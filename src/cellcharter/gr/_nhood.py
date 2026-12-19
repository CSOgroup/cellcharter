from __future__ import annotations

import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from squidpy._constants._pkg_constants import Key
from squidpy._docs import d
from squidpy.gr._utils import _assert_categorical_obs
from tqdm.auto import tqdm

from cellcharter.gr._utils import _assert_connectivity_key

_MAX_BATCH_EDGES = 4_000_000
_DIFF_PERM_BUDGET = 2_000_000
_TIE_RTOL = 1e-12


def _categorical_codes_and_categories(labels: pd.Series | pd.Categorical) -> tuple[np.ndarray, pd.Index]:
    if isinstance(labels, pd.Categorical):
        return np.asarray(labels.codes, dtype=np.intp), labels.categories
    if hasattr(labels, "cat"):
        return labels.cat.codes.to_numpy(dtype=np.intp, copy=False), labels.cat.categories
    cat = pd.Categorical(labels)
    return np.asarray(cat.codes, dtype=np.intp), cat.categories


def _parent_seed_sequence() -> np.random.SeedSequence:
    seed = int(np.random.randint(0, np.iinfo(np.int64).max, dtype=np.int64))
    return np.random.SeedSequence(seed)


def _extract_csr_edges(
    adj: sp.spmatrix | sp.sparray | np.ndarray,
) -> tuple[sp.spmatrix | sp.sparray, np.ndarray, np.ndarray, np.ndarray, bool]:
    if not sp.issparse(adj):
        adj = sp.csr_matrix(adj)
    elif adj.format != "csr":
        adj = adj.tocsr()
    n_obs = adj.shape[0]
    indptr = adj.indptr
    rows = np.repeat(np.arange(n_obs, dtype=np.intp), np.diff(indptr))
    cols = adj.indices.astype(np.intp, copy=False)
    data = np.asarray(adj.data)
    unit_weights = data.size > 0 and bool(np.all(data == 1))
    return adj, rows, cols, data, unit_weights


def _count_link_matrix(
    u_codes: np.ndarray,
    v_codes: np.ndarray,
    data: np.ndarray,
    n_clusters: int,
    unit_weights: bool,
    has_neg: bool,
) -> np.ndarray:
    if u_codes.size == 0 or n_clusters == 0:
        return np.zeros((n_clusters, n_clusters), dtype=np.float64)
    if has_neg:
        valid = (u_codes >= 0) & (v_codes >= 0)
        u_codes = u_codes[valid]
        v_codes = v_codes[valid]
        weights = None if unit_weights else data[valid]
    else:
        weights = None if unit_weights else data

    if u_codes.size == 0:
        return np.zeros((n_clusters, n_clusters), dtype=np.float64)

    flat = u_codes * n_clusters + v_codes
    counts = np.bincount(flat, weights=weights, minlength=n_clusters * n_clusters)
    return counts.reshape(n_clusters, n_clusters).astype(np.float64, copy=False)


def _stats_from_counts(
    counts: np.ndarray,
    row_sums: np.ndarray,
    cell_counts: np.ndarray,
    n_obs: int,
    total_deg: float,
    only_inter: bool,
    symmetric: bool,
) -> tuple[np.ndarray, np.ndarray]:
    n_clusters = counts.shape[0]
    if symmetric:
        observed = counts.astype(np.float64, copy=True)
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            observed = np.where(row_sums > 0, counts / row_sums, np.nan)

    expected = np.full((n_clusters, n_clusters), np.nan, dtype=np.float64)
    if total_deg > 0 and n_obs > 0:
        if not symmetric:
            expected[:] = cell_counts / float(n_obs)
        else:
            expected = np.outer(cell_counts, cell_counts) * (total_deg / float(n_obs * n_obs))
            diag = np.arange(n_clusters)
            expected[diag, diag] /= 2.0

    if only_inter:
        diag = np.arange(n_clusters)
        expected[diag, diag] = np.nan

    return observed, expected


def _stats_from_counts_batch(
    counts: np.ndarray,
    row_sums: np.ndarray | None,
    cell_counts: np.ndarray,
    n_obs: np.ndarray,
    total_deg: np.ndarray,
    log_fold_change: bool,
    only_inter: bool,
    symmetric: bool,
) -> np.ndarray:
    n_perms, n_clusters, _ = counts.shape
    if symmetric:
        observed = counts
    else:
        if row_sums is None:
            row_sums = counts.sum(axis=2, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            observed = np.where(row_sums > 0, counts / row_sums, np.nan)

    valid = (total_deg > 0) & (n_obs > 0)
    if not symmetric:
        expected = np.full((n_perms, 1, n_clusters), np.nan, dtype=np.float64)
        if np.any(valid):
            expected[valid, 0, :] = cell_counts[valid] / n_obs[valid, None]
    else:
        expected = np.full((n_perms, n_clusters, n_clusters), np.nan, dtype=np.float64)
        if np.any(valid):
            c_v = cell_counts[valid]
            scale = total_deg[valid] / (n_obs[valid] ** 2)
            exp_v = c_v[:, :, None] * c_v[:, None, :] * scale[:, None, None]
            diag = np.arange(n_clusters)
            exp_v[:, diag, diag] /= 2.0
            expected[valid] = exp_v

    with np.errstate(divide="ignore", invalid="ignore"):
        enrichment = np.log2(observed / expected) if log_fold_change else observed - expected

    if only_inter:
        diag = np.arange(n_clusters)
        enrichment[:, diag, diag] = np.nan

    return enrichment


def _run_nhood_perm_chunk(
    n_chunk: int,
    codes: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    weights: np.ndarray | None,
    n_clusters: int,
    symmetric: bool,
    has_neg: bool,
    is_graph_sym: bool,
    self_nodes: np.ndarray | None,
    self_weights: np.ndarray | None,
    obs_values: np.ndarray,
    batch_size: int,
    seed_seq: np.random.SeedSequence,
    edge_budget: int = _MAX_BATCH_EDGES,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed_seq)
    n_obs = codes.shape[0]
    n_edges = rows.shape[0]
    kk = n_clusters * n_clusters

    per_perm = max(1, n_edges + n_obs + kk)
    batch_len = max(1, min(n_chunk, batch_size, edge_budget // per_perm))
    idx_dtype = np.int32 if (n_clusters < 2_000_000_000 and batch_len * kk + 1 < 2_000_000_000) else np.intp
    codes_use = np.asarray(codes, dtype=idx_dtype)
    perm_buf = np.empty((batch_len, n_obs), dtype=idx_dtype)
    k_stride = idx_dtype(n_clusters)
    k1_stride = idx_dtype(n_clusters + 1)

    obs_sum = np.zeros((n_clusters, n_clusters), dtype=np.float64)
    pval_counts = np.zeros((n_clusters, n_clusters), dtype=np.int64)

    pos_mask = obs_values > 0
    neg_mask = obs_values < 0
    pos_thresh = obs_values[pos_mask] * (1.0 - _TIE_RTOL)
    neg_thresh = obs_values[neg_mask] * (1.0 - _TIE_RTOL)
    has_self = self_nodes is not None and self_nodes.size > 0
    w_dtype = np.float64 if weights is not None else np.int64

    done = 0
    while done < n_chunk:
        b = min(batch_len, n_chunk - done)
        p_slice = perm_buf[:b]
        p_slice[:] = codes_use
        rng.permuted(p_slice, axis=1, out=p_slice)

        batch_offsets = (np.arange(b, dtype=idx_dtype) * kk)[:, None]
        if n_edges > 0:
            cu = p_slice[:, rows]
            cv = p_slice[:, cols]
            if not has_neg:
                flat = cu * k_stride + cv + batch_offsets
                w_batch = None if weights is None else np.broadcast_to(weights, (b, n_edges)).ravel()
                cnts = np.bincount(flat.ravel(), weights=w_batch, minlength=b * kk).reshape(b, n_clusters, n_clusters)
            else:
                invalid_bin = b * kk
                inv_kk = idx_dtype(invalid_bin)
                valid = (cu >= 0) & (cv >= 0)
                flat = np.where(valid, cu * k_stride + cv + batch_offsets, inv_kk)
                w_batch = None if weights is None else np.broadcast_to(weights, (b, n_edges)).ravel()
                cnts = np.bincount(flat.ravel(), weights=w_batch, minlength=invalid_bin + 1)[:invalid_bin].reshape(
                    b, n_clusters, n_clusters
                )
            cnts = cnts.astype(w_dtype, copy=False)
        else:
            cnts = np.zeros((b, n_clusters, n_clusters), dtype=w_dtype)

        if is_graph_sym:
            m_batch = cnts + cnts.swapaxes(1, 2)
            if has_self:
                cs = p_slice[:, self_nodes]
                w_s = None if self_weights is None else np.broadcast_to(self_weights, (b, self_nodes.size)).ravel()
                if not has_neg:
                    flat_s = cs * k1_stride + batch_offsets
                    s_cnts = np.bincount(flat_s.ravel(), weights=w_s, minlength=b * kk).reshape(
                        b, n_clusters, n_clusters
                    )
                else:
                    invalid_bin = b * kk
                    inv_kk = idx_dtype(invalid_bin)
                    flat_s = np.where(cs >= 0, cs * k1_stride + batch_offsets, inv_kk)
                    s_cnts = np.bincount(flat_s.ravel(), weights=w_s, minlength=invalid_bin + 1)[:invalid_bin].reshape(
                        b, n_clusters, n_clusters
                    )
                m_batch = m_batch + s_cnts
        else:
            m_batch = cnts

        if symmetric:
            perm_obs = m_batch.astype(np.float64, copy=False)
        else:
            if has_neg and n_edges > 0:
                k_offsets = (np.arange(b, dtype=idx_dtype) * n_clusters)[:, None]
                inv_k = idx_dtype(b * n_clusters)
                if is_graph_sym:
                    cu_all = np.concatenate([cu, cv], axis=1)
                    if weights is None:
                        w_all = None
                    else:
                        w_parts = [weights, weights]
                        if has_self:
                            w_parts.append(self_weights)
                        w_sym = np.concatenate(w_parts)
                        w_all = np.broadcast_to(w_sym, (b, w_sym.size)).ravel()
                    if has_self:
                        cu_all = np.concatenate([cu_all, cs], axis=1)
                    valid_u = cu_all >= 0
                    flat_u = np.where(valid_u, cu_all + k_offsets, inv_k)
                    row_sums = (
                        np.bincount(flat_u.ravel(), weights=w_all, minlength=b * n_clusters + 1)[: b * n_clusters]
                        .reshape(b, n_clusters, 1)
                        .astype(np.float64, copy=False)
                    )
                else:
                    valid_u = cu >= 0
                    flat_u = np.where(valid_u, cu + k_offsets, inv_k)
                    w_u = None if weights is None else np.broadcast_to(weights, (b, n_edges)).ravel()
                    row_sums = (
                        np.bincount(flat_u.ravel(), weights=w_u, minlength=b * n_clusters + 1)[: b * n_clusters]
                        .reshape(b, n_clusters, 1)
                        .astype(np.float64, copy=False)
                    )
            else:
                row_sums = m_batch.sum(axis=2, keepdims=True)
            with np.errstate(divide="ignore", invalid="ignore"):
                perm_obs = np.where(row_sums > 0, m_batch / row_sums, np.nan)

        obs_sum += perm_obs.sum(axis=0)

        if np.any(pos_mask):
            pval_counts[pos_mask] += (perm_obs[:, pos_mask] < pos_thresh[None, :]).sum(axis=0)
        if np.any(neg_mask):
            pval_counts[neg_mask] += (perm_obs[:, neg_mask] > neg_thresh[None, :]).sum(axis=0)

        done += b

    return obs_sum, pval_counts


def _observed_n_clusters_links(adj, labels, symmetric=True):
    codes, categories = _categorical_codes_and_categories(labels)
    n_clusters = len(categories)
    _, rows, cols, data, unit_weights = _extract_csr_edges(adj)
    has_neg = bool((codes < 0).any())
    counts = _count_link_matrix(codes[rows], codes[cols], data, n_clusters, unit_weights, has_neg)
    if not symmetric:
        row_sums = counts.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            obs = np.where(row_sums > 0, counts / row_sums, np.nan)
    else:
        obs = counts
    return pd.DataFrame(obs, columns=categories, index=categories)


def _expected_n_clusters_links(adj, labels, only_inter=False, symmetric=True):
    codes, categories = _categorical_codes_and_categories(labels)
    n_clusters = len(categories)
    n_obs = adj.shape[0]
    total_deg = float(adj.sum(dtype=np.float64))
    valid_codes = codes[codes >= 0] if (codes < 0).any() else codes
    cell_counts = np.bincount(valid_codes, minlength=n_clusters).astype(np.float64)

    exp = np.full((n_clusters, n_clusters), np.nan, dtype=np.float64)
    if total_deg > 0 and n_obs > 0:
        if not symmetric:
            exp[:] = cell_counts / float(n_obs)
        else:
            exp = np.outer(cell_counts, cell_counts) * (total_deg / float(n_obs * n_obs))
            diag = np.arange(n_clusters)
            exp[diag, diag] /= 2.0
    if only_inter and not symmetric:
        diag = np.arange(n_clusters)
        exp[diag, diag] = np.nan
    elif only_inter and symmetric:
        # Upstream divides diagonal by 2 when symmetric; only_inter masking happens after.
        pass

    return pd.DataFrame(exp, columns=categories, index=categories)


def _nhood_enrichment(
    adj,
    labels,
    log_fold_change: bool = False,
    only_inter: bool = True,
    symmetric: bool = False,
    pvalues: bool = False,
    n_perms: int = 1000,
    n_jobs: int | None = 1,
    batch_size: int = 10,
    observed_expected=False,
):
    codes, cluster_categories = _categorical_codes_and_categories(labels)
    n_clusters = len(cluster_categories)
    n_obs = adj.shape[0]
    has_neg = bool((codes < 0).any())

    adj_csr, rows, cols, data, unit_weights = _extract_csr_edges(adj)
    is_adj_sym = (adj_csr != adj_csr.T).nnz == 0 if pvalues else False

    if only_inter and rows.size > 0:
        u_c = codes[rows]
        v_c = codes[cols]
        inter_mask = ((u_c != v_c) | (u_c < 0) | (v_c < 0)) if has_neg else (u_c != v_c)
        rows = rows[inter_mask]
        cols = cols[inter_mask]
        data = data[inter_mask]

    u_codes = codes[rows]
    v_codes = codes[cols]
    counts = _count_link_matrix(u_codes, v_codes, data, n_clusters, unit_weights, has_neg)
    if has_neg and u_codes.size > 0 and n_clusters > 0:
        valid_u = u_codes >= 0
        row_sums = np.bincount(
            u_codes[valid_u],
            weights=None if unit_weights else data[valid_u],
            minlength=n_clusters,
        )[:, None].astype(np.float64, copy=False)
    else:
        row_sums = counts.sum(axis=1, keepdims=True)
    total_deg = float(rows.size) if unit_weights else float(data.sum(dtype=np.float64))

    if not pvalues:
        valid_codes = codes[codes >= 0] if has_neg else codes
        cell_counts = np.bincount(valid_codes, minlength=n_clusters).astype(np.float64)
        obs_arr, exp_arr = _stats_from_counts(counts, row_sums, cell_counts, n_obs, total_deg, only_inter, symmetric)
        observed = pd.DataFrame(obs_arr, columns=cluster_categories, index=cluster_categories)
        expected = pd.DataFrame(exp_arr, columns=cluster_categories, index=cluster_categories)
    else:
        if symmetric:
            obs_arr = counts
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                obs_arr = np.where(row_sums > 0, counts / row_sums, np.nan)
        observed = pd.DataFrame(obs_arr, columns=cluster_categories, index=cluster_categories)

        if n_perms <= 0:
            exp_arr = np.full_like(obs_arr, np.nan)
            pval_arr = np.full_like(obs_arr, np.nan)
        else:
            weights = None if unit_weights else data.astype(np.float64, copy=False)
            if is_adj_sym and rows.size > 0:
                self_mask = rows == cols
                has_self = bool(np.any(self_mask))
                self_nodes = rows[self_mask] if has_self else None
                self_weights = weights[self_mask] if (has_self and weights is not None) else None
                upper_mask = rows < cols
                rows_use = rows[upper_mask]
                cols_use = cols[upper_mask]
                weights_use = weights[upper_mask] if weights is not None else None
            else:
                self_nodes = None
                self_weights = None
                rows_use = rows
                cols_use = cols
                weights_use = weights

            n_workers = (os.cpu_count() or 1) if (n_jobs is None or n_jobs == -1) else max(1, int(n_jobs))
            n_workers = min(n_workers, n_perms)
            eff_batch = max(1, int(batch_size))
            per_worker_budget = max(1, _MAX_BATCH_EDGES // n_workers)
            seed_seqs = _parent_seed_sequence().spawn(n_workers)

            if n_workers == 1:
                with tqdm(total=n_perms, disable=True) as pbar:
                    obs_sum, pval_counts = _run_nhood_perm_chunk(
                        n_perms,
                        codes,
                        rows_use,
                        cols_use,
                        weights_use,
                        n_clusters,
                        symmetric,
                        has_neg,
                        is_adj_sym,
                        self_nodes,
                        self_weights,
                        obs_arr,
                        eff_batch,
                        seed_seqs[0],
                        edge_budget=per_worker_budget,
                    )
                    pbar.update(n_perms)
            else:
                chunk_size = (n_perms + n_workers - 1) // n_workers
                chunks = [
                    min(chunk_size, n_perms - i * chunk_size) for i in range(n_workers) if i * chunk_size < n_perms
                ]
                obs_sum = np.zeros((n_clusters, n_clusters), dtype=np.float64)
                pval_counts = np.zeros((n_clusters, n_clusters), dtype=np.int64)
                with ThreadPoolExecutor(max_workers=len(chunks)) as executor:
                    futures = [
                        executor.submit(
                            _run_nhood_perm_chunk,
                            chunk_n,
                            codes,
                            rows_use,
                            cols_use,
                            weights_use,
                            n_clusters,
                            symmetric,
                            has_neg,
                            is_adj_sym,
                            self_nodes,
                            self_weights,
                            obs_arr,
                            eff_batch,
                            seed_seqs[i],
                            edge_budget=per_worker_budget,
                        )
                        for i, chunk_n in enumerate(chunks)
                    ]
                    for future in futures:
                        c_sum, c_pval = future.result()
                        obs_sum += c_sum
                        pval_counts += c_pval

            exp_arr = obs_sum / float(n_perms)
            pval_arr = 1.0 - (pval_counts / float(n_perms))

        expected = pd.DataFrame(exp_arr, columns=cluster_categories, index=cluster_categories)
        emprical_pvalues = pd.DataFrame(pval_arr, columns=observed.columns, index=observed.index)

    with np.errstate(divide="ignore", invalid="ignore"):
        enrichment = np.log2(observed / expected) if log_fold_change else observed - expected
    if only_inter:
        diagonal = np.eye(n_clusters, dtype=bool)
        observed = observed.mask(diagonal)
        expected = expected.mask(diagonal)
        enrichment = enrichment.mask(diagonal)

    result = {"enrichment": enrichment}

    if pvalues:
        result["pvalue"] = emprical_pvalues

    if observed_expected:
        result["observed"] = observed
        result["expected"] = expected
    return result


@d.dedent
def nhood_enrichment(
    adata: AnnData,
    cluster_key: str,
    connectivity_key: str | None = None,
    log_fold_change: bool = False,
    only_inter: bool = True,
    symmetric: bool = False,
    pvalues: bool = False,
    n_perms: int = 1000,
    n_jobs: int | None = 1,
    batch_size: int = 10,
    observed_expected: bool = False,
    copy: bool = False,
) -> dict | None:
    """
    A modified version of squidpy's `neighborhood enrichment <https://squidpy.readthedocs.io/en/stable/api/squidpy.gr.nhood_enrichment.html>`_.

    This function computes the neighborhood enrichment between clusters in the spatial graph.
    It allows for the computation of the expected neighborhood enrichment using the analytical formula or by permutation.
    The analytical version is much faster, but the version based on permutation allows to estimate p-values for each enrichment value.

    Setting the symmetric parameter to `False` allows to compute the neighborhood enrichment between `cell1` and `cell2` as the ratio between the number of links between `cell1` and `cell2` and the total number of links of `cell1`.
    This results in enrichment values that are not symmetric, i.e. the neighborhood enrichment between `cell1` and `cell2` is not equal to the enrichment between `cell2` and `cell1`.

    Parameters
    ----------
    %(adata)s
    %(cluster_key)s
    %(conn_key)s
    only_inter
        Consider only links between cells that belong to the different clusters.
    symmetric
        If `True`, the neighborhood enrichment between `cell1` and `cell2` is equal to the enrichment between `cell2` and `cell1`.
    pvalues
        If `True`, compute the p-values for each neighborhood enrichment value using permutation of the cluster labels.
    n_perms
        Number of permutations to use to compute the expected neighborhood enrichment if `pvalues` is `True`.
    n_jobs
        Number of jobs to run in parallel if `pvalues` is `True`.
    batch_size
        Number of permutations to run in each batch if `pvalues` is `True`.
    %(copy)s
    observed_expected
        If `True`, return the observed and expected neighborhood proportions.

    Returns
    -------
    If ``copy = True``, returns a :class:`dict` with the following keys:
        - ``'enrichment'`` - the neighborhood enrichment.
        - ``'pvalue'`` - the enrichment pvalues (if `pvalues` is `True`).
        - ``'observed'`` - the observed neighborhood proportions (if `observed_expected is True`).
        - ``'expected'`` - the expected neighborhood proportions (if `observed_expected is True`).

    Otherwise, modifies the ``adata`` with the following key:
        - :attr:`anndata.AnnData.uns` ``['{cluster_key}_nhood_enrichment']`` - the above mentioned dict.
        - :attr:`anndata.AnnData.uns` ``['{cluster_key}_nhood_enrichment']['params']`` - the parameters used.
    """
    connectivity_key = Key.obsp.spatial_conn(connectivity_key)
    _assert_connectivity_key(adata, connectivity_key)
    _assert_categorical_obs(adata, key=cluster_key)

    result = _nhood_enrichment(
        adata.obsp[connectivity_key],
        adata.obs[cluster_key],
        log_fold_change=log_fold_change,
        only_inter=only_inter,
        symmetric=symmetric,
        pvalues=pvalues,
        n_perms=n_perms,
        n_jobs=n_jobs,
        batch_size=batch_size,
        observed_expected=observed_expected,
    )

    if copy:
        return result
    else:
        adata.uns[f"{cluster_key}_nhood_enrichment"] = result
        adata.uns[f"{cluster_key}_nhood_enrichment"]["params"] = {
            "connectivity_key": connectivity_key,
            "log_fold_change": log_fold_change,
            "only_inter": only_inter,
            "symmetric": symmetric,
            "pvalues": pvalues,
            "n_perms": n_perms if pvalues else None,
        }


def _diff_nhood_enrichment(
    labels: pd.Categorical,
    conditions: pd.Categorical,
    condition_groups: tuple[str, str],
    connectivities: sp.csr_matrix,
    pvalues: bool = False,
    libraries: pd.Categorical | None = None,
    n_perms: int = 1000,
    n_jobs: int = 1,
    **nhood_kwargs,
):
    del n_jobs  # Vectorized NumPy batching replaces process-pool spawning.
    allowed_kwargs = {"log_fold_change", "only_inter", "symmetric", "batch_size", "observed_expected"}
    unknown_kwargs = set(nhood_kwargs) - allowed_kwargs
    if unknown_kwargs:
        bad = ", ".join(sorted(unknown_kwargs))
        raise TypeError(f"_diff_nhood_enrichment() got unexpected keyword argument(s): {bad}")
    log_fold_change = nhood_kwargs.get("log_fold_change", False)
    only_inter = nhood_kwargs.get("only_inter", True)
    symmetric = nhood_kwargs.get("symmetric", False)

    codes, cluster_categories = _categorical_codes_and_categories(labels)
    n_clusters = len(cluster_categories)
    has_neg = bool((codes < 0).any())

    cond_codes, cond_categories = _categorical_codes_and_categories(conditions)
    cond_to_idx = {cat: idx for idx, cat in enumerate(cond_categories)}
    n_conds = len(cond_categories)

    _, rows, cols, data, unit_weights = _extract_csr_edges(connectivities)
    if only_inter and rows.size > 0:
        u_c = codes[rows]
        v_c = codes[cols]
        inter_mask = ((u_c != v_c) | (u_c < 0) | (v_c < 0)) if has_neg else (u_c != v_c)
        rows = rows[inter_mask]
        cols = cols[inter_mask]
        data = data[inter_mask]

    u_codes = codes[rows]
    v_codes = codes[cols]
    valid_both = (u_codes >= 0) & (v_codes >= 0) if has_neg else np.ones(rows.size, dtype=bool)
    valid_src = (u_codes >= 0) if has_neg else np.ones(rows.size, dtype=bool)

    req_cond_to_idx: dict[object, int] = {}
    for cat in condition_groups:
        if cat in cond_to_idx and cat not in req_cond_to_idx:
            req_cond_to_idx[cat] = len(req_cond_to_idx)
    n_req = len(req_cond_to_idx)
    if n_req > 0:
        cond_remap = np.full(n_conds, -1, dtype=np.intp)
        for cat, r_idx in req_cond_to_idx.items():
            cond_remap[cond_to_idx[cat]] = r_idx
        req_codes = np.where(cond_codes >= 0, cond_remap[np.maximum(cond_codes, 0)], -1)
    else:
        req_codes = np.full(cond_codes.shape, -1, dtype=np.intp)

    # Per-condition cell counts, link matrices (both endpoints labeled), and normalization totals (retained edges).
    valid_cells = (codes >= 0) & (req_codes >= 0)
    n_obs_cond = np.bincount(req_codes[req_codes >= 0], minlength=n_req).astype(np.int64)
    cnt_cond = (
        np.bincount(req_codes[valid_cells] * n_clusters + codes[valid_cells], minlength=n_req * n_clusters)
        .reshape(n_req, n_clusters)
        .astype(np.float64)
    )

    req_u = req_codes[rows]
    req_v = req_codes[cols]
    same_cond = (req_u == req_v) & (req_u >= 0)
    same_cond_both = same_cond & valid_both
    if np.any(same_cond_both):
        flat_c = (
            req_u[same_cond_both] * (n_clusters * n_clusters)
            + u_codes[same_cond_both] * n_clusters
            + v_codes[same_cond_both]
        )
        w_c = None if unit_weights else data[same_cond_both]
        m_cond = (
            np.bincount(flat_c, weights=w_c, minlength=n_req * n_clusters * n_clusters)
            .reshape(n_req, n_clusters, n_clusters)
            .astype(np.float64)
        )
    else:
        m_cond = np.zeros((n_req, n_clusters, n_clusters), dtype=np.float64)

    if np.any(same_cond):
        deg_cond = np.bincount(
            req_u[same_cond],
            weights=None if unit_weights else data[same_cond],
            minlength=n_req,
        ).astype(np.float64)
    else:
        deg_cond = np.zeros(n_req, dtype=np.float64)

    if has_neg:
        same_cond_src = same_cond & valid_src
        if np.any(same_cond_src):
            flat_rc = req_u[same_cond_src] * n_clusters + u_codes[same_cond_src]
            w_rc = None if unit_weights else data[same_cond_src]
            row_sums_cond = (
                np.bincount(flat_rc, weights=w_rc, minlength=n_req * n_clusters)
                .reshape(n_req, n_clusters, 1)
                .astype(np.float64)
            )
        else:
            row_sums_cond = np.zeros((n_req, n_clusters, 1), dtype=np.float64)
    else:
        row_sums_cond = m_cond.sum(axis=2, keepdims=True)

    enrichments = {}
    diag = np.arange(n_clusters)
    for condition in condition_groups:
        c_idx = req_cond_to_idx.get(condition)
        if c_idx is None:
            enr = np.full((n_clusters, n_clusters), np.nan, dtype=np.float64)
        else:
            m_c = m_cond[c_idx]
            obs_c, exp_c = _stats_from_counts(
                m_c,
                row_sums_cond[c_idx],
                cnt_cond[c_idx],
                int(n_obs_cond[c_idx]),
                float(deg_cond[c_idx]),
                only_inter,
                symmetric,
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                enr = np.log2(obs_c / exp_c) if log_fold_change else obs_c - exp_c
            if only_inter:
                enr[diag, diag] = np.nan
        enrichments[condition] = pd.DataFrame(enr, columns=cluster_categories, index=cluster_categories)

    if pvalues:
        # Factorize libraries; reserve slot L for any missing (NaN) library so permutation totals stay exact.
        lib_codes_raw, _ = pd.factorize(libraries, sort=False)
        n_libs_valid = int(lib_codes_raw.max()) + 1 if lib_codes_raw.size > 0 else 0
        has_nan_lib = bool((lib_codes_raw < 0).any())
        n_lib_slots = n_libs_valid + (1 if has_nan_lib else 0)
        lib_codes = np.where(lib_codes_raw >= 0, lib_codes_raw, n_libs_valid) if has_nan_lib else lib_codes_raw

        n_obs_lib = np.bincount(lib_codes, minlength=n_lib_slots).astype(np.float64)
        valid_cell_lib = codes >= 0 if has_neg else slice(None)
        cnt_lib = (
            np.bincount(
                lib_codes[valid_cell_lib] * n_clusters + codes[valid_cell_lib], minlength=n_lib_slots * n_clusters
            )
            .reshape(n_lib_slots, n_clusters)
            .astype(np.float64)
        )

        lib_u = lib_codes[rows]
        lib_v = lib_codes[cols]
        all_intra_lib = bool(np.all(lib_u == lib_v)) if rows.size > 0 else True
        if all_intra_lib:
            if np.any(valid_both):
                flat_l = (
                    lib_u[valid_both] * (n_clusters * n_clusters)
                    + u_codes[valid_both] * n_clusters
                    + v_codes[valid_both]
                )
                w_l = None if unit_weights else data[valid_both]
                m_lib = (
                    np.bincount(flat_l, weights=w_l, minlength=n_lib_slots * n_clusters * n_clusters)
                    .reshape(n_lib_slots, n_clusters, n_clusters)
                    .astype(np.float64)
                )
            else:
                m_lib = np.zeros((n_lib_slots, n_clusters, n_clusters), dtype=np.float64)
            deg_lib = (
                np.bincount(lib_u, weights=None if unit_weights else data, minlength=n_lib_slots).astype(np.float64)
                if rows.size > 0
                else np.zeros(n_lib_slots, dtype=np.float64)
            )
            if has_neg and np.any(valid_src):
                flat_rl = lib_u[valid_src] * n_clusters + u_codes[valid_src]
                w_rl = None if unit_weights else data[valid_src]
                row_sums_lib = (
                    np.bincount(flat_rl, weights=w_rl, minlength=n_lib_slots * n_clusters)
                    .reshape(n_lib_slots, n_clusters)
                    .astype(np.float64)
                )
            else:
                row_sums_lib = None
            m_pairs = None
            deg_pairs = None
            row_sums_pairs = None
            pair_u = None
            pair_v = None
        else:
            # Store only active (lib_u, lib_v) pairs to avoid O(L^2 * K^2) dense memory on large library counts.
            pair_key = lib_u * n_lib_slots + lib_v
            uniq_keys, pair_inv = np.unique(pair_key, return_inverse=True)
            n_pairs = uniq_keys.size
            pair_u = uniq_keys // n_lib_slots
            pair_v = uniq_keys % n_lib_slots
            if np.any(valid_both):
                flat_lp = (
                    pair_inv[valid_both] * (n_clusters * n_clusters)
                    + u_codes[valid_both] * n_clusters
                    + v_codes[valid_both]
                )
                w_lp = None if unit_weights else data[valid_both]
                m_pairs = (
                    np.bincount(flat_lp, weights=w_lp, minlength=n_pairs * n_clusters * n_clusters)
                    .reshape(n_pairs, n_clusters, n_clusters)
                    .astype(np.float64)
                )
            else:
                m_pairs = np.zeros((n_pairs, n_clusters, n_clusters), dtype=np.float64)
            deg_pairs = np.bincount(pair_inv, weights=None if unit_weights else data, minlength=n_pairs).astype(
                np.float64
            )
            if has_neg and np.any(valid_src):
                flat_rp = pair_inv[valid_src] * n_clusters + u_codes[valid_src]
                w_rp = None if unit_weights else data[valid_src]
                row_sums_pairs = (
                    np.bincount(flat_rp, weights=w_rp, minlength=n_pairs * n_clusters)
                    .reshape(n_pairs, n_clusters)
                    .astype(np.float64)
                )
            else:
                row_sums_pairs = None
            m_lib = None
            deg_lib = None
            row_sums_lib = None

    result = {}
    rng = np.random.default_rng(_parent_seed_sequence()) if pvalues else None

    for condition1, condition2 in combinations(condition_groups, 2):
        observed_diff_enrichment = enrichments[condition1] - enrichments[condition2]
        result_key = f"{condition1}_{condition2}"
        result[result_key] = {"enrichment": observed_diff_enrichment}

        if pvalues:
            obs_arr = observed_diff_enrichment.to_numpy(dtype=np.float64)
            pval_counts = np.zeros_like(obs_arr)
            c1_idx = cond_to_idx.get(condition1, -1)
            c2_idx = cond_to_idx.get(condition2, -1)
            s1_libs = np.unique(lib_codes[cond_codes == c1_idx]) if c1_idx >= 0 else np.empty(0, dtype=np.intp)
            s2_libs = np.unique(lib_codes[cond_codes == c2_idx]) if c2_idx >= 0 else np.empty(0, dtype=np.intp)
            n1 = s1_libs.size
            all_libs = np.concatenate((s1_libs, s2_libs))

            if n_perms > 0 and all_libs.size > 0:
                kk = max(1, n_clusters * n_clusters)
                pair_dim = 0 if all_intra_lib else n_pairs
                per_draw = max(1, kk + n_lib_slots + all_libs.size + pair_dim)
                perm_batch = max(1, min(n_perms, _DIFF_PERM_BUDGET // per_draw))
                perm_buf = np.empty((perm_batch, all_libs.size), dtype=np.intp)
                in_g1_buf = np.empty((perm_batch, n_lib_slots), dtype=bool)
                in_g0_buf = np.empty((perm_batch, n_lib_slots), dtype=bool)
                pos = obs_arr > 0
                neg = obs_arr < 0
                e1_arr = enrichments[condition1].to_numpy(dtype=np.float64)
                e2_arr = enrichments[condition2].to_numpy(dtype=np.float64)
                finite_obs = np.isfinite(obs_arr)
                scale = np.where(
                    finite_obs,
                    np.maximum(np.abs(obs_arr), np.maximum(np.abs(e1_arr), np.abs(e2_arr))),
                    0.0,
                )
                tie_tol = _TIE_RTOL * scale
                pos_thresh = np.where(finite_obs[pos], obs_arr[pos] - tie_tol[pos], obs_arr[pos])
                neg_thresh = np.where(finite_obs[neg], obs_arr[neg] + tie_tol[neg], obs_arr[neg])

                done = 0
                while done < n_perms:
                    b = min(perm_batch, n_perms - done)
                    p_all = perm_buf[:b]
                    p_all[:] = all_libs
                    rng.permuted(p_all, axis=1, out=p_all)
                    p_s1 = p_all[:, :n1]

                    in_g1 = in_g1_buf[:b]
                    in_g0 = in_g0_buf[:b]
                    in_g1.fill(False)
                    if p_s1.size > 0:
                        in_g1[np.arange(b)[:, None], p_s1] = True
                    np.logical_not(in_g1, out=in_g0)

                    g1_f = in_g1.astype(np.float64)
                    g0_f = in_g0.astype(np.float64)
                    n_1 = g1_f @ n_obs_lib
                    n_0 = g0_f @ n_obs_lib
                    cnt_1 = g1_f @ cnt_lib
                    cnt_0 = g0_f @ cnt_lib
                    if all_intra_lib:
                        m_1 = np.tensordot(g1_f, m_lib, axes=(1, 0))
                        m_0 = np.tensordot(g0_f, m_lib, axes=(1, 0))
                        deg_1 = g1_f @ deg_lib
                        deg_0 = g0_f @ deg_lib
                        row_1 = (
                            np.tensordot(g1_f, row_sums_lib, axes=(1, 0))[:, :, None]
                            if row_sums_lib is not None
                            else None
                        )
                        row_0 = (
                            np.tensordot(g0_f, row_sums_lib, axes=(1, 0))[:, :, None]
                            if row_sums_lib is not None
                            else None
                        )
                    else:
                        p_step = max(1, _DIFF_PERM_BUDGET // b)
                        if n_pairs <= p_step:
                            active_g1 = (in_g1[:, pair_u] & in_g1[:, pair_v]).astype(np.float64)
                            active_g0 = (in_g0[:, pair_u] & in_g0[:, pair_v]).astype(np.float64)
                            m_1 = np.tensordot(active_g1, m_pairs, axes=(1, 0))
                            m_0 = np.tensordot(active_g0, m_pairs, axes=(1, 0))
                            deg_1 = active_g1 @ deg_pairs
                            deg_0 = active_g0 @ deg_pairs
                            row_1 = (
                                np.tensordot(active_g1, row_sums_pairs, axes=(1, 0))[:, :, None]
                                if row_sums_pairs is not None
                                else None
                            )
                            row_0 = (
                                np.tensordot(active_g0, row_sums_pairs, axes=(1, 0))[:, :, None]
                                if row_sums_pairs is not None
                                else None
                            )
                        else:
                            m_1 = np.zeros((b, n_clusters, n_clusters), dtype=np.float64)
                            m_0 = np.zeros((b, n_clusters, n_clusters), dtype=np.float64)
                            deg_1 = np.zeros(b, dtype=np.float64)
                            deg_0 = np.zeros(b, dtype=np.float64)
                            row_1 = (
                                np.zeros((b, n_clusters, 1), dtype=np.float64) if row_sums_pairs is not None else None
                            )
                            row_0 = (
                                np.zeros((b, n_clusters, 1), dtype=np.float64) if row_sums_pairs is not None else None
                            )
                            for p0 in range(0, n_pairs, p_step):
                                p1 = min(n_pairs, p0 + p_step)
                                pu = pair_u[p0:p1]
                                pv = pair_v[p0:p1]
                                ag1 = (in_g1[:, pu] & in_g1[:, pv]).astype(np.float64)
                                ag0 = (in_g0[:, pu] & in_g0[:, pv]).astype(np.float64)
                                m_1 += np.tensordot(ag1, m_pairs[p0:p1], axes=(1, 0))
                                m_0 += np.tensordot(ag0, m_pairs[p0:p1], axes=(1, 0))
                                deg_1 += ag1 @ deg_pairs[p0:p1]
                                deg_0 += ag0 @ deg_pairs[p0:p1]
                                if row_sums_pairs is not None:
                                    row_1 += np.tensordot(ag1, row_sums_pairs[p0:p1], axes=(1, 0))[:, :, None]
                                    row_0 += np.tensordot(ag0, row_sums_pairs[p0:p1], axes=(1, 0))[:, :, None]

                    enr_0 = _stats_from_counts_batch(
                        m_0, row_0, cnt_0, n_0, deg_0, log_fold_change, only_inter, symmetric
                    )
                    enr_1 = _stats_from_counts_batch(
                        m_1, row_1, cnt_1, n_1, deg_1, log_fold_change, only_inter, symmetric
                    )
                    with np.errstate(divide="ignore", invalid="ignore"):
                        diff_perms = enr_0 - enr_1

                    if np.any(pos):
                        pval_counts[pos] += (diff_perms[:, pos] < pos_thresh[None, :]).sum(axis=0)
                    if np.any(neg):
                        pval_counts[neg] += (diff_perms[:, neg] > neg_thresh[None, :]).sum(axis=0)

                    done += b

            result[result_key]["pvalue_counts"] = pval_counts

    return result


@d.dedent
def diff_nhood_enrichment(
    adata: AnnData,
    cluster_key: str,
    condition_key: str,
    condition_groups: tuple[str, str] | None = None,
    connectivity_key: str | None = None,
    pvalues: bool = False,
    library_key: str | None = "library_id",
    n_perms: int = 1000,
    n_jobs: int | None = None,
    copy: bool = False,
    **nhood_kwargs,
) -> dict | None:
    r"""
    Differential neighborhood enrichment between conditions.

    Parameters
    ----------
    %(adata)s
    %(cluster_key)s

    condition_key
        Key in :attr:`anndata.AnnData.obs` where the sample condition is stored.
    condition_groups
        The condition groups to compare. If `None`, all conditions in `condition_key` will be used.
    %(conn_key)s
    pvalues
        If `True`, compute the p-values for each differential neighborhood enrichment through permutation of the condition key for each Z-dimension.
    library_key
        If multiple library_id, column in anndata.AnnData.obs which stores mapping between library_id and obs. Used only if `pvalues` is `True` to permute the condition labels.
    n_perms
        Number of permutations to use to compute the expected neighborhood enrichment if `pvalues` is `True`.
    n_jobs
        Kept for backwards compatibility; permutations run via vectorized NumPy batching in the caller process.

    %(copy)s
    nhood_kwargs
        Keyword arguments for :func:`gr.nhood_enrichment`. The following arguments are not allowed:
            - ``n_perms``
            - ``pvalues``
            - ``n_jobs``

    Returns
    -------
    If ``copy = True``, returns a :class:`dict` of all pairwise differential neighborhood enrichments between conditions stored as ``{condition1}_{condition2}``.
    The differential neighborhood enrichment is a :class:`dict` with the following keys:
        - ``'enrichment'`` - the differential neighborhood enrichment.
        - ``'pvalue'`` - the enrichment pvalues (if `pvalues` is `True`).

    """
    connectivity_key = Key.obsp.spatial_conn(connectivity_key)
    _assert_connectivity_key(adata, connectivity_key)
    _assert_categorical_obs(adata, key=cluster_key)
    _assert_categorical_obs(adata, key=condition_key)

    if condition_groups is None:
        condition_groups = adata.obs[condition_key].cat.categories

    if "observed_expected" in nhood_kwargs:
        warnings.warn(
            "The `observed_expected` can be used only in `pl.nhood_enrichment`, hence it will be ignored.", stacklevel=2
        )
        nhood_kwargs.pop("observed_expected")

    diff_nhood = _diff_nhood_enrichment(
        labels=adata.obs[cluster_key],
        conditions=adata.obs[condition_key],
        condition_groups=condition_groups,
        connectivities=adata.obsp[connectivity_key],
        pvalues=pvalues,
        libraries=adata.obs[library_key] if pvalues else None,
        n_perms=n_perms,
        n_jobs=n_jobs,
        **nhood_kwargs,
    )

    result = {}
    for condition_pair_key in diff_nhood.keys():
        result[condition_pair_key] = {}
        result[condition_pair_key]["enrichment"] = diff_nhood[condition_pair_key]["enrichment"]
        if pvalues:
            result[condition_pair_key]["pvalue"] = pd.DataFrame(
                1 - (diff_nhood[condition_pair_key]["pvalue_counts"] / n_perms),
                columns=diff_nhood[condition_pair_key]["enrichment"].columns,
                index=diff_nhood[condition_pair_key]["enrichment"].index,
            )

    if copy:
        return result
    else:
        adata.uns[f"{cluster_key}_{condition_key}_diff_nhood_enrichment"] = result

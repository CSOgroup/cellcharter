from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sps
from anndata import AnnData
from scipy.sparse import spdiags
from squidpy._constants._pkg_constants import Key as sqKey
from squidpy._docs import d
from tqdm.auto import tqdm

from cellcharter._constants._pkg_constants import Key
from cellcharter._utils import str2list


def _aggregate_mean(adj, x):
    return adj @ x


def _aggregate_var(adj, x):
    mean = adj @ x
    mean_squared = adj @ (x * x)
    return mean_squared - mean * mean


def _aggregate(adj, x, method):
    if method == "mean":
        return _aggregate_mean(adj, x)
    elif method == "var":
        return _aggregate_var(adj, x)
    else:
        raise NotImplementedError


def _mul_broadcast(mat1, mat2):
    return spdiags(mat2, 0, len(mat2), len(mat2)) * mat1


def _hop(adj_hop, adj, adj_visited=None):
    adj_hop = adj_hop @ adj

    if adj_visited is not None:
        adj_hop = adj_hop > adj_visited  # Logical not for sparse matrices
        adj_visited = adj_visited + adj_hop

    return adj_hop, adj_visited


def _normalize(adj):
    deg = np.array(np.sum(adj, axis=1)).squeeze()

    with warnings.catch_warnings():
        # If a cell doesn't have neighbors deg = 0 -> divide by zero
        warnings.filterwarnings(action="ignore", category=RuntimeWarning)
        deg_inv = 1 / deg
    deg_inv[deg_inv == float("inf")] = 0

    return _mul_broadcast(adj, deg_inv)


def _normalize_hop(adj_hop):
    deg = np.asarray(adj_hop.sum(axis=1)).ravel()
    deg_inv = np.zeros(deg.shape[0], dtype=np.float64)
    nz = deg > 0
    deg_inv[nz] = 1.0 / deg[nz]
    if adj_hop.format == "csr":
        adj_f = adj_hop.astype(np.float64)
        adj_f.data *= np.repeat(deg_inv, np.diff(adj_f.indptr))
        return adj_f
    return _mul_broadcast(adj_hop, deg_inv)


def _setdiag(array, value):
    # Same matrix as `array.tolil().setdiag(value)` then `.tocsr()`, built from COO in one step:
    # LIL sets the diagonal item by item in Python, which is slow on large graphs.
    csr = sps.csr_array if isinstance(array, sps.sparray) else sps.csr_matrix
    coo = array.tocoo()
    off_diag = coo.row != coo.col
    n = min(array.shape)
    rows = np.concatenate([coo.row[off_diag], np.arange(n, dtype=coo.row.dtype)])
    cols = np.concatenate([coo.col[off_diag], np.arange(n, dtype=coo.col.dtype)])
    data = np.concatenate([coo.data[off_diag], np.full(n, value, dtype=array.dtype)])
    array = csr((data, (rows, cols)), shape=array.shape, dtype=array.dtype)
    if value == 0:
        array.eliminate_zeros()
    return array


def _zero_diag_bool_csr(adj):
    if adj.format != "csr":
        return _setdiag(adj.astype(bool), 0)
    adj_b = adj.astype(bool, copy=True)
    adj_b.sum_duplicates()
    adj_b.eliminate_zeros()
    if adj_b.nnz == 0:
        return adj_b
    row_ids = np.repeat(np.arange(adj_b.shape[0], dtype=adj_b.indices.dtype), np.diff(adj_b.indptr))
    diag_mask = adj_b.indices == row_ids
    if np.any(diag_mask):
        adj_b.data[diag_mask] = False
        adj_b.eliminate_zeros()
    return adj_b


def _aggregate_neighbors(
    adj: sps.spmatrix,
    X: np.ndarray,
    nhood_layers: list,
    aggregations: str | list | None = "mean",
    disable_tqdm: bool = True,
    out: np.ndarray | None = None,
) -> np.ndarray:
    for agg in aggregations:
        if agg not in ("mean", "var"):
            raise NotImplementedError

    is_sparse_X = sps.issparse(X)
    has_var = "var" in aggregations
    layer_set = set(nhood_layers)
    max_layer = max(layer_set) if layer_set else -1
    nonzero_layers = [i for i in range(max_layer + 1) if i > 0 and i in layer_set]
    last_nonzero = nonzero_layers[-1] if nonzero_layers else 0

    adj = _zero_diag_bool_csr(adj)
    adj_hop = adj
    adj_visited = _setdiag(adj.copy(), 1) if last_nonzero > 1 else None

    if is_sparse_X:
        X_use = X.astype(np.float64, copy=False) if X.dtype != np.float64 else X
        X_sq = X_use.power(2) if has_var else None
        Xs = []
        for i in tqdm(range(0, max_layer + 1), disable=disable_tqdm):
            if i in layer_set:
                if i == 0:
                    Xs.append(X)
                else:
                    if i > 1:
                        adj_hop = adj_hop @ adj
                        adj_hop = adj_hop > adj_visited
                        if i < last_nonzero:
                            adj_visited = adj_visited + adj_hop
                    adj_hop_norm = _normalize_hop(adj_hop)
                    mean = adj_hop_norm @ X_use
                    for agg in aggregations:
                        if agg == "mean":
                            Xs.append(mean)
                        else:
                            Xs.append((adj_hop_norm @ X_sq) - mean.multiply(mean))

        if not Xs:
            csr_cls = sps.csr_array if isinstance(X, sps.sparray) else sps.csr_matrix
            return csr_cls((X.shape[0], 0), dtype=np.float32)
        res = sps.hstack(Xs, format="csr").astype(np.float32, copy=False)
        if isinstance(X, sps.sparray) and not isinstance(res, sps.sparray):
            return sps.csr_array(res)
        if not isinstance(X, sps.sparray) and isinstance(res, sps.sparray):
            return sps.csr_matrix(res)
        return res

    X_dense = np.asarray(X)
    n_obs, n_features = X_dense.shape
    out_cols = n_features * ((1 if 0 in layer_set else 0) + len(nonzero_layers) * len(aggregations))
    res = out if out is not None else np.empty((n_obs, out_cols), dtype=np.float32)

    if nonzero_layers:
        if has_var:
            X_both = np.empty((n_obs, n_features * 2), dtype=np.float64)
            X_both[:, :n_features] = X_dense
            X_both[:, n_features:] = X_dense * X_dense
        else:
            X_both = np.asarray(X_dense, dtype=np.float64)
    else:
        X_both = None

    col = 0
    for i in tqdm(range(0, max_layer + 1), disable=disable_tqdm):
        if i in layer_set:
            if i == 0:
                res[:, col : col + n_features] = X_dense
                col += n_features
            else:
                if i > 1:
                    adj_hop = adj_hop @ adj
                    adj_hop = adj_hop > adj_visited
                    if i < last_nonzero:
                        adj_visited = adj_visited + adj_hop

                deg = np.diff(adj_hop.indptr)
                deg_inv = np.zeros(n_obs, dtype=np.float64)
                nz = deg > 0
                deg_inv[nz] = 1.0 / deg[nz]

                adj_f = sps.csr_matrix(
                    (np.ones(adj_hop.nnz, dtype=np.float64), adj_hop.indices, adj_hop.indptr),
                    shape=adj_hop.shape,
                )
                hop_sum = adj_f @ X_both
                hop_sum *= deg_inv[:, None]
                if has_var:
                    mean = hop_sum[:, :n_features]
                    var = hop_sum[:, n_features:] - mean * mean
                    for agg in aggregations:
                        res[:, col : col + n_features] = mean if agg == "mean" else var
                        col += n_features
                else:
                    for _ in aggregations:
                        res[:, col : col + n_features] = hop_sum
                        col += n_features

    return res


def _group_sample_indices(sample_series) -> list[np.ndarray]:
    codes, _ = pd.factorize(sample_series, sort=False)
    if codes.size == 0:
        return []
    if np.all(codes >= 0):
        order = np.argsort(codes, kind="mergesort")
        sorted_codes = codes[order]
        splits = np.flatnonzero(sorted_codes[1:] != sorted_codes[:-1]) + 1
        return list(np.split(order, splits))
    n_samples = int(codes.max()) + 1
    return [np.flatnonzero(codes == s_idx) for s_idx in range(n_samples)]


@d.dedent
def aggregate_neighbors(
    adata: AnnData,
    n_layers: int | list,
    aggregations: str | list | None = "mean",
    connectivity_key: str | None = None,
    use_rep: str | None = None,
    sample_key: str | None = None,
    out_key: str | None = "X_cellcharter",
    copy: bool = False,
) -> np.ndarray | None:
    """
    Aggregate the features from each neighborhood layers and concatenate them, and optionally with the cells' features, into a single vector.

    Parameters
    ----------
    %(adata)s
    n_layers
        Which neighborhood layers to aggregate from.
        If :class:`int`, the output vector includes the cells' features and the aggregated features of the neighbors until the layer at distance ``n_layers``, i.e. cells | 1-hop neighbors | ... | ``n_layers``-hop.
        If :class:`list`, every element corresponds to the distances at which the neighbors' features will be aggregated and concatenated. For example, [0, 1, 3] corresponds to cells|1-hop neighbors|3-hop neighbors.
    aggregations
        Which functions to use to aggregate the neighbors features. Default: ```mean``.
    connectivity_key
        Key in :attr:`anndata.AnnData.obsp` where spatial connectivities are stored.
    use_rep
        Key of the features. If :class:`None`, adata.X is used. Else, the key is used to access the field in the AnnData .obsm mapping.
    sample_key
        Key in :attr:`anndata.AnnData.obs` where the sample labels are stored. Must be different from :class:`None` if adata contains multiple samples.
    out_key
        Key in :attr:`anndata.AnnData.obsm` where the output matrix is stored if ``copy = False``.
    %(copy)s

    Returns
    -------
    If ``copy = True``, returns a :class:`numpy.ndarray` of the features aggregated and concatenated.

    Otherwise, modifies the ``adata`` with the following key:
        - :attr:`anndata.AnnData.obsm` ``['{{out_key}}']`` - the above mentioned :class:`numpy.ndarray`.
    """
    connectivity_key = sqKey.obsp.spatial_conn(connectivity_key)
    sample_key = Key.obs.sample if sample_key is None else sample_key
    aggregations = str2list(aggregations)

    X = adata.X if use_rep is None else adata.obsm[use_rep]
    full_adj = adata.obsp[connectivity_key]
    if full_adj.format != "csr":
        full_adj = full_adj.tocsr()

    if isinstance(n_layers, int):
        n_layers = list(range(n_layers + 1))

    if sample_key in adata.obs:
        sample_idx_groups = _group_sample_indices(adata.obs[sample_key])
    else:
        sample_idx_groups = [np.arange(adata.shape[0], dtype=np.intp)]

    is_sparse_X = sps.issparse(X)
    layer_set = set(n_layers)
    out_cols = X.shape[1] * (
        (1 if 0 in layer_set else 0) + sum(1 for layer in layer_set if layer > 0) * len(aggregations)
    )

    if not is_sparse_X:
        X = np.asarray(X)
        X_aggregated = np.zeros((adata.n_obs, out_cols), dtype=np.float32)
        for idxs in tqdm(sample_idx_groups, disable=(len(sample_idx_groups) == 1)):
            if idxs.size == adata.n_obs and np.array_equal(idxs, np.arange(adata.n_obs)):
                _aggregate_neighbors(
                    adj=full_adj,
                    X=X,
                    nhood_layers=n_layers,
                    aggregations=aggregations,
                    disable_tqdm=(len(sample_idx_groups) != 1),
                    out=X_aggregated,
                )
            elif idxs.size > 0 and (idxs[-1] - idxs[0] + 1 == idxs.size):
                start, stop = int(idxs[0]), int(idxs[-1]) + 1
                _aggregate_neighbors(
                    adj=full_adj[start:stop, start:stop],
                    X=X[start:stop],
                    nhood_layers=n_layers,
                    aggregations=aggregations,
                    disable_tqdm=(len(sample_idx_groups) != 1),
                    out=X_aggregated[start:stop],
                )
            else:
                res = _aggregate_neighbors(
                    adj=full_adj[idxs, :][:, idxs],
                    X=X[idxs],
                    nhood_layers=n_layers,
                    aggregations=aggregations,
                    disable_tqdm=(len(sample_idx_groups) != 1),
                )
                X_aggregated[idxs] = res
    else:
        sample_results = []
        for idxs in tqdm(sample_idx_groups, disable=(len(sample_idx_groups) == 1)):
            if idxs.size == adata.n_obs and np.array_equal(idxs, np.arange(adata.n_obs)):
                adj_sub = full_adj
                X_sub = X
            elif idxs.size > 0 and (idxs[-1] - idxs[0] + 1 == idxs.size):
                start, stop = int(idxs[0]), int(idxs[-1]) + 1
                adj_sub = full_adj[start:stop, start:stop]
                X_sub = X[start:stop]
            else:
                adj_sub = full_adj[idxs, :][:, idxs]
                X_sub = X[idxs]

            X_sample_aggregated = _aggregate_neighbors(
                adj=adj_sub,
                X=X_sub,
                nhood_layers=n_layers,
                aggregations=aggregations,
                disable_tqdm=(len(sample_idx_groups) != 1),
            )
            sample_results.append(X_sample_aggregated)

        if (
            len(sample_results) == 1
            and sample_idx_groups[0].size == adata.n_obs
            and np.array_equal(sample_idx_groups[0], np.arange(adata.n_obs))
        ):
            X_aggregated = sample_results[0]
        elif len(sample_results) == 0:
            csr_cls = sps.csr_array if isinstance(X, sps.sparray) else sps.csr_matrix
            X_aggregated = csr_cls((adata.n_obs, out_cols), dtype=np.float32)
        else:
            stacked = sps.vstack(sample_results, format="csr", dtype=np.float32)
            concat_idxs = np.concatenate(sample_idx_groups)
            if concat_idxs.size == adata.n_obs:
                if np.array_equal(concat_idxs, np.arange(adata.n_obs)):
                    X_aggregated = stacked
                else:
                    inv_order = np.empty(adata.n_obs, dtype=np.intp)
                    inv_order[concat_idxs] = np.arange(adata.n_obs, dtype=np.intp)
                    X_aggregated = stacked[inv_order]
            else:
                # Sample column contained NaNs: place aggregated rows at their original positions.
                csr_cls = sps.csr_array if isinstance(X, sps.sparray) else sps.csr_matrix
                row_map = csr_cls(
                    (np.ones(concat_idxs.size, dtype=np.float32), (concat_idxs, np.arange(concat_idxs.size))),
                    shape=(adata.n_obs, concat_idxs.size),
                )
                X_aggregated = (row_map @ stacked).tocsr()
            if isinstance(X, sps.sparray) and not isinstance(X_aggregated, sps.sparray):
                X_aggregated = sps.csr_array(X_aggregated)
            elif not isinstance(X, sps.sparray) and isinstance(X_aggregated, sps.sparray):
                X_aggregated = sps.csr_matrix(X_aggregated)

    if copy:
        return X_aggregated

    adata.obsm[out_key] = X_aggregated

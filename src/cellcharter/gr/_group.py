from __future__ import annotations

import numpy as np
import pandas as pd
from anndata import AnnData
from squidpy._docs import d


def _encode_column(series: pd.Series) -> tuple[np.ndarray, pd.Index]:
    if hasattr(series, "cat"):
        return series.cat.codes.to_numpy(dtype=np.intp, copy=False), series.cat.categories
    codes, uniques = pd.factorize(series, sort=True)
    return codes.astype(np.intp, copy=False), pd.Index(uniques)


def _proportion(obs: pd.DataFrame, id_key: str, val_key: str, normalize: bool = True) -> pd.DataFrame:
    id_codes, id_cats = _encode_column(obs[id_key])
    val_codes, val_cats = _encode_column(obs[val_key])
    n_id = len(id_cats)
    n_val = len(val_cats)

    valid = (id_codes >= 0) & (val_codes >= 0)
    if np.any(valid) and n_id > 0 and n_val > 0:
        counts = np.bincount(id_codes[valid] * n_val + val_codes[valid], minlength=n_id * n_val).reshape(n_id, n_val)
    else:
        counts = np.zeros((n_id, n_val), dtype=np.int64)

    if normalize:
        row_sums = counts.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            data = np.where(row_sums > 0, counts / row_sums, np.nan)
    else:
        data = counts

    return pd.DataFrame(
        data,
        index=pd.Index(id_cats, name=id_key),
        columns=pd.Index(val_cats, name=val_key),
    )


def _enrichment(observed: pd.DataFrame, expected: pd.DataFrame, log: bool = True) -> pd.DataFrame:
    enrichment = observed.div(expected, axis="index", level=0)

    if log:
        with np.errstate(divide="ignore"):
            enrichment = np.log2(enrichment)
    enrichment = enrichment.fillna(enrichment.min())
    return enrichment


def _empirical_pvalues(observed: pd.DataFrame, expected: np.ndarray) -> pd.DataFrame:
    obs_vals = observed.values
    pvalues = np.zeros(obs_vals.shape, dtype=np.float64)
    pos = obs_vals > 0
    neg = obs_vals < 0
    if np.any(pos):
        pvalues[pos] = 1 - np.sum(expected[:, pos] < obs_vals[pos], axis=0) / expected.shape[0]
    if np.any(neg):
        pvalues[neg] = 1 - np.sum(expected[:, neg] > obs_vals[neg], axis=0) / expected.shape[0]
    return pd.DataFrame(pvalues, columns=observed.columns, index=observed.index)


def _sample_contingency_permutations(
    group_totals: np.ndarray,
    label_totals: np.ndarray,
    n_obs: int,
    n_perms: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw exact multivariate hypergeometric contingency tables matching full-column permutations."""
    n_groups = group_totals.shape[0]
    n_labels = label_totals.shape[0]
    perm_counts = np.zeros((n_perms, n_groups, n_labels), dtype=np.int64)
    if n_perms <= 0 or n_obs <= 0 or n_groups == 0 or n_labels == 0:
        return perm_counts

    rem_cols = np.broadcast_to(label_totals.astype(np.int64, copy=False), (n_perms, n_labels)).copy()
    total_rem_row = int(n_obs)

    for g_idx in range(n_groups):
        row_need = int(group_totals[g_idx])
        if row_need <= 0:
            continue
        rem_pool = np.full(n_perms, total_rem_row, dtype=np.int64)
        rem_need = np.full(n_perms, row_need, dtype=np.int64)

        for l_idx in range(n_labels):
            if label_totals[l_idx] <= 0:
                continue
            good = rem_cols[:, l_idx]
            bad = rem_pool - good

            draw = np.zeros(n_perms, dtype=np.int64)
            all_good = (rem_need > 0) & (good > 0) & (bad <= 0)
            if np.any(all_good):
                draw[all_good] = rem_need[all_good]

            active = (rem_need > 0) & (good > 0) & (bad > 0)
            if np.any(active):
                draw[active] = rng.hypergeometric(good[active], bad[active], rem_need[active])

            perm_counts[:, g_idx, l_idx] = draw
            rem_pool -= good
            rem_cols[:, l_idx] -= draw
            rem_need -= draw

        total_rem_row -= row_need

    return perm_counts


@d.dedent
def enrichment(
    adata: AnnData,
    group_key: str,
    label_key: str,
    pvalues: bool = False,
    n_perms: int = 1000,
    log: bool = True,
    observed_expected: bool = False,
    copy: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None:
    """
    Compute the enrichment of `label_key` in `group_key`.

    Parameters
    ----------
    %(adata)s
    group_key
        Key in :attr:`anndata.AnnData.obs` where groups are stored.
    label_key
        Key in :attr:`anndata.AnnData.obs` where labels are stored.
    pvalues
        If `True`, compute empirical p-values by permutation. It will result in a slower computation.
    n_perms
        Number of permutations to compute empirical p-values.
    log
        If `True` use log2 fold change, otherwise use fold change.
    observed_expected
        If `True`, return also the observed and expected proportions.
    %(copy)s

    Returns
    -------
    If ``copy = True``, returns a :class:`dict` with the following keys:
        - ``'enrichment'`` - the enrichment values.
        - ``'pvalue'`` - the enrichment pvalues (if `pvalues is True`).
        - ``'observed'`` - the observed proportions (if `observed_expected is True`).
        - ``'expected'`` - the expected proportions (if `observed_expected is True`).

    Otherwise, modifies the ``adata`` with the following keys:
        - :attr:`anndata.AnnData.uns` ``['{group_key}_{label_key}_nhood_enrichment']`` - the above mentioned dict.
        - :attr:`anndata.AnnData.uns` ``['{group_key}_{label_key}_nhood_enrichment']['params']`` - the parameters used.
    """
    g_codes, g_cats = _encode_column(adata.obs[group_key])
    l_codes, l_cats = _encode_column(adata.obs[label_key])
    n_groups = len(g_cats)
    n_labels = len(l_cats)
    n_obs = adata.shape[0]

    valid_both = (g_codes >= 0) & (l_codes >= 0)
    if np.any(valid_both) and n_groups > 0 and n_labels > 0:
        obs_counts = np.bincount(
            g_codes[valid_both] * n_labels + l_codes[valid_both],
            minlength=n_groups * n_labels,
        ).reshape(n_groups, n_labels)
    else:
        obs_counts = np.zeros((n_groups, n_labels), dtype=np.int64)

    col_sums = obs_counts.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        obs_arr = np.where(col_sums > 0, obs_counts / col_sums, 0.0)

    row_index = pd.Index(g_cats, name=group_key)
    col_index = pd.Index(l_cats, name=label_key)
    observed = pd.DataFrame(obs_arr, index=row_index, columns=col_index)

    group_totals = (
        np.bincount(g_codes[g_codes >= 0], minlength=n_groups) if n_groups > 0 else np.zeros(0, dtype=np.int64)
    )
    if not pvalues:
        p_group = group_totals / float(n_obs) if n_obs > 0 else np.zeros(n_groups, dtype=np.float64)
        exp_arr = np.broadcast_to(p_group[:, None], (n_groups, n_labels)).copy()
        expected = pd.DataFrame(exp_arr, index=row_index, columns=col_index)
    else:
        if n_perms <= 0:
            raise ValueError("n_perms must be >= 1 when pvalues=True.")
        # Upstream permutation shuffles all N rows of group_key across all non-missing label_key rows
        # and normalizes each label column by its non-missing group count in that permutation.
        label_totals = (
            np.bincount(l_codes[l_codes >= 0], minlength=n_labels) if n_labels > 0 else np.zeros(0, dtype=np.int64)
        )
        rng = np.random.default_rng(int(np.random.randint(0, np.iinfo(np.int64).max, dtype=np.int64)))
        perm_counts = _sample_contingency_permutations(group_totals, label_totals, n_obs, n_perms, rng)
        perm_col_sums = perm_counts.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            perm_props = np.where(perm_col_sums > 0, perm_counts / perm_col_sums, np.nan)

        empirical_pvalues = _empirical_pvalues(observed, perm_props)
        exp_arr = perm_props.mean(axis=0)
        expected = pd.DataFrame(exp_arr, index=row_index, columns=col_index)

    enrichment_df = _enrichment(observed, expected, log=log)

    result = {"enrichment": enrichment_df}

    if observed_expected:
        result["observed"] = observed
        result["expected"] = expected

    if pvalues:
        result["pvalue"] = empirical_pvalues

    if copy:
        return result
    else:
        adata.uns[f"{group_key}_{label_key}_enrichment"] = result
        adata.uns[f"{group_key}_{label_key}_enrichment"]["params"] = {"log": log}

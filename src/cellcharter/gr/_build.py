from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sps
from anndata import AnnData
from scipy.sparse import csr_matrix
from squidpy._constants._pkg_constants import Key
from squidpy._docs import d

from cellcharter.gr._utils import _assert_connectivity_key


def _label_codes(labels: pd.Series | pd.Categorical) -> np.ndarray:
    if isinstance(labels, pd.Categorical):
        return np.asarray(labels.codes, dtype=np.intp)
    if hasattr(labels, "cat"):
        return labels.cat.codes.to_numpy(dtype=np.intp, copy=False)
    codes, _ = pd.factorize(labels, sort=False)
    return codes.astype(np.intp, copy=False)


def _compact_csr(adjacency: sps.spmatrix | sps.sparray, keep_edges: np.ndarray) -> None:
    keep = keep_edges & (adjacency.data != 0)
    indptr = adjacency.indptr
    cumsum = np.empty(keep.size + 1, dtype=indptr.dtype)
    cumsum[0] = 0
    np.cumsum(keep, out=cumsum[1:])
    new_data = adjacency.data[keep]
    new_indices = adjacency.indices[keep]
    new_indptr = cumsum[indptr]
    adjacency.data = new_data
    adjacency.indices = new_indices
    adjacency.indptr = new_indptr


def _same_csr_structure(mat1: sps.spmatrix | sps.sparray, mat2: sps.spmatrix | sps.sparray) -> bool:
    return (
        mat1.format == "csr"
        and mat2.format == "csr"
        and mat1.shape == mat2.shape
        and mat1.nnz == mat2.nnz
        and np.array_equal(mat1.indptr, mat2.indptr)
        and np.array_equal(mat1.indices, mat2.indices)
    )


@d.dedent
def remove_long_links(
    adata: AnnData,
    distance_percentile: float = 99.0,
    connectivity_key: str | None = None,
    distances_key: str | None = None,
    neighs_key: str | None = None,
    copy: bool = False,
) -> tuple[csr_matrix, csr_matrix] | None:
    """
    Remove links between cells at a distance bigger than a certain percentile of all positive distances.

    It is designed for data with generic coordinates.

    Parameters
    ----------
    %(adata)s

    distance_percentile
        Percentile of the distances between cells over which links are trimmed after the network is built.
    %(conn_key)s

    distances_key
        Key in :attr:`anndata.AnnData.obsp` where spatial distances are stored.
        Default is: :attr:`anndata.AnnData.obsp` ``['{{Key.obsp.spatial_dist()}}']``.
    neighs_key
        Key in :attr:`anndata.AnnData.uns` where the parameters from gr.spatial_neighbors are stored.
        Default is: :attr:`anndata.AnnData.uns` ``['{{Key.uns.spatial_neighs()}}']``.

    %(copy)s

    Returns
    -------
    If ``copy = True``, returns a :class:`tuple` with the new spatial connectivities and distances matrices.

    Otherwise, modifies the ``adata`` with the following keys:
        - :attr:`anndata.AnnData.obsp` ``['{{connectivity_key}}']`` - the new spatial connectivities.
        - :attr:`anndata.AnnData.obsp` ``['{{distances_key}}']`` - the new spatial distances.
        - :attr:`anndata.AnnData.uns`  ``['{{neighs_key}}']`` - :class:`dict` containing parameters.
    """
    connectivity_key = Key.obsp.spatial_conn(connectivity_key)
    distances_key = Key.obsp.spatial_dist(distances_key)
    neighs_key = Key.uns.spatial_neighs(neighs_key)
    _assert_connectivity_key(adata, connectivity_key)
    _assert_connectivity_key(adata, distances_key)

    conns, dists = adata.obsp[connectivity_key], adata.obsp[distances_key]

    if copy:
        conns, dists = conns.copy(), dists.copy()

    if sps.issparse(conns) and not conns.has_canonical_format:
        conns.sum_duplicates()
    if sps.issparse(dists) and dists is not conns and not dists.has_canonical_format:
        dists.sum_duplicates()

    nonzeros = dists.data[dists.data != 0]
    threshold = float(np.percentile(nonzeros, distance_percentile)) if nonzeros.size > 0 else 0.0
    too_long = dists.data > threshold

    if _same_csr_structure(conns, dists):
        conns.data[too_long] = 0
        conns.eliminate_zeros()
        if dists is not conns:
            dists.data[too_long] = 0
            dists.eliminate_zeros()
    else:
        if dists.format == "csr":
            mask_cls = sps.csr_array if isinstance(conns, sps.sparray) else sps.csr_matrix
            mask = mask_cls((too_long, dists.indices.copy(), dists.indptr.copy()), shape=dists.shape)
            conns[mask] = 0
        else:
            conns[dists > threshold] = 0
        dists.data[too_long] = 0
        conns.eliminate_zeros()
        dists.eliminate_zeros()

    if copy:
        return conns, dists
    else:
        adata.uns[neighs_key]["params"]["radius"] = threshold


def _remove_intra_cluster_links(labels, adjacency):
    codes = _label_codes(labels)
    if adjacency.format == "csr":
        row_codes = np.repeat(codes, np.diff(adjacency.indptr))
        col_codes = codes[adjacency.indices]
        keep_edges = (row_codes != col_codes) | (row_codes < 0)
        _compact_csr(adjacency, keep_edges)
        return adjacency

    coo = adjacency.tocoo()
    row_codes = codes[coo.row]
    col_codes = codes[coo.col]
    keep_edges = (row_codes != col_codes) | (row_codes < 0)
    adjacency.data *= keep_edges.astype(adjacency.data.dtype, copy=False)
    adjacency.eliminate_zeros()
    return adjacency


@d.dedent
def remove_intra_cluster_links(
    adata: AnnData,
    cluster_key: str,
    connectivity_key: str | None = None,
    distances_key: str | None = None,
    copy: bool = False,
) -> tuple[csr_matrix, csr_matrix] | None:
    """
    Remove links between cells that belong to the same cluster.

    Used in :func:`cellcharter.gr.nhood_enrichment` to consider only interactions between cells of different clusters.

    Parameters
    ----------
    %(adata)s

    cluster_key
        Key in :attr:`anndata.AnnData.obs` of the cluster labeling to consider.

    %(conn_key)s

    distances_key
        Key in :attr:`anndata.AnnData.obsp` where spatial distances are stored.
        Default is: :attr:`anndata.AnnData.obsp` ``['{{Key.obsp.spatial_dist()}}']``.

    %(copy)s

    Returns
    -------
    If ``copy = True``, returns a :class:`tuple` with the new spatial connectivities and distances matrices.

    Otherwise, modifies the ``adata`` with the following keys:
        - :attr:`anndata.AnnData.obsp` ``['{{connectivity_key}}']`` - the new spatial connectivities.
        - :attr:`anndata.AnnData.obsp` ``['{{distances_key}}']`` - the new spatial distances.
    """
    connectivity_key = Key.obsp.spatial_conn(connectivity_key)
    distances_key = Key.obsp.spatial_dist(distances_key)
    _assert_connectivity_key(adata, connectivity_key)
    _assert_connectivity_key(adata, distances_key)

    conns = adata.obsp[connectivity_key].copy() if copy else adata.obsp[connectivity_key]
    dists = adata.obsp[distances_key].copy() if copy else adata.obsp[distances_key]
    codes = _label_codes(adata.obs[cluster_key])

    same_obj = conns is dists
    if _same_csr_structure(conns, dists):
        row_codes = np.repeat(codes, np.diff(conns.indptr))
        col_codes = codes[conns.indices]
        keep_edges = (row_codes != col_codes) | (row_codes < 0)
        _compact_csr(conns, keep_edges)
        if not same_obj:
            _compact_csr(dists, keep_edges)
    else:
        labels = adata.obs[cluster_key]
        conns = _remove_intra_cluster_links(labels, conns)
        dists = conns if same_obj else _remove_intra_cluster_links(labels, dists)

    if copy:
        return conns, dists


def _connected_components(adj: sps.spmatrix, min_cells: int = 250, count: int = 0) -> tuple[np.ndarray, int]:
    n_components, labels = sps.csgraph.connected_components(adj, return_labels=True)
    if labels.size == 0:
        return labels, 0
    counts = np.bincount(labels, minlength=n_components)
    valid_ids = np.flatnonzero(counts >= min_cells)
    if valid_ids.size == 0:
        return np.full(labels.shape, -1, dtype=np.intp), 0

    first_node = np.empty(n_components, dtype=np.intp)
    first_node[labels[::-1]] = np.arange(labels.size - 1, -1, -1, dtype=np.intp)
    valid_ids = valid_ids[np.argsort(first_node[valid_ids], kind="mergesort")]

    remap = np.full(n_components, -1, dtype=np.intp)
    remap[valid_ids] = np.arange(valid_ids.size, dtype=np.intp) + count
    return remap[labels], int(valid_ids.size)


@d.dedent
def connected_components(
    adata: AnnData,
    cluster_key: str | None = None,
    min_cells: int = 250,
    connectivity_key: str | None = None,
    out_key: str = "component",
    copy: bool = False,
) -> None | np.ndarray:
    """
    Compute the connected components of the spatial graph.

    Parameters
    ----------
    %(adata)s
    cluster_key
        Key in :attr:`anndata.AnnData.obs` where the cluster labels are stored. If :class:`None`, the connected components are computed on the whole dataset.
    min_cells
        Minimum number of cells for a connected component to be considered.
    %(conn_key)s
    out_key
        Key in :attr:`anndata.AnnData.obs` where the output matrix is stored if ``copy = False``.
    %(copy)s

    Returns
    -------
    If ``copy = True``, returns a :class:`numpy.ndarray` with the connected components labels.

    Otherwise, modifies the ``adata`` with the following key:
        - :attr:`anndata.AnnData.obs` ``['{{out_key}}']`` - - the above mentioned :class:`numpy.ndarray`.
    """
    connectivity_key = Key.obsp.spatial_conn(connectivity_key)
    adj = adata.obsp[connectivity_key]
    n_obs = adata.n_obs

    if cluster_key is not None:
        # Preserve exact unique() insertion order so component IDs "0", "1", ... match per-cluster iteration.
        codes, _ = pd.factorize(adata.obs[cluster_key], sort=False)
        codes = codes.astype(np.intp, copy=False)
        if not sps.issparse(adj):
            adj_arr = np.asarray(adj)
            adj_csr = sps.csr_matrix(np.isfinite(adj_arr) & (adj_arr != 0))
        elif adj.format != "csr":
            adj_csr = adj.tocsr()
        else:
            adj_csr = adj
        row_codes = np.repeat(codes, np.diff(adj_csr.indptr))
        col_codes = codes[adj_csr.indices]
        intra_mask = (row_codes == col_codes) & (row_codes >= 0)

        cumsum = np.empty(intra_mask.size + 1, dtype=adj_csr.indptr.dtype)
        cumsum[0] = 0
        np.cumsum(intra_mask, out=cumsum[1:])
        intra_indices = adj_csr.indices[intra_mask]
        intra_indptr = cumsum[adj_csr.indptr]
        intra_data = np.ones(intra_indices.size, dtype=bool)
        adj_intra = sps.csr_matrix((intra_data, intra_indices, intra_indptr), shape=(n_obs, n_obs))

        n_comps, sub_labels = sps.csgraph.connected_components(adj_intra, return_labels=True)
        if n_obs > 0:
            counts = np.bincount(sub_labels, minlength=n_comps)
            valid_ids = np.flatnonzero(counts >= min_cells)
            if valid_ids.size > 0:
                first_node = np.empty(n_comps, dtype=np.intp)
                first_node[sub_labels[::-1]] = np.arange(n_obs - 1, -1, -1, dtype=np.intp)
                comp_clusters = codes[first_node[valid_ids]]
                keep = comp_clusters >= 0
                valid_ids = valid_ids[keep]
                comp_clusters = comp_clusters[keep]
                comp_first = first_node[valid_ids]
                # Order by (cluster insertion index, earliest node index within cluster).
                order = np.lexsort((comp_first, comp_clusters))
                valid_ids = valid_ids[order]

                comp_map = np.full(n_comps, -1, dtype=np.intp)
                comp_map[valid_ids] = np.arange(valid_ids.size, dtype=np.intp)
                final_codes = comp_map[sub_labels]
            else:
                final_codes = np.full(n_obs, -1, dtype=np.intp)
        else:
            final_codes = np.empty(0, dtype=np.intp)
        n_valid = int((final_codes >= 0).any() and (final_codes.max() + 1) or 0)
    else:
        final_codes, n_valid = _connected_components(adj=adj, min_cells=min_cells)

    categories = [str(i) for i in range(n_valid)]
    categorical = pd.Categorical.from_codes(final_codes, categories=categories)

    if copy:
        return categorical

    adata.obs[out_key] = pd.Series(categorical, index=adata.obs.index)

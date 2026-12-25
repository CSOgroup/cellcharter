import warnings

import numpy as np
import pytest
import scipy.sparse as sps
import squidpy as sq
from anndata import AnnData

from cellcharter.gr import aggregate_neighbors
from cellcharter.gr._aggr import _setdiag


class TestAggregateNeighbors:
    def test_aggregate_neighbors(self):
        n_layers = 2
        aggregations = ["mean", "var"]

        G = sps.csr_matrix(
            np.array(
                [
                    [0, 1, 1, 1, 1, 0, 0, 0, 0],
                    [1, 0, 0, 0, 0, 1, 0, 0, 0],
                    [1, 0, 0, 0, 0, 0, 1, 1, 0],
                    [1, 0, 0, 0, 1, 0, 0, 0, 1],
                    [1, 0, 0, 1, 0, 0, 0, 0, 0],
                    [0, 1, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 1, 0, 0, 0, 0, 1, 0],
                    [0, 0, 1, 0, 0, 0, 1, 0, 0],
                    [0, 0, 0, 1, 0, 0, 0, 0, 0],
                ]
            )
        )

        X = np.vstack((np.power(2, np.arange(G.shape[0])), np.power(2, np.arange(G.shape[0])[::-1]))).T.astype(
            np.float32
        )

        adata = AnnData(X=X, obsp={"spatial_connectivities": G})

        L1_mean_truth = np.vstack(
            ([7.5, 16.5, 64.66, 91, 4.5, 2, 66, 34, 8], [60, 132, 87.33, 91, 144, 128, 33, 34, 32])
        ).T.astype(np.float32)

        L2_mean_truth = np.vstack(
            ([120, 9.33, 8.67, 3, 87.33, 1, 1, 1, 8.5], [3.75, 37.33, 58.67, 96, 64.33, 256, 256, 256, 136])
        ).T.astype(np.float32)

        L1_var_truth = np.vstack(
            ([5.36, 15.5, 51.85, 116.83, 3.5, 0, 62, 30, 0], [42.90, 124, 119.27, 116.83, 112, 0, 31, 30, 0])
        ).T.astype(np.float32)

        L2_var_truth = np.vstack(
            ([85.79, 4.99, 5.73, 1.0, 119.27, 0, 0, 0, 7.5], [2.68, 19.96, 49.46, 32, 51.85, 0, 0, 0, 120])
        ).T.astype(np.float32)

        aggregate_neighbors(adata, n_layers=n_layers, aggregations=["mean", "var"])

        assert adata.obsm["X_cellcharter"].shape == (adata.shape[0], X.shape[1] * (n_layers * len(aggregations) + 1))

        np.testing.assert_allclose(adata.obsm["X_cellcharter"][:, [0, 1]], X, rtol=0.01)
        np.testing.assert_allclose(adata.obsm["X_cellcharter"][:, [2, 3]], L1_mean_truth, rtol=0.01)
        np.testing.assert_allclose(adata.obsm["X_cellcharter"][:, [4, 5]], L1_var_truth**2, rtol=0.01)
        np.testing.assert_allclose(adata.obsm["X_cellcharter"][:, [6, 7]], L2_mean_truth, rtol=0.01)
        np.testing.assert_allclose(adata.obsm["X_cellcharter"][:, [8, 9]], L2_var_truth**2, rtol=0.01)

    def test_aggregations(self, adata: AnnData):
        sq.gr.spatial_neighbors(adata)
        aggregate_neighbors(adata, n_layers=3, aggregations="mean", out_key="X_str")
        aggregate_neighbors(adata, n_layers=3, aggregations=["mean"], out_key="X_list")

        assert (adata.obsm["X_str"] != adata.obsm["X_list"]).nnz == 0

    @pytest.mark.parametrize("container", [sps.csr_matrix, sps.csc_matrix, sps.csr_array])
    @pytest.mark.parametrize("value", [0, 1])
    @pytest.mark.parametrize("dtype", [bool, np.float32])
    @pytest.mark.parametrize("shape", [(50, 50), (40, 60)])
    def test_setdiag_matches_lil(self, container, value, dtype, shape):
        rng = np.random.default_rng(0)
        dense = (rng.random(shape) < 0.1).astype(dtype)
        diag = np.arange(0, min(shape), 3)
        dense[diag, diag] = 1
        array = container(dense)
        array.data[0] = 0  # an explicitly stored zero

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", sps.SparseEfficiencyWarning)
            expected = _setdiag_lil(array.copy(), value)
        result = _setdiag(array, value)

        assert type(result) is type(expected)
        assert result.dtype == expected.dtype
        assert result.has_canonical_format
        expected.sort_indices()  # the LIL reference can leave a row's diagonal entry last
        np.testing.assert_array_equal(result.indptr, expected.indptr)
        np.testing.assert_array_equal(result.indices, expected.indices)
        np.testing.assert_array_equal(result.data, expected.data)


@pytest.mark.parametrize("sparse", [False, True])
def test_skipped_layers_match_shortest_path_rings(sparse):
    # A line of cells: the neighbors at distance k of cell i are exactly the cells i - k and i + k.
    n = 8
    line = sps.diags([np.ones(n - 1), np.ones(n - 1)], [-1, 1], format="csr")
    features = np.eye(n)  # one feature per cell, so each output column names the cell it came from
    adata = AnnData(sps.csr_matrix(features) if sparse else features, obsp={"spatial_connectivities": line})

    out = aggregate_neighbors(adata, n_layers=[0, 1, 3], copy=True)
    out = out.toarray() if sps.issparse(out) else out

    distance = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    for block, layer in enumerate([0, 1, 3]):
        np.testing.assert_array_equal(out[:, block * n : (block + 1) * n] > 0, distance == layer)


def _setdiag_lil(array, value):
    """Reference: the LIL implementation of `_setdiag` up to cellcharter 0.3.9."""
    if isinstance(array, sps.csr_matrix):
        array = array.tolil()
    array.setdiag(value)
    array = array.tocsr()
    if value == 0:
        array.eliminate_zeros()
    return array

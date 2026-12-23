import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sps
import squidpy as sq
from anndata import AnnData

from cellcharter.gr import aggregate_neighbors
from cellcharter.gr._aggr import _aggregate_neighbors, _setdiag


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

    @pytest.mark.parametrize("sparse_x", [False, True])
    @pytest.mark.parametrize("container", [sps.csr_matrix, sps.csr_array])
    @pytest.mark.parametrize("interleaved", [False, True])
    @pytest.mark.parametrize("aggs", [["mean", "var"], ["var", "mean"]])
    def test_multisample_interleaved_and_isolated_cells(
        self, sparse_x: bool, container, interleaved: bool, aggs: list[str]
    ):
        rng = np.random.default_rng(42)
        n_per_sample = 25
        samples = np.repeat(["s0", "s1", "s2"], n_per_sample)
        n_obs = len(samples)

        blocks = []
        for _ in range(3):
            u = rng.integers(0, n_per_sample - 2, size=40)
            v = rng.integers(0, n_per_sample - 2, size=40)
            g = sps.csr_matrix((np.ones(len(u), dtype=np.float32), (u, v)), shape=(n_per_sample, n_per_sample))
            g = ((g + g.T) > 0).astype(np.float32)
            # Leave last 2 cells in each sample completely isolated (degree 0).
            blocks.append(g)
        adj = container(sps.block_diag(blocks, format="csr"))

        X_dense = rng.normal(size=(n_obs, 6)).astype(np.float32)
        if sparse_x:
            X_dense[X_dense < 0.3] = 0.0
            X = container(X_dense)
        else:
            X = X_dense

        if interleaved:
            perm = rng.permutation(n_obs)
            samples = samples[perm]
            adj = container(adj[perm, :][:, perm])
            X = container(X[perm]) if sparse_x else X[perm]

        ad_obj = AnnData(
            X=X if sparse_x else np.zeros((n_obs, 1), dtype=np.float32),
            obs=pd.DataFrame({"sample": pd.Categorical(samples)}),
            obsm={} if sparse_x else {"rep": X},
            obsp={"spatial_connectivities": adj},
        )
        res = aggregate_neighbors(
            ad_obj,
            n_layers=3,
            aggregations=aggs,
            use_rep=None if sparse_x else "rep",
            sample_key="sample",
            copy=True,
        )
        if sparse_x:
            assert type(res) is container
        else:
            assert isinstance(res, np.ndarray)
        assert res.dtype == np.float32

        # Check sample-by-sample against direct _aggregate_neighbors reference.
        res_dense = res.toarray() if sparse_x else res
        for s in ["s0", "s1", "s2"]:
            mask = ad_obj.obs["sample"].to_numpy() == s
            sub_adj = adj[mask, :][:, mask]
            sub_x = X[mask]
            ref_sub = _aggregate_neighbors(sub_adj, sub_x, [0, 1, 2, 3], aggs)
            ref_arr = (ref_sub.toarray() if sparse_x else ref_sub).astype(np.float32)
            np.testing.assert_allclose(res_dense[mask], ref_arr, rtol=1e-5, atol=1e-5)

        # copy=False writes to obsm[out_key].
        aggregate_neighbors(
            ad_obj,
            n_layers=3,
            aggregations=aggs,
            use_rep=None if sparse_x else "rep",
            sample_key="sample",
            out_key="X_cc_test",
            copy=False,
        )
        assert "X_cc_test" in ad_obj.obsm
        written = ad_obj.obsm["X_cc_test"].toarray() if sparse_x else ad_obj.obsm["X_cc_test"]
        np.testing.assert_allclose(written, res_dense, rtol=1e-6, atol=1e-6)

    def test_dataframe_obsm_and_duplicate_csr_edges(self):
        # Non-contiguous interleaved DataFrame in obsm[use_rep].
        adj_ms = sps.csr_matrix(
            (
                np.ones(4, dtype=np.float32),
                (np.array([0, 2, 1, 3]), np.array([2, 0, 3, 1])),
            ),
            shape=(4, 4),
        )
        df_rep = pd.DataFrame(
            {"f0": [1.0, 10.0, 3.0, 30.0], "f1": [2.0, 20.0, 4.0, 40.0]},
            index=[f"c{i}" for i in range(4)],
        )
        ad_df = AnnData(
            X=np.zeros((4, 1), dtype=np.float32),
            obs=pd.DataFrame({"sample": pd.Categorical(["s0", "s1", "s0", "s1"])}, index=df_rep.index),
            obsm={"df_rep": df_rep},
            obsp={"spatial_connectivities": adj_ms},
        )
        res_df = aggregate_neighbors(
            ad_df, n_layers=1, aggregations="mean", use_rep="df_rep", sample_key="sample", copy=True
        )
        expected_df = np.array(
            [
                [1.0, 2.0, 3.0, 4.0],
                [10.0, 20.0, 30.0, 40.0],
                [3.0, 4.0, 1.0, 2.0],
                [30.0, 40.0, 10.0, 20.0],
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(res_df, expected_df, rtol=1e-6, atol=1e-6)

        # Duplicate CSR edges (0->1 twice, 0->2 once): boolean semantics weights neighbors 1 and 2 equally -> mean 4.5.
        adj_dup = sps.csr_matrix(
            (np.array([1.0, 1.0, 1.0], dtype=np.float32), np.array([1, 1, 2]), np.array([0, 3, 3, 3])),
            shape=(3, 3),
        )
        assert not adj_dup.has_canonical_format
        ad_dup = AnnData(
            X=np.array([[0.0], [0.0], [9.0]], dtype=np.float32),
            obsp={"spatial_connectivities": adj_dup},
        )
        res_dup = aggregate_neighbors(ad_dup, n_layers=1, aggregations="mean", use_rep=None, copy=True)
        np.testing.assert_allclose(res_dup[0], [0.0, 4.5], rtol=1e-6, atol=1e-6)


def test_dense_variance_of_large_constant_feature_does_not_overflow():
    line = sps.diags([np.ones(2), np.ones(2)], [-1, 1], format="csr")
    adata = AnnData(np.full((3, 1), 1e154), obsp={"spatial_connectivities": line})
    out = aggregate_neighbors(adata, n_layers=[1], aggregations="var", copy=True)
    np.testing.assert_array_equal(out, np.zeros((3, 1)))


def _setdiag_lil(array, value):
    """Reference: the LIL implementation of `_setdiag` up to cellcharter 0.3.9."""
    if isinstance(array, sps.csr_matrix):
        array = array.tolil()
    array.setdiag(value)
    array = array.tocsr()
    if value == 0:
        array.eliminate_zeros()
    return array

import numpy as np
import pandas as pd
import pytest
import scipy
import squidpy as sq
from anndata import AnnData
from squidpy._constants._pkg_constants import Key

import cellcharter as cc

_CK = "cell type"
key = Key.uns.nhood_enrichment(_CK)

adata = sq.datasets.imc()
sq.gr.spatial_neighbors(adata, coord_type="generic", delaunay=True)
cc.gr.remove_long_links(adata)


class TestNhoodEnrichment:
    def test_enrichment(self):
        cc.gr.nhood_enrichment(adata, cluster_key=_CK, only_inter=False, log_fold_change=False)
        enrichment = adata.uns[key]["enrichment"]
        assert np.all((enrichment >= -1) & (enrichment <= 1))

        del adata.uns[key]

    def test_fold_change(self):
        cc.gr.nhood_enrichment(adata, cluster_key=_CK, log_fold_change=True)

        del adata.uns[key]

    def test_nhood_obs_exp(self):
        cc.gr.nhood_enrichment(adata, cluster_key=_CK, only_inter=False, observed_expected=True)
        observed = adata.uns[key]["observed"]
        expected = adata.uns[key]["expected"]

        assert observed.shape[0] == adata.obs[_CK].cat.categories.shape[0]
        assert observed.shape == expected.shape
        assert np.all((observed >= 0) & (observed <= 1))
        assert np.all((expected >= 0) & (expected <= 1))

        del adata.uns[key]

    def test_symmetric(self):
        result = cc.gr.nhood_enrichment(
            adata, cluster_key=_CK, symmetric=True, log_fold_change=True, only_inter=False, copy=True
        )
        assert scipy.linalg.issymmetric(result["enrichment"].values, atol=1e-02)

        result = cc.gr.nhood_enrichment(
            adata, cluster_key=_CK, symmetric=True, log_fold_change=False, only_inter=False, copy=True
        )
        assert scipy.linalg.issymmetric(result["enrichment"].values, atol=1e-02)

        result = cc.gr.nhood_enrichment(
            adata, cluster_key=_CK, symmetric=True, log_fold_change=False, only_inter=True, copy=True
        )
        result["enrichment"][result["enrichment"].isna()] = 0  # issymmetric fails with NaNs
        assert scipy.linalg.issymmetric(result["enrichment"].values, atol=1e-02)

        result = cc.gr.nhood_enrichment(
            adata, cluster_key=_CK, symmetric=True, log_fold_change=True, only_inter=True, copy=True
        )
        result["enrichment"][result["enrichment"].isna()] = 0  # issymmetric fails with NaNs
        assert scipy.linalg.issymmetric(result["enrichment"].values, atol=1e-02)

    def test_perm(self):
        result_analytical = cc.gr.nhood_enrichment(
            adata, cluster_key=_CK, only_inter=True, pvalues=False, observed_expected=True, copy=True
        )
        result_perm = cc.gr.nhood_enrichment(
            adata,
            cluster_key=_CK,
            only_inter=True,
            pvalues=True,
            n_perms=5000,
            observed_expected=True,
            copy=True,
            n_jobs=15,
        )
        np.testing.assert_allclose(result_analytical["enrichment"], result_perm["enrichment"], atol=0.1)
        np.testing.assert_allclose(result_analytical["observed"], result_perm["observed"], atol=0.1)
        np.testing.assert_allclose(result_analytical["expected"], result_perm["expected"], atol=0.1)

    @pytest.mark.parametrize("only_inter", [False, True])
    @pytest.mark.parametrize("symmetric", [False, True])
    @pytest.mark.parametrize("log_fold_change", [False, True])
    def test_analytical_parity_directed_weighted_with_nan(
        self, only_inter: bool, symmetric: bool, log_fold_change: bool
    ):
        rng = np.random.default_rng(7)
        n_obs = 60
        rows = rng.integers(0, n_obs, size=240)
        cols = rng.integers(0, n_obs, size=240)
        weights = rng.uniform(0.5, 2.5, size=240)
        # Directed, weighted graph (explicitly asymmetric).
        adj = scipy.sparse.csr_matrix((weights, (rows, cols)), shape=(n_obs, n_obs))
        adj.sum_duplicates()

        raw_labels = np.array(["a", "b", "c", "unused"], dtype=object)[rng.integers(0, 3, size=n_obs)]
        raw_labels[[3, 17, 41]] = np.nan
        labels = np.asarray(raw_labels, dtype=object)

        ad_obj = AnnData(X=np.zeros((n_obs, 1), dtype=np.float32))
        ad_obj.obs["cluster"] = pd.Categorical(labels, categories=["a", "b", "c", "unused"])
        ad_obj.obsp["spatial_connectivities"] = adj.copy()
        orig_nnz = adj.nnz
        orig_sum = float(adj.sum())

        res = cc.gr.nhood_enrichment(
            ad_obj,
            cluster_key="cluster",
            only_inter=only_inter,
            symmetric=symmetric,
            log_fold_change=log_fold_change,
            pvalues=False,
            observed_expected=True,
            copy=True,
        )

        # Must not mutate adata.obsp in place.
        assert ad_obj.obsp["spatial_connectivities"].nnz == orig_nnz
        assert np.isclose(float(ad_obj.obsp["spatial_connectivities"].sum()), orig_sum)

        # Naive reference computation.
        cats = ad_obj.obs["cluster"].cat.categories
        adj_ref = adj.copy()
        if only_inter:
            r_idx = np.repeat(np.arange(adj_ref.shape[0]), np.diff(adj_ref.indptr))
            c_idx = adj_ref.indices
            keep = ad_obj.obs["cluster"].iloc[r_idx].to_numpy() != ad_obj.obs["cluster"].iloc[c_idx].to_numpy()
            adj_ref.data *= keep
            adj_ref.eliminate_zeros()

        obs_ref = np.zeros((len(cats), len(cats)))
        vals = ad_obj.obs["cluster"].to_numpy()
        for i, c1 in enumerate(cats):
            row_mat = adj_ref[vals == c1]
            row_sum = row_mat.sum()
            for j, c2 in enumerate(cats):
                val = row_mat[:, vals == c2].sum()
                obs_ref[i, j] = val if symmetric else (val / row_sum if row_sum != 0 else np.nan)

        deg_bar = adj_ref.sum() / n_obs
        degrees = np.full(n_obs, deg_bar)
        exp_ref = np.zeros((len(cats), len(cats)))
        total_deg = degrees.sum()
        for i, c1 in enumerate(cats):
            for j, c2 in enumerate(cats):
                sf = degrees[vals == c1].sum()
                tf = degrees[vals == c2].sum()
                v = tf / total_deg if total_deg != 0 else np.nan
                if c1 == c2:
                    if symmetric:
                        v /= 2.0
                    elif only_inter:
                        v = np.nan
                if symmetric:
                    v *= sf
                exp_ref[i, j] = v

        with np.errstate(divide="ignore", invalid="ignore"):
            enr_ref = np.log2(obs_ref / exp_ref) if log_fold_change else obs_ref - exp_ref
        if only_inter:
            diag = np.eye(len(cats), dtype=bool)
            obs_ref[diag] = np.nan
            exp_ref[diag] = np.nan
            enr_ref[diag] = np.nan

        np.testing.assert_allclose(res["observed"].to_numpy(), obs_ref, rtol=1e-12, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(res["expected"].to_numpy(), exp_ref, rtol=1e-12, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(res["enrichment"].to_numpy(), enr_ref, rtol=1e-12, atol=1e-12, equal_nan=True)

    @pytest.mark.parametrize("n_jobs", [1, 2, -1, None])
    def test_perm_n_jobs_and_asymmetric_graph(self, n_jobs: int | None):
        rng = np.random.default_rng(11)
        n_obs = 120
        rows = rng.integers(0, n_obs, size=400)
        cols = rng.integers(0, n_obs, size=400)
        adj = scipy.sparse.csr_matrix((rng.uniform(0.1, 1.5, size=400), (rows, cols)), shape=(n_obs, n_obs))
        adj.sum_duplicates()

        ad_obj = AnnData(X=np.zeros((n_obs, 1), dtype=np.float32))
        ad_obj.obs["cluster"] = pd.Categorical(rng.integers(0, 4, size=n_obs).astype(str))
        ad_obj.obsp["spatial_connectivities"] = adj

        res = cc.gr.nhood_enrichment(
            ad_obj,
            cluster_key="cluster",
            only_inter=False,
            symmetric=False,
            pvalues=True,
            n_perms=80,
            n_jobs=n_jobs,
            observed_expected=True,
            copy=True,
        )
        pv = res["pvalue"].to_numpy()
        assert pv.shape == (4, 4)
        assert np.all(np.isfinite(pv))
        assert np.all((pv >= 0.0) & (pv <= 1.0))

    def test_perm_symmetric_weighted_with_nan_and_self_loops(self):
        rng = np.random.default_rng(19)
        n_obs = 80
        rows = rng.integers(0, n_obs, size=200)
        cols = rng.integers(0, n_obs, size=200)
        weights = rng.uniform(0.5, 2.0, size=200)
        adj = scipy.sparse.csr_matrix((weights, (rows, cols)), shape=(n_obs, n_obs))
        adj = adj + adj.T
        adj.sum_duplicates()

        raw_labels = np.array(["a", "b", "c"], dtype=object)[rng.integers(0, 3, size=n_obs)]
        raw_labels[[0, 5, 19, 42]] = np.nan
        ad_obj = AnnData(X=np.zeros((n_obs, 1), dtype=np.float32))
        ad_obj.obs["cluster"] = pd.Categorical(raw_labels, categories=["a", "b", "c"])
        ad_obj.obsp["spatial_connectivities"] = adj

        res_ana = cc.gr.nhood_enrichment(
            ad_obj,
            cluster_key="cluster",
            only_inter=False,
            symmetric=False,
            pvalues=False,
            observed_expected=True,
            copy=True,
        )
        res_perm = cc.gr.nhood_enrichment(
            ad_obj,
            cluster_key="cluster",
            only_inter=False,
            symmetric=False,
            pvalues=True,
            n_perms=200,
            n_jobs=2,
            batch_size=5,
            observed_expected=True,
            copy=True,
        )
        np.testing.assert_allclose(res_perm["observed"].to_numpy(), res_ana["observed"].to_numpy(), rtol=1e-12)
        np.testing.assert_allclose(res_perm["expected"].to_numpy(), res_ana["expected"].to_numpy(), atol=0.05)
        pv = res_perm["pvalue"].to_numpy()
        assert np.all(np.isfinite(pv))
        assert np.all((pv >= 0.0) & (pv <= 1.0))

    def test_unit_weight_only_inter_symmetric_and_dense_obsp(self):
        # Labels [A, A, B] with 1 intra edge (0->1) and 1 inter edge (1->2): only 1 retained edge -> exp[A, B] = 2/9.
        adj_sparse = scipy.sparse.csr_matrix(
            ([1.0, 1.0], ([0, 1], [1, 2])),
            shape=(3, 3),
        )
        ad_unit = AnnData(
            X=np.zeros((3, 1), dtype=np.float32),
            obs=pd.DataFrame({"cluster": pd.Categorical(["A", "A", "B"], categories=["A", "B"])}),
            obsp={"spatial_connectivities": adj_sparse},
        )
        res_sym = cc.gr.nhood_enrichment(
            ad_unit,
            cluster_key="cluster",
            only_inter=True,
            symmetric=True,
            pvalues=False,
            observed_expected=True,
            copy=True,
        )
        np.testing.assert_allclose(res_sym["expected"].loc["A", "B"], 2.0 / 9.0, rtol=1e-12)

        # Dense ndarray in obsp with only_inter=False should work cleanly.
        ad_dense = AnnData(
            X=np.zeros((3, 1), dtype=np.float32),
            obs=pd.DataFrame({"cluster": pd.Categorical(["A", "A", "B"], categories=["A", "B"])}),
            obsp={"spatial_connectivities": adj_sparse.toarray()},
        )
        res_dense = cc.gr.nhood_enrichment(
            ad_dense,
            cluster_key="cluster",
            only_inter=False,
            symmetric=False,
            pvalues=False,
            observed_expected=True,
            copy=True,
        )
        np.testing.assert_allclose(res_dense["observed"].loc["A", "B"], 0.5, rtol=1e-12)

    def test_seed_zero_perms_and_nan_row_propagation(self):
        adj_dir = scipy.sparse.csr_matrix(([1.0], ([0], [1])), shape=(2, 2))
        ad_two = AnnData(
            X=np.zeros((2, 1), dtype=np.float32),
            obs=pd.DataFrame({"cluster": pd.Categorical(["A", "B"], categories=["A", "B"])}),
            obsp={"spatial_connectivities": adj_dir},
        )
        res_zero = cc.gr.nhood_enrichment(
            ad_two, cluster_key="cluster", only_inter=False, pvalues=True, n_perms=0, observed_expected=True, copy=True
        )
        assert np.all(np.isnan(res_zero["expected"].to_numpy()))
        assert np.all(np.isnan(res_zero["pvalue"].to_numpy()))

        res_nan = cc.gr.nhood_enrichment(
            ad_two,
            cluster_key="cluster",
            only_inter=False,
            pvalues=True,
            n_perms=100,
            observed_expected=True,
            copy=True,
        )
        assert np.all(np.isnan(res_nan["expected"].to_numpy()))

        # Reproducibility with np.random.seed for both serial and multi-worker paths.
        rng = np.random.default_rng(31)
        n_obs = 40
        adj = scipy.sparse.csr_matrix(
            (np.ones(120, dtype=np.float32), (rng.integers(0, n_obs, 120), rng.integers(0, n_obs, 120))),
            shape=(n_obs, n_obs),
        )
        adj.sum_duplicates()
        ad_seed = AnnData(
            X=np.zeros((n_obs, 1), dtype=np.float32),
            obs=pd.DataFrame({"cluster": pd.Categorical(rng.integers(0, 3, size=n_obs).astype(str))}),
            obsp={"spatial_connectivities": adj},
        )
        np.random.seed(77)
        r1 = cc.gr.nhood_enrichment(ad_seed, cluster_key="cluster", pvalues=True, n_perms=60, n_jobs=2, copy=True)
        np.random.seed(77)
        r2 = cc.gr.nhood_enrichment(ad_seed, cluster_key="cluster", pvalues=True, n_perms=60, n_jobs=2, copy=True)
        np.testing.assert_allclose(r1["enrichment"].to_numpy(), r2["enrichment"].to_numpy(), equal_nan=True)
        np.testing.assert_allclose(r1["pvalue"].to_numpy(), r2["pvalue"].to_numpy(), equal_nan=True)

    def test_large_int64_weights_no_overflow(self):
        data = np.array([2**62, 2**62], dtype=np.int64)
        adj = scipy.sparse.csr_matrix((data, ([0, 1], [1, 0])), shape=(2, 2))
        ad_big = AnnData(
            X=np.zeros((2, 1), dtype=np.float32),
            obs=pd.DataFrame({"cluster": pd.Categorical(["A", "B"], categories=["A", "B"])}),
            obsp={"spatial_connectivities": adj},
        )
        res = cc.gr.nhood_enrichment(
            ad_big,
            cluster_key="cluster",
            only_inter=False,
            symmetric=True,
            pvalues=False,
            observed_expected=True,
            copy=True,
        )
        expected_ab = float(2**63) / 4.0
        np.testing.assert_allclose(res["expected"].loc["A", "B"], expected_ab, rtol=1e-12)
        assert np.all(np.isfinite(res["enrichment"].to_numpy()))

    def test_perm_budget_bounds_large_clusters_and_empty_inter_edges(self):
        n_obs = 20
        n_clusters = 200
        cats = [f"c{i}" for i in range(n_clusters)]
        # Intra-cluster edges only: only_inter=True drops every retained edge.
        labels = ["c0"] * n_obs
        adj = scipy.sparse.csr_matrix(
            (np.ones(2, dtype=np.float32), ([0, 1], [1, 0])),
            shape=(n_obs, n_obs),
        )
        ad_sparse = AnnData(
            X=np.zeros((n_obs, 1), dtype=np.float32),
            obs=pd.DataFrame({"cluster": pd.Categorical(labels, categories=cats)}),
            obsp={"spatial_connectivities": adj},
        )
        res = cc.gr.nhood_enrichment(
            ad_sparse,
            cluster_key="cluster",
            only_inter=True,
            pvalues=True,
            n_perms=10,
            batch_size=1000,
            n_jobs=1,
            observed_expected=True,
            copy=True,
        )
        assert res["enrichment"].shape == (n_clusters, n_clusters)
        assert res["pvalue"].shape == (n_clusters, n_clusters)
        assert np.all(np.isnan(res["enrichment"].to_numpy()))
        assert np.all(np.isfinite(res["pvalue"].to_numpy()))

    def test_perm_preserves_floating_point_ties(self):
        rows = [0, 1, 0, 3, 2, 1, 2, 3]
        cols = [1, 0, 3, 0, 1, 2, 3, 2]
        weights = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.3, 0.3], dtype=np.float64)
        adj = scipy.sparse.csr_matrix((weights, (rows, cols)), shape=(4, 4))
        ad_tie = AnnData(
            X=np.zeros((4, 1), dtype=np.float32),
            obs=pd.DataFrame({"cluster": pd.Categorical(["A", "B", "A", "B"], categories=["A", "B"])}),
            obsp={"spatial_connectivities": adj},
        )
        np.random.seed(0)
        res = cc.gr.nhood_enrichment(
            ad_tie,
            cluster_key="cluster",
            only_inter=True,
            symmetric=True,
            pvalues=True,
            n_perms=600,
            n_jobs=1,
            copy=True,
        )
        assert 0.2 < res["pvalue"].loc["A", "B"] < 0.5

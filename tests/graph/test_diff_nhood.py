import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sps
from anndata import AnnData

import cellcharter as cc

_CLUSTER_KEY = "cell_type"
_CONDITION_KEY = "sample"
key = f"{_CLUSTER_KEY}_{_CONDITION_KEY}_diff_nhood_enrichment"


class TestDiffNhoodEnrichment:
    def test_enrichment(self, codex_adata: AnnData):
        n_conditions = codex_adata.obs[_CONDITION_KEY].cat.categories.shape[0]
        cc.gr.diff_nhood_enrichment(
            codex_adata, cluster_key=_CLUSTER_KEY, condition_key=_CONDITION_KEY, only_inter=False, log_fold_change=False
        )

        assert len(codex_adata.uns[key]) == n_conditions * (n_conditions - 1) / 2

        for nhood_enrichment in codex_adata.uns[key].values():
            enrichment = nhood_enrichment["enrichment"]
            assert np.all((enrichment >= -1) & (enrichment <= 1))

        del codex_adata.uns[key]

    def test_pvalues(self, codex_adata: AnnData):
        n_conditions = codex_adata.obs[_CONDITION_KEY].cat.categories.shape[0]
        cc.gr.diff_nhood_enrichment(
            codex_adata,
            cluster_key=_CLUSTER_KEY,
            condition_key=_CONDITION_KEY,
            library_key="sample",
            only_inter=True,
            log_fold_change=True,
            pvalues=True,
            n_perms=100,
        )

        assert len(codex_adata.uns[key]) == n_conditions * (n_conditions - 1) / 2

        for nhood_enrichment in codex_adata.uns[key].values():
            assert "pvalue" in nhood_enrichment
            pvalue = nhood_enrichment["pvalue"]
            assert np.all((pvalue >= 0) & (pvalue <= 1))

        del codex_adata.uns[key]

    def test_symmetric_vs_nonsymmetric(self, codex_adata: AnnData):
        # Test symmetric case
        cc.gr.diff_nhood_enrichment(codex_adata, cluster_key=_CLUSTER_KEY, condition_key=_CONDITION_KEY, symmetric=True)
        symmetric_result = codex_adata.uns[key].copy()
        del codex_adata.uns[key]

        # Test non-symmetric case
        cc.gr.diff_nhood_enrichment(
            codex_adata, cluster_key=_CLUSTER_KEY, condition_key=_CONDITION_KEY, symmetric=False
        )
        nonsymmetric_result = codex_adata.uns[key]

        # Results should be different when symmetric=False
        for pair_key in symmetric_result:
            assert not np.allclose(
                symmetric_result[pair_key]["enrichment"], nonsymmetric_result[pair_key]["enrichment"], equal_nan=True
            )

        del codex_adata.uns[key]

    def test_condition_groups(self, codex_adata: AnnData):
        conditions = codex_adata.obs[_CONDITION_KEY].cat.categories[:2]
        cc.gr.diff_nhood_enrichment(
            codex_adata, cluster_key=_CLUSTER_KEY, condition_key=_CONDITION_KEY, condition_groups=conditions
        )

        # Should only have one comparison
        assert len(codex_adata.uns[key]) == 1
        pair_key = f"{conditions[0]}_{conditions[1]}"
        assert pair_key in codex_adata.uns[key]

        del codex_adata.uns[key]

    def test_invalid_inputs(self, codex_adata: AnnData):
        # Test invalid cluster key
        with pytest.raises(KeyError):
            cc.gr.diff_nhood_enrichment(codex_adata, cluster_key="invalid_key", condition_key=_CONDITION_KEY)

        # Test invalid condition key
        with pytest.raises(KeyError):
            cc.gr.diff_nhood_enrichment(codex_adata, cluster_key=_CLUSTER_KEY, condition_key="invalid_key")

        # Test invalid library key when using pvalues
        with pytest.raises(KeyError):
            cc.gr.diff_nhood_enrichment(
                codex_adata,
                cluster_key=_CLUSTER_KEY,
                condition_key=_CONDITION_KEY,
                library_key="invalid_key",
                pvalues=True,
            )

    def test_copy_return(self, codex_adata: AnnData):
        # Test copy=True returns results without modifying adata
        result = cc.gr.diff_nhood_enrichment(
            codex_adata, cluster_key=_CLUSTER_KEY, condition_key=_CONDITION_KEY, copy=True
        )

        assert key not in codex_adata.uns
        assert isinstance(result, dict)
        assert len(result) > 0

    @pytest.mark.parametrize("cross_library", [False, True])
    def test_three_conditions_unequal_libs_and_cross_edges(self, cross_library: bool):
        rng = np.random.default_rng(23)
        lib_sizes = [30, 40, 35, 45, 50]
        n_obs = sum(lib_sizes)
        libs = np.repeat([f"lib_{i}" for i in range(5)], lib_sizes)
        # Unequal library counts across 3 conditions: c0 (2 libs), c1 (1 lib), c2 (2 libs).
        cond_map = {"lib_0": "c0", "lib_1": "c0", "lib_2": "c1", "lib_3": "c2", "lib_4": "c2"}
        conds = [cond_map[lib] for lib in libs]
        clusters = rng.integers(0, 3, size=n_obs).astype(str)

        if cross_library:
            u = rng.integers(0, n_obs, size=600)
            v = rng.integers(0, n_obs, size=600)
        else:
            us, vs = [], []
            offset = 0
            for sz in lib_sizes:
                us.append(offset + rng.integers(0, sz, size=120))
                vs.append(offset + rng.integers(0, sz, size=120))
                offset += sz
            u = np.concatenate(us)
            v = np.concatenate(vs)

        adj = sps.csr_matrix((np.ones(len(u), dtype=np.float32), (u, v)), shape=(n_obs, n_obs))
        adj = ((adj + adj.T) > 0).astype(np.float32)

        ad_obj = AnnData(
            X=np.zeros((n_obs, 1), dtype=np.float32),
            obs=pd.DataFrame(
                {
                    "cluster": pd.Categorical(clusters),
                    "condition": pd.Categorical(conds, categories=["c0", "c1", "c2"]),
                    "library_id": pd.Categorical(libs),
                }
            ),
            obsp={"spatial_connectivities": adj},
        )

        res = cc.gr.diff_nhood_enrichment(
            ad_obj,
            cluster_key="cluster",
            condition_key="condition",
            library_key="library_id",
            pvalues=True,
            n_perms=40,
            only_inter=True,
            symmetric=False,
            copy=True,
        )
        assert set(res.keys()) == {"c0_c1", "c0_c2", "c1_c2"}

        # Exact observed differential enrichment check against per-condition nhood_enrichment.
        cond_enr = {}
        for cond in ["c0", "c1", "c2"]:
            sub = ad_obj[ad_obj.obs["condition"] == cond].copy()
            cond_enr[cond] = cc.gr.nhood_enrichment(
                sub, cluster_key="cluster", only_inter=True, symmetric=False, pvalues=False, copy=True
            )["enrichment"]

        for c1, c2 in [("c0", "c1"), ("c0", "c2"), ("c1", "c2")]:
            pair = res[f"{c1}_{c2}"]
            expected_diff = (cond_enr[c1] - cond_enr[c2]).to_numpy()
            np.testing.assert_allclose(
                pair["enrichment"].to_numpy(), expected_diff, rtol=1e-12, atol=1e-12, equal_nan=True
            )
            pv = pair["pvalue"].to_numpy()
            assert np.all(np.isfinite(pv))
            assert np.all((pv >= 0.0) & (pv <= 1.0))

    def test_unknown_kwarg_nan_totals_seed_and_many_libs_sparse_pairs(self):
        # Directed A -> NaN edge affects condition 1 row_sums and diff_enrichment at (A, B).
        adj = sps.csr_matrix(
            ([1.0, 1.0, 1.0], ([0, 0, 3], [1, 2, 4])),
            shape=(6, 6),
        )
        ad_nan = AnnData(
            X=np.zeros((6, 1), dtype=np.float32),
            obs=pd.DataFrame(
                {
                    "cluster": pd.Categorical(["A", "B", None, "A", "B", None], categories=["A", "B"]),
                    "condition": pd.Categorical(["c1", "c1", "c1", "c2", "c2", "c2"], categories=["c1", "c2"]),
                    "library_id": pd.Categorical([None, None, None, "lib2", "lib2", "lib2"], categories=["lib2"]),
                }
            ),
            obsp={"spatial_connectivities": adj},
        )
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            cc.gr.diff_nhood_enrichment(
                ad_nan, cluster_key="cluster", condition_key="condition", only_intr=False, copy=True
            )

        res_nan = cc.gr.diff_nhood_enrichment(
            ad_nan,
            cluster_key="cluster",
            condition_key="condition",
            library_key="library_id",
            pvalues=True,
            n_perms=20,
            only_inter=True,
            symmetric=False,
            copy=True,
        )
        np.testing.assert_allclose(res_nan["c1_c2"]["enrichment"].loc["A", "B"], -0.5, rtol=1e-12, atol=1e-12)
        assert np.all(np.isfinite(res_nan["c1_c2"]["pvalue"].to_numpy()))

        # Sparse cross-library pairs with L=200 libraries and seed determinism.
        rng = np.random.default_rng(42)
        n_libs = 200
        n_obs = n_libs * 2
        libs = np.repeat([f"L{i:03d}" for i in range(n_libs)], 2)
        conds = ["c1"] * n_libs + ["c2"] * n_libs
        u = np.concatenate([np.arange(0, n_obs, 2), [0]])
        v = np.concatenate([np.arange(1, n_obs, 2), [n_obs - 1]])  # 1 cross-library edge
        adj_many = sps.csr_matrix((np.ones(u.size, dtype=np.float32), (u, v)), shape=(n_obs, n_obs))
        ad_many = AnnData(
            X=np.zeros((n_obs, 1), dtype=np.float32),
            obs=pd.DataFrame(
                {
                    "cluster": pd.Categorical(rng.integers(0, 10, size=n_obs).astype(str)),
                    "condition": pd.Categorical(conds, categories=["c1", "c2"]),
                    "library_id": pd.Categorical(libs),
                }
            ),
            obsp={"spatial_connectivities": adj_many},
        )
        np.random.seed(99)
        r1 = cc.gr.diff_nhood_enrichment(
            ad_many,
            cluster_key="cluster",
            condition_key="condition",
            library_key="library_id",
            pvalues=True,
            n_perms=20,
            copy=True,
        )
        np.random.seed(99)
        r2 = cc.gr.diff_nhood_enrichment(
            ad_many,
            cluster_key="cluster",
            condition_key="condition",
            library_key="library_id",
            pvalues=True,
            n_perms=20,
            copy=True,
        )
        np.testing.assert_allclose(
            r1["c1_c2"]["enrichment"].to_numpy(), r2["c1_c2"]["enrichment"].to_numpy(), equal_nan=True
        )
        np.testing.assert_allclose(r1["c1_c2"]["pvalue"].to_numpy(), r2["c1_c2"]["pvalue"].to_numpy(), equal_nan=True)

    def test_forwarded_kwargs_complement_shared_libs_and_many_cond_cats(self):
        # 1. observed_expected warns and is ignored; batch_size is accepted cleanly.
        adj_base = sps.csr_matrix(([1.0, 1.0], ([0, 2], [1, 3])), shape=(4, 4))
        ad_base = AnnData(
            X=np.zeros((4, 1), dtype=np.float32),
            obs=pd.DataFrame(
                {
                    "cluster": pd.Categorical(["A", "B", "A", "B"], categories=["A", "B"]),
                    "condition": pd.Categorical(["c1", "c1", "c2", "c2"], categories=["c1", "c2"]),
                    "library_id": pd.Categorical(["l1", "l1", "l2", "l2"]),
                }
            ),
            obsp={"spatial_connectivities": adj_base},
        )
        with pytest.warns(UserWarning, match="observed_expected"):
            res_oe = cc.gr.diff_nhood_enrichment(
                ad_base, cluster_key="cluster", condition_key="condition", observed_expected=True, copy=True
            )
        res_bs = cc.gr.diff_nhood_enrichment(
            ad_base, cluster_key="cluster", condition_key="condition", batch_size=5, copy=True
        )
        np.testing.assert_allclose(
            res_oe["c1_c2"]["enrichment"].to_numpy(), res_bs["c1_c2"]["enrichment"].to_numpy(), equal_nan=True
        )

        # 2. Three conditions preserve full complement in permutations.
        adj_3 = sps.csr_matrix(([4.0, 2.0, 8.0], ([0, 2, 4], [1, 3, 5])), shape=(6, 6))
        ad_3 = AnnData(
            X=np.zeros((6, 1), dtype=np.float32),
            obs=pd.DataFrame(
                {
                    "cluster": pd.Categorical(["A", "B"] * 3, categories=["A", "B"]),
                    "condition": pd.Categorical(["c1", "c1", "c2", "c2", "c3", "c3"], categories=["c1", "c2", "c3"]),
                    "library_id": pd.Categorical(["lib1", "lib1", "lib2", "lib2", "lib3", "lib3"]),
                }
            ),
            obsp={"spatial_connectivities": adj_3},
        )
        res_3 = cc.gr.diff_nhood_enrichment(
            ad_3,
            cluster_key="cluster",
            condition_key="condition",
            condition_groups=("c1", "c2"),
            library_key="library_id",
            only_inter=True,
            symmetric=True,
            pvalues=True,
            n_perms=20,
            copy=True,
        )
        np.testing.assert_allclose(res_3["c1_c2"]["enrichment"].loc["A", "B"], 1.5, rtol=1e-12)
        np.testing.assert_allclose(res_3["c1_c2"]["pvalue"].loc["A", "B"], 1.0, rtol=1e-12)

        # 3. Shared library ID across conditions preserves ticket multiplicity.
        adj_shared = sps.csr_matrix(([4.0, 8.0, 2.0], ([0, 2, 4], [1, 3, 5])), shape=(6, 6))
        ad_shared = AnnData(
            X=np.zeros((6, 1), dtype=np.float32),
            obs=pd.DataFrame(
                {
                    "cluster": pd.Categorical(["A", "B"] * 3, categories=["A", "B"]),
                    "condition": pd.Categorical(["c1"] * 4 + ["c2"] * 2, categories=["c1", "c2"]),
                    "library_id": pd.Categorical(["S", "S", "T", "T", "S", "S"]),
                }
            ),
            obsp={"spatial_connectivities": adj_shared},
        )
        np.random.seed(0)
        res_shared = cc.gr.diff_nhood_enrichment(
            ad_shared,
            cluster_key="cluster",
            condition_key="condition",
            library_key="library_id",
            only_inter=True,
            symmetric=True,
            pvalues=True,
            n_perms=200,
            copy=True,
        )
        assert res_shared["c1_c2"]["pvalue"].loc["A", "B"] < 1.0

        # 4. Many unused condition categories match compact category subset.
        many_cats = ["c1", "c2"] + [f"unused_{i}" for i in range(498)]
        ad_many_cats = ad_base.copy()
        ad_many_cats.obs["condition"] = ad_many_cats.obs["condition"].cat.set_categories(many_cats)
        res_many = cc.gr.diff_nhood_enrichment(
            ad_many_cats,
            cluster_key="cluster",
            condition_key="condition",
            condition_groups=("c1", "c2"),
            copy=True,
        )
        np.testing.assert_allclose(
            res_many["c1_c2"]["enrichment"].to_numpy(), res_bs["c1_c2"]["enrichment"].to_numpy(), equal_nan=True
        )

    def test_diff_perm_preserves_floating_point_ties(self):
        rows = [0, 1, 0, 3, 2, 1, 2, 3, 4, 5]
        cols = [1, 0, 3, 0, 1, 2, 3, 2, 5, 4]
        weights = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.3, 0.3, 0.1, 0.1], dtype=np.float64)
        adj = sps.csr_matrix((weights, (rows, cols)), shape=(6, 6))
        ad_tie = AnnData(
            X=np.zeros((6, 1), dtype=np.float32),
            obs=pd.DataFrame(
                {
                    "cluster": pd.Categorical(["A", "B", "A", "B", "A", "B"], categories=["A", "B"]),
                    "condition": pd.Categorical(["c1", "c1", "c1", "c1", "c2", "c2"], categories=["c1", "c2"]),
                    "library_id": pd.Categorical(["lib1", "lib1", "lib1", "lib1", "lib2", "lib2"]),
                }
            ),
            obsp={"spatial_connectivities": adj},
        )
        np.random.seed(0)
        res = cc.gr.diff_nhood_enrichment(
            ad_tie,
            cluster_key="cluster",
            condition_key="condition",
            library_key="library_id",
            only_inter=True,
            symmetric=True,
            pvalues=True,
            n_perms=400,
            copy=True,
        )
        assert 0.35 < res["c1_c2"]["pvalue"].loc["A", "B"] < 0.65

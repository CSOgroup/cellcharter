import numpy as np
import pandas as pd
import pytest
import squidpy as sq
from anndata import AnnData

import cellcharter as cc

GROUP_KEY = "batch"
LABEL_KEY = "Cell_class"
key = f"{GROUP_KEY}_{LABEL_KEY}_enrichment"

adata = sq.datasets.merfish()


class TestEnrichment:
    def test_enrichment(self):
        cc.gr.enrichment(adata, group_key=GROUP_KEY, label_key=LABEL_KEY)

        assert key in adata.uns
        assert "enrichment" in adata.uns[key]
        assert "params" in adata.uns[key]

        del adata.uns[key]

    def test_copy(self):
        enrichment_dict = cc.gr.enrichment(adata, group_key=GROUP_KEY, label_key=LABEL_KEY, copy=True)

        assert "enrichment" in enrichment_dict

        enrichment_dict = cc.gr.enrichment(
            adata, group_key=GROUP_KEY, label_key=LABEL_KEY, copy=True, observed_expected=True
        )

        assert "enrichment" in enrichment_dict
        assert "observed" in enrichment_dict
        assert "expected" in enrichment_dict

    def test_obs_exp(self):
        cc.gr.enrichment(adata, group_key=GROUP_KEY, label_key=LABEL_KEY, observed_expected=True)

        assert key in adata.uns
        assert "enrichment" in adata.uns[key]
        assert "observed" in adata.uns[key]
        assert "expected" in adata.uns[key]

        observed = adata.uns[key]["observed"]
        expected = adata.uns[key]["expected"]

        assert observed.shape == (
            adata.obs[GROUP_KEY].cat.categories.shape[0],
            adata.obs[LABEL_KEY].cat.categories.shape[0],
        )
        assert expected.shape[0] == adata.obs[GROUP_KEY].cat.categories.shape[0]
        assert np.all((observed >= 0) & (observed <= 1))
        assert np.all((expected >= 0) & (expected <= 1))

    def test_perm(self):
        result_analytical = cc.gr.enrichment(
            adata, group_key=GROUP_KEY, label_key=LABEL_KEY, pvalues=False, copy=True, observed_expected=True
        )
        result_perm = cc.gr.enrichment(
            adata,
            group_key=GROUP_KEY,
            label_key=LABEL_KEY,
            pvalues=True,
            n_perms=5000,
            observed_expected=True,
            copy=True,
        )
        np.testing.assert_allclose(result_analytical["enrichment"], result_perm["enrichment"], atol=0.1)
        np.testing.assert_allclose(result_analytical["observed"], result_perm["observed"], atol=0.1)
        np.testing.assert_allclose(result_analytical["expected"], result_perm["expected"], atol=0.1)

    def test_non_categorical_unused_nan_and_names(self):
        df = pd.DataFrame(
            {
                "grp": pd.Categorical(["g0", "g0", "g1", np.nan, "g0"], categories=["g0", "g1", "unused_g"]),
                "lbl": pd.Categorical(["l0", "l1", "l0", "l0", np.nan], categories=["l0", "l1", "unused_l"]),
                "grp_str": ["g0", "g0", "g1", "g1", "g0"],
                "lbl_str": ["l0", "l1", "l0", "l1", "l0"],
            }
        )
        ad_obj = AnnData(X=np.zeros((len(df), 1), dtype=np.float32), obs=df)

        res_cat = cc.gr.enrichment(
            ad_obj, group_key="grp", label_key="lbl", pvalues=False, observed_expected=True, copy=True
        )
        assert res_cat["enrichment"].index.name == "grp"
        assert res_cat["enrichment"].columns.name == "lbl"
        assert list(res_cat["observed"].index) == ["g0", "g1", "unused_g"]
        assert list(res_cat["observed"].columns) == ["l0", "l1", "unused_l"]
        np.testing.assert_allclose(res_cat["observed"].loc["g0", "l0"], 0.5)
        np.testing.assert_allclose(res_cat["observed"].loc["unused_g"].to_numpy(), 0.0)
        np.testing.assert_allclose(res_cat["expected"].loc["g0"].to_numpy(), 3.0 / 5.0)

        res_str = cc.gr.enrichment(
            ad_obj, group_key="grp_str", label_key="lbl_str", pvalues=True, n_perms=200, copy=True
        )
        assert res_str["enrichment"].index.name == "grp_str"
        assert res_str["enrichment"].columns.name == "lbl_str"
        assert np.all((res_str["pvalue"].to_numpy() >= 0.0) & (res_str["pvalue"].to_numpy() <= 1.0))

    def test_hypergeometric_matches_explicit_permutations_and_signal(self):
        rng = np.random.default_rng(101)
        n = 400
        # Asymmetric margins with NaNs in both group_key and label_key.
        g_vals = rng.choice(["g0", "g1", "g2", None], size=n, p=[0.45, 0.30, 0.15, 0.10])
        l_vals = rng.choice(["l0", "l1", "l2", None], size=n, p=[0.40, 0.35, 0.15, 0.10])
        ad_null = AnnData(
            X=np.zeros((n, 1), dtype=np.float32),
            obs=pd.DataFrame(
                {
                    "grp": pd.Categorical(g_vals, categories=["g0", "g1", "g2"]),
                    "lbl": pd.Categorical(l_vals, categories=["l0", "l1", "l2"]),
                }
            ),
        )
        res_fast = cc.gr.enrichment(
            ad_null, "grp", "lbl", pvalues=True, n_perms=4000, observed_expected=True, copy=True
        )
        # Explicit row-permutation reference (mirrors upstream _observed_permuted with NaNs in both columns).
        ref_rng = np.random.default_rng(102)
        obs_df = ad_null.obs[["grp", "lbl"]].copy()
        perm_stack = np.empty((2000, 3, 3), dtype=np.float64)
        for idx in range(2000):
            obs_df["grp"] = obs_df["grp"].iloc[ref_rng.permutation(n)].to_numpy()
            perm_stack[idx] = cc.gr._group._proportion(obs_df, id_key="lbl", val_key="grp").reindex().T.to_numpy()
        np.testing.assert_allclose(res_fast["expected"].to_numpy(), perm_stack.mean(axis=0), atol=0.015)
        assert float(res_fast["pvalue"].to_numpy().mean()) > 0.15

        # Strongly enriched positive control: block-diagonal correspondence.
        strong_g = np.repeat(["g0", "g1", "g2"], 100)
        strong_l = np.repeat(["l0", "l1", "l2"], 100)
        ad_strong = AnnData(
            X=np.zeros((300, 1), dtype=np.float32),
            obs=pd.DataFrame(
                {
                    "grp": pd.Categorical(strong_g, categories=["g0", "g1", "g2"]),
                    "lbl": pd.Categorical(strong_l, categories=["l0", "l1", "l2"]),
                }
            ),
        )
        res_strong = cc.gr.enrichment(ad_strong, "grp", "lbl", pvalues=True, n_perms=300, copy=True)
        diag = np.eye(3, dtype=bool)
        assert np.all(res_strong["pvalue"].to_numpy()[diag] <= 0.01)
        assert np.all(res_strong["enrichment"].to_numpy()[diag] > 1.0)

    def test_perm_seed_nan_and_invalid_n_perms(self):
        ad_obj = AnnData(
            X=np.zeros((3, 1), dtype=np.float32),
            obs=pd.DataFrame(
                {
                    "grp": pd.Categorical(["A", "B", None], categories=["A", "B"]),
                    "lbl": pd.Categorical(["rare", "common", "common"], categories=["rare", "common"]),
                }
            ),
        )
        with pytest.raises(ValueError, match="n_perms"):
            cc.gr.enrichment(ad_obj, "grp", "lbl", pvalues=True, n_perms=0, copy=True)

        np.random.seed(123)
        res1 = cc.gr.enrichment(ad_obj, "grp", "lbl", pvalues=True, n_perms=200, observed_expected=True, copy=True)
        np.random.seed(123)
        res2 = cc.gr.enrichment(ad_obj, "grp", "lbl", pvalues=True, n_perms=200, observed_expected=True, copy=True)

        np.testing.assert_allclose(res1["expected"].to_numpy(), res2["expected"].to_numpy(), equal_nan=True)
        np.testing.assert_allclose(res1["pvalue"].to_numpy(), res2["pvalue"].to_numpy(), equal_nan=True)
        assert np.all(np.isnan(res1["expected"]["rare"].to_numpy()))

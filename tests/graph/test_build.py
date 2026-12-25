import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sps
import squidpy as sq
from anndata import AnnData
from squidpy._constants._pkg_constants import Key

import cellcharter as cc


class TestRemoveLongLinks:
    def test_remove_long_links(self, non_visium_adata: AnnData):
        # ground-truth removing connections longer that 50th percentile
        correct_dist_perc = np.array(
            [
                [0.0, 2.0, 0.0, 4.12310563],
                [2.0, 0.0, 0, 5.0],
                [0.0, 0, 0.0, 0.0],
                [4.12310563, 5.0, 0.0, 0.0],
            ]
        )
        correct_graph_perc = np.array(
            [[0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]]
        )

        sq.gr.spatial_neighbors(non_visium_adata, coord_type="generic", delaunay=True)
        cc.gr.remove_long_links(non_visium_adata, distance_percentile=50)

        spatial_graph = non_visium_adata.obsp[Key.obsp.spatial_conn()].toarray()
        spatial_dist = non_visium_adata.obsp[Key.obsp.spatial_dist()].toarray()

        np.testing.assert_array_equal(spatial_graph, correct_graph_perc)
        np.testing.assert_allclose(spatial_dist, correct_dist_perc)


class TestRemoveIntraClusterLinks:
    def test_mixed_clusters(self, non_visium_adata: AnnData):
        non_visium_adata.obsp[Key.obsp.spatial_conn()] = sps.csr_matrix(
            np.ones((non_visium_adata.shape[0], non_visium_adata.shape[0]))
        )
        non_visium_adata.obsp[Key.obsp.spatial_dist()] = sps.csr_matrix(
            [[0, 1, 4, 4], [1, 0, 6, 3], [4, 6, 0, 9], [4, 3, 9, 0]]
        )
        non_visium_adata.obs["cluster"] = ["0", "0", "1", "1"]

        correct_conns = np.array([[0, 0, 1, 1], [0, 0, 1, 1], [1, 1, 0, 0], [1, 1, 0, 0]])
        correct_dists = np.array([[0, 0, 4, 4], [0, 0, 6, 3], [4, 6, 0, 0], [4, 3, 0, 0]])

        cc.gr.remove_intra_cluster_links(non_visium_adata, cluster_key="cluster")

        trimmed_conns = non_visium_adata.obsp[Key.obsp.spatial_conn()].toarray()
        trimmed_dists = non_visium_adata.obsp[Key.obsp.spatial_dist()].toarray()

        np.testing.assert_array_equal(trimmed_conns, correct_conns)
        np.testing.assert_allclose(trimmed_dists, correct_dists)

    def test_same_clusters(self, non_visium_adata: AnnData):
        non_visium_adata.obsp[Key.obsp.spatial_conn()] = sps.csr_matrix(
            np.ones((non_visium_adata.shape[0], non_visium_adata.shape[0]))
        )
        non_visium_adata.obsp[Key.obsp.spatial_dist()] = sps.csr_matrix(
            [[0, 1, 4, 4], [1, 0, 6, 3], [4, 6, 0, 9], [4, 3, 9, 0]]
        )
        non_visium_adata.obs["cluster"] = ["0", "0", "0", "0"]

        correct_conns = np.zeros((non_visium_adata.shape[0], non_visium_adata.shape[0]))
        correct_dists = np.zeros((non_visium_adata.shape[0], non_visium_adata.shape[0]))

        cc.gr.remove_intra_cluster_links(non_visium_adata, cluster_key="cluster")

        trimmed_conns = non_visium_adata.obsp[Key.obsp.spatial_conn()].toarray()
        trimmed_dists = non_visium_adata.obsp[Key.obsp.spatial_dist()].toarray()

        np.testing.assert_array_equal(trimmed_conns, correct_conns)
        np.testing.assert_allclose(trimmed_dists, correct_dists)

    def test_different_clusters(self, non_visium_adata: AnnData):
        non_visium_adata.obsp[Key.obsp.spatial_conn()] = sps.csr_matrix(
            np.ones((non_visium_adata.shape[0], non_visium_adata.shape[0]))
        )
        non_visium_adata.obsp[Key.obsp.spatial_dist()] = sps.csr_matrix(
            [[0, 1, 4, 4], [1, 0, 6, 3], [4, 6, 0, 9], [4, 3, 9, 0]]
        )
        non_visium_adata.obs["cluster"] = ["0", "1", "2", "3"]

        correct_conns = non_visium_adata.obsp[Key.obsp.spatial_conn()].copy()
        correct_conns.setdiag(0)
        correct_dists = non_visium_adata.obsp[Key.obsp.spatial_dist()]

        cc.gr.remove_intra_cluster_links(non_visium_adata, cluster_key="cluster")

        trimmed_conns = non_visium_adata.obsp[Key.obsp.spatial_conn()].toarray()
        trimmed_dists = non_visium_adata.obsp[Key.obsp.spatial_dist()].toarray()

        np.testing.assert_array_equal(trimmed_conns, correct_conns.toarray())
        np.testing.assert_allclose(trimmed_dists, correct_dists.toarray())

    def test_copy(self, non_visium_adata: AnnData):
        non_visium_adata.obsp[Key.obsp.spatial_conn()] = sps.csr_matrix(
            np.ones((non_visium_adata.shape[0], non_visium_adata.shape[0]))
        )
        non_visium_adata.obsp[Key.obsp.spatial_dist()] = sps.csr_matrix(
            [[0, 1, 4, 4], [1, 0, 6, 3], [4, 6, 0, 9], [4, 3, 9, 0]]
        )
        non_visium_adata.obs["cluster"] = ["0", "0", "1", "1"]

        correct_conns = non_visium_adata.obsp[Key.obsp.spatial_conn()].copy()
        correct_dists = non_visium_adata.obsp[Key.obsp.spatial_dist()].copy()

        cc.gr.remove_intra_cluster_links(non_visium_adata, cluster_key="cluster", copy=True)

        trimmed_conns = non_visium_adata.obsp[Key.obsp.spatial_conn()].toarray()
        trimmed_dists = non_visium_adata.obsp[Key.obsp.spatial_dist()].toarray()

        np.testing.assert_array_equal(trimmed_conns, correct_conns.toarray())
        np.testing.assert_allclose(trimmed_dists, correct_dists.toarray())


class TestConnectedComponents:
    def test_component_present(self, adata: AnnData):
        sq.gr.spatial_neighbors(adata, coord_type="grid", n_neighs=6, delaunay=False)
        cc.gr.connected_components(adata, min_cells=10)

        assert "component" in adata.obs

    def test_connected_components_no_cluster(self):
        adata = AnnData(
            X=np.full((4, 2), 1),
        )

        adata.obsp[Key.obsp.spatial_conn()] = sps.csr_matrix(
            np.array(
                [
                    [0, 1, 0, 0],
                    [1, 0, 0, 0],
                    [0, 0, 0, 1],
                    [0, 0, 1, 0],
                ]
            )
        )
        correct_components = np.array(["0", "0", "1", "1"])

        components = cc.gr.connected_components(adata, min_cells=0, copy=True)

        np.testing.assert_array_equal(components, correct_components)

        components = cc.gr.connected_components(adata, min_cells=0, copy=False, out_key="comp")
        assert "comp" in adata.obs
        np.testing.assert_array_equal(adata.obs["comp"].values, correct_components)

    def test_connected_components_cluster(self):
        adata = AnnData(X=np.full((4, 2), 1), obs={"cluster": ["0", "0", "1", "1"]})

        adata.obsp[Key.obsp.spatial_conn()] = sps.csr_matrix(
            np.array(
                [
                    [0, 1, 0, 0],
                    [1, 0, 0, 1],
                    [0, 0, 0, 1],
                    [0, 1, 1, 0],
                ]
            )
        )
        correct_components = np.array(["0", "0", "1", "1"])

        components = cc.gr.connected_components(adata, cluster_key="cluster", min_cells=0, copy=True)

        np.testing.assert_array_equal(components, correct_components)

        components = cc.gr.connected_components(adata, cluster_key="cluster", min_cells=0, copy=False, out_key="comp")
        assert "comp" in adata.obs
        np.testing.assert_array_equal(adata.obs["comp"].values, correct_components)

    def test_connected_components_min_cells(self):
        adata = AnnData(X=np.full((5, 2), 1), obs={"cluster": ["0", "0", "0", "1", "1"]})

        adata.obsp[Key.obsp.spatial_conn()] = sps.csr_matrix(
            np.array(
                [
                    [0, 1, 1, 0, 0],
                    [1, 0, 0, 0, 0],
                    [1, 0, 0, 0, 1],
                    [0, 0, 0, 0, 1],
                    [0, 0, 1, 1, 0],
                ]
            )
        )
        correct_components = np.array(["0", "0", "0", "1", "1"])
        components = cc.gr.connected_components(adata, cluster_key="cluster", min_cells=2, copy=True)
        np.testing.assert_array_equal(components, correct_components)

        correct_components = pd.Series(["0", "0", "0", "-1", "-1"])
        components = cc.gr.connected_components(adata, cluster_key="cluster", min_cells=3, copy=True)
        components = components.add_categories(["-1"])
        components = components.fillna("-1")
        np.testing.assert_array_equal(components, correct_components)

    def test_codex(self, codex_adata: AnnData):
        min_cells = 250
        correct_number_components = 97
        if "component" in codex_adata.obs:
            del codex_adata.obs["component"]
        cc.gr.connected_components(codex_adata, cluster_key="cluster_cellcharter", min_cells=min_cells)

        assert codex_adata.obs["component"].dtype == "category"
        assert len(codex_adata.obs["component"].cat.categories) == correct_number_components
        for component in codex_adata.obs["component"].cat.categories:
            # Check that all components have at least min_cells cells
            assert np.sum(codex_adata.obs["component"] == component) >= min_cells

            # Check that all cells in the component are in the same cluster
            assert len(codex_adata.obs["cluster_cellcharter"][codex_adata.obs["component"] == component].unique()) == 1

    @pytest.mark.parametrize("container", [sps.csr_matrix, sps.csr_array])
    @pytest.mark.parametrize("mismatched", [False, True])
    def test_remove_long_links_containers_and_mismatched_sparsity(self, container, mismatched: bool):
        conns_dense = np.array(
            [
                [0.0, 1.0, 1.0, 0.0],
                [1.0, 0.0, 1.0, 1.0],
                [1.0, 1.0, 0.0, 1.0],
                [0.0, 1.0, 1.0, 0.0],
            ]
        )
        dists_dense = np.array(
            [
                [0.0, 1.0, 5.0, 0.0],
                [1.0, 0.0, 2.0, 6.0],
                [5.0, 2.0, 0.0, 3.0],
                [0.0, 6.0, 3.0, 0.0],
            ]
        )
        conns = container(conns_dense)
        if mismatched:
            # Extra explicit zero and extra entry in conns so (indptr, indices) differ from dists.
            conns = container(np.ones((4, 4)) - np.eye(4))
        dists = container(dists_dense)

        ad_obj = AnnData(
            X=np.zeros((4, 1), dtype=np.float32),
            obsp={"spatial_connectivities": conns, "spatial_distances": dists},
            uns={"spatial_neighbors": {"params": {}}},
        )
        c_copy, d_copy = cc.gr.remove_long_links(ad_obj, distance_percentile=50.0, copy=True)
        assert type(c_copy) is container
        assert type(d_copy) is container
        assert (d_copy.toarray() <= np.percentile([1.0, 2.0, 3.0, 5.0, 6.0], 50.0)).all()
        assert np.array_equal(ad_obj.obsp["spatial_distances"].toarray(), dists_dense)

        cc.gr.remove_long_links(ad_obj, distance_percentile=50.0, copy=False)
        np.testing.assert_allclose(ad_obj.obsp["spatial_distances"].toarray(), d_copy.toarray())
        np.testing.assert_allclose(ad_obj.obsp["spatial_connectivities"].toarray(), c_copy.toarray())

    @pytest.mark.parametrize("categorical", [False, True])
    @pytest.mark.parametrize("mismatched", [False, True])
    def test_remove_intra_cluster_links_nan_zeros_and_mismatch(self, categorical: bool, mismatched: bool):
        raw = np.array(["a", "a", "b", "b", np.nan], dtype=object)
        obs = pd.DataFrame({"cluster": pd.Categorical(raw) if categorical else pd.Series(raw, dtype=object)})
        conns = sps.csr_matrix(
            np.array(
                [
                    [0.0, 1.0, 1.0, 0.0, 1.0],
                    [1.0, 0.0, 0.0, 1.0, 0.0],
                    [1.0, 0.0, 0.0, 1.0, 1.0],
                    [0.0, 1.0, 1.0, 0.0, 0.0],
                    [1.0, 0.0, 1.0, 0.0, 1.0],
                ]
            )
        )
        dists = conns * 2.0
        if mismatched:
            dists[0, 3] = 3.0
        conns.data[0] = 0.0  # explicit stored zero

        ad_obj = AnnData(
            X=np.zeros((5, 1), dtype=np.float32),
            obs=obs,
            obsp={"spatial_connectivities": conns.copy(), "spatial_distances": dists.copy()},
        )
        c_res, d_res = cc.gr.remove_intra_cluster_links(ad_obj, cluster_key="cluster", copy=True)

        # Reference matching upstream NaN behavior (NaN != x and NaN != NaN are True).
        def ref_remove(labels_s, mat):
            r = np.repeat(np.arange(mat.shape[0]), np.diff(mat.indptr))
            c = mat.indices
            mask = (np.asarray(labels_s.iloc[r]) != np.asarray(labels_s.iloc[c])).astype(int)
            out = mat.copy()
            out.data *= mask
            out.eliminate_zeros()
            return out

        np.testing.assert_allclose(c_res.toarray(), ref_remove(ad_obj.obs["cluster"], conns).toarray())
        np.testing.assert_allclose(d_res.toarray(), ref_remove(ad_obj.obs["cluster"], dists).toarray())

    @pytest.mark.parametrize("categorical", [False, True])
    def test_connected_components_matches_naive_label_by_label(self, categorical: bool):
        rng = np.random.default_rng(31)
        n_obs = 40
        clusters = np.array(["b", "a", "c", None], dtype=object)[rng.choice([0, 1, 2, 0, 1, 3], size=n_obs)]
        # Build graph with multiple components per cluster and some cross-cluster edges.
        u = rng.integers(0, n_obs, size=90)
        v = rng.integers(0, n_obs, size=90)
        adj = sps.csr_matrix((np.ones(len(u), dtype=np.float32), (u, v)), shape=(n_obs, n_obs))
        adj = ((adj + adj.T) > 0).astype(np.float32)

        obs = pd.DataFrame({"cluster": pd.Categorical(clusters) if categorical else pd.Series(clusters, dtype=object)})
        ad_fast = AnnData(
            X=np.zeros((n_obs, 1), dtype=np.float32), obs=obs, obsp={"spatial_connectivities": adj.copy()}
        )
        comp_copy = cc.gr.connected_components(ad_fast, cluster_key="cluster", min_cells=3, copy=True)
        cc.gr.connected_components(ad_fast, cluster_key="cluster", min_cells=3, copy=False)

        # Exact naive per-cluster reference from upstream logic.
        ref_out = pd.Series(index=ad_fast.obs.index, dtype="object")
        count = 0
        for cl in ad_fast.obs["cluster"].unique():
            mask = ad_fast.obs["cluster"] == cl
            sub_adj = ad_fast[mask].obsp["spatial_connectivities"]
            n_c, lbls = sps.csgraph.connected_components(sub_adj, return_labels=True)
            comps, cnts = np.unique(lbls, return_counts=True)
            small = comps[cnts < 3]
            small_idx = np.isin(lbls, small)
            lbls[small_idx] = -1
            lbls[~small_idx] = pd.factorize(lbls[~small_idx])[0] + count
            ref_out[mask] = lbls
            count += n_c - len(small)
        missing = ref_out.isna() | (ref_out == -1)
        ref_out = (
            ref_out.where(~missing, np.nan).map(lambda x: str(int(x)) if pd.notna(x) else np.nan).astype("category")
        )
        ref_out = ref_out.cat.reorder_categories(sorted(ref_out.cat.categories, key=lambda x: int(x)))

        def assert_cat_equal(actual, desired):
            a = np.asarray(actual, dtype=object)
            d = np.asarray(desired, dtype=object)
            np.testing.assert_array_equal(pd.isna(a), pd.isna(d))
            np.testing.assert_array_equal(a[~pd.isna(a)], d[~pd.isna(d)])

        assert_cat_equal(comp_copy, ref_out.values)
        assert_cat_equal(ad_fast.obs["component"], ref_out)

        # cluster_key=None with min_cells filtering.
        comp_none = cc.gr.connected_components(ad_fast, cluster_key=None, min_cells=5, copy=True)
        n_c_all, lbls_all = sps.csgraph.connected_components(adj, return_labels=True)
        comps, cnts = np.unique(lbls_all, return_counts=True)
        small = comps[cnts < 5]
        small_idx = np.isin(lbls_all, small)
        lbls_all[small_idx] = -1
        lbls_all[~small_idx] = pd.factorize(lbls_all[~small_idx])[0]
        ref_none = pd.Series(lbls_all).astype(str).astype("category")
        ref_none[ref_none == "-1"] = np.nan
        ref_none = ref_none.cat.remove_unused_categories()
        assert_cat_equal(comp_none, ref_none.values)

    def test_connected_components_preserves_stored_zero_weight_edges(self):
        # SciPy csgraph treats explicitly stored zeros as edges; cluster_key != None should match cluster_key=None.
        adj = sps.csr_matrix(
            (np.array([0.0, 0.0], dtype=np.float32), np.array([1, 0]), np.array([0, 1, 2, 2])),
            shape=(3, 3),
        )
        ad_obj = AnnData(
            X=np.zeros((3, 1), dtype=np.float32),
            obs=pd.DataFrame({"cluster": pd.Categorical(["a", "a", "b"])}),
            obsp={"spatial_connectivities": adj},
        )
        comp_cl = cc.gr.connected_components(ad_obj, cluster_key="cluster", min_cells=2, copy=True)
        comp_all = cc.gr.connected_components(ad_obj, cluster_key=None, min_cells=2, copy=True)
        assert comp_cl[0] == "0" and comp_cl[1] == "0" and pd.isna(comp_cl[2])
        assert comp_all[0] == "0" and comp_all[1] == "0" and pd.isna(comp_all[2])

    def test_connected_components_dense_connectivity(self):
        rng = np.random.default_rng(17)
        n_obs = 24
        u = rng.integers(0, n_obs, size=50)
        v = rng.integers(0, n_obs, size=50)
        adj = sps.csr_matrix((np.ones(u.size, dtype=np.float32), (u, v)), shape=(n_obs, n_obs))
        adj = ((adj + adj.T) > 0).astype(np.float32)

        obs = pd.DataFrame({"cluster": pd.Categorical(rng.choice(["a", "b"], size=n_obs))})
        ad_sparse = AnnData(
            X=np.zeros((n_obs, 1), dtype=np.float32), obs=obs.copy(), obsp={"spatial_connectivities": adj}
        )
        ad_dense = AnnData(
            X=np.zeros((n_obs, 1), dtype=np.float32), obs=obs.copy(), obsp={"spatial_connectivities": adj.toarray()}
        )

        for key in ["cluster", None]:
            res_sp = cc.gr.connected_components(ad_sparse, cluster_key=key, min_cells=3, copy=True)
            res_dn = cc.gr.connected_components(ad_dense, cluster_key=key, min_cells=3, copy=True)
            np.testing.assert_array_equal(pd.isna(res_sp), pd.isna(res_dn))
            np.testing.assert_array_equal(np.asarray(res_sp)[~pd.isna(res_sp)], np.asarray(res_dn)[~pd.isna(res_dn)])

    def test_connected_components_dense_nonfinite_ignored(self):
        adj = np.array(
            [
                [0.0, np.nan, np.inf, 0.0],
                [np.nan, 0.0, -np.inf, 1.0],
                [np.inf, -np.inf, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        ad_obj = AnnData(
            X=np.zeros((4, 1), dtype=np.float32),
            obs=pd.DataFrame({"cluster": pd.Categorical(["a", "a", "a", "a"])}),
            obsp={"spatial_connectivities": adj},
        )
        comp_cl = cc.gr.connected_components(ad_obj, cluster_key="cluster", min_cells=2, copy=True)
        comp_all = cc.gr.connected_components(ad_obj, cluster_key=None, min_cells=2, copy=True)
        # Only nodes 1 and 3 share a finite nonzero edge.
        assert pd.isna(comp_cl[0]) and pd.isna(comp_cl[2])
        assert comp_cl[1] == "0" and comp_cl[3] == "0"
        np.testing.assert_array_equal(pd.isna(comp_cl), pd.isna(comp_all))
        np.testing.assert_array_equal(np.asarray(comp_cl)[~pd.isna(comp_cl)], np.asarray(comp_all)[~pd.isna(comp_all)])

    def test_remove_long_links_noncanonical_csr_duplicates(self):
        # Logical distances are 6.0 (0->1: 3+3) and 4.0 (0->2: 4); 50th percentile is 5.0.
        conns = sps.csr_matrix(([1.0, 1.0], [1, 2], [0, 2, 2, 2]), shape=(3, 3), dtype=np.float32)
        dists = sps.csr_matrix(([3.0, 3.0, 4.0], [1, 1, 2], [0, 3, 3, 3]), shape=(3, 3), dtype=np.float32)
        ad_obj = AnnData(
            X=np.zeros((3, 1), dtype=np.float32),
            obsp={"spatial_connectivities": conns, "spatial_distances": dists},
            uns={"spatial_neighbors": {"params": {}}},
        )
        c_res, d_res = cc.gr.remove_long_links(ad_obj, distance_percentile=50.0, copy=True)
        assert c_res[0, 1] == 0.0 and c_res[0, 2] == 1.0
        assert d_res[0, 1] == 0.0 and d_res[0, 2] == 4.0

    def test_remove_intra_cluster_links_aliased_csr_inplace(self):
        shared = sps.csr_matrix(
            ([1.0, 1.0, 1.0, 1.0], ([0, 1, 0, 2], [1, 0, 2, 0])),
            shape=(3, 3),
            dtype=np.float32,
        )
        ad_obj = AnnData(
            X=np.zeros((3, 1), dtype=np.float32),
            obs=pd.DataFrame({"cluster": pd.Categorical(["a", "a", "b"])}),
            obsp={"spatial_connectivities": shared, "spatial_distances": shared},
        )
        assert ad_obj.obsp["spatial_connectivities"] is ad_obj.obsp["spatial_distances"]
        cc.gr.remove_intra_cluster_links(ad_obj, cluster_key="cluster", copy=False)
        expected = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
        np.testing.assert_allclose(ad_obj.obsp["spatial_connectivities"].toarray(), expected)
        np.testing.assert_allclose(ad_obj.obsp["spatial_distances"].toarray(), expected)

import dataclasses
import random

import numpy as np
import pytest
import scipy.sparse as sps
import squidpy as sq
import torch
from sklearn.datasets import make_blobs
from torchgmm.base.data import PreparedData

import cellcharter as cc


class TestCluster:
    @pytest.mark.parametrize("dataset_name", ["mibitof"])
    def test_sparse(self, dataset_name: str):
        download_dataset = getattr(sq.datasets, dataset_name)
        adata = download_dataset()
        adata.X = sps.csr_matrix(adata.X)

        sq.gr.spatial_neighbors(adata, coord_type="generic", delaunay=True)
        cc.gr.remove_long_links(adata)

        gmm = cc.tl.Cluster(n_clusters=(10))

        # Check if fit raises a ValueError
        with pytest.raises(ValueError):
            gmm.fit(adata, use_rep=None)


class TestGaussianMixture:
    TRAINER_PARAMS = {"accelerator": "cpu", "enable_progress_bar": False, "enable_model_summary": False}

    @staticmethod
    def _data():
        X, _ = make_blobs(n_samples=1500, n_features=10, centers=8, cluster_std=3.0, random_state=0)
        return X.astype(np.float32)

    def _fit_labels(self, X, random_state):
        gmm = cc.tl.GaussianMixture(n_clusters=8, random_state=random_state, trainer_params=dict(self.TRAINER_PARAMS))
        gmm.fit(X)
        return np.asarray(gmm.predict(X))

    def test_random_state_reproducible(self):
        X = self._data()
        np.testing.assert_array_equal(self._fit_labels(X, 0), self._fit_labels(X, 0))

    def test_random_state_different_seeds(self):
        X = self._data()
        assert not np.array_equal(self._fit_labels(X, 0), self._fit_labels(X, 1))

    def test_random_state_preserves_global_rng(self):
        X = self._data()

        def seed():
            random.seed(123)
            np.random.seed(123)
            torch.manual_seed(123)

        def draw():
            return random.random(), np.random.rand(), torch.rand(1).item()

        seed()
        expected = draw()
        seed()
        self._fit_labels(X, 0)
        assert draw() == expected

    def test_direct_runtime_kwargs_and_inference_methods(self):
        X = self._data()
        gmm = cc.tl.GaussianMixture(
            n_clusters=8,
            random_state=0,
            accelerator="cpu",
            max_epochs=20,
            enable_progress_bar=False,
        )
        prepared = PreparedData.from_array(X, torch.device("cpu"), torch.float32)
        gmm.fit(prepared)

        labels = gmm.predict(prepared)
        proba = gmm.predict_proba(prepared)
        sample_nll = gmm.score_samples(prepared)
        mean_nll = gmm.score(prepared)

        assert isinstance(labels, np.ndarray)
        assert labels.shape == (X.shape[0],)
        assert isinstance(proba, torch.Tensor)
        assert proba.shape == (X.shape[0], 8)
        torch.testing.assert_close(proba.sum(dim=1), torch.ones(X.shape[0]))
        assert isinstance(sample_nll, torch.Tensor)
        assert sample_nll.shape == (X.shape[0],)
        assert np.isclose(mean_nll, sample_nll.mean().item(), atol=1e-5)
        assert np.isclose(mean_nll, gmm.nll_, atol=1e-4)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
    def test_random_state_cpu_fit_preserves_cuda_rng(self):
        X = self._data()

        def seed():
            torch.cuda.manual_seed_all(123)

        def draw():
            return [torch.rand(1, device=f"cuda:{i}").item() for i in range(torch.cuda.device_count())]

        seed()
        expected = draw()
        seed()
        self._fit_labels(X, 0)
        assert draw() == expected

    @pytest.mark.skipif(torch.cuda.device_count() < 2, reason="At least 2 CUDA devices are required")
    def test_random_state_single_gpu_fit_preserves_other_gpu_rng(self):
        X = self._data()

        def seed():
            with torch.cuda.device(0):
                torch.cuda.manual_seed(123)
            with torch.cuda.device(1):
                torch.cuda.manual_seed(456)

        def draw():
            return (
                torch.rand(1, device="cuda:0").item(),
                torch.rand(1, device="cuda:1").item(),
            )

        seed()
        expected = draw()
        seed()
        gmm = cc.tl.GaussianMixture(
            n_clusters=8,
            random_state=0,
            accelerator="cuda:0",
            max_epochs=10,
            enable_progress_bar=False,
        )
        gmm.fit(X)
        assert draw() == expected

    def test_random_state_mps_fit_restores_mps_rng(self, monkeypatch):
        """MPS RNG state is saved and restored without device arguments (supported by all Torch versions)."""
        X = self._data()
        calls = []
        state = torch.tensor([1, 2, 3], dtype=torch.uint8)

        monkeypatch.setattr(torch.mps, "get_rng_state", lambda: calls.append("get") or state)
        monkeypatch.setattr(torch.mps, "set_rng_state", lambda new_state: calls.append(("set", new_state)))
        monkeypatch.setattr(torch.mps, "manual_seed", lambda seed: calls.append(("seed", seed)))

        gmm = cc.tl.GaussianMixture(n_clusters=2, random_state=0, max_epochs=2, enable_progress_bar=False)
        runtime = dataclasses.replace(gmm.runtime_config(default_max_epochs=100), device_type="mps")
        monkeypatch.setattr(type(gmm), "runtime_config", lambda self, **kwargs: runtime)
        monkeypatch.setattr(type(gmm), "_fit", lambda self, data: self)
        gmm.fit(X)

        assert calls == ["get", ("seed", 0), ("set", state)]

    def test_fit_predict_matches_fit_then_predict_and_preserves_rng(self):
        X = self._data()

        def seed():
            random.seed(77)
            np.random.seed(77)
            torch.manual_seed(77)

        def draw():
            return random.random(), np.random.rand(), torch.rand(1).item()

        gmm_ref = cc.tl.GaussianMixture(n_clusters=8, random_state=42, accelerator="cpu", enable_progress_bar=False)
        gmm_ref.fit(X)
        expected_labels = gmm_ref.predict(X)

        seed()
        expected_rng = draw()
        seed()
        gmm_fp = cc.tl.GaussianMixture(n_clusters=8, random_state=42, accelerator="cpu", enable_progress_bar=False)
        fp_labels = gmm_fp.fit_predict(X)
        assert draw() == expected_rng

        assert isinstance(fp_labels, np.ndarray)
        np.testing.assert_array_equal(fp_labels, expected_labels)
        assert np.isclose(gmm_fp.nll_, gmm_ref.nll_, atol=1e-6)

    def test_cholesky_retry_from_zero_regularization_ends(self):
        gmm = cc.tl.GaussianMixture(n_clusters=2, covariance_regularization=0.0)

        def singular():
            raise torch._C._LinAlgError("singular matrix")

        with pytest.raises(ValueError, match="covariance regularization = 1"):
            gmm._fit_with_retry(singular)

    def test_fit_predict_cholesky_retry(self, monkeypatch):
        X = self._data()
        gmm = cc.tl.GaussianMixture(
            n_clusters=8,
            covariance_regularization=1e-6,
            random_state=0,
            accelerator="cpu",
            enable_progress_bar=False,
        )
        orig_fit_with_runtime = gmm._fit_with_runtime
        attempts = 0

        def fail_once(data, *, return_labels: bool):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise torch._C._LinAlgError("singular matrix")
            return orig_fit_with_runtime(data, return_labels=return_labels)

        monkeypatch.setattr(gmm, "_fit_with_runtime", fail_once)
        labels = gmm.fit_predict(X)
        assert attempts == 2
        assert labels.shape == (X.shape[0],)
        assert np.isclose(gmm.covariance_regularization, 1e-5)

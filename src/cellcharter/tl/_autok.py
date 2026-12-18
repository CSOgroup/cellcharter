from __future__ import annotations

import concurrent.futures
import inspect
import json
import logging
import os
import pickle
import warnings
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sps
import torch
from scipy.signal import find_peaks
from sklearn.metrics import fowlkes_mallows_score, mean_absolute_percentage_error
from torchgmm.base.data import PreparedData
from torchgmm.base.utils.path import PathType
from torchgmm.bayes import GaussianMixture as TorchGaussianMixture
from tqdm.auto import tqdm

import cellcharter as cc

logger = logging.getLogger(__name__)


def _fowlkes_mallows_score(labels_true, labels_pred) -> float:
    """Return :func:`sklearn.metrics.fowlkes_mallows_score`, faster for small non-negative integer labels.

    The contingency table is counted with :func:`numpy.bincount` instead of sklearn's :func:`numpy.unique`-based table.
    The integers ``tk``, ``pk`` and ``qk`` and the final formula are sklearn's, so the score is the same float.
    Other inputs are passed to sklearn.
    """
    a = np.asarray(labels_true)
    b = np.asarray(labels_pred)
    if a.ndim != 1 or a.shape != b.shape or a.size == 0 or a.dtype.kind not in "iu" or b.dtype.kind not in "iu":
        return fowlkes_mallows_score(labels_true, labels_pred)
    n_true, n_pred = int(a.max()) + 1, int(b.max()) + 1
    if a.min() < 0 or b.min() < 0 or n_true * n_pred > max(a.size, 2**20):
        return fowlkes_mallows_score(labels_true, labels_pred)
    a = a.astype(np.int64, copy=False)
    b = b.astype(np.int64, copy=False)
    n = a.size
    c = np.bincount(a * n_pred + b, minlength=n_true * n_pred)
    tk = np.dot(c, c) - n
    pk = np.sum(np.bincount(b, minlength=n_pred) ** 2) - n
    qk = np.sum(np.bincount(a, minlength=n_true) ** 2) - n
    return float(np.sqrt(tk / pk) * np.sqrt(tk / qk)) if tk != 0.0 else 0.0


class ClusterAutoK:
    """
    Identify the best candidates for the number of clusters.

    Parameters
    ----------
    n_clusters
        Numbers of clusters to evaluate. Either a tuple ``(min, max)`` defining a range (bounds included), or a list
        of values, which can be non-consecutive (e.g. ``[5, 10, 15, 20]``). The stability of each `K` is computed
        against `K-1` and `K+1`, so these neighbors are also fitted when they are not already included.
        Values lower than 2 cannot be evaluated and are ignored.
    max_runs
        Maximum number of repetitions for each value of number of clusters.
    convergence_tol
        Convergence tolerance for the clustering stability. If the Mean Absolute Percentage Error between consecutive iterations is below `convergence_tol` the algorithm stops without reaching `max_runs`.
    model_class
        Class of the model to be used for clustering. It must accept as `random_state` and `n_clusters` as initialization parameters.
    model_params
        Keyword args for `model_class`
    similarity_function
        The similarity function used between clustering results. Defaults to :func:`sklearn.metrics.fowlkes_mallows_score`.

    Examples
    --------
    >>> adata = anndata.read_h5ad(path_to_anndata)
    >>> sq.gr.spatial_neighbors(adata, coord_type="generic", delaunay=True)
    >>> cc.gr.remove_long_links(adata)
    >>> cc.gr.aggregate_neighbors(adata, n_layers=3)
    >>> model_params = {
    ...     "random_state": 42,
    ...     "accelerator": "cpu",  # or "gpu", "cuda:1", "mps"
    ...     "enable_progress_bar": False,
    ... }
    >>> models = cc.tl.ClusterAutoK(
    ...     n_clusters=(2, 10), model_class=cc.tl.GaussianMixture, model_params=model_params, max_runs=5
    ... )
    """

    #: The cluster assignments for each repetition and number of clusters.
    labels: dict

    #: The stability values of all combinations of runs between K and K-1, and between K and K+1, for each K in `n_clusters`
    stability: np.ndarray

    def __init__(
        self,
        n_clusters: tuple[int, int] | list[int],
        max_runs: int = 10,
        convergence_tol: float = 1e-2,
        model_class: type = None,
        model_params: dict = None,
        similarity_function: callable = None,
    ):
        n_clusters = range(n_clusters[0], n_clusters[1] + 1) if isinstance(n_clusters, tuple) else n_clusters
        n_clusters = sorted({int(k) for k in n_clusters})
        if any(k < 2 for k in n_clusters):
            warnings.warn("Stability cannot be computed for less than 2 clusters, ignoring them.", stacklevel=2)
            n_clusters = [k for k in n_clusters if k >= 2]
        if len(n_clusters) == 0:
            raise ValueError("`n_clusters` must contain at least one value greater than or equal to 2.")
        self.n_clusters = n_clusters
        self.max_runs = max_runs
        self.convergence_tol = convergence_tol
        self.model_class = model_class if model_class else cc.tl.GaussianMixture
        self.model_params = model_params if model_params else {}
        self.similarity_function = similarity_function if similarity_function else fowlkes_mallows_score
        self.stability = []

    @property
    def _fit_n_clusters(self) -> list[int]:
        """Numbers of clusters to fit: each K in `n_clusters` together with its neighbors K-1 and K+1."""
        return sorted({k + d for k in self.n_clusters for d in (-1, 0, 1)})

    def fit(self, adata: ad.AnnData, use_rep: str = "X_cellcharter"):
        """
        Cluster data multiple times for each number of clusters (K) in the selected range and compute the average stability for each them.

        Parameters
        ----------
        adata
            Annotated data object.
        use_rep
            Key in :attr:`anndata.AnnData.obsm` to use as data to fit the clustering model. If ``None``, uses :attr:`anndata.AnnData.X`.
        """
        if use_rep not in adata.obsm:
            raise ValueError(f"{use_rep} not found in adata.obsm. If you want to use adata.X, set use_rep=None")

        X = adata.obsm[use_rep] if use_rep is not None else adata.X

        self.labels = defaultdict(list)
        self.best_models = {}

        random_state = self.model_params.pop("random_state", 0)
        if isinstance(random_state, np.random.RandomState):
            random_state = int(random_state.randint(np.iinfo(np.int32).max))
        elif random_state is not None and random_state < 0:
            # SeedSequence only accepts non-negative entropy
            random_state %= 2**32
        # Derive independent per-run seeds, so that instances with close random states do not share runs.
        run_seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(random_state).spawn(self.max_runs)]

        # Disable the progress bar by default, without discarding other user-provided trainer params.
        trainer_params = self.model_params.get("trainer_params") or {}
        self.model_params["trainer_params"] = {"enable_progress_bar": False, **trainer_params}

        fit_n_clusters = self._fit_n_clusters
        fit_X = X
        if issubclass(self.model_class, TorchGaussianMixture) and not sps.issparse(X):
            probe = self.model_class(n_clusters=fit_n_clusters[0], random_state=run_seeds[0], **self.model_params)
            runtime = probe.runtime_config(default_max_epochs=100)
            if runtime.world_size == 1 and not (
                torch.distributed.is_available() and torch.distributed.is_initialized()
            ):
                # X is not modified while fitting and fit_X does not outlive this call, so borrow its
                # storage instead of holding a second full-size copy on the host.
                fit_X = PreparedData.from_array(X, device=runtime.device_for_rank(0), dtype=runtime.dtype, copy=False)

        # Stability between K and K+1, for each K such that both K and K+1 are fitted
        pair_stability = defaultdict(list)
        previous_stability = None
        similarity = self.similarity_function
        if similarity is fowlkes_mallows_score:
            similarity = _fowlkes_mallows_score
        for i in range(self.max_runs):
            print(f"Iteration {i + 1}/{self.max_runs}")
            new_labels = {}

            for k in tqdm(fit_n_clusters, disable=(len(fit_n_clusters) == 1)):
                clustering = self.model_class(n_clusters=k, random_state=run_seeds[i], **self.model_params)
                if (
                    isinstance(clustering, cc.tl.GaussianMixture)
                    and type(clustering).fit is cc.tl.GaussianMixture.fit
                    and type(clustering).predict is cc.tl.GaussianMixture.predict
                    and type(clustering).predict_proba is TorchGaussianMixture.predict_proba
                ):
                    new_labels[k] = clustering.fit_predict(fit_X)
                else:
                    clustering.fit(fit_X)
                    new_labels[k] = clustering.predict(fit_X)

                if (k not in self.best_models.keys()) or (clustering.nll_ < self.best_models[k].nll_):
                    self.best_models[k] = clustering

            if i > 0:
                pair_ks = [k for k in fit_n_clusters if k + 1 in new_labels]
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    for k in pair_ks:
                        pairs = [(new_labels[k], previous_labels) for previous_labels in self.labels[k + 1]]
                        pair_stability[k].extend(executor.map(lambda x: similarity(*x), pairs))

                if previous_stability is not None:
                    stability_change = mean_absolute_percentage_error(
                        np.mean(self._mirror_stability(previous_stability), axis=1),
                        np.mean(self._mirror_stability(pair_stability), axis=1),
                    )
                    if stability_change < self.convergence_tol:
                        for k, new_l in new_labels.items():
                            self.labels[k].append(new_l)
                        print(
                            f"Convergence with a change in stability of {stability_change} reached after {i + 1} iterations"
                        )
                        break

                previous_stability = deepcopy(pair_stability)

            for k, new_l in new_labels.items():
                self.labels[k].append(new_l)

        if self.max_runs > 1:
            self.stability = self._mirror_stability(pair_stability)
        else:
            self.stability = None

    def _mirror_stability(self, pair_stability: dict) -> np.ndarray:
        """For each K in `n_clusters`, combine its stability with K+1 and with K-1."""
        return np.array([pair_stability[k] + pair_stability[k - 1] for k in self.n_clusters])

    @property
    def best_k(self) -> int:
        """The number of clusters with the highest stability."""
        if self.max_runs <= 1:
            raise ValueError("Cannot compute stability with max_runs <= 1")
        stability_mean = np.mean(self.stability, axis=1)
        return self.n_clusters[np.argmax(stability_mean)]

    @property
    def peaks(self) -> list[int]:
        """Find the peaks in the stability curve."""
        if self.max_runs <= 1:
            raise ValueError("Cannot compute stability with max_runs <= 1")
        stability_mean = np.mean(self.stability, axis=1)
        peaks, _ = find_peaks(stability_mean)
        return np.array(self.n_clusters)[peaks]

    def predict(self, adata: ad.AnnData, use_rep: str = None, k: int = None) -> pd.Categorical:
        """
        Predict the labels for the data in ``use_rep`` using the fitted model.

        Parameters
        ----------
        adata
            Annotated data object.
        use_rep
            Key in :attr:`anndata.AnnData.obsm` used as data to fit the clustering model. If ``None``, uses :attr:`anndata.AnnData.obsm['X_cellcharter']` if present, otherwise :attr:`anndata.AnnData.X`.
        k
            Number of clusters to predict using the fitted model. If ``None``, the number of clusters with the highest stability will be selected. If ``max_runs > 1``, the model with the largest marginal likelihood will be used among the ones fitted on ``k``.
        """
        k = self.best_k if k is None else k
        assert k in self.best_models, f"No model was fitted with {k} clusters"

        X = (
            adata.obsm[use_rep]
            if use_rep is not None
            else adata.obsm["X_cellcharter"]
            if "X_cellcharter" in adata.obsm
            else adata.X
        )
        return pd.Categorical(self.best_models[k].predict(X).astype(str), categories=np.arange(k).astype(str))

    @property
    def persistent_attributes(self) -> list[str]:
        """Returns the list of fitted attributes that ought to be saved and loaded. By default, this encompasses all annotations."""
        return list(self.__annotations__.keys())

    def save(self, path: PathType, best_k=False) -> None:
        """
        Saves the ClusterAutoK object and the clustering models to the provided directory using pickle.

        Parameters
        ----------
        path
            The directory to which all files should be saved.
        best_k
            Save only the best model out all number of clusters `K`. If ``false``, save the best model for each value of `K`.
        Note
        ----------
            If the dictionary returned by :func:`get_params` is not JSON-serializable, this method
            uses :mod:`pickle` which is not necessarily backwards-compatible.
        """
        path = Path(path)
        assert not path.exists() or path.is_dir(), "Estimators can only be saved to a directory."

        path.mkdir(parents=True, exist_ok=True)
        self._save_parameters(path)
        self._save_attributes(path, best_k=best_k)

    def _save_parameters(self, path: Path) -> None:
        """
        Saves the parameters of ClusterAutoK. By default, it uses JSON and falls back to :mod:`pickle`.

        Parameters
        ----------
        path
            The directory to which the parameters should be saved.
        """
        params = self.get_params()
        try:
            data = json.dumps(params, indent=4)
            with (path / "params.json").open("w+") as f:
                f.write(data)
        except TypeError:
            # warnings.warn(
            #     f"Failed to serialize parameters of `{self.__class__.__name__}` to JSON. " "Falling back to `pickle`.",
            #     stacklevel=2,
            # )
            with (path / "params.pickle").open("wb+") as f:
                pickle.dump(params, f)

    def _save_attributes(self, path: Path, best_k: bool) -> None:
        """
        Saves the attributes of ClusterAutoK. By default, it uses JSON and falls back to :mod:`pickle`.

        Parameters
        ----------
        path
            The directory to which the fitted attributed should be saved.
        best_k
            Save only the best model out all number of clusters `K`. If ``false``, save the best model for each value of `K`.
        """
        if len(self.persistent_attributes) == 0:
            return

        if best_k:
            model = self.best_models[self.best_k]
            model.save(path / "best_models" / f"{model.__class__.__name__}_k{self.best_k}")
        else:
            for k, model in self.best_models.items():
                model.save(path / "best_models" / f"{model.__class__.__name__}_k{k}")

        attributes = {
            attribute: getattr(self, attribute)
            for attribute in self.persistent_attributes
            if attribute != "best_models"
        }
        try:
            data = json.dumps(attributes, indent=4)
            with (path / "attributes.json").open("w+") as f:
                f.write(data)
        except TypeError:
            # warnings.warn(
            #     f"Failed to serialize fitted attributes of `{self.__class__.__name__}` to JSON. "
            #     "Falling back to `pickle`.",
            #     stacklevel=2,
            # )
            with (path / "attributes.pickle").open("wb+") as f:
                pickle.dump(attributes, f)

    @classmethod
    def load(cls, path: Path):
        """
        Loads the estimator and (if available) the fitted model.

        This method should only be expected to work to load an estimator that has previously been saved via :func:`save`.

        Parameters
        ----------
        path
            The directory from which to load the estimator.

        Returns
        -------
            The loaded estimator, either fitted or not.
        """
        path = Path(path)
        assert path.is_dir(), "Estimators can only be loaded from a directory."

        model = cls._load_parameters(path)
        try:
            model._load_attributes(path)
        except FileNotFoundError:
            warnings.warn(f"Failed to read fitted attributes of `{cls.__name__}` at path '{path}'", stacklevel=2)

        return model

    @classmethod
    def _load_parameters(cls, path: Path):
        """
        Initializes this estimator by loading its parameters.

        If subclasses overwrite :func:`save_parameters`, this method should also be overwritten.
        Typically, this method should not be called directly. It is called as part of :func:`load`.

        Parameters
        ----------
        path
            The directory from which the parameters should be loaded.
        """
        json_path = path / "params.json"
        pickle_path = path / "params.pickle"

        if json_path.exists():
            with json_path.open() as f:
                params = json.load(f)
        else:
            with pickle_path.open("rb") as f:
                params = pickle.load(f)

        with warnings.catch_warnings():
            # Models saved with older versions also stored K=1 as neighbor of K=2
            warnings.filterwarnings("ignore", message="Stability cannot be computed")
            return cls(**params)

    def _load_attributes(self, path: Path) -> None:
        """
        Loads the fitted attributes that are stored at the fitted path.

        If subclasses overwrite :func:`save_attributes`, this method should also be overwritten.
        Typically, this method should not be called directly. It is called as part of :func:`load`.

        Parameters
        ----------
        path
            The directory from which the parameters should be loaded.

        Raises
        ------
        FileNotFoundError
            If the no fitted attributes have been stored.
        """
        json_path = path / "attributes.json"
        pickle_path = path / "attributes.pickle"

        if json_path.exists():
            with json_path.open() as f:
                self.set_params(json.load(f))
        else:
            with pickle_path.open("rb") as f:
                self.set_params(pickle.load(f))

        # Legacy parameters stored every fitted K, including the border neighbors.
        # The constructor may already have discarded K=1. Detect this layout even
        # for a single run, which has no stability values.
        fitted_counts = sorted(self.labels)
        if self.n_clusters == [k for k in fitted_counts if k >= 2]:
            self.n_clusters = fitted_counts[1:-1]

        self.best_models = {}
        for model_dir in os.listdir(path / "best_models"):
            model = self.model_class()
            model = model.load(path / "best_models" / model_dir)

            self.best_models[model.n_clusters] = model

    def get_params(self) -> dict[str, Any]:
        """
        Returns the estimator's parameters as passed to the initializer.

        Args
        ----------
        deep
            Ignored. For Scikit-learn compatibility.

        Returns
        -------
            The mapping from init parameters to values.
        """
        signature = inspect.signature(self.__class__.__init__)
        parameters = [p.name for p in signature.parameters.values() if p.name != "self"]
        return {p: getattr(self, p) for p in parameters}

    def set_params(self, values: dict[str, Any]):
        """
        Sets the provided values. The estimator is returned as well, but the estimator on which this function is called is also modified.

        Parameters
        ----------
        values
            The values to set.

        Returns
        -------
            The estimator where the values have been set.
        """
        for key, value in values.items():
            setattr(self, key, value)
        return self

from __future__ import annotations

import logging
import random
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sps
import torch
from torchgmm.base.data import PreparedData, TensorLike
from torchgmm.bayes import GaussianMixture as TorchGaussianMixture
from torchgmm.bayes.gmm.model import GaussianMixtureModel

from cellcharter._utils import AnyRandom

logger = logging.getLogger(__name__)


class GaussianMixture(TorchGaussianMixture):
    """
    Adapted version of GaussianMixture clustering model from the `torchgmm <https://github.com/CSOgroup/torchgmm/>`_ library.

    Parameters
    ----------
    n_clusters
        The number of components in the GMM. The dimensionality of each component is automatically inferred from the data.
    covariance_type
        The type of covariance to assume for all Gaussian components.
    init_strategy
        The strategy for initializing component means and covariances.
    init_means
        An optional initial guess for the means of the components. If provided,
        must be a tensor of shape ``[num_components, num_features]``. If this is given,
        the ``init_strategy`` is ignored and the means are handled as if K-means
        initialization has been run.
    convergence_tolerance
        The change in the per-datapoint negative log-likelihood which
        implies that training has converged.
    covariance_regularization
        A small value which is added to the diagonal of the
        covariance matrix to ensure that it is positive semi-definite.
    batch_size
        The batch size to use when fitting the model. If not provided, the full
        data will be used as a single batch when it fits on the target device. Set this
        if the full data does not fit into memory.
    max_epochs
        Maximum number of EM iterations (default: ``100``).
    accelerator
        Target device selector: ``"auto"``, ``"cpu"``, ``"gpu"`` / ``"cuda"``,
        ``"cuda:<index>"``, ``"mps"``, or a :class:`torch.device`.
    devices
        Device selection: ``"auto"``, ``1``, a positive integer count for local DDP,
        ``-1`` / ``"all"`` for all visible CUDA devices, or a list of CUDA device indices.
    precision
        Floating-point precision: ``32`` / ``"32"`` / ``"32-true"`` / ``torch.float32`` or
        ``64`` / ``"64"`` / ``"64-true"`` / ``torch.float64``.
    strategy
        Distributed launch strategy when ``devices > 1``: ``"auto"``, ``"ddp"``,
        ``"ddp_spawn"``, or ``"ddp_fork"``.
    enable_progress_bar
        Whether to show a ``tqdm`` progress bar during fitting.
    trainer_params
        Optional legacy dictionary of execution parameters (``accelerator``, ``devices``,
        ``max_epochs``, ``precision``, ``strategy``, ``enable_progress_bar``). Direct
        keyword arguments take precedence over entries in ``trainer_params``.
    random_state
        Initialization seed. Since ``torchgmm`` relies on the global Python, NumPy and PyTorch random number
        generators, they are seeded during ``fit`` and restored afterwards. Seeded fits are therefore not
        reproducible if other threads use these generators concurrently.

    """

    #: The fitted PyTorch module with all estimated parameters.
    model_: GaussianMixtureModel
    #: A boolean indicating whether the model converged during training.
    converged_: bool
    #: The number of iterations the model was fitted for, excluding initialization.
    num_iter_: int
    #: The average per-datapoint negative log-likelihood at the last training step.
    nll_: float

    def __init__(
        self,
        n_clusters: int = 1,
        *,
        covariance_type: str = "full",
        init_strategy: str = "kmeans",
        init_means: torch.Tensor | None = None,
        convergence_tolerance: float = 0.001,
        covariance_regularization: float = 1e-06,
        batch_size: int | None = None,
        max_epochs: int | None = None,
        accelerator: str | torch.device | None = None,
        devices: int | list[int] | str | None = None,
        precision: int | str | torch.dtype | None = None,
        strategy: str | None = None,
        enable_progress_bar: bool | None = None,
        trainer_params: dict[str, Any] | None = None,
        random_state: AnyRandom = 0,
    ):
        super().__init__(
            num_components=n_clusters,
            covariance_type=covariance_type,
            init_strategy=init_strategy,
            init_means=init_means,
            convergence_tolerance=convergence_tolerance,
            covariance_regularization=covariance_regularization,
            batch_size=batch_size,
            max_epochs=max_epochs,
            accelerator=accelerator,
            devices=devices,
            precision=precision,
            strategy=strategy,
            enable_progress_bar=enable_progress_bar,
            trainer_params=trainer_params,
        )
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, data: TensorLike | PreparedData) -> GaussianMixture:
        """
        Fits the Gaussian mixture on the provided data, estimating component priors, means and covariances. Parameters are estimated using the EM algorithm.

        Parameters
        ----------
        data
            The tabular data to fit on. The dimensionality of the Gaussian mixture is automatically inferred from this data.

        Returns
        -------
            The fitted Gaussian mixture.
        """
        if sps.issparse(data):
            raise ValueError(
                "Sparse data is not supported. You may have forgotten to reduce the dimensionality of the data. Otherwise, please convert the data to a dense format."
            )
        if self.random_state is None:
            return self._fit(data)
        return self._seeded_fit(data)

    def _run_seeded(self, fn):
        seed = self.random_state
        if isinstance(seed, np.random.RandomState):
            seed = int(seed.randint(np.iinfo(np.int32).max))

        # torchgmm does not accept a seed, so we seed only the CPU generator and the selected accelerator devices,
        # restoring their state afterwards to avoid side effects on other devices.
        runtime = self.runtime_config(default_max_epochs=100)
        fork_devices = []
        if runtime.device_type == "cuda":
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                dev = runtime.device_for_external_rank()
                fork_devices = [dev.index] if dev.index is not None else []
            else:
                fork_devices = [d for d in runtime.device_ids if d is not None]
        use_mps = runtime.device_type == "mps"

        python_state, numpy_state = random.getstate(), np.random.get_state()
        # fork_rng only covers CUDA on older Torch versions, and their MPS RNG functions take no device argument.
        mps_state = torch.mps.get_rng_state() if use_mps else None
        try:
            with torch.random.fork_rng(devices=fork_devices):
                random.seed(seed)
                np.random.seed(seed % 2**32)
                torch.default_generator.manual_seed(seed)
                for device_id in fork_devices:
                    with torch.cuda.device(device_id):
                        torch.cuda.manual_seed(seed)
                if use_mps:
                    torch.mps.manual_seed(seed)
                return fn()
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            if mps_state is not None:
                torch.mps.set_rng_state(mps_state)

    def _seeded_fit(self, data: TensorLike | PreparedData) -> GaussianMixture:
        return self._run_seeded(lambda: self._fit(data))

    def _fit_with_retry(self, fn):
        try:
            return fn()
        except torch._C._LinAlgError as e:
            if self.covariance_regularization >= 1:
                raise ValueError(
                    "Cholesky decomposition failed even with covariance regularization = 1. The matrix may be singular."
                ) from e
            else:
                # Zero times 10 stays zero and would retry forever.
                self.covariance_regularization = self.covariance_regularization * 10 or 1e-6
                logger.warning(
                    f"Cholesky decomposition failed. Retrying with covariance regularization {self.covariance_regularization}."
                )
                return self._fit_with_retry(fn)

    def _fit(self, data: TensorLike | PreparedData) -> GaussianMixture:
        super_fit = super().fit
        return self._fit_with_retry(lambda: super_fit(data))

    def fit_predict(self, data: TensorLike | PreparedData) -> np.ndarray:
        """
        Fit the Gaussian mixture on the provided data and return the predicted component indices.

        Reuses the final post-M-step likelihood pass inside ``torchgmm`` instead of running a separate
        prediction pass over the dataset.

        Parameters
        ----------
        data
            The tabular data to fit on.

        Returns
        -------
            A NumPy array of shape ``[num_datapoints]`` with the indices of the most likely components.
        """
        if sps.issparse(data):
            raise ValueError(
                "Sparse data is not supported. You may have forgotten to reduce the dimensionality of the data. Otherwise, please convert the data to a dense format."
            )
        if (
            type(self).fit is not GaussianMixture.fit
            or type(self).predict is not GaussianMixture.predict
            or type(self).predict_proba is not TorchGaussianMixture.predict_proba
        ):
            return self.fit(data).predict(data)

        def _run() -> np.ndarray:
            labels = self._fit_with_retry(lambda: self._fit_with_runtime(data, return_labels=True))
            return self.predict(data) if labels is None else labels.cpu().numpy()

        if self.random_state is None:
            return _run()
        return self._run_seeded(_run)

    def predict(self, data: TensorLike | PreparedData) -> np.ndarray:
        """
        Computes the most likely components for each of the provided datapoints.

        Parameters
        ----------
        data
            The datapoints for which to obtain the most likely components.

        Returns
        -------
            A NumPy array of shape ``[num_datapoints]`` with the indices of the most likely components.
        Note
        ----------
            Use :func:`predict_proba` to obtain probabilities for each component instead of the
            most likely component only.
        """
        return super().predict(data).cpu().numpy()


class Cluster(GaussianMixture):
    """
    Cluster cells or spots based on the neighborhood aggregated features from CellCharter.

    Parameters
    ----------
    n_clusters
        The number of components in the GMM. The dimensionality of each component is automatically inferred from the data.
    covariance_type
        The type of covariance to assume for all Gaussian components.
    init_strategy
        The strategy for initializing component means and covariances.
    init_means
        An optional initial guess for the means of the components. If provided,
        must be a tensor of shape ``[num_components, num_features]``. If this is given,
        the ``init_strategy`` is ignored and the means are handled as if K-means
        initialization has been run.
    convergence_tolerance
        The change in the per-datapoint negative log-likelihood which
        implies that training has converged.
    covariance_regularization
        A small value which is added to the diagonal of the
        covariance matrix to ensure that it is positive semi-definite.
    batch_size
        The batch size to use when fitting the model. If not provided, the full
        data will be used as a single batch when it fits on the target device. Set this
        if the full data does not fit into memory.
    max_epochs
        Maximum number of EM iterations (default: ``100``).
    accelerator
        Target device selector: ``"auto"``, ``"cpu"``, ``"gpu"`` / ``"cuda"``,
        ``"cuda:<index>"``, ``"mps"``, or a :class:`torch.device`.
    devices
        Device selection: ``"auto"``, ``1``, a positive integer count for local DDP,
        ``-1`` / ``"all"`` for all visible CUDA devices, or a list of CUDA device indices.
    precision
        Floating-point precision: ``32`` / ``"32"`` / ``"32-true"`` / ``torch.float32`` or
        ``64`` / ``"64"`` / ``"64-true"`` / ``torch.float64``.
    strategy
        Distributed launch strategy when ``devices > 1``: ``"auto"``, ``"ddp"``,
        ``"ddp_spawn"``, or ``"ddp_fork"``.
    enable_progress_bar
        Whether to show a ``tqdm`` progress bar during fitting.
    trainer_params
        Optional legacy dictionary of execution parameters (``accelerator``, ``devices``,
        ``max_epochs``, ``precision``, ``strategy``, ``enable_progress_bar``). Direct
        keyword arguments take precedence over entries in ``trainer_params``.
    random_state
        Initialization seed.

    Examples
    --------
    >>> adata = anndata.read_h5ad(path_to_anndata)
    >>> sq.gr.spatial_neighbors(adata, coord_type="generic", delaunay=True)
    >>> cc.gr.remove_long_links(adata)
    >>> cc.gr.aggregate_neighbors(adata, n_layers=3)
    >>> model = cc.tl.Cluster(n_clusters=11)
    >>> model.fit(adata, use_rep="X_cellcharter")
    """

    def __init__(
        self,
        n_clusters: int = 1,
        *,
        covariance_type: str = "full",
        init_strategy: str = "kmeans",
        init_means: torch.Tensor | None = None,
        convergence_tolerance: float = 0.001,
        covariance_regularization: float = 1e-06,
        batch_size: int | None = None,
        max_epochs: int | None = None,
        accelerator: str | torch.device | None = None,
        devices: int | list[int] | str | None = None,
        precision: int | str | torch.dtype | None = None,
        strategy: str | None = None,
        enable_progress_bar: bool | None = None,
        trainer_params: dict[str, Any] | None = None,
        random_state: AnyRandom = 0,
    ):
        super().__init__(
            n_clusters=n_clusters,
            covariance_type=covariance_type,
            init_strategy=init_strategy,
            init_means=init_means,
            convergence_tolerance=convergence_tolerance,
            covariance_regularization=covariance_regularization,
            batch_size=batch_size,
            max_epochs=max_epochs,
            accelerator=accelerator,
            devices=devices,
            precision=precision,
            strategy=strategy,
            enable_progress_bar=enable_progress_bar,
            trainer_params=trainer_params,
            random_state=random_state,
        )

    def fit(self, adata: ad.AnnData, use_rep: str = "X_cellcharter"):
        """
        Fit data into ``n_clusters`` clusters.

        Parameters
        ----------
        adata
            Annotated data object.
        use_rep
            Key in :attr:`anndata.AnnData.obsm` to use as data to fit the clustering model.
        """
        X = adata.X if use_rep is None else adata.obsm[use_rep]

        super().fit(X)

        adata.uns["_cellcharter"] = {k: v for k, v in self.get_params().items() if k != "init_means"}

    def predict(self, adata: ad.AnnData, use_rep: str = "X_cellcharter") -> pd.Categorical:
        """
        Predict the labels for the data in ``use_rep`` using the fitted model.

        Parameters
        ----------
        adata
            Annotated data object.
        use_rep
            Key in :attr:`anndata.AnnData.obsm` used as data to fit the clustering model. If ``None``, uses :attr:`anndata.AnnData.X`.
        k
            Number of clusters to predict using the fitted model. If ``None``, the number of clusters with the highest stability will be selected. If ``max_runs > 1``, the model with the largest marginal likelihood will be used among the ones fitted on ``k``.
        """
        X = adata.X if use_rep is None else adata.obsm[use_rep]
        return pd.Categorical(super().predict(X).astype(str), categories=np.arange(self.n_clusters).astype(str))

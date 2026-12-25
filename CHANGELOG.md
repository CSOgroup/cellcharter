# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/en/1.0.0/
[semantic versioning]: https://semver.org/spec/v2.0.0.html

## [Unreleased]

### Fixed

- `cc.gr.aggregate_neighbors` with a list of layers that skips one, such as `n_layers=[0, 1, 3]`, now aggregates the requested layer. The 3-hop block previously contained the 2-hop neighbors.

## [0.4.0] - 2026-12-14

### Changed

- Require TorchGMM 0.2, which replaces PyTorch Lightning with a pure-PyTorch engine. PyTorch Lightning is no longer a dependency ([#140](https://github.com/CSOgroup/cellcharter/pull/140), [#141](https://github.com/CSOgroup/cellcharter/pull/141)).
- `cc.tl.GaussianMixture` and `cc.tl.Cluster` accept the runtime options `accelerator`, `devices`, `max_epochs`, `precision`, `strategy` and `enable_progress_bar` directly. `trainer_params` is still supported; direct keyword arguments take precedence.
- `cc.tl.ClusterAutoK` prepares the data once on the target device and reuses it across all fits and runs, without copying the input on CPU ([#140](https://github.com/CSOgroup/cellcharter/pull/140), [#141](https://github.com/CSOgroup/cellcharter/pull/141)).

### Fixed

- Fitting with `random_state` no longer changes the random number generator state of CPU or GPU devices not used for the fit ([#142](https://github.com/CSOgroup/cellcharter/pull/142)).

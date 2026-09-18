# Changelog

This project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.2.0] - 2026-09-18

### Added

- `Tensor3D` values stored in channel-height-width (CHW) order.
- `FilterBank` values stored in output-input-height-width (OIHW) order.
- CPU and CUDA convolution overloads supporting multiple input and output
  channels.
- Hand-calculated channel-mixing, spatial-kernel, and invalid-channel tests.
- A multi-channel example.

### Changed

- Updated the CMake package version to `0.2.0`.

## [0.1.0] - 2026-09-15

### Added

- A public, namespaced C++ API for single-channel `Image2D` values.
- A readable CPU reference implementation of 2D cross-correlation.
- A naive CUDA implementation using one thread per output pixel.
- CUDA runtime detection and descriptive CUDA error handling.
- Hand-calculated CPU and CUDA correctness tests.
- Optional CUDA builds and exported CMake targets.
- A minimal CPU usage example.

[Unreleased]: https://github.com/liamtannerr/convolutional-engine/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/liamtannerr/convolutional-engine/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/liamtannerr/convolutional-engine/releases/tag/v0.1.0

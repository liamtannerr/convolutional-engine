# CUDA Convolution Engine

A small C++17 convolution library built to make the transition from a readable
CPU implementation to CUDA explicit. Version `0.1.0` provides single-channel
2D cross-correlation on the CPU and with a naive CUDA kernel.

The project favors a small, understandable implementation over premature
abstraction. New tensor shapes and convolution operations will be introduced in
versioned increments.

## Current API

```cpp
#include <convolutional_engine/convolution.h>

using convolutional_engine::Image2D;

const Image2D input{
    3,
    3,
    {1, 2, 3,
     4, 5, 6,
     7, 8, 9}
};

const Image2D kernel{
    3,
    3,
    {0, 0, 0,
     0, 1, 0,
     0, 0, 0}
};

const auto cpuOutput = convolutional_engine::conv2dCpu(input, kernel);

if (convolutional_engine::isCudaAvailable()) {
    const auto cudaOutput = convolutional_engine::conv2dCuda(input, kernel);
}
```

PyTorch `conv2d` and OpenCV `filter2D` use the same cross-correlation
convention: the kernel is applied without being flipped.

## Version 0.1.0 limitations

- Single-channel input and output
- Row-major, 32-bit floating-point values
- Positive, odd kernel width and height
- Stride 1 and dilation 1
- Zero padding with output dimensions equal to the input dimensions
- One image per call; no batch dimension
- GPU memory is allocated and copied on every CUDA call
- No tiled CUDA implementation or performance guarantees yet

These constraints are part of the documented `0.1.0` interface rather than
hidden assumptions.

## Build

Requirements:

- CMake 3.18 or newer
- A C++17 compiler
- An NVIDIA CUDA toolkit and CUDA-capable GPU for the CUDA target

Configure, build, and test:

```sh
cmake -S . -B build
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

CMake builds `ConvolutionalEngine::cpu` on every platform. It adds
`ConvolutionalEngine::cuda` when it finds a CUDA compiler. To request a
CPU-only build explicitly:

```sh
cmake -S . -B build -DCONVOLUTION_ENABLE_CUDA=OFF
```

Run the example with:

```sh
./build/convolution_example
```

## Use from another CMake project

When this repository is present inside another source tree:

```cmake
add_subdirectory(path/to/convolutional-engine)
target_link_libraries(my_program PRIVATE ConvolutionalEngine::cpu)
```

After the `v0.1.0` Git tag is published, CMake can fetch that exact release:

```cmake
include(FetchContent)

FetchContent_Declare(
    convolutional_engine
    GIT_REPOSITORY https://github.com/liamtannerr/convolutional-engine.git
    GIT_TAG v0.1.0
)

FetchContent_MakeAvailable(convolutional_engine)
target_link_libraries(my_program PRIVATE ConvolutionalEngine::cpu)
```

The project also provides standard CMake installation metadata:

```sh
cmake --install build --prefix /path/to/install
```

An installed consumer can use:

```cmake
find_package(ConvolutionalEngine 0.1 CONFIG REQUIRED)
target_link_libraries(my_program PRIVATE ConvolutionalEngine::cpu)
```

Use `ConvolutionalEngine::cuda` instead when the installed package was built
with CUDA.

## Project layout

```text
include/convolutional_engine/convolution.h  Public API
src/cpu_convolution.cpp                     CPU reference implementation
src/convolution.cu                          CUDA kernel and host wrapper
tests/test_convolution.cpp                  Correctness tests
examples/basic.cpp                          Minimal usage example
cmake/                                      Installed-package configuration
legacy/                                     Original image-based prototype
```

Only files under `include/convolutional_engine/` are public API. Functions in
the anonymous namespaces inside `src/` are private implementation details.

## Understanding the CUDA host wrapper

`conv2dCuda` is ordinary C++ code running on the CPU. It:

1. Allocates GPU memory.
2. Copies the input and kernel to the GPU.
3. Launches one CUDA thread per output pixel.
4. Checks for errors and waits for completion.
5. Copies the result back to the CPU.
6. Frees the GPU memory.

Keeping these steps together is intentionally less optimized but easier to
study. Reusable buffers will only be introduced after the simple behavior is
well tested and benchmarked.

## Planned releases

- `0.2.0`: multiple input and output channels
- `0.3.0`: PyTorch comparison tests and stride support
- `0.4.0`: dilation support
- Later `0.x` releases: tiled, depthwise, pointwise, and transposed convolution

See [CHANGELOG.md](CHANGELOG.md) for released changes.

## License

This project is available under the [MIT License](LICENSE).

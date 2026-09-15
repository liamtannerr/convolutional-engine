# CUDA Convolution Engine

A small convolution library built to learn how a CPU implementation maps to
CUDA. The current milestone intentionally supports only single-channel,
32-bit floating-point images, odd-sized kernels, stride 1, and zero padding.

The operation is cross-correlation, which is the convention used by PyTorch
`conv2d` and OpenCV `filter2D`: the kernel is not flipped.

## Current structure

- `include/convolution.h` defines the small public API and the `Image2D` type.
- `src/cpu_convolution.cpp` is the readable CPU reference implementation.
- `src/convolution.cu` contains the naive CUDA kernel and its host wrapper.
- `tests/test_convolution.cpp` contains hand-calculated correctness tests.
- `legacy/` contains the original image engine and demo. It is preserved for
  reference but is not part of the new build.
- `third_party/` contains the image-loading headers used only by the legacy demo.

## How a CUDA call works

`conv2dCuda` is ordinary C++ code running on the CPU. It performs six steps:

1. Allocate GPU memory.
2. Copy the input and kernel to the GPU.
3. Launch `conv2dKernel`, with one CUDA thread per output pixel.
4. Check for errors and wait for the kernel to finish.
5. Copy the result back to the CPU.
6. Free the GPU memory.

This surrounding CPU function is commonly called a host wrapper. Allocation
and copying happen on every call for now because that is easier to understand.
Reusable GPU buffers can be introduced later as an optimization.

## Build and test

```sh
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

CUDA is built automatically when CMake finds a CUDA compiler. Without CUDA,
the CPU implementation and tests still build, and the test executable reports
that its CUDA comparisons were skipped.

## Planned progression

1. Validate this naive CUDA implementation on an NVIDIA machine.
2. Add multiple input and output channels.
3. Compare results with PyTorch through a small Python interface.
4. Add stride and dilation one at a time.
5. Reintroduce shared-memory tiling as a measured optimization.
6. Add depthwise, pointwise, and transposed convolution.

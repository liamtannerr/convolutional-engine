#include "convolutional_engine/convolution.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using convolutional_engine::Image2D;
using convolutional_engine::conv2dCpu;

#ifdef CONVOLUTION_HAS_CUDA
using convolutional_engine::conv2dCuda;
using convolutional_engine::isCudaAvailable;
#endif

void expectValuesNear(
    const std::vector<float>& actual,
    const std::vector<float>& expected,
    const std::string& testName) {
    if (actual.size() != expected.size()) {
        throw std::runtime_error(testName + ": result size is incorrect");
    }

    constexpr float tolerance = 1e-5f;
    for (std::size_t index = 0; index < actual.size(); ++index) {
        if (std::fabs(actual[index] - expected[index]) > tolerance) {
            throw std::runtime_error(
                testName + ": value " + std::to_string(index) +
                " was " + std::to_string(actual[index]) +
                ", expected " + std::to_string(expected[index]));
        }
    }
}

void testIdentityKernel() {
    const Image2D input{3, 3, {1, 2, 3, 4, 5, 6, 7, 8, 9}};
    const Image2D identity{3, 3, {0, 0, 0, 0, 1, 0, 0, 0, 0}};

    expectValuesNear(conv2dCpu(input, identity).values,
                     input.values,
                     "CPU identity kernel");

#ifdef CONVOLUTION_HAS_CUDA
    if (isCudaAvailable()) {
        expectValuesNear(conv2dCuda(input, identity).values,
                         input.values,
                         "CUDA identity kernel");
    }
#endif
}

void testZeroPadding() {
    const Image2D input{3, 3, {1, 2, 3, 4, 5, 6, 7, 8, 9}};
    const Image2D allOnes{3, 3, {1, 1, 1, 1, 1, 1, 1, 1, 1}};
    const std::vector<float> expected{12, 21, 16, 27, 45, 33, 24, 39, 28};

    const Image2D cpuOutput = conv2dCpu(input, allOnes);
    expectValuesNear(cpuOutput.values, expected, "CPU zero padding");

#ifdef CONVOLUTION_HAS_CUDA
    if (isCudaAvailable()) {
        const Image2D cudaOutput = conv2dCuda(input, allOnes);
        expectValuesNear(cudaOutput.values, expected, "CUDA zero padding");
        expectValuesNear(cudaOutput.values, cpuOutput.values, "CPU/CUDA agreement");
    }
#endif
}

void testKernelIsNotFlipped() {
    const Image2D input{3, 3, {1, 2, 3, 4, 5, 6, 7, 8, 9}};
    const Image2D rightNeighbor{3, 3, {0, 0, 0, 0, 0, 1, 0, 0, 0}};
    const std::vector<float> expected{2, 3, 0, 5, 6, 0, 8, 9, 0};

    expectValuesNear(conv2dCpu(input, rightNeighbor).values,
                     expected,
                     "CPU cross-correlation convention");

#ifdef CONVOLUTION_HAS_CUDA
    if (isCudaAvailable()) {
        expectValuesNear(conv2dCuda(input, rightNeighbor).values,
                         expected,
                         "CUDA cross-correlation convention");
    }
#endif
}

}  // namespace

int main() {
    try {
        testIdentityKernel();
        testZeroPadding();
        testKernelIsNotFlipped();
        std::cout << "CPU convolution tests passed.\n";

#ifdef CONVOLUTION_HAS_CUDA
        if (isCudaAvailable()) {
            std::cout << "CUDA convolution tests passed.\n";
        } else {
            std::cout << "CUDA tests skipped: no CUDA device is available.\n";
        }
#else
        std::cout << "CUDA tests skipped: the project was built without CUDA.\n";
#endif
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Test failure: " << error.what() << '\n';
        return 1;
    }
}

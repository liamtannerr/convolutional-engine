#include "convolutional_engine/convolution.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using convolutional_engine::Image2D;
using convolutional_engine::FilterBank;
using convolutional_engine::Tensor3D;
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

void testMultipleInputAndOutputChannels() {
    // CHW input: two 2x2 channels.
    const Tensor3D input{
        2,
        2,
        2,
        {1, 2,
         3, 4,

         10, 20,
         30, 40}
    };

    // Two 1x1 output filters in OIHW order:
    // output 0 = 2 * input 0 + 0.5 * input 1
    // output 1 = -1 * input 0 + 1 * input 1
    const FilterBank filters{2, 2, 1, 1, {2.0f, 0.5f, -1.0f, 1.0f}};
    const std::vector<float> expected{
        7, 14,
        21, 28,

        9, 18,
        27, 36
    };

    const Tensor3D cpuOutput = conv2dCpu(input, filters);
    if (cpuOutput.channels != 2 ||
        cpuOutput.height != 2 ||
        cpuOutput.width != 2) {
        throw std::runtime_error("CPU multi-channel output shape is incorrect");
    }
    expectValuesNear(cpuOutput.values, expected, "CPU multi-channel mixing");

#ifdef CONVOLUTION_HAS_CUDA
    if (isCudaAvailable()) {
        const Tensor3D cudaOutput = conv2dCuda(input, filters);
        expectValuesNear(cudaOutput.values,
                         expected,
                         "CUDA multi-channel mixing");
        expectValuesNear(cudaOutput.values,
                         cpuOutput.values,
                         "multi-channel CPU/CUDA agreement");
    }
#endif
}

void testMultiChannelSpatialKernel() {
    const Tensor3D input{
        2,
        2,
        2,
        {1, 2,
         3, 4,

         10, 20,
         30, 40}
    };
    const FilterBank filters{
        1,
        2,
        3,
        3,
        {1, 1, 1,
         1, 1, 1,
         1, 1, 1,

         1, 1, 1,
         1, 1, 1,
         1, 1, 1}
    };
    const std::vector<float> expected{110, 110, 110, 110};

    const Tensor3D cpuOutput = conv2dCpu(input, filters);
    expectValuesNear(cpuOutput.values,
                     expected,
                     "CPU multi-channel spatial kernel");

#ifdef CONVOLUTION_HAS_CUDA
    if (isCudaAvailable()) {
        const Tensor3D cudaOutput = conv2dCuda(input, filters);
        expectValuesNear(cudaOutput.values,
                         expected,
                         "CUDA multi-channel spatial kernel");
    }
#endif
}

void testMismatchedChannelsAreRejected() {
    const Tensor3D input{2, 1, 1, {1, 2}};
    const FilterBank filters{1, 1, 1, 1, {1}};

    try {
        static_cast<void>(conv2dCpu(input, filters));
    } catch (const std::invalid_argument&) {
        return;
    }

    throw std::runtime_error("mismatched input channels were not rejected");
}

}  // namespace

int main() {
    try {
        testIdentityKernel();
        testZeroPadding();
        testKernelIsNotFlipped();
        testMultipleInputAndOutputChannels();
        testMultiChannelSpatialKernel();
        testMismatchedChannelsAreRejected();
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

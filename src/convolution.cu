#include "convolutional_engine/convolution.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace convolutional_engine {

namespace {

void checkCuda(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(result));
    }
}

void validate(const Image2D& input, const Image2D& kernel) {
    if (input.width <= 0 || input.height <= 0) {
        throw std::invalid_argument("input dimensions must be positive");
    }
    if (input.values.size() !=
        static_cast<std::size_t>(input.width) * input.height) {
        throw std::invalid_argument("input data does not match its dimensions");
    }
    if (kernel.width <= 0 || kernel.height <= 0 ||
        kernel.width % 2 == 0 || kernel.height % 2 == 0) {
        throw std::invalid_argument("kernel dimensions must be positive and odd");
    }
    if (kernel.values.size() !=
        static_cast<std::size_t>(kernel.width) * kernel.height) {
        throw std::invalid_argument("kernel data does not match its dimensions");
    }
}

void validate(const Tensor3D& input, const FilterBank& filters) {
    if (input.channels <= 0 || input.height <= 0 || input.width <= 0) {
        throw std::invalid_argument("input dimensions must be positive");
    }
    const std::size_t inputSize = static_cast<std::size_t>(input.channels) *
                                  input.height * input.width;
    if (input.values.size() != inputSize) {
        throw std::invalid_argument("input data does not match its dimensions");
    }
    if (filters.outputChannels <= 0 || filters.inputChannels <= 0 ||
        filters.height <= 0 || filters.width <= 0 ||
        filters.height % 2 == 0 || filters.width % 2 == 0) {
        throw std::invalid_argument(
            "filter dimensions must be positive and spatial dimensions odd");
    }
    if (filters.inputChannels != input.channels) {
        throw std::invalid_argument(
            "filter input channels must match tensor channels");
    }
    const std::size_t filterSize =
        static_cast<std::size_t>(filters.outputChannels) *
        filters.inputChannels * filters.height * filters.width;
    if (filters.values.size() != filterSize) {
        throw std::invalid_argument("filter data does not match its dimensions");
    }
}

// Device code: every CUDA thread calculates one output pixel.
__global__ void conv2dKernel(
    const float* input,
    const float* kernel,
    float* output,
    int inputWidth,
    int inputHeight,
    int kernelWidth,
    int kernelHeight) {
    const int outputX = blockIdx.x * blockDim.x + threadIdx.x;
    const int outputY = blockIdx.y * blockDim.y + threadIdx.y;

    if (outputX >= inputWidth || outputY >= inputHeight) {
        return;
    }

    const int radiusX = kernelWidth / 2;
    const int radiusY = kernelHeight / 2;
    float sum = 0.0f;

    for (int kernelY = 0; kernelY < kernelHeight; ++kernelY) {
        for (int kernelX = 0; kernelX < kernelWidth; ++kernelX) {
            const int inputX = outputX + kernelX - radiusX;
            const int inputY = outputY + kernelY - radiusY;

            if (inputX >= 0 && inputX < inputWidth &&
                inputY >= 0 && inputY < inputHeight) {
                sum += input[inputY * inputWidth + inputX] *
                       kernel[kernelY * kernelWidth + kernelX];
            }
        }
    }

    output[outputY * inputWidth + outputX] = sum;
}

// Device code: each thread calculates one spatial position in one output
// channel. blockIdx.z chooses the output channel.
__global__ void conv2dMultiChannelKernel(
    const float* input,
    const float* filters,
    float* output,
    int inputChannels,
    int outputChannels,
    int inputWidth,
    int inputHeight,
    int kernelWidth,
    int kernelHeight) {
    const int outputX = blockIdx.x * blockDim.x + threadIdx.x;
    const int outputY = blockIdx.y * blockDim.y + threadIdx.y;
    const int outputChannel = blockIdx.z;

    if (outputX >= inputWidth || outputY >= inputHeight ||
        outputChannel >= outputChannels) {
        return;
    }

    const int radiusX = kernelWidth / 2;
    const int radiusY = kernelHeight / 2;
    float sum = 0.0f;

    for (int inputChannel = 0;
         inputChannel < inputChannels;
         ++inputChannel) {
        for (int kernelY = 0; kernelY < kernelHeight; ++kernelY) {
            for (int kernelX = 0; kernelX < kernelWidth; ++kernelX) {
                const int inputX = outputX + kernelX - radiusX;
                const int inputY = outputY + kernelY - radiusY;

                if (inputX >= 0 && inputX < inputWidth &&
                    inputY >= 0 && inputY < inputHeight) {
                    const int inputIndex =
                        (inputChannel * inputHeight + inputY) * inputWidth +
                        inputX;
                    const int filterIndex =
                        ((outputChannel * inputChannels + inputChannel) *
                         kernelHeight + kernelY) * kernelWidth + kernelX;
                    sum += input[inputIndex] * filters[filterIndex];
                }
            }
        }
    }

    const int outputIndex =
        (outputChannel * inputHeight + outputY) * inputWidth + outputX;
    output[outputIndex] = sum;
}

}  // namespace

bool isCudaAvailable() {
    int deviceCount = 0;
    return cudaGetDeviceCount(&deviceCount) == cudaSuccess && deviceCount > 0;
}

// Host code: this is the bridge between ordinary C++ memory and the CUDA kernel.
Image2D conv2dCuda(const Image2D& input, const Image2D& kernel) {
    validate(input, kernel);

    const std::size_t inputBytes = input.values.size() * sizeof(float);
    const std::size_t kernelBytes = kernel.values.size() * sizeof(float);

    Image2D output{
        input.width,
        input.height,
        std::vector<float>(input.values.size(), 0.0f)
    };

    float* deviceInput = nullptr;
    float* deviceKernel = nullptr;
    float* deviceOutput = nullptr;

    try {
        // 1. Reserve memory on the GPU.
        checkCuda(cudaMalloc(&deviceInput, inputBytes), "allocating input");
        checkCuda(cudaMalloc(&deviceKernel, kernelBytes), "allocating kernel");
        checkCuda(cudaMalloc(&deviceOutput, inputBytes), "allocating output");

        // 2. Copy the input and kernel from CPU memory to GPU memory.
        checkCuda(cudaMemcpy(deviceInput, input.values.data(), inputBytes,
                             cudaMemcpyHostToDevice),
                  "copying input to GPU");
        checkCuda(cudaMemcpy(deviceKernel, kernel.values.data(), kernelBytes,
                             cudaMemcpyHostToDevice),
                  "copying kernel to GPU");

        // 3. Launch enough 16x16 thread blocks to cover the whole output.
        const dim3 block(16, 16);
        const dim3 grid(
            (input.width + block.x - 1) / block.x,
            (input.height + block.y - 1) / block.y);

        conv2dKernel<<<grid, block>>>(
            deviceInput,
            deviceKernel,
            deviceOutput,
            input.width,
            input.height,
            kernel.width,
            kernel.height);

        // 4. Check launch errors, then wait for the GPU to finish.
        checkCuda(cudaGetLastError(), "launching convolution kernel");
        checkCuda(cudaDeviceSynchronize(), "running convolution kernel");

        // 5. Copy the completed output from GPU memory back to CPU memory.
        checkCuda(cudaMemcpy(output.values.data(), deviceOutput, inputBytes,
                             cudaMemcpyDeviceToHost),
                  "copying output from GPU");
    } catch (...) {
        // Free anything allocated before an error, then preserve that error.
        cudaFree(deviceInput);
        cudaFree(deviceKernel);
        cudaFree(deviceOutput);
        throw;
    }

    // 6. The result now lives on the CPU, so the GPU allocations can be released.
    cudaFree(deviceInput);
    cudaFree(deviceKernel);
    cudaFree(deviceOutput);

    return output;
}

Tensor3D conv2dCuda(const Tensor3D& input, const FilterBank& filters) {
    validate(input, filters);

    const std::size_t inputBytes = input.values.size() * sizeof(float);
    const std::size_t filterBytes = filters.values.size() * sizeof(float);

    Tensor3D output{
        filters.outputChannels,
        input.height,
        input.width,
        std::vector<float>(
            static_cast<std::size_t>(filters.outputChannels) *
            input.height * input.width,
            0.0f)
    };
    const std::size_t outputBytes = output.values.size() * sizeof(float);

    float* deviceInput = nullptr;
    float* deviceFilters = nullptr;
    float* deviceOutput = nullptr;

    try {
        checkCuda(cudaMalloc(&deviceInput, inputBytes), "allocating input");
        checkCuda(cudaMalloc(&deviceFilters, filterBytes), "allocating filters");
        checkCuda(cudaMalloc(&deviceOutput, outputBytes), "allocating output");

        checkCuda(cudaMemcpy(deviceInput, input.values.data(), inputBytes,
                             cudaMemcpyHostToDevice),
                  "copying input to GPU");
        checkCuda(cudaMemcpy(deviceFilters, filters.values.data(), filterBytes,
                             cudaMemcpyHostToDevice),
                  "copying filters to GPU");

        const dim3 block(16, 16);
        const dim3 grid(
            (input.width + block.x - 1) / block.x,
            (input.height + block.y - 1) / block.y,
            filters.outputChannels);

        conv2dMultiChannelKernel<<<grid, block>>>(
            deviceInput,
            deviceFilters,
            deviceOutput,
            input.channels,
            filters.outputChannels,
            input.width,
            input.height,
            filters.width,
            filters.height);

        checkCuda(cudaGetLastError(), "launching multi-channel kernel");
        checkCuda(cudaDeviceSynchronize(), "running multi-channel kernel");

        checkCuda(cudaMemcpy(output.values.data(), deviceOutput, outputBytes,
                             cudaMemcpyDeviceToHost),
                  "copying output from GPU");
    } catch (...) {
        cudaFree(deviceInput);
        cudaFree(deviceFilters);
        cudaFree(deviceOutput);
        throw;
    }

    cudaFree(deviceInput);
    cudaFree(deviceFilters);
    cudaFree(deviceOutput);

    return output;
}

}  // namespace convolutional_engine

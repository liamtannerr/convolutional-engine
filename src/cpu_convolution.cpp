#include "convolutional_engine/convolution.h"

#include <stdexcept>

namespace convolutional_engine {

namespace {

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

}  // namespace

Image2D conv2dCpu(const Image2D& input, const Image2D& kernel) {
    validate(input, kernel);

    Image2D output{
        input.width,
        input.height,
        std::vector<float>(input.values.size(), 0.0f)
    };

    const int radiusX = kernel.width / 2;
    const int radiusY = kernel.height / 2;

    for (int outputY = 0; outputY < output.height; ++outputY) {
        for (int outputX = 0; outputX < output.width; ++outputX) {
            float sum = 0.0f;

            for (int kernelY = 0; kernelY < kernel.height; ++kernelY) {
                for (int kernelX = 0; kernelX < kernel.width; ++kernelX) {
                    const int inputY = outputY + kernelY - radiusY;
                    const int inputX = outputX + kernelX - radiusX;

                    if (inputX >= 0 && inputX < input.width &&
                        inputY >= 0 && inputY < input.height) {
                        const float inputValue =
                            input.values[inputY * input.width + inputX];
                        const float kernelValue =
                            kernel.values[kernelY * kernel.width + kernelX];
                        sum += inputValue * kernelValue;
                    }
                }
            }

            output.values[outputY * output.width + outputX] = sum;
        }
    }

    return output;
}

Tensor3D conv2dCpu(const Tensor3D& input, const FilterBank& filters) {
    validate(input, filters);

    Tensor3D output{
        filters.outputChannels,
        input.height,
        input.width,
        std::vector<float>(
            static_cast<std::size_t>(filters.outputChannels) *
            input.height * input.width,
            0.0f)
    };

    const int radiusX = filters.width / 2;
    const int radiusY = filters.height / 2;

    for (int outputChannel = 0;
         outputChannel < output.channels;
         ++outputChannel) {
        for (int outputY = 0; outputY < output.height; ++outputY) {
            for (int outputX = 0; outputX < output.width; ++outputX) {
                float sum = 0.0f;

                for (int inputChannel = 0;
                     inputChannel < input.channels;
                     ++inputChannel) {
                    for (int kernelY = 0;
                         kernelY < filters.height;
                         ++kernelY) {
                        for (int kernelX = 0;
                             kernelX < filters.width;
                             ++kernelX) {
                            const int inputY = outputY + kernelY - radiusY;
                            const int inputX = outputX + kernelX - radiusX;

                            if (inputX >= 0 && inputX < input.width &&
                                inputY >= 0 && inputY < input.height) {
                                const int inputIndex =
                                    (inputChannel * input.height + inputY) *
                                    input.width + inputX;
                                const int filterIndex =
                                    ((outputChannel * filters.inputChannels +
                                      inputChannel) * filters.height +
                                     kernelY) * filters.width + kernelX;
                                sum += input.values[inputIndex] *
                                       filters.values[filterIndex];
                            }
                        }
                    }
                }

                const int outputIndex =
                    (outputChannel * output.height + outputY) *
                    output.width + outputX;
                output.values[outputIndex] = sum;
            }
        }
    }

    return output;
}

}  // namespace convolutional_engine

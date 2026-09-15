#ifndef CONVOLUTIONAL_ENGINE_CONVOLUTION_H
#define CONVOLUTIONAL_ENGINE_CONVOLUTION_H

#include <vector>

namespace convolutional_engine {

// A single-channel, row-major, 32-bit floating-point image.
// Pixel (row, column) is stored at values[row * width + column].
struct Image2D {
    int width;
    int height;
    std::vector<float> values;
};

// Return an output with the same width and height as the input.
// Values outside the input are treated as zero. Kernel dimensions must be odd.
//
// Like PyTorch conv2d and OpenCV filter2D, these functions perform
// cross-correlation: the kernel is not flipped before it is applied.
Image2D conv2dCpu(const Image2D& input, const Image2D& kernel);
Image2D conv2dCuda(const Image2D& input, const Image2D& kernel);

// Return true when the CUDA runtime can access at least one CUDA device.
bool isCudaAvailable();

}  // namespace convolutional_engine

#endif

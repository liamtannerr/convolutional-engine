#ifndef CONVOLUTION_H
#define CONVOLUTION_H

#include <vector>

// A deliberately small, single-channel, row-major image type.
// Pixel (row, column) is stored at values[row * width + column].
struct Image2D {
    int width;
    int height;
    std::vector<float> values;
};

// These functions return an output with the same width and height as the input.
// Values outside the input are treated as zero. The kernel dimensions must be odd.
//
// Like PyTorch conv2d and OpenCV filter2D, these functions perform
// cross-correlation: the kernel is not flipped before it is applied.
Image2D conv2dCpu(const Image2D& input, const Image2D& kernel);
Image2D conv2dCuda(const Image2D& input, const Image2D& kernel);

// Lets tests and examples skip GPU work on machines without a CUDA device.
bool isCudaAvailable();

#endif

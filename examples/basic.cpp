#include "convolutional_engine/convolution.h"

#include <iostream>

int main() {
    const convolutional_engine::Image2D input{
        3,
        3,
        {1, 2, 3,
         4, 5, 6,
         7, 8, 9}
    };

    const convolutional_engine::Image2D edgeKernel{
        3,
        3,
        {-1, -1, -1,
         -1,  8, -1,
         -1, -1, -1}
    };

    const auto output = convolutional_engine::conv2dCpu(input, edgeKernel);

    for (int row = 0; row < output.height; ++row) {
        for (int column = 0; column < output.width; ++column) {
            std::cout << output.values[row * output.width + column] << ' ';
        }
        std::cout << '\n';
    }
}

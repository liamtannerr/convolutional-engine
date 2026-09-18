#include "convolutional_engine/convolution.h"

#include <iostream>

int main() {
    const convolutional_engine::Tensor3D input{
        2,
        2,
        2,
        {1, 2,
         3, 4,

         10, 20,
         30, 40}
    };

    const convolutional_engine::FilterBank filters{
        2,
        2,
        1,
        1,
        {2.0f, 0.5f,
         -1.0f, 1.0f}
    };

    const auto output = convolutional_engine::conv2dCpu(input, filters);

    for (int channel = 0; channel < output.channels; ++channel) {
        std::cout << "output channel " << channel << ":\n";
        for (int row = 0; row < output.height; ++row) {
            for (int column = 0; column < output.width; ++column) {
                const int index =
                    (channel * output.height + row) * output.width + column;
                std::cout << output.values[index] << ' ';
            }
            std::cout << '\n';
        }
    }
}

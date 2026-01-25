#pragma once

#include <vector>
#include "Layer.hpp"

using namespace std;

// Single-channel 2D convolution layer with a single kernel.
class ConvLayer : public Layer {
public:
    // Input dimensions (width x height).
    int input_width;
    int input_height;

    // Kernel dimensions.
    int kernel_width;
    int kernel_height;

    ConvLayer(int input_width, int input_height, int kernel_width, int kernel_height, Activation activation, bool has_bias = true);
    ConvLayer(ConvLayer& other);
    void random_weights();
    void set_weights(vector<vector<double>> weights);
    void compute_output(std::vector<double> inputs);


    // assumes output_gradients has been set for this layer
    void compute_gradients(vector<double> inputs, double mult);

private:
    void compute_weighted_sum(std::vector<double> inputs);
};

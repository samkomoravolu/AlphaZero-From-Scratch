#pragma once

#include <vector>
#include "Layer.hpp"

using namespace std;

// Fully connected layer with optional bias and configurable activation.
class DenseLayer : public Layer {
public:
    // Number of inputs expected by this layer.
    int num_inputs;

    DenseLayer(int num_inputs, int num_outputs, Activation activation = LINEAR, bool has_bias = true);
    DenseLayer(DenseLayer& other);
    void random_weights();
    void set_weights(vector<vector<double>> weights);
    void compute_output(std::vector<double> inputs);


    // assumes output_gradients has been set for this layer
    void compute_gradients(vector<double> inputs, double mult);

private:
    void compute_weighted_sum(std::vector<double> inputs);
};

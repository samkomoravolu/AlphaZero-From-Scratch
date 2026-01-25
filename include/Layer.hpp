#pragma once

#include "Util.hpp"
#include <assert.h>

// Base interface for all network layers used by NeuralNet.

class Layer {
public:
    // Forward pass: fills outputs based on inputs.
    virtual void compute_output(std::vector<double> inputs) = 0;
    // Backprop step: uses output_gradients to accumulate loss_gradients.
    virtual void compute_gradients(std::vector<double> inputs, double mult) = 0;
    // Initialize weights/biases.
    virtual void random_weights() = 0;
    // Replace weights with a provided matrix.
    virtual void set_weights(std::vector<std::vector<double>> weights) = 0;
    // Compute raw weighted sums before activation.
    virtual void compute_weighted_sum(std::vector<double> inputs) = 0;
    virtual ~Layer() {}

    // Activation applied to weighted_sums.
    Activation activation;
    // Weights are stored as [output][input] for dense, [row][col] for conv.
    vector<vector<double>> weights;
    vector<double> biases;

    // Cached forward and backward pass intermediates.
    vector<double> weighted_sums;
    vector<double> outputs;
    vector<vector<double>> gradients;
    vector<vector<double>> loss_gradients;
    vector<double> bias_gradients;
    vector<double> bias_loss_gradients;
    vector<double> output_gradients;
    vector<double> activation_gradients;

    // Output size for the layer.
    int num_outputs;
    // Whether the layer includes per-output bias terms.
    bool has_bias;

};

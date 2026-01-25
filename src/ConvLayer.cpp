#include "ConvLayer.hpp"
#include <random>
#include <iostream>

ConvLayer::ConvLayer(int input_width, int input_height, int kernel_width, int kernel_height, Activation activation, bool has_bias) {

    assert(input_width >= kernel_width);
    assert(input_height >= kernel_height);
    assert(kernel_width >= 1);
    assert(kernel_height >= 1);

    this->input_width = input_width;
    this->input_height = input_height;
    this->kernel_width = kernel_width;
    this->kernel_height = kernel_height;
    this->activation = activation;
    this->num_outputs = (input_width - kernel_width + 1) * (input_height - kernel_height + 1);
    this->has_bias = has_bias;

    // Pre-allocate buffers used during forward and backward passes.
    weighted_sums = vector<double>(num_outputs, 0);
    outputs = vector<double>(num_outputs, 0);
    gradients = vector<vector<double>>(kernel_height, vector<double>(kernel_width, 0));
    loss_gradients = vector<vector<double>>(kernel_height, vector<double>(kernel_width, 0));
    bias_gradients = vector<double>(has_bias ? num_outputs : 0, 0);
    bias_loss_gradients = vector<double>(has_bias ? num_outputs : 0, 0);
    output_gradients = vector<double>(num_outputs, 0);
    activation_gradients = vector<double>(num_outputs, 0);
    random_weights();
}

ConvLayer::ConvLayer(ConvLayer& other) {
    assert(&other != nullptr);
    input_width = other.input_width;
    input_height = other.input_height;
    kernel_width = other.kernel_width;
    kernel_height = other.kernel_height;
    activation = other.activation;
    num_outputs = other.num_outputs;
    has_bias = other.has_bias;

    weights = other.weights;
    biases = other.biases;
    weighted_sums = other.weighted_sums;
    outputs = other.outputs;
    gradients = other.gradients;
    loss_gradients = other.loss_gradients;
    bias_gradients = other.bias_gradients;
    bias_loss_gradients = other.bias_loss_gradients;
    output_gradients = other.output_gradients;
    activation_gradients = other.activation_gradients;
}

void ConvLayer::random_weights() {
    // Initialize kernel with fan-in scaling; biases start at 0.
    random_device rd;
    mt19937 gen(rd());
    int fan_in = kernel_width * kernel_height;
    double scale = activation == RELU ? sqrt(2.0 / fan_in) : sqrt(1.0 / fan_in);
    normal_distribution<double> dist(0, scale);
    weights = vector<vector<double>>(kernel_height, vector<double>(kernel_width, 0));
    biases = vector<double>(has_bias ? num_outputs : 0, 0);
    for (int i = 0; i < kernel_height; i++) {
        for (int j = 0; j < kernel_width; j++) {
            weights[i][j] = dist(gen);
        }
    }
    for (int i = 0; i < (int) biases.size(); i++) {
        biases[i] = 0;
    }
}

void ConvLayer::set_weights(vector<vector<double>> weights) {
    assert((int) weights.size() == kernel_height);
    assert((int) weights[0].size() == kernel_width);
    this->weights = weights;
}

void ConvLayer::compute_output(vector<double> inputs) {
    // Forward pass: convolution + activation.
    assert((int) inputs.size() == input_width * input_height);
    compute_weighted_sum(inputs);
    outputs = apply_activation(weighted_sums, activation);
}

void ConvLayer::compute_weighted_sum(vector<double> inputs) {
    // Compute raw convolution responses for each output position.
    assert((int) inputs.size() == input_width * input_height);
    for (int i = 0; i < num_outputs; i++) {
        weighted_sums[i] = 0;
        int output_width = input_width - kernel_width + 1;
        int row = i / output_width;
        int col = i % output_width;

        for (int j = 0; j < kernel_height; j++) {
            for (int k = 0; k < kernel_width; k++) {
                weighted_sums[i] += weights[j][k] * inputs[(row + j) * input_width + col + k];
            }
        }
        if (has_bias) weighted_sums[i] += biases[i];
    }
}

void ConvLayer::compute_gradients(vector<double> inputs, double mult) {
    // Backpropagate gradients for the convolution kernel and biases.
    assert((int) inputs.size() == input_width * input_height);
    compute_output(inputs);
    activation_gradients = apply_activation_derivative(weighted_sums, activation);
    int output_width = input_width - kernel_width + 1;

    for (auto& row : gradients) {
        for (double& gradient : row) {
            gradient = 0;
        }
    }
    for (double& bias_gradient : bias_gradients) {
        bias_gradient = 0;
    }

    for (int i = 0; i < num_outputs; i++) {
        int row = i / output_width;
        int col = i % output_width;
        for (int j = 0; j < kernel_height; j++) {
            for (int k = 0; k < kernel_width; k++) {
                gradients[j][k] += output_gradients[i] * activation_gradients[i] * inputs[(row + j) * input_width + col + k];
            }
        }
        if (has_bias) bias_gradients[i] += output_gradients[i] * activation_gradients[i];
    }

    for (int kernel_row = 0; kernel_row < kernel_height; ++kernel_row) {
        for (int kernel_col = 0; kernel_col < kernel_width; ++kernel_col) {
            loss_gradients[kernel_row][kernel_col] += mult * gradients[kernel_row][kernel_col];
        }
    }
    for (int bias = 0; bias < (int) biases.size(); ++bias) {
        bias_loss_gradients[bias] += mult * bias_gradients[bias];
    }
}

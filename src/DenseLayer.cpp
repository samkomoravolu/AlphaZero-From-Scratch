#include "DenseLayer.hpp"
#include <random>
#include <iostream>

DenseLayer::DenseLayer(int num_inputs, int num_outputs, Activation activation, bool has_bias) {
    assert(num_inputs >= 1);
    assert(num_outputs >= 1);

    this->num_inputs = num_inputs;
    this->num_outputs = num_outputs;
    this->activation = activation;
    this->has_bias = has_bias;

    // Pre-allocate buffers used during forward and backward passes.
    weighted_sums = vector<double>(num_outputs, 0);
    outputs = vector<double>(num_outputs, 0);
    gradients = vector<vector<double>>(num_outputs, vector<double>(num_inputs, 0));
    loss_gradients = vector<vector<double>>(num_outputs, vector<double>(num_inputs, 0));
    bias_gradients = vector<double>(has_bias ? num_outputs : 0, 0);
    bias_loss_gradients = vector<double>(has_bias ? num_outputs : 0, 0);
    output_gradients = vector<double>(num_outputs, 0);
    activation_gradients = vector<double>(num_outputs, 0);
    random_weights();
}

DenseLayer::DenseLayer(DenseLayer& other) {
    assert(&other != nullptr);
    num_inputs = other.num_inputs;
    num_outputs = other.num_outputs;
    activation = other.activation;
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

void DenseLayer::random_weights() {
    // Initialize weights with fan-in scaling; biases start at 0.
    weights = vector<vector<double>>(num_outputs, vector<double>(num_inputs, 0));
    biases = vector<double>(has_bias ? num_outputs : 0, 0);
    random_device rd;
    mt19937 gen(rd());
    double scale = activation == RELU ? sqrt(2.0 / num_inputs) : sqrt(1.0 / num_inputs);
    normal_distribution<double> dist(0, scale);
    for (int i = 0; i < num_outputs; i++) {
        for (int j = 0; j < num_inputs; j++) {
            weights[i][j] = dist(gen);
        }
        if (has_bias) biases[i] = 0;
    }
}

void DenseLayer::set_weights(vector<vector<double>> weights) {
    assert((int) weights.size() == num_outputs);
    assert((int) weights[0].size() == num_inputs);
    this->weights = weights;
}

void DenseLayer::compute_weighted_sum(vector<double> inputs) {
    // Weighted sum for each output neuron.
    assert((int) inputs.size() == num_inputs);
    for (int i = 0; i < num_outputs; i++) {
        weighted_sums[i] = 0;
        for (int j = 0; j < num_inputs; j++) {
            weighted_sums[i] += weights[i][j] * inputs[j];
        }
        if (has_bias) weighted_sums[i] += biases[i];
    }
}

void DenseLayer::compute_output(vector<double> inputs) {
    // Forward pass: linear combination + activation.
    assert((int) inputs.size() == num_inputs);
    compute_weighted_sum(inputs);
    outputs = apply_activation(weighted_sums, activation);
}

void DenseLayer::compute_gradients(vector<double> inputs, double mult) {
    // Backpropagate gradients for this layer.
    assert((int) inputs.size() == num_inputs);
    compute_output(inputs);
    activation_gradients = apply_activation_derivative(weighted_sums, activation);
    for (int i = 0; i < num_outputs; i++) {
        for (int j = 0; j < num_inputs; j++) {
            gradients[i][j] = output_gradients[i] * activation_gradients[i] * inputs[j];
            loss_gradients[i][j] += mult * gradients[i][j];
        }
        if (has_bias) bias_gradients[i] = output_gradients[i] * activation_gradients[i];
        if (has_bias) bias_loss_gradients[i] += mult * bias_gradients[i];
    }
}

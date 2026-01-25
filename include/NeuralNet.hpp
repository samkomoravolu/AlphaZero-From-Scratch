#pragma once

#include <string>
#include "Layer.hpp"
#include "DenseLayer.hpp"
#include "ConvLayer.hpp"

// Lightweight neural network wrapper that chains Layer objects.
class NeuralNet {
public:
    NeuralNet() {}
    NeuralNet(vector<Layer*> layers);
    NeuralNet(string filename);
    NeuralNet(const NeuralNet& other);
    ~NeuralNet();
    NeuralNet& operator=(const NeuralNet& other);

    // Serialize model weights to a text file.
    void WriteToFile(string filename);
    // Forward pass through all layers.
    vector<double> compute_output(vector<double> inputs);
    // Random sample indices for SGD batches.
    vector<size_t> generate_samples(size_t dataset_size, size_t batch_size);
    // Train on in-memory data and labels.
    void train(vector<vector<double>>& dataset, vector<vector<double>>& labels, double learning_rate,
        double gamma, size_t epochs, size_t batch_size, Loss loss = MEAN_SQUARED_ERROR);
    // Train from a CSV file using selected label columns.
    void train(string dataset, set<string> labels, double learning_rate, double gamma,
        size_t epochs, size_t batch_size, Loss loss = MEAN_SQUARED_ERROR);
    // Train on MNIST-style image/label IDX files.
    void train(string train_images, string train_labels, string test_images, string test_labels,
        double learning_rate, double gamma, size_t epochs, size_t batch_size, Loss loss = MEAN_SQUARED_ERROR);

private:
    // Layers are owned by this class and freed in the destructor.
    vector<Layer*> layers;
    // Backprop per-output-neuron to accumulate gradients.
    void compute_gradients(vector<double> inputs, int output_neuron, double mult);
    // Compute and accumulate gradients over a batch.
    double compute_loss_gradients(vector<vector<double>>& inputs,
        vector<vector<double>>& labels, vector<size_t> samples, Loss loss);
    // Apply gradient step to all weights and biases.
    void update_weights(double learning_rate);
};

#include <fstream>
#include <cmath>
#include <iostream>
#include <sstream>
#include <set>
#include <limits>
#include "NeuralNet.hpp"


using namespace std;

NeuralNet::NeuralNet(vector<Layer*> layers) {
    assert(layers.size() > 0);
    this->layers = vector<Layer*>();
    for (int i = 0; i < (int) layers.size(); i++) {
        // Ensure adjacent layer sizes are compatible.
        auto conv_layer = dynamic_cast<ConvLayer*>(layers[i]);
        int num_inputs = conv_layer ? conv_layer->input_width * conv_layer->input_height : ((DenseLayer*) layers[i])->num_inputs;
        if (i > 0) assert(num_inputs == layers[i - 1]->num_outputs);
        this->layers.push_back(layers[i]);
    }
}

NeuralNet::~NeuralNet() {
    // Owns layer pointers, so clean them up.
    for (int i = 0; i < (int) layers.size(); i++) {
        delete layers[i];
        layers[i] = nullptr;
    }
}

NeuralNet::NeuralNet(const NeuralNet& other) {
    assert(&other != nullptr);
    this->layers = vector<Layer*>();
    for (Layer* layer : other.layers) {
        // Deep copy concrete layer types.
        DenseLayer* dense_layer = dynamic_cast<DenseLayer*>(layer);
        if (dense_layer) {
            layers.push_back(new DenseLayer(*dense_layer));
            continue;
        }
        ConvLayer* conv_layer = dynamic_cast<ConvLayer*>(layer);
        layers.push_back(new ConvLayer(*conv_layer));
    }
}

NeuralNet& NeuralNet::operator=(const NeuralNet& other) {
    assert(&other != nullptr);
    // Free existing layers and deep copy from source.
    for (Layer* layer : layers) {
        delete layer;
    }
    layers.clear();
    for (Layer* layer : other.layers) {
        DenseLayer* dense_layer = dynamic_cast<DenseLayer*>(layer);
        if (dense_layer) {
            layers.push_back(new DenseLayer(*dense_layer));
            continue;
        }
        ConvLayer* conv_layer = dynamic_cast<ConvLayer*>(layer);
        layers.push_back(new ConvLayer(*conv_layer));
    }
    return *this;
}

// write the weights and biases of each layer to file in binary format, separated by newlines
// begin the file with the number of layers
// then for each layer, write the number of inputs, number of outputs, weights, and biases
void NeuralNet::WriteToFile(string filename) {
    ofstream file;
    file.open(filename);
    assert(file.is_open());
    file << layers.size() << endl;
    for (Layer* layer : layers) {
        file << (int) layer->has_bias << " ";
        DenseLayer* dense_layer = dynamic_cast<DenseLayer*>(layer);
        if (dense_layer) {
            file << 0 << " " << (int) layer->activation << " " << dense_layer->num_inputs << " " << dense_layer->num_outputs << " ";
            for (vector<double> row : layer->weights) {
                for (double weight : row) {
                    file << weight << " ";
                }
            }
            for (double bias : layer->biases) {
                file << bias << " ";
            }
            file << endl;
            continue;
        }

        ConvLayer* conv_layer = dynamic_cast<ConvLayer*>(layer);
        file << 1 << " " << (int) layer->activation << " " << conv_layer->input_width << " " << conv_layer->input_height << " "
            << conv_layer->kernel_width << " " << conv_layer->kernel_height << " ";
        for (vector<double> row : layer->weights) {
            for (double weight : row) {
                file << weight << " ";
            }
        }
        for (double bias : layer->biases) {
            file << bias << " ";
        }
        file << endl;
    }
    file.close();

}

NeuralNet::NeuralNet(string filename) {
    // Rehydrate a network from serialized weights.
    ifstream file;
    file.open(filename);
    assert(file.is_open());
    int num_layers;
    file >> num_layers;
    for (int i = 0; i < num_layers; i++) {
        int has_bias;
        int layer_type;
        int activation;

        file >> has_bias;
        file >> layer_type;
        file >> activation;
        if (layer_type == 0) {
            int num_inputs;
            int num_outputs;
            file >> num_inputs;
            file >> num_outputs;
            DenseLayer* layer = new DenseLayer(num_inputs, num_outputs, (Activation) activation, (bool) has_bias);
            for (int i = 0; i < num_outputs; i++) {
                for (int j = 0; j < num_inputs; j++) {
                    file >> layer->weights[i][j];
                }
            }
            for (auto& bias : layer->biases) {
                file >> bias;
            }
            layers.push_back((Layer*) layer);
        } else {
            int input_width;
            int input_height;
            int kernel_width;
            int kernel_height;
            file >> input_width;
            file >> input_height;
            file >> kernel_width;
            file >> kernel_height;
            ConvLayer* layer = new ConvLayer(input_width, input_height, kernel_width, kernel_height, (Activation) activation, (bool) has_bias);
            for (int i = 0; i < kernel_width; i++) {
                for (int j = 0; j < kernel_height; j++) {
                    file >> layer->weights[i][j];
                }
            }
            for (auto& bias : layer->biases) {
                file >> bias;
            }
            layers.push_back((Layer*) layer);
        }
    }
}

vector<double> NeuralNet::compute_output(vector<double> inputs) {
    // Forward pass through all layers.
    auto conv_layer = dynamic_cast<ConvLayer*>(layers[0]);
    int num_inputs = conv_layer ? conv_layer->input_width * conv_layer->input_height : ((DenseLayer*) layers[0])->num_inputs;
    assert((int) inputs.size() == num_inputs);
    for (Layer* layer : layers) {
        layer->compute_output(inputs);
        inputs = layer->outputs;
    }
    return inputs;
}

// compute the gradients for each layer and weight with respect to the output neuron using backpropagation
void NeuralNet::compute_gradients(vector<double> inputs, int output_neuron, double mult) {
    auto conv_layer = dynamic_cast<ConvLayer*>(layers[0]);
    int num_inputs = conv_layer ? conv_layer->input_width * conv_layer->input_height : ((DenseLayer*) layers[0])->num_inputs;
    assert((int) inputs.size() == num_inputs);
    assert(output_neuron >= 0 && output_neuron < layers[layers.size() - 1]->num_outputs);

    for (int layer_number = layers.size() - 1; layer_number >= 0; layer_number--) {
        Layer* layer = layers[layer_number];

        // if this is the output layer, set the output gradients to 1
        if (layer_number == (int) layers.size() - 1) {
            layer->output_gradients = vector<double>(layer->num_outputs, 0);
            layer->output_gradients[output_neuron] = 1;
        } else {
            // chain rule to compute output gradients for this layer
            Layer* next_layer = layers[layer_number + 1];
            DenseLayer* next_dense_layer = dynamic_cast<DenseLayer*>(next_layer);
            if (next_dense_layer) {
                for (int output = 0; output < layer->num_outputs; output++) {
                    layer->output_gradients[output] = 0;

                    // sum the gradients from the next layer
                    for (int next_output = 0; next_output < next_dense_layer->num_outputs; next_output++) {
                        double next_grad = next_layer->output_gradients[next_output];
                        layer->output_gradients[output] += next_grad * next_layer->activation_gradients[next_output]
                            * next_layer->weights[next_output][output];
                    }
                }
            }
            else {
                ConvLayer* next_conv_layer = dynamic_cast<ConvLayer*>(next_layer);
                assert(layer != nullptr);
                assert(layer->num_outputs < 4000 && layer->num_outputs > 0);
                layer->output_gradients = vector<double>(layer->num_outputs, 0);
                for (int next_output = 0; next_output < next_conv_layer->num_outputs; ++next_output) {
                    for (int kernel_row = 0; kernel_row < next_conv_layer->kernel_height; kernel_row++) {
                        for (int kernel_col = 0; kernel_col < next_conv_layer->kernel_width; kernel_col++) {
                            int next_output_width = (next_conv_layer->input_width - next_conv_layer->kernel_width + 1);
                            int row = next_output / next_output_width + kernel_row;
                            int col = next_output % next_output_width + kernel_col;
                            int output = row * next_conv_layer->input_width + col;
                            layer->output_gradients[output] += next_conv_layer->output_gradients[next_output]
                                * next_layer->activation_gradients[next_output]
                                * next_layer->weights[kernel_row][kernel_col];
                        }
                    }
                }

            }
        }

        // compute gradients for this layer
        layer->compute_gradients(layer_number == 0 ? inputs : layers[layer_number - 1]->outputs, mult);
    }
}

// compute the gradients for each weight and bias in the network with respect to the loss function
double NeuralNet::compute_loss_gradients(vector<vector<double>>& dataset,
    vector<vector<double>>& labels, vector<size_t> samples, Loss loss) {
    assert(samples.size() > 0);
    assert(dataset.size() == labels.size());
    
    // used to find loss/accuracy
    double performance = 0;
    double ce_loss = 0;
    int ce_correct = 0;

    for (int layer_number = 0; layer_number < (int) layers.size(); layer_number++) {
        // Reset accumulated gradients for this batch.
        for (double& bias_grad : layers[layer_number]->bias_loss_gradients) {
            bias_grad = 0;
        }
        DenseLayer* dense_layer = dynamic_cast<DenseLayer*>(layers[layer_number]);
        if (dense_layer) {
            for (int i = 0; i < layers[layer_number]->num_outputs; i++) {
                for (int j = 0; j < dense_layer->num_inputs; j++) {
                    dense_layer->loss_gradients[i][j] = 0;
                }
            }
        } else {
            ConvLayer* conv_layer = dynamic_cast<ConvLayer*>(layers[layer_number]);
            for (int row = 0; row < conv_layer->kernel_height; row++) {
                for (int col = 0; col < conv_layer->kernel_width; col++) {
                    conv_layer->loss_gradients[row][col] = 0;
                }
            }
        }
    }

    // loop through each input and compute the gradients
    for (int i : samples) {
        vector<double> input = dataset[i];
        vector<double> target = labels[i];
        vector<double> output = compute_output(input);

        if (loss == CROSS_ENTROPY) {
            const double eps = 1e-12;
            if (output.size() > 1) {
                int max_col = 0;
                int max_target = 0;
                for (int j = 0; j < (int) output.size(); j++) {
                    double p = std::max(eps, std::min(1.0 - eps, output[j]));
                    ce_loss += -target[j] * log(p);
                    if (output[j] > output[max_col]) {
                        max_col = j;
                    }
                    if (target[j] > target[max_target]) {
                        max_target = j;
                    }
                }
                ce_correct += max_col == max_target ? 1 : 0;
            } else {
                double p = std::max(eps, std::min(1.0 - eps, output[0]));
                ce_loss += -(target[0] * log(p) + (1 - target[0]) * log(1 - p));
                ce_correct += round(output[0]) == target[0] ? 1 : 0;
            }
        } else {
            for (int j = 0; j < (int) output.size(); j++) {
                performance += (output[j] - target[j]) * (output[j] - target[j]);
            }
        }

        bool softmax_ce = loss == CROSS_ENTROPY && (int) output.size() > 1 &&
            layers[layers.size() - 1]->activation == SOFTMAX;
        if (softmax_ce) {
            Layer* output_layer = layers[layers.size() - 1];
            output_layer->output_gradients = vector<double>(output_layer->num_outputs, 0);
            for (int k = 0; k < output_layer->num_outputs; k++) {
                output_layer->output_gradients[k] = output[k] - target[k];
            }

            for (int layer_number = layers.size() - 1; layer_number >= 0; layer_number--) {
                Layer* layer = layers[layer_number];

                if (layer_number != (int) layers.size() - 1) {
                    Layer* next_layer = layers[layer_number + 1];
                    DenseLayer* next_dense_layer = dynamic_cast<DenseLayer*>(next_layer);
                    if (next_dense_layer) {
                        for (int output_idx = 0; output_idx < layer->num_outputs; output_idx++) {
                            layer->output_gradients[output_idx] = 0;
                            for (int next_output = 0; next_output < next_dense_layer->num_outputs; next_output++) {
                                double next_grad = next_layer->output_gradients[next_output];
                                layer->output_gradients[output_idx] += next_grad * next_layer->activation_gradients[next_output]
                                    * next_layer->weights[next_output][output_idx];
                            }
                        }
                    } else {
                        ConvLayer* next_conv_layer = dynamic_cast<ConvLayer*>(next_layer);
                        assert(layer != nullptr);
                        assert(layer->num_outputs < 4000 && layer->num_outputs > 0);
                        layer->output_gradients = vector<double>(layer->num_outputs, 0);
                        for (int next_output = 0; next_output < next_conv_layer->num_outputs; ++next_output) {
                            for (int kernel_row = 0; kernel_row < next_conv_layer->kernel_height; kernel_row++) {
                                for (int kernel_col = 0; kernel_col < next_conv_layer->kernel_width; kernel_col++) {
                                    int next_output_width = (next_conv_layer->input_width - next_conv_layer->kernel_width + 1);
                                    int row = next_output / next_output_width + kernel_row;
                                    int col = next_output % next_output_width + kernel_col;
                                    int output_idx = row * next_conv_layer->input_width + col;
                                    layer->output_gradients[output_idx] += next_conv_layer->output_gradients[next_output]
                                        * next_layer->activation_gradients[next_output]
                                        * next_layer->weights[kernel_row][kernel_col];
                                }
                            }
                        }
                    }
                }

                layer->compute_gradients(layer_number == 0 ? input : layers[layer_number - 1]->outputs, 1.0);
            }
            continue;
        }

        for (int output_neuron = 0; output_neuron < (int) output.size(); output_neuron++) {
            double mult = (output[output_neuron] - target[output_neuron]);
            if (loss == CROSS_ENTROPY) {
                if (output[output_neuron] == 1 - target[output_neuron]) {
                    cout << "Warning: Cross entropy loss is not defined for output of 0 or 1" << endl;
                }
                if (target[output_neuron] == 1) {
                    mult = -1 / output[output_neuron];
                } else {
                    mult = 1 / (1 - output[output_neuron]);
                }
            }
            compute_gradients(input, output_neuron, mult);
        }
    }

    // normalize the gradients to magnitude 1
    if (loss == CROSS_ENTROPY) {
        double acc = (double) ce_correct / samples.size();
        cout << "loss=" << (ce_loss / samples.size()) << " acc=" << acc << endl;
        return acc;
    }
    cout << performance / samples.size() << endl;
    return performance / samples.size();
}

void NeuralNet::update_weights(double learning_rate) {
    assert(learning_rate > 0);

    // Apply gradient step to each layer.
    for (auto& layer : layers) {
        for (int i = 0; i < (int) layer->weights.size(); i++) {
            for (int j = 0; j < (int) layer->weights[i].size(); j++) {
                layer->weights[i][j] -= learning_rate * layer->loss_gradients[i][j];
            }
        }
        for (int i = 0; i < (int) layer->biases.size(); i++) {
            layer->biases[i] -= learning_rate * layer->bias_loss_gradients[i];
        }
    }
}

vector<size_t> NeuralNet::generate_samples(size_t dataset_size, size_t batch_size) {
    assert(batch_size > 0);
    assert(dataset_size > 0);

    // Sample with replacement for SGD batches.
    vector<size_t> sample_indices;
    for (size_t i = 0; i < batch_size; i++) {
        int index = (rand() * RAND_MAX + rand()) % dataset_size;
        sample_indices.push_back(index);
    }
    return sample_indices;
}

void NeuralNet::train(vector<vector<double>>& dataset, vector<vector<double>>& labels,
    double learning_rate, double gamma, size_t epochs, size_t batch_size, Loss loss) {
    assert(dataset.size() == labels.size());
    assert(learning_rate > 0);
    assert(epochs > 0);
    assert(batch_size > 0);

    // Track best model across epochs.
    auto best_performance = loss == CROSS_ENTROPY ? -1 : std::numeric_limits<double>::infinity();
    auto best_net = *this;
    for (size_t epoch = 0; epoch < epochs; epoch++) {
        auto samples = generate_samples(dataset.size(), batch_size);
        cout << "Epoch " << epoch << ": ";
        double performance = compute_loss_gradients(dataset, labels, samples, loss);
        if ((loss == CROSS_ENTROPY && performance > best_performance) ||
            (loss == MEAN_SQUARED_ERROR && performance < best_performance)) {
            best_performance = performance;
            best_net = *this;
        }
        update_weights(learning_rate);
        learning_rate *= gamma;
    }
    cout << "Best performance: " << best_performance << endl;
    *this = best_net;
}

// read the dataset csv file and split into inputs and labels, train model
void NeuralNet::train(string dataset, set<string> labels, double learning_rate,
    double gamma, size_t epochs, size_t batch_size, Loss loss) {
    assert(learning_rate > 0);
    assert(epochs > 0);
    assert(batch_size > 0);
    assert(labels.size() > 0);

    auto dataset_values = extract_columns_from_csv(dataset, labels);

    // split dataset into 80% training and 20% testing
    vector<vector<double>> training_dataset;
    vector<vector<double>> training_labels;
    vector<vector<double>> testing_dataset;
    vector<vector<double>> testing_labels;

    for (int i = 0; i < (int) dataset_values.first.size(); i++) {
        if (rand() % 5 == 0) {
            testing_dataset.push_back(dataset_values.first[i]);
            testing_labels.push_back(dataset_values.second[i]);
        } else {
            training_dataset.push_back(dataset_values.first[i]);
            training_labels.push_back(dataset_values.second[i]);
        }
    }

    train(training_dataset, training_labels, learning_rate, gamma, epochs, batch_size, loss);

    // calculate the accuracy
    double performance = 0;
    for (int i = 0; i < (int) testing_dataset.size(); i++) {
        vector<double> output = compute_output(testing_dataset[i]);
        if (loss == CROSS_ENTROPY) {
            if (output.size() > 1) {
                int max_col = 0;
                int max_target = 0;
                for (int j = 0; j < (int) output.size(); j++) {
                    if (output[j] > output[max_col]) {
                        max_col = j;
                    }
                    if (testing_labels[i][j] > testing_labels[i][max_target]) {
                        max_target = j;
                    }
                }
                performance += max_col == max_target ? 1 : 0;
            } else {
                performance += round(output[0]) == testing_labels[i][0] ? 1 : 0;
            }
        } else {
            for (int j = 0; j < (int) output.size(); j++) {
                performance += (output[j] - testing_labels[i][j]) * (output[j] - testing_labels[i][j]);
            }
        }
    }

    cout << "Accuracy: " << performance / testing_dataset.size() << endl;
}

void NeuralNet::train(string train_images, string train_labels, string test_images, string test_labels,
    double learning_rate, double gamma, size_t epochs, size_t batch_size, Loss loss) {
    assert(learning_rate > 0);
    assert(epochs > 0);
    assert(batch_size > 0);

    auto training_dataset = loadImages(train_images);
    auto training_labels = loadLabels(train_labels);
    auto testing_dataset = loadImages(test_images);
    auto testing_labels = loadLabels(test_labels);

    train(training_dataset, training_labels, learning_rate, gamma, epochs, batch_size, loss);

    // calculate the accuracy
    double performance = 0;
    for (int i = 0; i < (int) testing_dataset.size(); i++) {
        vector<double> output = compute_output(testing_dataset[i]);
        if (loss == CROSS_ENTROPY) {
            if (output.size() > 1) {
                int max_col = 0;
                int max_target = 0;
                for (int j = 0; j < (int) output.size(); j++) {
                    if (output[j] > output[max_col]) {
                        max_col = j;
                    }
                    if (testing_labels[i][j] > testing_labels[i][max_target]) {
                        max_target = j;
                    }
                }
                performance += max_col == max_target ? 1 : 0;
            } else {
                performance += round(output[0]) == testing_labels[i][0] ? 1 : 0;
            }
        } else {
            for (int j = 0; j < (int) output.size(); j++) {
                performance += (output[j] - testing_labels[i][j]) * (output[j] - testing_labels[i][j]);
            }
        }
    }

    cout << "Accuracy: " << performance / testing_dataset.size() << endl;
}

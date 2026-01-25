#pragma once

#include <set>
#include <vector>
#include <string>
#include <stdexcept>
#include <cstdint>
#include <iostream>
#include <fstream>
#include <sstream>
#include <cmath>

using namespace std;

// Supported activation functions.
enum Activation {
    LINEAR,
    RELU,
    SIGMOID,
    TANH,
    SOFTMAX
};

// Supported loss functions.
enum Loss {
    MEAN_SQUARED_ERROR,
    CROSS_ENTROPY
};

// Neural network utility functions.
vector<double> apply_activation(vector<double> inputs, Activation activation);
vector<double> apply_activation_derivative(vector<double> inputs, Activation activation);
double uniform();

// CSV loading helpers.
vector<string> split(const string &line, char delimiter);
pair<vector<vector<double>>, vector<vector<double>>> extract_columns_from_csv(const string &csv_file,
                                                               const set<string> &column_names);
// MNIST-style IDX image loading.
std::vector<std::vector<double>> loadImages(const std::string &filePath);
vector<vector<double>> loadLabels(const std::string &filePath);
int reverseInt(int i);

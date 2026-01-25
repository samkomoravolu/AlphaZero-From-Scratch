#include "Util.hpp"

using namespace std;

// Split a string by a single-character delimiter.
vector<string> split(const string &line, char delimiter) {
    vector<string> tokens;
    string token;
    istringstream tokenStream(line);
    while (getline(tokenStream, token, delimiter)) {
        tokens.push_back(token);
    }
    return tokens;
}

// Extract non-label columns as inputs and label columns as outputs.
pair<vector<vector<double>>, vector<vector<double>>> extract_columns_from_csv(const string &csv_file,
                                                               const set<string> &column_names) {
    vector<vector<double>> dataset;
    vector<vector<double>> labels;
    ifstream file(csv_file);

    if (!file.is_open()) {
        cerr << "Could not open the file: " << csv_file << endl;
        return {dataset, labels};
    }

    string line;
    set<size_t> label_indices;
    bool header_parsed = false;

    while (getline(file, line)) {
        vector<string> tokens = split(line, ',');

        if (!header_parsed) {
            // Parse the header to map column names to indices
            for (size_t i = 0; i < tokens.size(); ++i) {
                if (column_names.count(tokens[i])) {
                    label_indices.insert(i);
                }
            }

            // Initialize the result vector with the number of columns
            header_parsed = true;
        } else {
            // Extract the requested columns
            labels.push_back({});
            dataset.push_back({});
            for (size_t i = 0; i < tokens.size(); ++i) {
                if (label_indices.count(i)) {
                    labels.back().push_back(stod(tokens[i]));
                } else {
                    dataset.back().push_back(stod(tokens[i]));
                }
            }
        }
    }

    file.close();
    return {dataset, labels};
}

// Apply element-wise activation (softmax uses the vector as a whole).
vector<double> apply_activation(vector<double> inputs, Activation activation) {
    vector<double> outputs(inputs.size(), 0);

    double exp_sum = 0;
    double max_input = 0;
    if (activation == SOFTMAX && !inputs.empty()) {
        max_input = inputs[0];
        for (double input : inputs) {
            if (input > max_input) max_input = input;
        }
        for (double input : inputs) {
            exp_sum += exp(input - max_input);
        }
    }

    for (int i = 0; i < (int) inputs.size(); i++) {
        switch (activation) {
            case LINEAR:
                outputs[i] = inputs[i];
                break;
            case RELU:
                outputs[i] = max(0.0, inputs[i]);
                break;
            case SIGMOID:
                outputs[i] = 1 / (1 + exp(-inputs[i]));
                outputs[i] = max(0.00001, min(0.99999, outputs[i]));
                break;
            case TANH:
                outputs[i] = tanh(inputs[i]);
                outputs[i] = max(0.00001, min(0.99999, outputs[i]));
                break;
            case SOFTMAX:
                // Compute softmax for each output node with basic stabilization.
                outputs[i] = exp(inputs[i] - max_input) / exp_sum;
                break;
        }
    }
    return outputs;
}

// Derivatives for each supported activation.
vector<double> apply_activation_derivative(vector<double> inputs, Activation activation) {
    vector<double> outputs(inputs.size(), 0);

    double exp_sum = 0;
    if (activation == SOFTMAX) {
        for (double input : inputs) {
            exp_sum += exp(input);
        }
    }

    for (int i = 0; i < (int) inputs.size(); i++) {
        switch (activation) {
            case LINEAR:
                outputs[i] = 1;
                break;
            case RELU:
                outputs[i] = inputs[i] > 0 ? 1 : 0;
                break;
            case SIGMOID:
                outputs[i] = exp(-inputs[i]) / ((1 + exp(-inputs[i])) * (1 + exp(-inputs[i])));
                break;
            case TANH:
                outputs[i] = 1 - tanh(inputs[i]) * tanh(inputs[i]);
                break;
        case SOFTMAX:
            // For cross-entropy, the softmax gradient is handled in the loss term.
            outputs[i] = 1.0;
            break;
        }
    }
    return outputs;
}

// Uniform random in [0, 1).
double uniform() {
    return (double) rand() / RAND_MAX;
}

vector<vector<double>> loadImages(const string &filePath) {
    ifstream file(filePath, ios::binary);
    if (!file.is_open()) {
        throw runtime_error("Could not open file: " + filePath);
    }

    // Read the IDX header.
    int magicNumber = 0;
    int numberOfImages = 0;
    int numberOfRows = 0;
    int numberOfColumns = 0;

    file.read(reinterpret_cast<char*>(&magicNumber), 4);
    magicNumber = reverseInt(magicNumber);  // Reverse the endian format
    if (magicNumber != 2051) {
        throw runtime_error("Invalid MNIST image file!");
    }

    file.read(reinterpret_cast<char*>(&numberOfImages), 4);
    numberOfImages = reverseInt(numberOfImages);

    file.read(reinterpret_cast<char*>(&numberOfRows), 4);
    numberOfRows = reverseInt(numberOfRows);

    file.read(reinterpret_cast<char*>(&numberOfColumns), 4);
    numberOfColumns = reverseInt(numberOfColumns);

    cout << "Number of images: " << numberOfImages << endl;
    cout << "Image size: " << numberOfRows << "x" << numberOfColumns << endl;

    // Prepare to store image data.
    vector<vector<double>> images;
    images.resize(numberOfImages, vector<double>(numberOfRows * numberOfColumns));

    // Read image data.
    for (int i = 0; i < numberOfImages; ++i) {
        auto image = vector<uint8_t>(numberOfRows * numberOfColumns);
        file.read(reinterpret_cast<char*>(image.data()), numberOfRows * numberOfColumns);
        for (int j = 0; j < numberOfRows * numberOfColumns; ++j) {
            images[i][j] = image[j] / 255.0;
        }
    }

    file.close();
    // Keep full dataset.
    return images;
}

vector<vector<double>> loadLabels(const string &filePath) {
    ifstream file(filePath, ios::binary);
    if (!file.is_open()) {
        throw runtime_error("Could not open file: " + filePath);
    }

    // Read the IDX header.
    int magicNumber = 0;
    int numberOfLabels = 0;

    file.read(reinterpret_cast<char*>(&magicNumber), 4);
    magicNumber = reverseInt(magicNumber);
    if (magicNumber != 2049) {
        throw runtime_error("Invalid MNIST label file!");
    }

    file.read(reinterpret_cast<char*>(&numberOfLabels), 4);
    numberOfLabels = reverseInt(numberOfLabels);

    cout << "Number of labels: " << numberOfLabels << endl;

    // Prepare to store label data.
    vector<vector<double>> labels(numberOfLabels);

    // Read label data.
    for (int i = 0; i < numberOfLabels; ++i) {
        uint8_t label;
        file.read(reinterpret_cast<char*>(&label), 1);
        labels[i] = vector<double>(10, 0);
        labels[i][label] = 1;
    }

    file.close();
    // Keep full dataset.
    return labels;
}

// Reverse endianness for IDX file headers.
int reverseInt(int i) {
    unsigned char c1, c2, c3, c4;
    c1 = i & 255;
    c2 = (i >> 8) & 255;
    c3 = (i >> 16) & 255;
    c4 = (i >> 24) & 255;
    return ((int)c1 << 24) + ((int)c2 << 16) + ((int)c3 << 8) + c4;
}

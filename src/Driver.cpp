#include "NeuralNet.hpp"
#include "Board.hpp"
#include "MCTS.hpp"
#include "Engine.hpp"
#include "ConvLayer.hpp"
#include "DenseLayer.hpp"
#include <cctype>
#include <filesystem>
#include <iostream>
#include <string>

using namespace std;

#define NUM_EPISODES 50
#define MCTS_ITERATIONS 2000
#define EPOCHS 20
#define NN_EPOCHS 500
#define LEARNING_RATE 0.03
#define GAMMA 0.99
#define BATCH_SIZE 100
#define MCTS_THREADS 8

namespace fs = std::filesystem;

struct RunDir {
    fs::path dir;
    int index;
};

bool parse_run_index(const string& name, const string& prefix, int& out_index) {
    string expected_prefix = prefix + "_";
    if (name.rfind(expected_prefix, 0) != 0) return false;
    string suffix = name.substr(expected_prefix.size());
    if (suffix.empty()) return false;
    for (char ch : suffix) {
        if (!isdigit(static_cast<unsigned char>(ch))) return false;
    }
    out_index = stoi(suffix);
    return true;
}

RunDir create_run_dir(const string& task) {
    fs::path base_dir = fs::path("models") / task;
    fs::create_directories(base_dir);

    int max_index = 0;
    for (const auto& entry : fs::directory_iterator(base_dir)) {
        if (!entry.is_directory()) continue;
        int index = 0;
        if (parse_run_index(entry.path().filename().string(), task, index)) {
            if (index > max_index) max_index = index;
        }
    }

    int next_index = max_index + 1;
    fs::path run_dir = base_dir / (task + "_" + to_string(next_index));
    fs::create_directories(run_dir);
    return {run_dir, next_index};
}

bool find_latest_run_dir(const string& task, RunDir& out_run) {
    fs::path base_dir = fs::path("models") / task;
    if (!fs::exists(base_dir)) return false;

    int max_index = 0;
    for (const auto& entry : fs::directory_iterator(base_dir)) {
        if (!entry.is_directory()) continue;
        int index = 0;
        if (parse_run_index(entry.path().filename().string(), task, index)) {
            if (index > max_index) max_index = index;
        }
    }

    if (max_index == 0) return false;
    out_run = {base_dir / (task + "_" + to_string(max_index)), max_index};
    return true;
}

void train_banknote_classifier() {
    auto dnn = NeuralNet(vector<Layer*>{
        new DenseLayer(4, 5, RELU, true),
        new DenseLayer(5, 3, RELU, true),
        new DenseLayer(3, 1, SIGMOID, true)
    });
    dnn.train("data/banknote/BankNote_Authentication.csv", {"class"}, LEARNING_RATE, GAMMA, NN_EPOCHS, BATCH_SIZE, CROSS_ENTROPY);
    auto run = create_run_dir("banknote");
    auto model_path = run.dir / ("banknote_" + to_string(run.index) + ".txt");
    dnn.WriteToFile(model_path.string());
}

void train_mnist_cnn() {
    const double mnist_lr = 0.03;
    const double mnist_gamma = 0.99;
    const size_t mnist_epochs = 200;
    const size_t mnist_batch = 64;

    auto cnn = NeuralNet(vector<Layer*>{
        new ConvLayer(28, 28, 5, 5, RELU, true),
        new ConvLayer(24, 24, 5, 5, RELU, true),
        new DenseLayer(400, 128, RELU, true),
        new DenseLayer(128, 10, SOFTMAX, true)
    });
    cnn.train("data/mnist/train-images-idx3-ubyte", "data/mnist/train-labels-idx1-ubyte",
        "data/mnist/t10k-images-idx3-ubyte", "data/mnist/t10k-labels-idx1-ubyte",
        mnist_lr, mnist_gamma, mnist_epochs, mnist_batch, CROSS_ENTROPY);
    auto run = create_run_dir("mnist");
    auto model_path = run.dir / ("mnist_" + to_string(run.index) + ".txt");
    cnn.WriteToFile(model_path.string());
}

void train_connect4(int start_run_index = -1) {
    auto run = create_run_dir("connect4");
    auto base_name = "connect4_" + to_string(run.index);
    set_mcts_threads(MCTS_THREADS);
    if (start_run_index >= 1) {
        auto init_dir = fs::path("models") / "connect4" / ("connect4_" + to_string(start_run_index));
        auto init_value = init_dir / ("connect4_" + to_string(start_run_index) + "_value.txt");
        auto init_policy = init_dir / ("connect4_" + to_string(start_run_index) + "_policy.txt");
        if (fs::exists(init_value) && fs::exists(init_policy)) {
            trainConnect4(NUM_EPISODES, MCTS_ITERATIONS, EPOCHS, NN_EPOCHS,
                LEARNING_RATE, GAMMA, false, run.dir.string(), base_name,
                init_value.string(), init_policy.string());
            return;
        }
        cout << "Run " << start_run_index << " not found. Starting from scratch.\n";
    }

    trainConnect4(NUM_EPISODES, MCTS_ITERATIONS, EPOCHS, NN_EPOCHS,
        LEARNING_RATE, GAMMA, true, run.dir.string(), base_name);
}

void play_connect4_with_saved() {
    RunDir run;
    if (!find_latest_run_dir("connect4", run)) {
        cout << "No saved Connect4 models found in models/connect4.\n";
        return;
    }
    auto value_path = run.dir / ("connect4_" + to_string(run.index) + "_value.txt");
    auto policy_path = run.dir / ("connect4_" + to_string(run.index) + "_policy.txt");
    auto ValueNet = NeuralNet(value_path.string());
    auto PolicyNet = NeuralNet(policy_path.string());
    play_game(ValueNet, PolicyNet);
}

void print_usage(const string& exe) {
    cout << "Usage:\n";
    cout << "  " << exe << " banknote\n";
    cout << "  " << exe << " mnist\n";
    cout << "  " << exe << " connect4-train [run_index]\n";
    cout << "  " << exe << " connect4-play\n";
}

int main(int argc, char** argv) {
    srand((unsigned int)time(NULL));
    if (argc > 0) {
        auto exe_path = std::filesystem::absolute(argv[0]);
        auto project_root = exe_path.parent_path().parent_path();
        if (std::filesystem::exists(project_root)) {
            std::filesystem::current_path(project_root);
        }
    }
    string mode = argc > 1 ? argv[1] : "banknote";

    if (mode == "banknote") {
        train_banknote_classifier();
        return 0;
    }
    if (mode == "mnist") {
        train_mnist_cnn();
        return 0;
    }
    if (mode == "connect4-train") {
        int start_run_index = -1;
        if (argc > 2) {
            start_run_index = stoi(argv[2]);
        }
        train_connect4(start_run_index);
        return 0;
    }
    if (mode == "connect4-play") {
        play_connect4_with_saved();
        return 0;
    }

    print_usage(argc > 0 ? argv[0] : "driver");
    return 1;
}

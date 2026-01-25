#ifdef _OPENMP
static int g_mcts_threads = 4;
#endif

void set_mcts_threads(int threads) {
#ifdef _OPENMP
    if (threads > 0) {
        g_mcts_threads = threads;
    }
#else
    (void)threads;
#endif
}

#include "Engine.hpp"
#include <filesystem>
#include <iostream>
#include <random>
#ifdef _OPENMP
#include <omp.h>
#endif

#define FOURTWENTY 420

using namespace std;

pair<NeuralNet, NeuralNet> trainConnect4(int num_episodes, int mcts_iterations, int epochs, int nn_epochs,
    double learning_rate, double gamma, bool from_scratch, const string& save_dir, const string& base_name,
    const string& init_value_path, const string& init_policy_path) {
    assert(num_episodes > 0);
    assert(mcts_iterations > 0);
    assert(epochs > 0);
    assert(nn_epochs > 0);
    assert(learning_rate > 0);
    assert (gamma > 0 && gamma <= 1);

    // nn architecture
    vector<Layer*> ValueLayers = {
        new ConvLayer(6, 7, 2, 2, RELU),
        new ConvLayer(5, 6, 2, 2, RELU),
        new ConvLayer(4, 5, 2, 2, RELU),
        new DenseLayer(12, 7, RELU),
        new DenseLayer(7, 1, SIGMOID)
    };
    vector<Layer*> PolicyLayers = {
        new ConvLayer(6, 7, 2, 2, RELU),
        new ConvLayer(5, 6, 2, 2, RELU),
        new ConvLayer(4, 5, 2, 2, RELU),
        new DenseLayer(12, 7, SOFTMAX)
    };
    auto ValueNet = NeuralNet(ValueLayers);
    auto PolicyNet = NeuralNet(PolicyLayers);


    // load pretrained models
    if (!from_scratch) {
        if (!init_value_path.empty() && !init_policy_path.empty()) {
            ValueNet = NeuralNet(init_value_path);
            PolicyNet = NeuralNet(init_policy_path);
        } else {
            ValueNet = NeuralNet("models/ValueNet.txt");
            PolicyNet = NeuralNet("models/PolicyNet.txt");
        }
    }

    std::filesystem::path save_path = save_dir;
    bool should_save = !save_dir.empty();
    if (should_save) {
        std::filesystem::create_directories(save_path);
    }

    double best_winrate = -1.0;
    for (int i = 0; i < epochs; ++i) {
        // Self-play to generate training data.
        auto [X, Y_values, Y_policies] = execute_episode(num_episodes, mcts_iterations, ValueNet, PolicyNet);
        if (X.size() == 0) continue;

        auto OldValueNet = ValueNet;
        auto OldPolicyNet = PolicyNet;

        // Train value and policy networks.
        ValueNet.train(X, Y_values, learning_rate, gamma, nn_epochs, X.size(), MEAN_SQUARED_ERROR);
        PolicyNet.train(X, Y_policies, learning_rate, gamma, nn_epochs, X.size(), CROSS_ENTROPY);

        // Evaluate new nets against previous versions.
        Agent Old = Agent(OldValueNet, OldPolicyNet, 10);
        Agent New = Agent(ValueNet, PolicyNet, 10);
        double winrate = New.GetWinrate(Old);

        cout << "Winrate: " << winrate << endl;
        if (winrate < 0.50) {
            ValueNet = OldValueNet;
            PolicyNet = OldPolicyNet;
        }

        if (should_save && !base_name.empty() && winrate >= 0.50 && winrate > best_winrate) {
            best_winrate = winrate;
            auto best_value = save_path / (base_name + "_value.txt");
            auto best_policy = save_path / (base_name + "_policy.txt");
            ValueNet.WriteToFile(best_value.string());
            PolicyNet.WriteToFile(best_policy.string());
        }
        cout << "Epoch " << i << " complete" << endl;
    }
    return {ValueNet, PolicyNet};
}

tuple<vector<vector<double>>, vector<vector<double>>, vector<vector<double>>> execute_episode(int num_episodes, int mcts_iterations, NeuralNet ValueNet, NeuralNet PolicyNet) {
    assert(num_episodes > 0);
    assert(mcts_iterations > 0);

    auto X = vector<vector<double>>();
    auto Y_values = vector<vector<double>>();
    auto Y_policies = vector<vector<double>>();

#ifdef _OPENMP
    omp_set_num_threads(g_mcts_threads);
    bool use_parallel = num_episodes > 1;
#else
    bool use_parallel = false;
#endif

#pragma omp parallel for if(use_parallel) schedule(dynamic) firstprivate(ValueNet, PolicyNet)
    for (int i = 0; i < num_episodes; ++i) {
        std::mt19937 rng(static_cast<unsigned int>(
#ifdef _OPENMP
            (omp_get_thread_num() + 1)
#else
            1
#endif
            * 2654435761u + i));
        std::uniform_real_distribution<double> uniform01(0.0, 1.0);

        auto local_X = vector<vector<double>>();
        auto local_Y_values = vector<vector<double>>();
        auto local_Y_policies = vector<vector<double>>();
        auto local_turns = vector<int>();

        auto b = Board();
        auto root = new MCTS_Node(nullptr, b, 1);
        auto head = root;

        int winner = 0;

        while (1) {
            winner = root->s.check_winner();
            if (winner || root->s.is_full()) break;

            for (int j = 0; j < mcts_iterations; ++j) {
                root->select(ValueNet, PolicyNet);
            }

            // train on MCTS visits
            auto visits = root->N;
            auto policy = vector<double>(7, 0);
            for (int i = 0; i < 7; ++i) {
                policy[i] = (double)visits[i] / root->visits;
            }

            int action = 0;
            double r = uniform01(rng);
            for (int i = 0; i < 7; ++i) {
                r -= policy[i];
                if (r <= 0) {
                    action = i;
                    break;
                }
            }

            if (root->s.heights[action] == 6) {
                winner = -root->s.turn;
                break;
            }

            // Store training targets.
            local_X.push_back(root->s.to_input());
            local_Y_values.push_back({0.0});
            local_turns.push_back(root->s.turn);

            local_Y_policies.push_back(policy);

            root = root->children[action];

        }

        // Assign value targets from the perspective of the player to move.
        for (int j = 0; j < (int) local_Y_values.size(); ++j) {
            if (winner == 0) {
                local_Y_values[j][0] = 0.0;
            } else {
                local_Y_values[j][0] = (winner == local_turns[j]) ? 1.0 : -1.0;
            }
        }

        // print episode and winner
#pragma omp critical
        {
            if (use_parallel) {
#ifdef _OPENMP
                cout << "Thread " << omp_get_thread_num() << " Episode " << i << ": " << winner << endl;
#else
                cout << "Thread 0 Episode " << i << ": " << winner << endl;
#endif
            } else {
                cout << "Episode " << i << ": " << winner << endl;
            }
            root->s.print_board();
        }

        delete head;

#pragma omp critical
        {
            X.insert(X.end(), local_X.begin(), local_X.end());
            Y_values.insert(Y_values.end(), local_Y_values.begin(), local_Y_values.end());
            Y_policies.insert(Y_policies.end(), local_Y_policies.begin(), local_Y_policies.end());
        }
    }
    return {X, Y_values, Y_policies};
}

// function to play a game against the AI
void play_game(NeuralNet ValueNet, NeuralNet PolicyNet) {
    auto agent = Agent(ValueNet, PolicyNet, 3000);
    auto b = Board();
    auto you = Agent();
    you.play(agent, rand() % 2, true);
}

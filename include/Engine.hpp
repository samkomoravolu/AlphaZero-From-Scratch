#pragma once

#include "Board.hpp"
#include "MCTS.hpp"
#include "NeuralNet.hpp"
#include "ConvLayer.hpp"
#include "DenseLayer.hpp"
#include "Agent.hpp"
#include <string>

// Train AlphaZero-style agents for Connect4.
pair<NeuralNet, NeuralNet> trainConnect4(int num_episodes, int mcts_iterations, int epochs, int nn_epochs,
    double learning_rate, double gamma, bool from_scratch = true,
    const string& save_dir = "", const string& base_name = "",
    const string& init_value_path = "", const string& init_policy_path = "");
// Configure OpenMP thread count for MCTS self-play.
void set_mcts_threads(int threads);
// Execute a self-play episode to generate training data.
tuple<vector<vector<double>>, vector<vector<double>>, vector<vector<double>>> execute_episode(int num_episodes, int mcts_iterations, NeuralNet ValueNet, NeuralNet PolicyNet);
// Play a game against the trained agent.
void play_game(NeuralNet ValueNet, NeuralNet PolicyNet);

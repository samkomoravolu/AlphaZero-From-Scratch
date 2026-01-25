#pragma once

#include "MCTS.hpp"
#include "NeuralNet.hpp"
#include "Board.hpp"
#include <iostream>
#include <assert.h>

// Wraps MCTS + policy/value nets (or a human player).
class Agent {
public:
    Agent(NeuralNet ValueNet, NeuralNet PolicyNet, int MCTS_iterations);
    Agent();
    // Query a human player for a move.
    int poke_player(Board b);
    // Select a move using MCTS (or human input).
    int select_move(Board b);
    // Play a game against another agent.
    double play(Agent opponent, bool start_first, bool verbose = false);
    // Estimate winrate over a fixed number of games.
    double GetWinrate(Agent opponent);
private:
    NeuralNet ValueNet;
    NeuralNet PolicyNet;
    int MCTS_iterations;
};

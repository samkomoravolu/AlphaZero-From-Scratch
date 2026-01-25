// Node class to represent the Monte Carlo Tree Search tree.

#pragma once

#include <vector>
#include <set>
#include <cmath>
#include "MCTS.hpp"
#include "NeuralNet.hpp"
#include "Board.hpp"

using namespace std;

class MCTS_Node {
public:
    // Parent node (nullptr for root).
    MCTS_Node *parent;
    // Child nodes per action (columns 0-6).
    vector<MCTS_Node *> children;
    // Mean value estimates per action.
    vector<double> Q;
    // Total visit count for this node.
    int visits;
    // Visit counts per action.
    vector<int> N;
    // Prior probabilities per action from the policy net.
    vector<double> P;
    // Exploration constant.
    double c;
    // Track visited nodes to control expansion.
    set<MCTS_Node*> visited;
    // Game state stored at this node.
    Board s;

    MCTS_Node(MCTS_Node *parent, Board b, double c = sqrt(2), set<MCTS_Node*> visited = {});
    // Perform a selection/expansion/backprop step.
    double select(NeuralNet ValueNet, NeuralNet PolicyNet);
    ~MCTS_Node();
    // test th
};

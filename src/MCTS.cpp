#include <set>
#include <cmath>

#include "MCTS.hpp"

MCTS_Node::MCTS_Node(MCTS_Node *parent, Board b, double c, set<MCTS_Node*> visited) {
    assert(c > 0);

    this->parent = parent;
    this->visits = 0;
    this->visited = visited;
    this->N = vector<int>(7, 0);
    this->Q = vector<double>(7, 0);
    // Initialize uniform policy priors until the policy net is queried.
    this->P = vector<double>(7, 1/7);
    this->children = vector<MCTS_Node*>(7, nullptr);
    this->c = parent ? parent->c : c;
    this->s = b;
}

double MCTS_Node::select(NeuralNet ValueNet, NeuralNet PolicyNet) {
    // Terminal state handling.
    if (s.check_winner()) {
        return -s.check_winner();
    }

    if (s.is_full()) return 0;

    // Expand leaf nodes using the neural nets.
    if (visited.find(this) == visited.end()) {
        visited.insert(this);
        double v = ValueNet.compute_output(s.to_input())[0] * 2 - 1;
        P = PolicyNet.compute_output(s.to_input());
        return -v;
    }

    int best_col = -1;
    double best_u = -INFINITY;

    // Select action by maximizing UCB score.
    for (int col = 0; col < 7; ++col) {
        if (s.heights[col] == 6) continue;
        double u = Q[col] + c * P[col] * sqrt(visits) / (1 + N[col]);
        if (u > best_u) {
            best_u = u;
            best_col = col;
        }
    }

    // Lazily create child nodes as needed.
    if (children[best_col] == nullptr) {
        auto new_board = Board();
        new_board.board = s.board;
        new_board.heights = s.heights;
        new_board.turn = s.turn;
        new_board.Place(best_col);
        children[best_col] = new MCTS_Node(this, new_board, c, visited);
    }

    // Backpropagate value through selected child.
    double v = children[best_col]->select(ValueNet, PolicyNet);
    Q[best_col] = (Q[best_col] * N[best_col] + v) / (N[best_col] + 1);
    visits += 1;
    N[best_col] += 1;
    return -v;
}

MCTS_Node::~MCTS_Node() {
    for (auto child : children) {
        delete child;
    }
}

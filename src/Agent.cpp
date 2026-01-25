#include "Agent.hpp"

Agent::Agent(NeuralNet ValueNet, NeuralNet PolicyNet, int MCTS_iterations) {
    assert(MCTS_iterations >= 1);
    this->ValueNet = ValueNet;
    this->PolicyNet = PolicyNet;
    this->MCTS_iterations = MCTS_iterations;
}

Agent::Agent() {
    // -1 indicates the player is you!
    this->MCTS_iterations = -1;
}

// Prompt the user for a valid column move.
int Agent::poke_player(Board b) {
    int move = -1;
    while (move == -1) {
        cout << "Enter a move: ";
        try {
            cin >> move;
            if (move < 0 || move > 6 || b.heights[move] == 6) {
                cout << "Invalid move!\n" << endl;
                move = -1;
            }
        } catch (...) {
            cout << "Invalid move!\n" << endl;
            move = -1;
        }
    }
    return move;
}

int Agent::select_move(Board b) {
    // If this is a human player, delegate to input.
    if (MCTS_iterations == -1) {
        return poke_player(b);
    }

    // Run MCTS from the current board state.
    MCTS_Node root = MCTS_Node(nullptr, b, 0.8);
    for (int i = 0; i < MCTS_iterations; i++) {
        root.select(ValueNet, PolicyNet);
    }
    // Pick the most-visited action.
    int best_move = -1;
    double best_value = -1;
    for (int i = 0; i < (int) root.children.size(); i++) {
        if (root.N[i] > best_value) {
            best_value = root.N[i];
            best_move = i;
        }
    }
    if (best_move < 0 || best_move > 6) {
        return 0;
    }
    return best_move;
}

double Agent::play(Agent opponent, bool start_first, bool verbose) {
    Board b = Board();

    bool our_turn = start_first;
    while (1) {
        // check if game ended
        if (b.check_winner()) {
            if (verbose) cout << "Player " << (b.turn == 1 ? "O" : "X") << " wins!" << endl;
            return our_turn ? 0 : 1;
        }
        if (b.is_full()) {
            if (verbose) cout << "Tie game!" << endl;
            return 0.5;
        }

        // select and place
        int move = our_turn ? select_move(b) : opponent.select_move(b);
        if (move < 0 || move > 6 || b.heights[move] == 6) {
            if (verbose) cout << "Player " << ((start_first + our_turn) % 2 ? "O" : "X") << " wins!" << endl;
            return our_turn ? 0 : 1;
        }

        b.Place(move);
        if (verbose) b.print_board();
        our_turn = !our_turn;
    }
}

double Agent::GetWinrate(Agent opponent) {
    // Evaluate against an opponent over several games.
    double wins = 0;
    for (int i = 0; i < 10; ++i) {
        wins += play(opponent, i % 2);
    }
    return wins / 10;
}

#pragma once

#include <vector>
#include <assert.h>

using namespace std;

// Connect4 board representation and helper methods.
class Board {
public:
    Board();
    // Place a piece in the given column.
    int Place(int pos);
    // Whether the board is full.
    bool is_full();
    // Returns 1 or -1 for winner, 0 otherwise.
    int check_winner();
    // Flatten board to NN input, from current player's perspective.
    vector<double> to_input();
    // Print an ASCII board to stdout.
    void print_board();
    // board[row][col], row 0 is bottom.
    vector<vector<int>> board;
    // heights[col] tracks number of pieces in each column.
    vector<int> heights;
    // Current player turn: 1 or -1.
    int turn;
};

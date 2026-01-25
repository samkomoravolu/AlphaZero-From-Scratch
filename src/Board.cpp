#include "Board.hpp"
#include <iostream>
#include <cmath>

using namespace std;

Board::Board() {
    // Initialize empty board and column heights.
    this->board = vector<vector<int>>(6, vector<int>(7, 0));
    this->heights = vector<int>(7, 0);

    // 1 is player 1, -1 is player 2
    this->turn = 1;
}

int Board::Place(int col) {
    // Drop a piece into the given column.
    assert(col >= 0 && col < 7);
    board[heights[col]][col] = this->turn;
    heights[col] += 1;
    turn *= -1;
    return 0;
}

bool Board::is_full() {
    // True when all columns are filled.
    for (int i : heights) {
        if (i < 6) return false;
    }
    return true;
}

int Board::check_winner() {
    // Scan all 4-in-a-row patterns.
    assert(this != nullptr);
    assert(board.size() == 6);
    assert(board[0].size() == 7);
    for (int row = 0; row < 6; ++row) {
        for (int col = 0; col < 7; ++col) {
            if (row < 3 && abs(board[row][col] + board[row + 1][col] + board[row + 2][col]
                + board[row + 3][col]) == 4) {
                return board[row][col];
            }
            if (col < 4 && abs(board[row][col] + board[row][col + 1] + board[row][col + 2]
                + board[row][col + 3]) == 4) {
                return board[row][col];
            }
            if (row < 3 && col < 4 && abs(board[row][col] + board[row + 1][col + 1] + board[row + 2][col + 2]
                + board[row + 3][col + 3]) == 4) {
                return board[row][col];
            }
            if (row < 3 && col > 2 && abs(board[row][col] + board[row + 1][col - 1] + board[row + 2][col - 2]
                + board[row + 3][col - 3]) == 4) {
                return board[row][col];
            }
            
        }
    }
    return 0;
}

void Board::print_board() {
    // Print from top row to bottom row.
    for (int row = 5; row >= 0; --row) {
        cout << endl << "|";
        for (int col = 0; col < 7; ++col) {
            cout << (board[row][col] == -1 ? "O" : board[row][col] == 1 ? "X" : " ") << "|";
        }
    }
    cout << endl << endl;
}

vector<double> Board::to_input() {
    // Flatten board, multiplied by current turn for perspective invariance.
    auto input = vector<double>();
    for (const auto& row : board) {
        for (int i : row) {
            input.push_back((double) i * turn);
        }
    }
    return input;
}

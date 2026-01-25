# AlphaZero-From-Scratch

From-scratch neural networks in C++ with backpropagation and SGD, plus an AlphaZero-style MCTS agent for Connect4.

## Features
- Fully connected and convolutional layers with configurable activations.
- Backpropagation + SGD training loop.
- Cross-entropy and MSE losses.
- Banknote classifier (CSV dataset).
- Simple CNN training on MNIST-format IDX data.
- AlphaZero-style self-play for Connect4 with value and policy networks.

## Project Layout
- `src/`: Core NN, training, and Connect4/MCTS implementation.
- `include/`: Public headers for the NN and Connect4 engine.
- `data/banknote/`: Banknote dataset used in the PoC classifier.
- `data/mnist/`: MNIST-format image/label data (IDX files).
- `models/`: Saved models and experiment runs.
- `tools/`: Small utilities (e.g., model comparisons).

## Build
This project uses a simple Makefile (GCC/MinGW or similar toolchain):
```
make
```
The executable is placed in `bin/` as `driver.exe`.

## Run
```
bin/driver.exe banknote
bin/driver.exe mnist
bin/driver.exe connect4-train [run_index]
bin/driver.exe connect4-play
```

### Modes
- `banknote`: Trains a small dense network on `data/banknote/BankNote_Authentication.csv`.
- `mnist`: Trains a simple CNN on MNIST IDX data under `data/mnist/`.
- `connect4-train`: Runs AlphaZero-style self-play and trains value/policy nets.
  - Optional `run_index` starts from an existing run in `models/connect4/connect4_<N>/`.
- `connect4-play`: Loads the latest Connect4 run from `models/connect4/` and plays a game.

## Models and Runs
Each training run creates a new folder under `models/<task>/<task>_<N>/`.
Examples:
- `models/banknote/banknote_3/banknote_3.txt`
- `models/mnist/mnist_5/mnist_5.txt`
- `models/connect4/connect4_4/connect4_4_value.txt`
- `models/connect4/connect4_4/connect4_4_policy.txt`

## Neural Network Details
### Layers
- **DenseLayer**: Fully connected, optional bias, configurable activation.
- **ConvLayer**: Single-kernel 2D convolution (no pooling).

### Activations
- `LINEAR`, `RELU`, `SIGMOID`, `TANH`, `SOFTMAX`

### Losses
- **Cross-Entropy (`CROSS_ENTROPY`)**
  - Used for classification (policy net and MNIST/banknote classification).
  - For softmax + cross-entropy, the gradient uses `output - target`.
- **Mean Squared Error (`MEAN_SQUARED_ERROR`)**
  - Used for regression-style targets (value net).

### Training Loop
- Mini-batch sampling with replacement.
- Gradients are accumulated per batch and applied via SGD.
- For CE classification, logs both `loss` and `acc`.

## Connect4 / AlphaZero Pipeline
1. **Self-play** with MCTS to generate `(state, policy, value)` targets.
2. **Policy net** trained on MCTS visit distributions.
3. **Value net** trained on final game outcomes (win/loss/draw).
4. New networks are evaluated against previous ones.
5. Best model for each run is saved.

## Notes
- The implementation is intentionally minimal to make the math visible.
- Expect noisy metrics early in Connect4 training; MCTS targets are stochastic.
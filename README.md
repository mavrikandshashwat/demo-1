# Learning Machine Learning

This is my practice repository for learning machine learning. I'm starting with a small neural network built from scratch so I can see how predictions, errors, and weight updates fit together before using a framework.

## First project: A neural network that learns XOR

XOR outputs `1` when its two inputs are different and `0` when they're the same. A single linear decision boundary can't separate these four examples, so this network uses a hidden layer to learn a nonlinear boundary.

Run the example with Python 3. No third-party packages are needed:

```sh
python3 neural_network.py
```

The script prints the training loss and then the predicted probabilities and classes for all four inputs. These are the same examples the network trained on, so the output shows whether it learned the XOR truth table, not how well it generalizes to new data.

## How it works

1. **Forward pass:** Two inputs feed four hidden neurons, then one output neuron. Both layers use the sigmoid activation.
2. **Loss:** Mean squared error measures the difference between the predicted probabilities and the expected outputs.
3. **Backpropagation:** The chain rule tells us how much each weight and bias contributes to the error.
4. **Gradient descent:** After each example, the network adjusts its weights and biases to reduce that example's error.

Try changing the learning rate or training for fewer epochs and watching how the loss and predictions change.

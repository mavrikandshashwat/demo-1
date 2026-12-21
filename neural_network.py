"""Train a small neural network on XOR using only the standard library."""

import math
import random


XOR = [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 0)]


def sigmoid(x):
    # Use exp(-abs(x)) to avoid overflow for large negative inputs.
    z = math.exp(-abs(x))
    return 1 / (1 + z) if x >= 0 else z / (1 + z)


class NeuralNetwork:
    def __init__(self, hidden_size=4, seed=42):
        rng = random.Random(seed)
        self.hidden_weights = [[rng.uniform(-1, 1) for _ in range(2)]
                               for _ in range(hidden_size)]
        self.hidden_biases = [0.0] * hidden_size
        self.output_weights = [rng.uniform(-1, 1) for _ in range(hidden_size)]
        self.output_bias = 0.0

    def forward(self, inputs):
        hidden = [sigmoid(sum(w * x for w, x in zip(weights, inputs)) + bias)
                  for weights, bias in zip(self.hidden_weights, self.hidden_biases)]
        prediction = sigmoid(sum(w * h for w, h in zip(self.output_weights, hidden))
                             + self.output_bias)
        return hidden, prediction

    def train_step(self, inputs, target, learning_rate):
        hidden, prediction = self.forward(inputs)
        # Differentiate squared error, then multiply by the sigmoid derivative.
        output_delta = 2 * (prediction - target) * prediction * (1 - prediction)

        for i, activation in enumerate(hidden):
            # Backpropagate using the output weight before changing it.
            hidden_delta = output_delta * self.output_weights[i] * activation * (1 - activation)
            for j, value in enumerate(inputs):
                self.hidden_weights[i][j] -= learning_rate * hidden_delta * value
            self.hidden_biases[i] -= learning_rate * hidden_delta
            self.output_weights[i] -= learning_rate * output_delta * activation
        self.output_bias -= learning_rate * output_delta


def main():
    network = NeuralNetwork()
    learning_rate = 0.5
    epochs = 5000
    for epoch in range(1, epochs + 1):
        for inputs, target in XOR:
            network.train_step(inputs, target, learning_rate)
        if epoch == 1 or epoch % 1000 == 0:
            loss = sum((network.forward(x)[1] - y) ** 2 for x, y in XOR) / len(XOR)
            print(f"Epoch {epoch:4d} | Mean squared error: {loss:.4f}")

    print("\nXOR predictions:")
    for inputs, target in XOR:
        _, probability = network.forward(inputs)
        label = int(probability >= 0.5)
        print(f"{inputs} -> {probability:.3f} | class: {label} | expected: {target}")


if __name__ == "__main__":
    main()

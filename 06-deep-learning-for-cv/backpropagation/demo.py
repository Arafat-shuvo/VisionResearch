"""A tiny one-neuron sigmoid network with manual NumPy backpropagation."""
import numpy as np

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))

def main():
    x = np.array([[0.2, 0.7]], dtype=np.float64)
    target = np.array([[1.0]])
    w = np.array([[0.4], [-0.3]])
    b = np.array([[0.1]])
    z = x @ w + b
    pred = sigmoid(z)
    loss = 0.5 * float((pred - target) ** 2)
    dz = (pred - target) * pred * (1 - pred)
    dw = x.T @ dz
    db = dz
    print("Prediction:", float(pred), "loss:", loss)
    print("Gradient dW:", dw.ravel(), "db:", float(db))
    print("Apply gradient descent: W -= learning_rate * dW")

if __name__ == "__main__":
    main()

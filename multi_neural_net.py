import numpy as np


def relu(x):
    return np.maximum(0, x)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def neural_network(x, y):
    n = len(x)

    W1 = np.random.randn(3)
    b1 = np.zeros(3)

    W2 = np.random.randn(3)
    b2 = 0

    lr = 0.01

    for i in range(500):
        z1 = W1 * x[:, None] + b1
        h = relu(z1)

        z2 = np.sum(h * W2, axis=1) + b2
        y_pred = sigmoid(z2)

        error = y_pred - y

        dW2 = np.sum(h * error[:, None], axis=0)
        db2 = np.sum(error)

        dh = error[:, None] * W2
        dz1 = dh * (z1 > 0)

        dW1 = np.sum(dz1 * x[:, None], axis=0)
        db1 = np.sum(dz1, axis=0)

        W2 -= lr * dW2
        b2 -= lr * db2
        W1 -= lr * dW1
        b1 -= lr * db1

        if i % 50 == 0:
            loss = -np.mean(
                y * np.log(y_pred + 1e-9) + (1 - y) * np.log(1 - y_pred + 1e-9)
            )
            print(i, loss)
    print(W1, W2, b1, b2)
    return W1, W2, b1, b2


x = np.array([-2, -1, 0, 1, 2])
y = np.array([1, 0, 0, 0, 1])

w1, w2, b1, b2 = neural_network(x, y)
# a = int(input("enter a number"))
a = np.array([2, 3, -1.4, 0])
z1 = w1 * a[:, None] + b1
h = relu(z1)

z2 = np.sum(h * w2, axis=1) + b2
y_pred = sigmoid(z2)

print(y_pred)

import numpy as np


def relu(x):
    return np.maximum(x, 0)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def neural_Network(x, y):
    w1 = np.random.randn()
    w3 = np.random.randn()
    b1 = 0
    b2 = 0
    lr = 0.01
    for i in range(500):
        z_linear = w1 * x + b1
        z = relu(z_linear)
        pred_y = sigmoid(w3 * z + b2)

        error = pred_y - y

        dw3 = np.sum(error * z)
        db2 = np.sum(error)

        dz = z_linear > 0
        loss = error * w3 * dz

        dw1 = np.sum(loss * x)
        db1 = np.sum(loss)
        w3 -= lr * dw3
        w1 -= lr * dw1
        b1 -= lr * db1
        b2 -= lr * db2
        print(pred_y)
    print(w1, w3, b1, b2)
    return w1, w3, b1, b2


x = np.array([1, 2, 3, 4, 5, 6])
y = np.array([0, 0, 0, 1, 1, 1])
neural_Network(x, y)

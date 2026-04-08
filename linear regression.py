import numpy as np
import matplotlib.pyplot as plt


def gradient_descent(x, y):
    w1 = 0
    w2 = 1
    w3 = 1
    b = 0
    x2 = x * x
    x3 = x * x * x
    lr = 0.01
    n = len(x)

    for i in range(300):
        y_pred = (w1 * x) + (w2 * x2) + (w3 * x3) + b

        dw1 = (2 / n) * np.sum(x * (y_pred - y))
        dw2 = (2 / n) * np.sum(x2 * (y_pred - y))
        dw3 = (2 / n) * np.sum(x3 * (y_pred - y))
        db = (2 / n) * np.sum(y_pred - y)

        w1 = w1 - lr * dw1
        w2 = w2 - lr * dw2
        w3 = w3 - lr * dw3
        b = b - lr * db

        if i % 30 == 0:
            loss = np.mean((y - y_pred) ** 2)
            print(f"Iter {i}: Loss={loss}, w1={w1}, w2={w2},b={b}")

    plt.scatter(x, y)
    plt.plot(x, w1 * x + w2 * x2 + w3 * x3 + b)
    plt.show()
    return w1, w2, w3, b


# x = np.array([1, 2, 3, 4, 5])
# y = np.array([3, 5, 7, 9, 11])
x = np.array([-2, -1, 0, 1, 2])
y = np.array([-8, 1, 0, 1, 8])
w1, w2, w3, b = gradient_descent(x, y)
print("Final:", w1, w2, b)
inp = int(input("enter the number"))
print((w1 * inp) + (w2 * (inp * inp)) + (w3 * (inp * inp * inp)) + b)

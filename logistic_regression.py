import numpy as np
import matplotlib.pyplot as plt

# z=wx+b
# sigmoid(z)=1/1+e^-z
pred = False


def logisticRegression(x, y):
    w = 0
    w2 = 1
    b = 0
    x2 = x * x
    lr = 0.01
    n = len(x)
    for i in range(2000):
        z = (w * x) + (w2 * x2) + b
        y_pred = 1 / (1 + np.exp(-z))

        lw = 1 / n * (np.sum(x * (y_pred - y)))
        lw2 = 1 / n * (np.sum(x2 * (y_pred - y)))
        lb = 1 / n * (np.sum((y_pred - y)))

        w = w - lr * lw
        w2 = w2 - lr * lw2
        b = b - lr * lb

        if i % 10 == 0:
            loss = -np.mean(y * np.log(y_pred) + (1 - y) * np.log(1 - y_pred))
            print(i, loss)
    return w, w2, b


x = np.array([1, 2, 3, 4, 5, 6])
y = np.array([0, 0, 0, 1, 1, 1])

x = (x - np.mean(x)) / np.std(x)
x2 = x * x
w, w2, b = logisticRegression(x, y)

z = (w * x) + (w2 * x2) + b
probs = 1 / (1 + np.exp(-z))
preds = (probs >= 0.5).astype(int)

print("Probabilities:", probs)
print("Predictions:", preds)

plt.scatter(x, y)
plt.plot(x, probs)
plt.show()

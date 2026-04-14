"""
Day 1 — Solution: Linear Regression with Gradient Descent

The model computes y_hat = Xw + b. The MSE gradient w.r.t. w is
-(2/n) X^T (y - y_hat), and w.r.t. b is -(2/n) sum(y - y_hat).

Each iteration: compute predictions, compute the residual (y - y_hat),
use it to get gradients, update parameters.

Time:  O(n_iters * n * d) — each iteration is a matrix-vector product
Space: O(n + d)
"""

import numpy as np


class LinearRegressionGD:
    def __init__(self, lr=0.01, n_iters=1000):
        self.lr = lr
        self.n_iters = n_iters
        self.weights = None
        self.bias = None
        self.loss_history = []

    def fit(self, X, y):
        n, d = X.shape
        self.weights = np.zeros(d)
        self.bias = 0.0
        self.loss_history = []

        for _ in range(self.n_iters):
            y_hat = X @ self.weights + self.bias
            residual = y - y_hat

            mse = np.mean(residual ** 2)
            self.loss_history.append(mse)

            dw = -(2 / n) * (X.T @ residual)
            db = -(2 / n) * np.sum(residual)

            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def predict(self, X):
        return X @ self.weights + self.bias


# ─── Tests ───────────────────────────────────────────────────────────────────

def _generate_linear_data(n=200, d=3, noise=0.1, seed=42):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, d)
    w_true = np.array([2.0, -1.0, 0.5])
    b_true = 3.0
    y = X @ w_true + b_true + noise * rng.randn(n)
    return X, y, w_true, b_true


def test_convergence():
    X, y, w_true, b_true = _generate_linear_data()
    model = LinearRegressionGD(lr=0.1, n_iters=500)
    model.fit(X, y)
    assert model.loss_history[-1] < model.loss_history[0]
    assert model.loss_history[-1] < 0.05


def test_weights_close():
    X, y, w_true, b_true = _generate_linear_data()
    model = LinearRegressionGD(lr=0.1, n_iters=1000)
    model.fit(X, y)
    assert np.allclose(model.weights, w_true, atol=0.15)
    assert abs(model.bias - b_true) < 0.15


def test_predictions():
    X, y, _, _ = _generate_linear_data()
    model = LinearRegressionGD(lr=0.1, n_iters=1000)
    model.fit(X, y)
    y_pred = model.predict(X)
    assert y_pred.shape == y.shape
    mse = np.mean((y - y_pred) ** 2)
    assert mse < 0.05


def test_single_feature():
    rng = np.random.RandomState(0)
    X = rng.randn(100, 1)
    y = 3.0 * X.squeeze() + 1.0 + 0.05 * rng.randn(100)
    model = LinearRegressionGD(lr=0.1, n_iters=500)
    model.fit(X, y)
    assert abs(model.weights[0] - 3.0) < 0.2
    assert abs(model.bias - 1.0) < 0.2


if __name__ == "__main__":
    tests = [test_convergence, test_weights_close, test_predictions, test_single_feature]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print("Done.")

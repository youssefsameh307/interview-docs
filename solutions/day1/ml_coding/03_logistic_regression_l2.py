"""
Day 1 — Solution: Logistic Regression + L2 Regularization

The only difference from vanilla logistic regression:
- Loss adds:     lambda * ||w||^2
- Gradient adds:  2 * lambda * w

The bias is not regularized.

That's it. The reason it's one line is that d/dw(lambda * w^T w) = 2*lambda*w,
which is additive and independent of the data.
"""

import numpy as np


class LogisticRegressionL2:
    def __init__(self, lr=0.1, n_iters=1000, reg_lambda=0.1):
        self.lr = lr
        self.n_iters = n_iters
        self.reg_lambda = reg_lambda
        self.weights = None
        self.bias = None
        self.loss_history = []

    def _sigmoid(self, z):
        pos = z >= 0
        result = np.empty_like(z, dtype=float)
        result[pos] = 1 / (1 + np.exp(-z[pos]))
        exp_z = np.exp(z[~pos])
        result[~pos] = exp_z / (1 + exp_z)
        return result

    def fit(self, X, y):
        n, d = X.shape
        self.weights = np.zeros(d)
        self.bias = 0.0
        self.loss_history = []

        for _ in range(self.n_iters):
            z = X @ self.weights + self.bias
            y_hat = self._sigmoid(z)

            # Stable BCE + L2 penalty
            bce = np.mean(np.maximum(z, 0) - y * z + np.log1p(np.exp(-np.abs(z))))
            l2_penalty = self.reg_lambda * np.sum(self.weights ** 2)
            self.loss_history.append(bce + l2_penalty)

            # Gradients — the only change is + 2*lambda*w
            dw = (1 / n) * (X.T @ (y_hat - y)) + 2 * self.reg_lambda * self.weights
            db = (1 / n) * np.sum(y_hat - y)

            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def predict_proba(self, X):
        z = X @ self.weights + self.bias
        return self._sigmoid(z)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(float)


# ─── Tests ───────────────────────────────────────────────────────────────────

def _generate_binary_data(n=300, d=2, seed=42):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, d)
    w_true = np.array([2.0, -1.5])
    b_true = 0.5
    z = X @ w_true + b_true
    prob = 1 / (1 + np.exp(-z))
    y = (rng.rand(n) < prob).astype(float)
    return X, y


def test_convergence():
    X, y = _generate_binary_data()
    model = LogisticRegressionL2(lr=0.1, n_iters=500, reg_lambda=0.01)
    model.fit(X, y)
    assert model.loss_history[-1] < model.loss_history[0]


def test_regularization_shrinks_weights():
    X, y = _generate_binary_data()
    unreg = LogisticRegressionL2(lr=0.1, n_iters=1000, reg_lambda=0.0)
    unreg.fit(X, y)
    reg = LogisticRegressionL2(lr=0.1, n_iters=1000, reg_lambda=1.0)
    reg.fit(X, y)
    assert np.linalg.norm(reg.weights) < np.linalg.norm(unreg.weights)


def test_strong_regularization_near_zero():
    X, y = _generate_binary_data()
    model = LogisticRegressionL2(lr=0.01, n_iters=1000, reg_lambda=100.0)
    model.fit(X, y)
    assert np.linalg.norm(model.weights) < 0.1


def test_still_accurate():
    X, y = _generate_binary_data()
    model = LogisticRegressionL2(lr=0.5, n_iters=2000, reg_lambda=0.01)
    model.fit(X, y)
    preds = model.predict(X)
    accuracy = np.mean(preds == y)
    assert accuracy > 0.8


if __name__ == "__main__":
    tests = [test_convergence, test_regularization_shrinks_weights,
             test_strong_regularization_near_zero, test_still_accurate]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print("Done.")

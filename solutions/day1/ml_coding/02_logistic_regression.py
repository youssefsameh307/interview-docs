"""
Day 1 — Solution: Logistic Regression

The model: y_hat = sigmoid(Xw + b)
Loss: binary cross-entropy, computed from logits for stability.
Gradient: (1/n) * X^T(y_hat - y) — same structure as linear regression.

The stable sigmoid splits on the sign of z to avoid overflow in exp.
The stable loss uses: max(z,0) - y*z + log(1 + exp(-|z|)).
"""

import numpy as np


class LogisticRegression:
    def __init__(self, lr=0.1, n_iters=1000):
        self.lr = lr
        self.n_iters = n_iters
        self.weights = None
        self.bias = None
        self.loss_history = []

    def _sigmoid(self, z):
        # Stable sigmoid: avoid exp of large positive numbers
        pos = z >= 0
        result = np.empty_like(z, dtype=float)
        result[pos] = 1 / (1 + np.exp(-z[pos]))
        exp_z = np.exp(z[~pos])
        result[~pos] = exp_z / (1 + exp_z)
        return result

    def _compute_loss(self, z, y):
        # Stable BCE from logits: max(z,0) - y*z + log(1 + exp(-|z|))
        return np.mean(np.maximum(z, 0) - y * z + np.log1p(np.exp(-np.abs(z))))

    def fit(self, X, y):
        n, d = X.shape
        self.weights = np.zeros(d)
        self.bias = 0.0
        self.loss_history = []

        for _ in range(self.n_iters):
            z = X @ self.weights + self.bias
            y_hat = self._sigmoid(z)

            loss = self._compute_loss(z, y)
            self.loss_history.append(loss)

            dw = (1 / n) * (X.T @ (y_hat - y))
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
    model = LogisticRegression(lr=0.1, n_iters=500)
    model.fit(X, y)
    assert model.loss_history[-1] < model.loss_history[0]


def test_accuracy():
    X, y = _generate_binary_data()
    model = LogisticRegression(lr=0.5, n_iters=2000)
    model.fit(X, y)
    preds = model.predict(X)
    accuracy = np.mean(preds == y)
    assert accuracy > 0.8


def test_probabilities_valid():
    X, y = _generate_binary_data()
    model = LogisticRegression(lr=0.1, n_iters=500)
    model.fit(X, y)
    proba = model.predict_proba(X)
    assert np.all(proba >= 0) and np.all(proba <= 1)


def test_numerical_stability():
    X = np.array([[100.0], [-100.0], [0.0]])
    y = np.array([1.0, 0.0, 1.0])
    model = LogisticRegression(lr=0.01, n_iters=100)
    model.fit(X, y)
    assert not np.any(np.isnan(model.loss_history))
    assert not np.any(np.isinf(model.loss_history))


def test_predict_shape():
    X, y = _generate_binary_data()
    model = LogisticRegression(lr=0.1, n_iters=100)
    model.fit(X, y)
    assert model.predict(X).shape == y.shape
    assert model.predict_proba(X).shape == y.shape


if __name__ == "__main__":
    tests = [test_convergence, test_accuracy, test_probabilities_valid,
             test_numerical_stability, test_predict_shape]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print("Done.")

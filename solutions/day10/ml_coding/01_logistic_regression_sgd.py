"""
Day 10 — Solution: Logistic Regression with Mini-Batch SGD

Binary logistic regression: sigmoid + BCE + gradient is (ŷ - y) times input.
Multi-class: softmax + categorical CE + same (ŷ - y) gradient identity.

The L2 penalty adds λ*w to the gradient — weight decay. This is one line
of code but the reason it works is that it constrains the parameter space,
trading a small bias increase for a large variance decrease.

Mini-batch SGD: shuffle, split into batches, update after each batch.
The batch size controls the noise in the gradient estimate. Smaller batches
= more noise = implicit regularization (the noise helps escape sharp minima).
Larger batches = less noise = faster convergence but possibly to worse minima.
"""

import numpy as np


def sigmoid(z):
    """
    Numerically stable sigmoid.

    For z >= 0: 1 / (1 + exp(-z))
    For z < 0:  exp(z) / (1 + exp(z))

    Both are mathematically identical, but the second form avoids
    overflow in exp(-z) when z is very negative.
    """
    out = np.zeros_like(z, dtype=float)
    pos = z >= 0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_z = np.exp(z[neg])
    out[neg] = exp_z / (1.0 + exp_z)
    return out


def binary_cross_entropy(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-12, 1.0 - 1e-12)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


def softmax(z):
    z_shift = z - np.max(z, axis=-1, keepdims=True)
    exp_z = np.exp(z_shift)
    return exp_z / np.sum(exp_z, axis=-1, keepdims=True)


def categorical_cross_entropy(y_onehot, y_pred):
    y_pred = np.clip(y_pred, 1e-12, 1.0)
    return -np.mean(np.sum(y_onehot * np.log(y_pred), axis=1))


class BinaryLogisticRegression:
    def __init__(self, d, lr=0.1, reg=0.01):
        self.w = np.zeros(d)
        self.b = 0.0
        self.lr = lr
        self.reg = reg

    def predict_proba(self, X):
        return sigmoid(X @ self.w + self.b)

    def fit(self, X, y, epochs=100, batch_size=32, seed=42):
        rng = np.random.RandomState(seed)
        N = X.shape[0]
        losses = []

        for epoch in range(epochs):
            # Shuffle
            idx = rng.permutation(N)
            X_shuf = X[idx]
            y_shuf = y[idx]

            epoch_loss = 0.0
            n_batches = 0

            for start in range(0, N, batch_size):
                end = min(start + batch_size, N)
                X_b = X_shuf[start:end]
                y_b = y_shuf[start:end]
                B = X_b.shape[0]

                # Forward
                y_hat = sigmoid(X_b @ self.w + self.b)

                # Loss (for tracking)
                epoch_loss += binary_cross_entropy(y_b, y_hat) * B

                # Gradients
                error = y_hat - y_b                     # (B,)
                dw = (X_b.T @ error) / B + self.reg * self.w
                db = np.mean(error)

                # Update
                self.w -= self.lr * dw
                self.b -= self.lr * db
                n_batches += 1

            losses.append(epoch_loss / N)

        return losses

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


class MulticlassLogisticRegression:
    def __init__(self, d, K, lr=0.1, reg=0.01):
        self.W = np.zeros((d, K))
        self.b = np.zeros(K)
        self.lr = lr
        self.reg = reg

    def predict_proba(self, X):
        return softmax(X @ self.W + self.b)

    def fit(self, X, y_onehot, epochs=100, batch_size=32, seed=42):
        rng = np.random.RandomState(seed)
        N = X.shape[0]
        losses = []

        for epoch in range(epochs):
            idx = rng.permutation(N)
            X_shuf = X[idx]
            y_shuf = y_onehot[idx]

            epoch_loss = 0.0

            for start in range(0, N, batch_size):
                end = min(start + batch_size, N)
                X_b = X_shuf[start:end]
                y_b = y_shuf[start:end]
                B = X_b.shape[0]

                # Forward
                y_hat = softmax(X_b @ self.W + self.b)

                # Loss
                epoch_loss += categorical_cross_entropy(y_b, y_hat) * B

                # Gradients: the softmax + CE gradient identity
                error = y_hat - y_b                          # (B, K)
                dW = (X_b.T @ error) / B + self.reg * self.W  # (d, K)
                db = np.mean(error, axis=0)                    # (K,)

                # Update
                self.W -= self.lr * dW
                self.b -= self.lr * db

            losses.append(epoch_loss / N)

        return losses

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)


# ─── Helpers ─────────────────────────────────────────────────────────────────

def to_onehot(y, K):
    N = len(y)
    oh = np.zeros((N, K))
    oh[np.arange(N), y] = 1.0
    return oh


# ─── Tests ───────────────────────────────────────────────────────────────────

def test_sigmoid_basic():
    z = np.array([0.0, 100.0, -100.0])
    s = sigmoid(z)
    assert np.allclose(s[0], 0.5), f"sigmoid(0) should be 0.5, got {s[0]}"
    assert s[1] > 0.999, f"sigmoid(100) should be ~1, got {s[1]}"
    assert s[2] < 0.001, f"sigmoid(-100) should be ~0, got {s[2]}"


def test_sigmoid_stability():
    z = np.array([500.0, -500.0, 1000.0, -1000.0])
    s = sigmoid(z)
    assert not np.any(np.isnan(s)), "sigmoid should not produce NaN"
    assert not np.any(np.isinf(s)), "sigmoid should not produce Inf"


def test_bce_perfect():
    y = np.array([1.0, 0.0, 1.0])
    y_pred = np.array([0.999, 0.001, 0.999])
    loss = binary_cross_entropy(y, y_pred)
    assert loss < 0.01, f"Near-perfect predictions should give near-zero loss, got {loss}"


def test_bce_bad():
    y = np.array([1.0, 0.0])
    y_pred = np.array([0.001, 0.999])
    loss = binary_cross_entropy(y, y_pred)
    assert loss > 5.0, f"Wrong predictions should give high loss, got {loss}"


def test_softmax_sums_to_one():
    z = np.array([[1.0, 2.0, 3.0], [10.0, 1.0, 0.1]])
    s = softmax(z)
    assert s.shape == (2, 3)
    assert np.allclose(s.sum(axis=1), 1.0), "Softmax rows should sum to 1"


def test_softmax_stability():
    z = np.array([[1000.0, 1001.0, 999.0]])
    s = softmax(z)
    assert not np.any(np.isnan(s)), "Softmax should handle large inputs"
    assert np.allclose(s.sum(axis=1), 1.0)


def test_binary_fit_separable():
    np.random.seed(42)
    N = 100
    X0 = np.random.randn(N, 2) + np.array([-2, 0])
    X1 = np.random.randn(N, 2) + np.array([2, 0])
    X = np.vstack([X0, X1])
    y = np.array([0] * N + [1] * N, dtype=float)

    model = BinaryLogisticRegression(d=2, lr=0.1, reg=0.001)
    losses = model.fit(X, y, epochs=200, batch_size=32)

    assert losses[-1] < losses[0], "Loss should decrease during training"

    preds = model.predict(X)
    acc = np.mean(preds == y)
    assert acc > 0.90, f"Expected >90% accuracy on separable data, got {acc:.2f}"


def test_binary_loss_decreases():
    np.random.seed(7)
    N = 200
    X = np.random.randn(N, 5)
    w_true = np.array([1, -1, 0.5, 0, 0])
    y = (sigmoid(X @ w_true) > 0.5).astype(float)

    model = BinaryLogisticRegression(d=5, lr=0.05, reg=0.01)
    losses = model.fit(X, y, epochs=100, batch_size=32)

    early = np.mean(losses[:10])
    late = np.mean(losses[-10:])
    assert late < early, f"Loss should decrease: early avg {early:.4f} vs late avg {late:.4f}"


def test_multiclass_separable():
    np.random.seed(42)
    N = 60
    c0 = np.random.randn(N, 2) + np.array([0, 0])
    c1 = np.random.randn(N, 2) + np.array([6, 0])
    c2 = np.random.randn(N, 2) + np.array([0, 6])
    X = np.vstack([c0, c1, c2])
    y = np.array([0] * N + [1] * N + [2] * N)
    y_oh = to_onehot(y, 3)

    model = MulticlassLogisticRegression(d=2, K=3, lr=0.1, reg=0.001)
    losses = model.fit(X, y_oh, epochs=300, batch_size=32)

    assert losses[-1] < losses[0], "Loss should decrease"

    preds = model.predict(X)
    acc = np.mean(preds == y)
    assert acc > 0.90, f"Expected >90% on separable clusters, got {acc:.2f}"


def test_multiclass_loss_decreases():
    np.random.seed(123)
    N = 100
    X = np.random.randn(N, 4)
    y = np.random.randint(0, 3, N)
    y_oh = to_onehot(y, 3)

    model = MulticlassLogisticRegression(d=4, K=3, lr=0.05, reg=0.01)
    losses = model.fit(X, y_oh, epochs=200, batch_size=16)

    early = np.mean(losses[:20])
    late = np.mean(losses[-20:])
    assert late < early, f"Loss should decrease: early {early:.4f} vs late {late:.4f}"


def test_regularization_shrinks_weights():
    np.random.seed(42)
    N = 100
    X = np.random.randn(N, 3)
    y = (X[:, 0] > 0).astype(float)

    model_low = BinaryLogisticRegression(d=3, lr=0.1, reg=0.001)
    model_high = BinaryLogisticRegression(d=3, lr=0.1, reg=1.0)
    model_low.fit(X, y, epochs=200, batch_size=32)
    model_high.fit(X, y, epochs=200, batch_size=32)

    norm_low = np.linalg.norm(model_low.w)
    norm_high = np.linalg.norm(model_high.w)
    assert norm_high < norm_low, \
        f"Higher reg should give smaller weights: ||w_high||={norm_high:.4f} vs ||w_low||={norm_low:.4f}"


if __name__ == "__main__":
    tests = [test_sigmoid_basic, test_sigmoid_stability,
             test_bce_perfect, test_bce_bad,
             test_softmax_sums_to_one, test_softmax_stability,
             test_binary_fit_separable, test_binary_loss_decreases,
             test_multiclass_separable, test_multiclass_loss_decreases,
             test_regularization_shrinks_weights]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print("Done.")

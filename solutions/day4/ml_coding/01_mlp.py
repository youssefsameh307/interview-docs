"""
Day 4 — Solution: 2-Layer MLP from Scratch

Forward pass stores the intermediates needed by backward. Backward computes
gradients using the chain rule, walking the computational graph in reverse.

The softmax + cross-entropy gradient simplifies to (ŷ - y), which is both
elegant and numerically stable — you never need to form the full softmax
Jacobian.

Weight shapes:
  W1: (d_in, d_hidden)    b1: (d_hidden,)
  W2: (d_hidden, d_out)   b2: (d_out,)

Gradient shapes match their corresponding parameters.

Time per step:  O(N * d_in * d_hidden + N * d_hidden * d_out)  — dominated by matmuls
Space:          O(N * d_hidden) for the cache
"""

import numpy as np


class MLP:
    def __init__(self, d_in, d_hidden, d_out, lr=0.01):
        self.lr = lr
        # He initialization
        self.W1 = np.random.randn(d_in, d_hidden) * np.sqrt(2.0 / d_in)
        self.b1 = np.zeros(d_hidden)
        self.W2 = np.random.randn(d_hidden, d_out) * np.sqrt(2.0 / d_hidden)
        self.b2 = np.zeros(d_out)
        self.cache = {}
        self.grads = {}

    def _softmax(self, z):
        z_shift = z - z.max(axis=1, keepdims=True)
        exp_z = np.exp(z_shift)
        return exp_z / exp_z.sum(axis=1, keepdims=True)

    def forward(self, X):
        z1 = X @ self.W1 + self.b1           # (N, d_hidden)
        a1 = np.maximum(0, z1)                # ReLU
        z2 = a1 @ self.W2 + self.b2           # (N, d_out)
        y_hat = self._softmax(z2)

        self.cache = {'X': X, 'z1': z1, 'a1': a1, 'z2': z2, 'y_hat': y_hat}
        return y_hat

    def _cross_entropy_loss(self, y_hat, y_onehot):
        N = y_hat.shape[0]
        y_hat_clipped = np.clip(y_hat, 1e-12, 1.0)
        return -np.sum(y_onehot * np.log(y_hat_clipped)) / N

    def backward(self, y_onehot):
        X = self.cache['X']
        z1 = self.cache['z1']
        a1 = self.cache['a1']
        y_hat = self.cache['y_hat']
        N = X.shape[0]

        # Output layer
        dz2 = y_hat - y_onehot                   # (N, d_out)
        dW2 = a1.T @ dz2 / N                     # (d_hidden, d_out)
        db2 = dz2.mean(axis=0)                    # (d_out,)

        # Hidden layer
        da1 = dz2 @ self.W2.T                     # (N, d_hidden)
        dz1 = da1 * (z1 > 0).astype(float)        # ReLU derivative
        dW1 = X.T @ dz1 / N                       # (d_in, d_hidden)
        db1 = dz1.mean(axis=0)                     # (d_hidden,)

        self.grads = {'W1': dW1, 'b1': db1, 'W2': dW2, 'b2': db2}

    def update(self):
        self.W1 -= self.lr * self.grads['W1']
        self.b1 -= self.lr * self.grads['b1']
        self.W2 -= self.lr * self.grads['W2']
        self.b2 -= self.lr * self.grads['b2']

    def train_step(self, X, y_onehot):
        y_hat = self.forward(X)
        loss = self._cross_entropy_loss(y_hat, y_onehot)
        self.backward(y_onehot)
        self.update()
        return loss

    def predict(self, X):
        y_hat = self.forward(X)
        return np.argmax(y_hat, axis=1)


# ─── Helpers ─────────────────────────────────────────────────────────────────

def to_onehot(y, K):
    N = len(y)
    oh = np.zeros((N, K))
    oh[np.arange(N), y] = 1.0
    return oh


# ─── Tests ───────────────────────────────────────────────────────────────────

def test_softmax_basic():
    mlp = MLP(2, 3, 2)
    z = np.array([[1.0, 2.0], [3.0, 1.0]])
    s = mlp._softmax(z)
    assert s.shape == (2, 2)
    assert np.allclose(s.sum(axis=1), 1.0), "Softmax rows should sum to 1"


def test_softmax_stability():
    mlp = MLP(2, 3, 2)
    z = np.array([[1000.0, 1001.0]])
    s = mlp._softmax(z)
    assert not np.any(np.isnan(s)), "Softmax should handle large inputs"
    assert not np.any(np.isinf(s)), "Softmax should handle large inputs"
    assert np.allclose(s.sum(axis=1), 1.0)


def test_forward_shape():
    mlp = MLP(4, 8, 3)
    X = np.random.randn(10, 4)
    y_hat = mlp.forward(X)
    assert y_hat.shape == (10, 3), f"Expected (10, 3), got {y_hat.shape}"
    assert np.allclose(y_hat.sum(axis=1), 1.0), "Outputs should be probabilities"


def test_loss_perfect():
    mlp = MLP(2, 3, 2)
    y_hat = np.array([[0.999, 0.001], [0.001, 0.999]])
    y_oh = np.array([[1, 0], [0, 1]], dtype=float)
    loss = mlp._cross_entropy_loss(y_hat, y_oh)
    assert loss < 0.01, f"Near-perfect predictions should give near-zero loss, got {loss}"


def test_loss_bad():
    mlp = MLP(2, 3, 2)
    y_hat = np.array([[0.001, 0.999], [0.999, 0.001]])
    y_oh = np.array([[1, 0], [0, 1]], dtype=float)
    loss = mlp._cross_entropy_loss(y_hat, y_oh)
    assert loss > 5.0, f"Wrong predictions should give high loss, got {loss}"


def test_backward_shapes():
    mlp = MLP(4, 8, 3)
    X = np.random.randn(10, 4)
    y = np.random.randint(0, 3, 10)
    y_oh = to_onehot(y, 3)
    mlp.forward(X)
    mlp.backward(y_oh)
    assert mlp.grads['W1'].shape == (4, 8)
    assert mlp.grads['b1'].shape == (8,)
    assert mlp.grads['W2'].shape == (8, 3)
    assert mlp.grads['b2'].shape == (3,)


def test_gradient_descent_converges():
    np.random.seed(42)
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([0, 1, 1, 0])
    y_oh = to_onehot(y, 2)

    mlp = MLP(2, 16, 2, lr=0.5)
    for _ in range(2000):
        loss = mlp.train_step(X, y_oh)

    preds = mlp.predict(X)
    assert list(preds) == [0, 1, 1, 0], f"Should learn XOR, got {list(preds)}"


def test_multiclass_learning():
    np.random.seed(7)
    N = 50
    c0 = np.random.randn(N, 2) + [0, 0]
    c1 = np.random.randn(N, 2) + [5, 0]
    c2 = np.random.randn(N, 2) + [0, 5]
    X = np.vstack([c0, c1, c2])
    y = np.array([0]*N + [1]*N + [2]*N)
    y_oh = to_onehot(y, 3)

    mlp = MLP(2, 32, 3, lr=0.1)
    for _ in range(500):
        mlp.train_step(X, y_oh)

    preds = mlp.predict(X)
    acc = np.mean(preds == y)
    assert acc > 0.90, f"Expected >90% on separable clusters, got {acc:.2f}"


if __name__ == "__main__":
    tests = [test_softmax_basic, test_softmax_stability, test_forward_shape,
             test_loss_perfect, test_loss_bad, test_backward_shapes,
             test_gradient_descent_converges, test_multiclass_learning]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print("Done.")

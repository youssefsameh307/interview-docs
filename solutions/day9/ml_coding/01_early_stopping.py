"""
Day 9 -- ML Coding Exercise 1: Gradient Descent with Early Stopping
SOLUTION
"""

import numpy as np


def mse_loss(X, y, w):
    """
    Compute mean squared error.

    Args:
        X: features, shape (n, d)
        y: targets, shape (n,)
        w: weights, shape (d,)

    Returns:
        float: mean squared error
    """
    residuals = X @ w - y
    return np.mean(residuals ** 2)


def mse_gradient(X, y, w):
    """
    Compute gradient of MSE loss w.r.t. weights.

    Recall: MSE = (1/n) * ||Xw - y||^2
    Gradient: (2/n) * X^T (Xw - y)

    Args:
        X: features, shape (n, d)
        y: targets, shape (n,)
        w: weights, shape (d,)

    Returns:
        gradient, shape (d,)
    """
    n = X.shape[0]
    return (2.0 / n) * X.T @ (X @ w - y)


def train_with_early_stopping(X_train, y_train, X_val, y_val,
                               lr=0.01, max_epochs=1000, patience=10):
    """
    Train linear regression with gradient descent and early stopping.

    Args:
        X_train, y_train: training data
        X_val, y_val: validation data
        lr: learning rate
        max_epochs: maximum number of epochs
        patience: stop if val loss hasn't improved for this many epochs

    Returns:
        best_w: weights with lowest validation loss
        train_losses: list of training losses per epoch
        val_losses: list of validation losses per epoch
        stopped_epoch: epoch at which training stopped
    """
    n, d = X_train.shape
    w = np.zeros(d)

    best_w = w.copy()
    best_val_loss = float('inf')
    epochs_without_improvement = 0

    train_losses = []
    val_losses = []

    for epoch in range(1, max_epochs + 1):
        # 1. Compute gradient on training data
        grad = mse_gradient(X_train, y_train, w)

        # 2. Update weights
        w = w - lr * grad

        # 3. Compute and record losses
        train_loss = mse_loss(X_train, y_train, w)
        val_loss = mse_loss(X_val, y_val, w)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # 4. Check for improvement
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_w = w.copy()
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        # 5. Early stopping check
        if epochs_without_improvement >= patience:
            return best_w, train_losses, val_losses, epoch

    return best_w, train_losses, val_losses, max_epochs


# --- Tests -------------------------------------------------------------------

def make_linear_data(n, d, noise=0.1, seed=42):
    """Generate linear regression data with known weights."""
    rng = np.random.RandomState(seed)
    X = rng.randn(n, d)
    w_true = rng.randn(d)
    y = X @ w_true + noise * rng.randn(n)
    return X, y, w_true


def test_mse_loss_zero():
    """Perfect predictions should give zero loss."""
    X = np.array([[1, 0], [0, 1]], dtype=float)
    y = np.array([2.0, 3.0])
    w = np.array([2.0, 3.0])
    loss = mse_loss(X, y, w)
    assert abs(loss) < 1e-10, f"Expected ~0, got {loss}"


def test_mse_loss_nonzero():
    """Known loss value."""
    X = np.eye(2, dtype=float)
    y = np.array([1.0, 1.0])
    w = np.array([0.0, 0.0])
    loss = mse_loss(X, y, w)
    assert abs(loss - 1.0) < 1e-10, f"Expected 1.0, got {loss}"


def test_mse_gradient_direction():
    """Gradient should point in the direction that increases loss."""
    X = np.eye(3, dtype=float)
    y = np.array([1.0, 2.0, 3.0])
    w = np.zeros(3)
    grad = mse_gradient(X, y, w)
    expected = (2.0 / 3.0) * (w - y)
    assert np.allclose(grad, expected), f"Expected {expected}, got {grad}"


def test_early_stopping_converges():
    """Model should converge to approximately correct weights."""
    X, y, w_true = make_linear_data(200, 3, noise=0.01)
    X_train, X_val = X[:150], X[150:]
    y_train, y_val = y[:150], y[150:]

    best_w, train_losses, val_losses, stopped = train_with_early_stopping(
        X_train, y_train, X_val, y_val,
        lr=0.01, max_epochs=5000, patience=50
    )
    assert np.allclose(best_w, w_true, atol=0.1), \
        f"Weights should be close to true: {best_w} vs {w_true}"


def test_early_stopping_stops():
    """Training should stop before max_epochs on easy data."""
    X, y, _ = make_linear_data(200, 3, noise=0.01)
    X_train, X_val = X[:150], X[150:]
    y_train, y_val = y[:150], y[150:]

    _, _, _, stopped = train_with_early_stopping(
        X_train, y_train, X_val, y_val,
        lr=0.01, max_epochs=5000, patience=50
    )
    assert stopped < 5000, f"Should have stopped early, ran all {stopped} epochs"


def test_early_stopping_returns_best():
    """Returned weights should be the best, not the last."""
    X, y, w_true = make_linear_data(200, 3, noise=0.5)
    X_train, X_val = X[:150], X[150:]
    y_train, y_val = y[:150], y[150:]

    best_w, train_losses, val_losses, stopped = train_with_early_stopping(
        X_train, y_train, X_val, y_val,
        lr=0.01, max_epochs=5000, patience=20
    )
    best_val = mse_loss(X_val, y_val, best_w)
    assert best_val <= min(val_losses) + 1e-10, \
        f"best_w should achieve min val loss: {best_val} vs {min(val_losses)}"


def test_loss_tracking():
    """Loss lists should have the right length."""
    X, y, _ = make_linear_data(100, 2)
    X_train, X_val = X[:80], X[80:]
    y_train, y_val = y[:80], y[80:]

    _, train_losses, val_losses, stopped = train_with_early_stopping(
        X_train, y_train, X_val, y_val,
        lr=0.01, max_epochs=100, patience=10
    )
    assert len(train_losses) == stopped, \
        f"Expected {stopped} train losses, got {len(train_losses)}"
    assert len(val_losses) == stopped, \
        f"Expected {stopped} val losses, got {len(val_losses)}"


if __name__ == "__main__":
    tests = [test_mse_loss_zero, test_mse_loss_nonzero,
             test_mse_gradient_direction,
             test_early_stopping_converges, test_early_stopping_stops,
             test_early_stopping_returns_best, test_loss_tracking]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print("Done.")

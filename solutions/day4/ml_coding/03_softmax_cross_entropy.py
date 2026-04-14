"""
Day 4 — Solution: Softmax + Cross-Entropy

The combined gradient ∂L/∂z = (ŷ - y)/N is the most important identity
in classification networks. It is clean, cheap, and numerically stable.

Derivation sketch for a single sample:
  L = -Σ_k y_k log(ŷ_k)  where ŷ_k = exp(z_k) / Σ exp(z_j)

  ∂L/∂z_i = -Σ_k y_k * (1/ŷ_k) * ∂ŷ_k/∂z_i

  The softmax Jacobian: ∂ŷ_k/∂z_i = ŷ_k(δ_ki - ŷ_i)

  Substituting and simplifying:
  ∂L/∂z_i = -Σ_k y_k (δ_ki - ŷ_i) = -y_i + ŷ_i Σ_k y_k = ŷ_i - y_i

  (using Σ_k y_k = 1 for one-hot labels)
"""

import numpy as np


def softmax(z):
    z_shift = z - z.max(axis=1, keepdims=True)
    exp_z = np.exp(z_shift)
    return exp_z / exp_z.sum(axis=1, keepdims=True)


def cross_entropy_loss(y_hat, y_onehot):
    N = y_hat.shape[0]
    y_hat_clipped = np.clip(y_hat, 1e-12, 1.0)
    return -np.sum(y_onehot * np.log(y_hat_clipped)) / N


def softmax_cross_entropy_gradient(y_hat, y_onehot):
    N = y_hat.shape[0]
    return (y_hat - y_onehot) / N


# ─── Tests ───────────────────────────────────────────────────────────────────

def test_softmax_sums_to_one():
    z = np.array([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]])
    s = softmax(z)
    assert np.allclose(s.sum(axis=1), 1.0), "Rows should sum to 1"


def test_softmax_stability():
    z = np.array([[1000.0, 1001.0, 999.0]])
    s = softmax(z)
    assert not np.any(np.isnan(s)), "Should handle large inputs"
    assert not np.any(np.isinf(s)), "Should handle large inputs"
    assert np.allclose(s.sum(), 1.0)


def test_softmax_argmax_preserved():
    z = np.array([[0.5, 2.0, 0.1]])
    s = softmax(z)
    assert np.argmax(s) == 1, "Softmax should preserve argmax"


def test_ce_loss_perfect():
    y_hat = np.array([[0.99, 0.005, 0.005]])
    y_oh = np.array([[1.0, 0.0, 0.0]])
    loss = cross_entropy_loss(y_hat, y_oh)
    assert loss < 0.02, f"Near-perfect prediction should have low loss, got {loss:.4f}"


def test_ce_loss_bad():
    y_hat = np.array([[0.01, 0.98, 0.01]])
    y_oh = np.array([[1.0, 0.0, 0.0]])
    loss = cross_entropy_loss(y_hat, y_oh)
    assert loss > 4.0, f"Wrong prediction should have high loss, got {loss:.4f}"


def test_ce_loss_uniform():
    y_hat = np.array([[1/3, 1/3, 1/3]])
    y_oh = np.array([[1.0, 0.0, 0.0]])
    loss = cross_entropy_loss(y_hat, y_oh)
    assert abs(loss - np.log(3)) < 0.01, f"Expected ~{np.log(3):.4f}, got {loss:.4f}"


def test_gradient_shape():
    y_hat = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
    y_oh = np.array([[1, 0, 0], [0, 1, 0]], dtype=float)
    grad = softmax_cross_entropy_gradient(y_hat, y_oh)
    assert grad.shape == (2, 3), f"Expected (2, 3), got {grad.shape}"


def test_gradient_correct_class_negative():
    y_hat = np.array([[0.3, 0.4, 0.3]])
    y_oh = np.array([[1.0, 0.0, 0.0]])
    grad = softmax_cross_entropy_gradient(y_hat, y_oh)
    assert grad[0, 0] < 0, f"Correct class gradient should be negative, got {grad[0, 0]}"


def test_gradient_numerical():
    np.random.seed(42)
    z = np.random.randn(3, 4)
    y_oh = np.zeros((3, 4))
    y_oh[0, 1] = 1; y_oh[1, 0] = 1; y_oh[2, 3] = 1

    y_hat = softmax(z)
    analytic = softmax_cross_entropy_gradient(y_hat, y_oh)

    eps = 1e-5
    numerical = np.zeros_like(z)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            z_plus = z.copy(); z_plus[i, j] += eps
            z_minus = z.copy(); z_minus[i, j] -= eps
            loss_plus = cross_entropy_loss(softmax(z_plus), y_oh)
            loss_minus = cross_entropy_loss(softmax(z_minus), y_oh)
            numerical[i, j] = (loss_plus - loss_minus) / (2 * eps)

    assert np.allclose(analytic, numerical, atol=1e-5), \
        f"Analytic gradient should match numerical.\nAnalytic:\n{analytic}\nNumerical:\n{numerical}"


if __name__ == "__main__":
    tests = [test_softmax_sums_to_one, test_softmax_stability,
             test_softmax_argmax_preserved, test_ce_loss_perfect,
             test_ce_loss_bad, test_ce_loss_uniform,
             test_gradient_shape, test_gradient_correct_class_negative,
             test_gradient_numerical]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print("Done.")

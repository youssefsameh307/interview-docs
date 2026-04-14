"""
Day 7 -- ML Coding Exercise 2: Matrix Factorization for Collaborative Filtering (25 min)

Given a sparse user-item ratings matrix R (shape m x n), factorize it
into two low-rank matrices:
    R ≈ U @ V^T
where U is (m, k) and V is (n, k), k << min(m, n).

The predicted rating for user i, item j is: r_hat_ij = u_i . v_j

Training: minimize MSE on OBSERVED entries only, with L2 regularization:
    L = sum_{(i,j) observed} (r_ij - u_i . v_j)^2 + lambda * (||U||^2 + ||V||^2)

Gradients (for a single observed entry (i, j)):
    du_i = -2 * (r_ij - u_i . v_j) * v_j + 2 * lambda * u_i
    dv_j = -2 * (r_ij - u_i . v_j) * u_i + 2 * lambda * v_j

Implement:
- MatrixFactorization: fit via SGD on observed entries, predict ratings

Run: python 02_matrix_factorization.py
"""

import numpy as np


class MatrixFactorization:
    def __init__(self, n_users, n_items, k=10, lr=0.01, reg=0.1):
        self.k = k
        self.lr = lr
        self.reg = reg
        self.n_users = n_users
        self.n_items = n_items
        self.U = np.random.randn(n_users, k) * 0.1
        self.V = np.random.randn(n_items, k) * 0.1

    def fit(self, ratings, n_epochs=50):
        losses = []
        for epoch in range(n_epochs):
            # Shuffle ratings each epoch
            indices = np.random.permutation(len(ratings))
            total_loss = 0.0

            for idx in indices:
                u, i, r = ratings[idx]
                pred = self.U[u] @ self.V[i]
                error = r - pred

                # Gradients (SGD on single entry)
                u_grad = -2 * error * self.V[i] + 2 * self.reg * self.U[u]
                v_grad = -2 * error * self.U[u] + 2 * self.reg * self.V[i]

                self.U[u] -= self.lr * u_grad
                self.V[i] -= self.lr * v_grad

                total_loss += error ** 2

            mse = total_loss / len(ratings)
            losses.append(mse)

        return losses

    def predict(self, user_idx, item_idx):
        return float(self.U[user_idx] @ self.V[item_idx])

    def predict_all(self):
        return self.U @ self.V.T

    def recommend(self, user_idx, n=5, exclude=None):
        scores = self.U[user_idx] @ self.V.T
        if exclude:
            for idx in exclude:
                scores[idx] = -np.inf
        top_indices = np.argsort(scores)[::-1][:n]
        # Filter out -inf entries
        top_indices = [i for i in top_indices if scores[i] > -np.inf]
        return top_indices


# --- Tests -------------------------------------------------------------------

def test_init_shapes():
    mf = MatrixFactorization(100, 50, k=10)
    assert mf.U.shape == (100, 10), f"Expected U shape (100,10), got {mf.U.shape}"
    assert mf.V.shape == (50, 10), f"Expected V shape (50,10), got {mf.V.shape}"


def test_predict_single():
    mf = MatrixFactorization(5, 5, k=3)
    pred = mf.predict(0, 0)
    assert isinstance(pred, (float, np.floating)), f"Predict should return a float, got {type(pred)}"


def test_predict_all_shape():
    mf = MatrixFactorization(10, 20, k=5)
    R_hat = mf.predict_all()
    assert R_hat.shape == (10, 20), f"Expected (10,20), got {R_hat.shape}"


def test_fit_decreases_loss():
    np.random.seed(42)
    ratings = [(0, 0, 5), (0, 1, 3), (1, 0, 4), (1, 1, 1),
               (2, 0, 1), (2, 1, 5), (0, 2, 4), (2, 2, 2)]
    mf = MatrixFactorization(3, 3, k=2, lr=0.01, reg=0.01)
    losses = mf.fit(ratings, n_epochs=100)
    assert losses[-1] < losses[0], f"Loss should decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"


def test_fit_recovers_ratings():
    np.random.seed(42)
    ratings = [(0, 0, 5), (0, 1, 1), (1, 0, 1), (1, 1, 5)]
    mf = MatrixFactorization(2, 2, k=2, lr=0.01, reg=0.001)
    mf.fit(ratings, n_epochs=500)
    for u, i, r in ratings:
        pred = mf.predict(u, i)
        assert abs(pred - r) < 1.0, f"Rating ({u},{i}): expected ~{r}, got {pred:.2f}"


def test_recommend():
    np.random.seed(42)
    ratings = [(0, 0, 5), (0, 1, 1), (0, 2, 3)]
    mf = MatrixFactorization(1, 5, k=3, lr=0.01, reg=0.01)
    mf.fit(ratings, n_epochs=200)
    recs = mf.recommend(0, n=3, exclude={0, 1, 2})
    assert len(recs) == 2, f"Only 2 items available after excluding 3, got {len(recs)}"
    assert all(r not in {0, 1, 2} for r in recs), "Excluded items should not appear"


def test_recommend_order():
    np.random.seed(42)
    mf = MatrixFactorization(2, 5, k=3)
    mf.U = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    mf.V = np.array([[5.0, 0.0, 0.0],
                      [0.0, 5.0, 0.0],
                      [3.0, 0.0, 0.0],
                      [0.0, 0.0, 1.0],
                      [1.0, 0.0, 0.0]])
    recs = mf.recommend(0, n=3)
    assert recs[0] == 0, f"Item 0 should be top rec for user 0, got {recs[0]}"


if __name__ == "__main__":
    tests = [test_init_shapes, test_predict_single, test_predict_all_shape,
             test_fit_decreases_loss, test_fit_recovers_ratings,
             test_recommend, test_recommend_order]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print("Done.")

"""
Day 2 — Solution: K-Nearest Neighbors

The vectorized distance computation avoids looping over test points.
Using the identity ||a-b||^2 = ||a||^2 + ||b||^2 - 2*a^T*b, you compute
a (n_test x n_train) distance matrix in one shot.

Prediction: for each test row, argsort the distances, take the first k
indices, look up their labels, majority vote.

Time:  O(n_test * n_train * d) for distances + O(n_test * n_train * log(n_train)) for sorting
Space: O(n_test * n_train) for the distance matrix
"""

import numpy as np
from collections import Counter


class KNNClassifier:
    def __init__(self, k=3):
        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def _euclidean_distances(self, X):
        # ||a - b||^2 = ||a||^2 + ||b||^2 - 2*a^T*b
        X_sq = np.sum(X ** 2, axis=1, keepdims=True)        # (n_test, 1)
        train_sq = np.sum(self.X_train ** 2, axis=1)         # (n_train,)
        cross = X @ self.X_train.T                            # (n_test, n_train)
        dists_sq = X_sq + train_sq - 2 * cross
        dists_sq = np.maximum(dists_sq, 0)  # numerical safety
        return np.sqrt(dists_sq)

    def predict(self, X):
        dists = self._euclidean_distances(X)  # (n_test, n_train)
        n_test = X.shape[0]
        predictions = np.empty(n_test, dtype=self.y_train.dtype)

        for i in range(n_test):
            nearest_idx = np.argsort(dists[i])[:self.k]
            nearest_labels = self.y_train[nearest_idx]
            counts = Counter(nearest_labels)
            predictions[i] = counts.most_common(1)[0][0]

        return predictions


# ─── Tests ───────────────────────────────────────────────────────────────────

def test_simple_2d():
    X_train = np.array([[0, 0], [1, 1], [2, 2], [10, 10], [11, 11], [12, 12]], dtype=float)
    y_train = np.array([0, 0, 0, 1, 1, 1])
    X_test = np.array([[0.5, 0.5], [10.5, 10.5]], dtype=float)

    knn = KNNClassifier(k=3)
    knn.fit(X_train, y_train)
    preds = knn.predict(X_test)
    assert list(preds) == [0, 1]


def test_k_equals_1():
    X_train = np.array([[0, 0], [5, 5]], dtype=float)
    y_train = np.array([0, 1])
    X_test = np.array([[0.1, 0.1], [4.9, 4.9]], dtype=float)

    knn = KNNClassifier(k=1)
    knn.fit(X_train, y_train)
    preds = knn.predict(X_test)
    assert list(preds) == [0, 1]


def test_all_same_class():
    X_train = np.array([[0, 0], [1, 1], [2, 2]], dtype=float)
    y_train = np.array([1, 1, 1])
    X_test = np.array([[100, 100]], dtype=float)

    knn = KNNClassifier(k=3)
    knn.fit(X_train, y_train)
    preds = knn.predict(X_test)
    assert preds[0] == 1


def test_distances_shape():
    X_train = np.array([[0, 0], [1, 1], [2, 2]], dtype=float)
    y_train = np.array([0, 1, 0])
    X_test = np.array([[0.5, 0.5], [1.5, 1.5]], dtype=float)

    knn = KNNClassifier(k=1)
    knn.fit(X_train, y_train)
    dists = knn._euclidean_distances(X_test)
    assert dists.shape == (2, 3)


def test_multiclass():
    X_train = np.array([[0, 0], [1, 0], [0, 1], [10, 10], [11, 10], [10, 11],
                         [20, 0], [21, 0], [20, 1]], dtype=float)
    y_train = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    X_test = np.array([[0.5, 0.5], [10.5, 10.5], [20.5, 0.5]], dtype=float)

    knn = KNNClassifier(k=3)
    knn.fit(X_train, y_train)
    preds = knn.predict(X_test)
    assert list(preds) == [0, 1, 2]


if __name__ == "__main__":
    tests = [test_simple_2d, test_k_equals_1, test_all_same_class,
             test_distances_shape, test_multiclass]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print("Done.")

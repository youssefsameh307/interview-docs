"""
Day 8 -- ML Coding Exercise 3: K-Fold Cross-Validation (20 min)

K-Fold CV splits data into K folds, trains K models (each using K-1
folds for training, 1 fold for validation), and reports mean + std
of the validation scores.

CRITICAL: any preprocessing (scaling, feature selection) must happen
INSIDE each fold, fitted only on the training portion. Fitting on
the full dataset before splitting is data leakage.

Implement:
- k_fold_split: split indices into K folds
- k_fold_cv: run K-fold cross-validation given a model factory and scorer
- StandardScaler: simple mean/std scaler (fit on train, transform both)

Run: python 03_k_fold_cv.py
"""

import numpy as np


def k_fold_split(n_samples, k=5, shuffle=True, seed=None):
    indices = np.arange(n_samples)
    if shuffle:
        rng = np.random.RandomState(seed)
        rng.shuffle(indices)

    fold_sizes = np.full(k, n_samples // k)
    fold_sizes[:n_samples % k] += 1

    folds = []
    start = 0
    for size in fold_sizes:
        folds.append(indices[start:start + size])
        start += size
    return folds


class StandardScaler:
    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)

    def transform(self, X):
        return (X - self.mean_) / self.std_

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)


def k_fold_cv(X, y, model_factory, scorer, k=5, shuffle=True, seed=None):
    folds = k_fold_split(len(X), k=k, shuffle=shuffle, seed=seed)
    scores = []

    for i in range(k):
        val_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])

        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        # Fit scaler on training data only
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)

        model = model_factory()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)

        scores.append(scorer(y_val, y_pred))

    return scores


# --- A simple model for testing -----------------------------------------------

class MeanPredictor:
    def __init__(self):
        self.mean = 0.0

    def fit(self, X, y):
        self.mean = np.mean(y)

    def predict(self, X):
        return np.full(len(X), self.mean)


class NearestCentroid:
    def __init__(self):
        self.centroids = {}

    def fit(self, X, y):
        for c in np.unique(y):
            self.centroids[c] = X[y == c].mean(axis=0)

    def predict(self, X):
        preds = []
        for x in X:
            dists = {c: np.linalg.norm(x - mu) for c, mu in self.centroids.items()}
            preds.append(min(dists, key=dists.get))
        return np.array(preds)


def accuracy_scorer(y_true, y_pred):
    return np.mean(y_true == y_pred)


def neg_mse_scorer(y_true, y_pred):
    return -np.mean((y_true - y_pred) ** 2)


# --- Tests -------------------------------------------------------------------

def test_k_fold_split_count():
    folds = k_fold_split(100, k=5, seed=42)
    assert len(folds) == 5, f"Expected 5 folds, got {len(folds)}"


def test_k_fold_split_coverage():
    folds = k_fold_split(100, k=5, seed=42)
    all_indices = np.concatenate(folds)
    assert len(all_indices) == 100, f"Total indices: {len(all_indices)}, expected 100"
    assert len(np.unique(all_indices)) == 100, "Some indices missing or duplicated"


def test_k_fold_split_sizes():
    folds = k_fold_split(103, k=5, seed=42)
    sizes = [len(f) for f in folds]
    assert max(sizes) - min(sizes) <= 1, f"Fold sizes too uneven: {sizes}"


def test_scaler_fit_transform():
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    assert np.allclose(X_scaled.mean(axis=0), 0.0, atol=1e-10), "Mean should be ~0"
    assert np.allclose(X_scaled.std(axis=0), 1.0, atol=1e-10), "Std should be ~1"


def test_scaler_transform_uses_fitted_stats():
    X_train = np.array([[0.0, 0.0], [10.0, 10.0]])
    X_test = np.array([[5.0, 5.0]])
    scaler = StandardScaler()
    scaler.fit(X_train)
    X_test_scaled = scaler.transform(X_test)
    assert np.allclose(X_test_scaled, 0.0, atol=1e-10)


def test_k_fold_cv_returns_k_scores():
    np.random.seed(42)
    X = np.random.randn(50, 3)
    y = np.random.randn(50)
    scores = k_fold_cv(X, y, MeanPredictor, neg_mse_scorer, k=5, seed=42)
    assert len(scores) == 5, f"Expected 5 scores, got {len(scores)}"


def test_k_fold_cv_classification():
    np.random.seed(42)
    X0 = np.random.randn(50, 2) + np.array([0, 0])
    X1 = np.random.randn(50, 2) + np.array([10, 10])
    X = np.vstack([X0, X1])
    y = np.array([0] * 50 + [1] * 50)
    scores = k_fold_cv(X, y, NearestCentroid, accuracy_scorer, k=5, seed=42)
    mean_acc = np.mean(scores)
    assert mean_acc > 0.9, f"Expected accuracy > 0.9, got {mean_acc:.3f}"


def test_k_fold_cv_no_leakage():
    np.random.seed(42)
    X = np.random.randn(100, 2) * 10 + 50
    y = (X[:, 0] > 50).astype(int)
    scores = k_fold_cv(X, y, NearestCentroid, accuracy_scorer, k=5, seed=42)
    assert all(0 <= s <= 1 for s in scores), f"Scores out of range: {scores}"


if __name__ == "__main__":
    tests = [test_k_fold_split_count, test_k_fold_split_coverage,
             test_k_fold_split_sizes, test_scaler_fit_transform,
             test_scaler_transform_uses_fitted_stats, test_k_fold_cv_returns_k_scores,
             test_k_fold_cv_classification, test_k_fold_cv_no_leakage]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print("Done.")

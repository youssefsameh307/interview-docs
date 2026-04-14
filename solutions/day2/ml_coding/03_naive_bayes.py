"""
Day 2 — Solution: Gaussian Naive Bayes

Training: compute per-class priors, means, and variances.
Prediction: for each class, sum the log-prior and log-likelihoods
across all features, pick the class with the highest total.

Working in log-space avoids underflow from multiplying many small
probabilities. The Gaussian log-PDF decomposes into a sum over
features because of the naive independence assumption.

var_smoothing adds a small constant to variances to prevent
log(0) when a feature has zero variance within a class.
"""

import numpy as np


class GaussianNaiveBayes:
    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing
        self.classes = None
        self.priors = None
        self.means = None
        self.variances = None

    def fit(self, X, y):
        self.classes = np.unique(y)
        n_classes = len(self.classes)
        n_features = X.shape[1]

        self.priors = np.zeros(n_classes)
        self.means = np.zeros((n_classes, n_features))
        self.variances = np.zeros((n_classes, n_features))

        for idx, c in enumerate(self.classes):
            X_c = X[y == c]
            self.priors[idx] = X_c.shape[0] / X.shape[0]
            self.means[idx] = X_c.mean(axis=0)
            self.variances[idx] = X_c.var(axis=0) + self.var_smoothing

    def _log_gaussian_pdf(self, X, mean, var):
        # log N(x; μ, σ²) = -0.5*log(2π) - 0.5*log(σ²) - (x-μ)²/(2σ²)
        # Sum over features for each sample
        log_prob = -0.5 * np.log(2 * np.pi * var) - 0.5 * ((X - mean) ** 2) / var
        return np.sum(log_prob, axis=1)  # (n_samples,)

    def predict(self, X):
        n_samples = X.shape[0]
        log_posteriors = np.zeros((n_samples, len(self.classes)))

        for idx, c in enumerate(self.classes):
            log_prior = np.log(self.priors[idx])
            log_likelihood = self._log_gaussian_pdf(X, self.means[idx], self.variances[idx])
            log_posteriors[:, idx] = log_prior + log_likelihood

        return self.classes[np.argmax(log_posteriors, axis=1)]


# ─── Tests ───────────────────────────────────────────────────────────────────

def _make_gaussian_data(seed=42):
    rng = np.random.RandomState(seed)
    n = 100
    X0 = rng.randn(n, 2) + np.array([0, 0])
    X1 = rng.randn(n, 2) + np.array([4, 4])
    X = np.vstack([X0, X1])
    y = np.array([0]*n + [1]*n)
    return X, y


def test_fit_shapes():
    X, y = _make_gaussian_data()
    nb = GaussianNaiveBayes()
    nb.fit(X, y)
    assert nb.priors.shape == (2,)
    assert nb.means.shape == (2, 2)
    assert nb.variances.shape == (2, 2)


def test_priors():
    X, y = _make_gaussian_data()
    nb = GaussianNaiveBayes()
    nb.fit(X, y)
    assert np.allclose(nb.priors, [0.5, 0.5])


def test_separable_data():
    X, y = _make_gaussian_data()
    nb = GaussianNaiveBayes()
    nb.fit(X, y)
    preds = nb.predict(X)
    accuracy = np.mean(preds == y)
    assert accuracy > 0.9


def test_three_classes():
    rng = np.random.RandomState(0)
    X0 = rng.randn(50, 2) + np.array([0, 0])
    X1 = rng.randn(50, 2) + np.array([5, 5])
    X2 = rng.randn(50, 2) + np.array([10, 0])
    X = np.vstack([X0, X1, X2])
    y = np.array([0]*50 + [1]*50 + [2]*50)

    nb = GaussianNaiveBayes()
    nb.fit(X, y)
    preds = nb.predict(X)
    accuracy = np.mean(preds == y)
    assert accuracy > 0.9


def test_predict_shape():
    X, y = _make_gaussian_data()
    nb = GaussianNaiveBayes()
    nb.fit(X, y)
    preds = nb.predict(X[:5])
    assert preds.shape == (5,)


if __name__ == "__main__":
    tests = [test_fit_shapes, test_priors, test_separable_data,
             test_three_classes, test_predict_shape]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print("Done.")

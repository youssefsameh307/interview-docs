"""
Day 3 — Solution: Random Forest Classifier

A random forest builds B decision trees, each on a bootstrap sample of the
data, with a random subset of features considered at each split. Predictions
are majority-voted across all trees.

The two sources of randomness — bootstrap samples and feature subsampling —
decorrelate the trees. The variance of an average of B estimators with
pairwise correlation ρ is: ρσ² + (1-ρ)σ²/B. Increasing B shrinks the
second term, but the first term (ρσ²) is the floor. Feature subsampling
reduces ρ, which is why it matters more than simply adding more trees.

Implementation note: feature subsampling here is done per-tree (select a
random subset of columns, train the tree on those columns only). A more
faithful implementation would subsample at each split within the tree, which
is what the max_features parameter in the DecisionTreeClassifier supports.

Time:  O(B * d' * n * log(n) * n) where d' = max_features
Space: O(B * n) for the ensemble of trees
"""

import numpy as np
from collections import Counter
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
from _decision_tree_impl import DecisionTreeClassifier


class RandomForestClassifier:
    def __init__(self, n_trees=10, max_depth=10, min_samples_split=2,
                 max_features="sqrt"):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.trees = []
        self.feature_subsets = []

    def _bootstrap_sample(self, X, y):
        n = X.shape[0]
        idx = np.random.randint(0, n, size=n)
        return X[idx], y[idx]

    def _get_max_features(self, n_features):
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        elif isinstance(self.max_features, int):
            return min(self.max_features, n_features)
        else:
            return n_features

    def fit(self, X, y):
        self.trees = []
        self.feature_subsets = []
        n_features = X.shape[1]
        m = self._get_max_features(n_features)

        for _ in range(self.n_trees):
            X_boot, y_boot = self._bootstrap_sample(X, y)

            # Select a random subset of features for this tree
            feat_idx = np.sort(np.random.choice(n_features, m, replace=False))
            self.feature_subsets.append(feat_idx)

            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split
            )
            tree.fit(X_boot[:, feat_idx], y_boot)
            self.trees.append(tree)

    def predict(self, X):
        # Collect predictions from all trees
        all_preds = np.array([
            tree.predict(X[:, feat_idx])
            for tree, feat_idx in zip(self.trees, self.feature_subsets)
        ])  # shape: (n_trees, n_samples)

        # Majority vote for each sample
        n_samples = X.shape[0]
        predictions = np.empty(n_samples, dtype=all_preds.dtype)
        for i in range(n_samples):
            counts = Counter(all_preds[:, i])
            predictions[i] = counts.most_common(1)[0][0]

        return predictions


# ─── Tests ───────────────────────────────────────────────────────────────────

def test_bootstrap_shape():
    rf = RandomForestClassifier()
    X = np.arange(20).reshape(10, 2).astype(float)
    y = np.array([0]*5 + [1]*5)
    X_s, y_s = rf._bootstrap_sample(X, y)
    assert X_s.shape == X.shape, f"Bootstrap should preserve shape, got {X_s.shape}"
    assert y_s.shape == y.shape


def test_bootstrap_has_repeats():
    rf = RandomForestClassifier()
    np.random.seed(0)
    X = np.arange(200).reshape(100, 2).astype(float)
    y = np.zeros(100, dtype=int)
    X_s, _ = rf._bootstrap_sample(X, y)
    unique_rows = len(set(map(tuple, X_s.tolist())))
    assert unique_rows < 100, "Bootstrap should have some repeated rows"


def test_separable_clusters():
    np.random.seed(42)
    c0 = np.random.randn(50, 2) + np.array([0, 0])
    c1 = np.random.randn(50, 2) + np.array([10, 10])
    X = np.vstack([c0, c1])
    y = np.array([0]*50 + [1]*50)

    rf = RandomForestClassifier(n_trees=10, max_depth=5)
    rf.fit(X, y)
    preds = rf.predict(X)
    acc = np.mean(preds == y)
    assert acc > 0.95, f"Expected >95% on separable data, got {acc:.2f}"


def test_multiclass():
    np.random.seed(7)
    c0 = np.random.randn(30, 2) + np.array([0, 0])
    c1 = np.random.randn(30, 2) + np.array([10, 0])
    c2 = np.random.randn(30, 2) + np.array([0, 10])
    X = np.vstack([c0, c1, c2])
    y = np.array([0]*30 + [1]*30 + [2]*30)

    rf = RandomForestClassifier(n_trees=15, max_depth=8)
    rf.fit(X, y)
    preds = rf.predict(X)
    acc = np.mean(preds == y)
    assert acc > 0.90, f"Expected >90% on 3-class separable data, got {acc:.2f}"


def test_more_trees_doesnt_hurt():
    np.random.seed(42)
    X = np.random.randn(80, 4)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)

    rf5 = RandomForestClassifier(n_trees=5, max_depth=5)
    rf5.fit(X, y)
    acc5 = np.mean(rf5.predict(X) == y)

    rf50 = RandomForestClassifier(n_trees=50, max_depth=5)
    rf50.fit(X, y)
    acc50 = np.mean(rf50.predict(X) == y)

    assert acc50 >= acc5 - 0.05, f"50 trees ({acc50:.2f}) shouldn't be much worse than 5 ({acc5:.2f})"


def test_feature_subsampling():
    np.random.seed(42)
    X = np.random.randn(60, 4)
    y = (X[:, 0] > 0).astype(int)

    rf = RandomForestClassifier(n_trees=20, max_depth=5, max_features=1)
    rf.fit(X, y)
    preds = rf.predict(X)
    acc = np.mean(preds == y)
    assert acc > 0.70, f"Even with max_features=1, should beat random, got {acc:.2f}"


if __name__ == "__main__":
    tests = [test_bootstrap_shape, test_bootstrap_has_repeats,
             test_separable_clusters, test_multiclass,
             test_more_trees_doesnt_hurt, test_feature_subsampling]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print("Done.")

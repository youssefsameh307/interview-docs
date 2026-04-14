"""
Day 3 — Solution: Decision Tree Classifier

The tree is built top-down, greedily. At each node:
1. Try every feature and every midpoint between consecutive distinct values.
2. Pick the (feature, threshold) that maximizes information gain.
3. Split the data, recurse on each child.
4. Stop when the node is pure, too small, or too deep.

Prediction: walk the tree from root to leaf, following left if x[feature] <= threshold,
right otherwise. The leaf stores the majority class of the training samples that landed there.

Time:  O(d * n * log(n)) per node for the sort-based split search, times O(n) nodes
       in the worst case → O(d * n² * log(n)) total for a fully grown tree.
Space: O(n) for the tree (each sample can end up in its own leaf).
"""

import numpy as np
from collections import Counter


class DecisionTreeClassifier:
    def __init__(self, max_depth=10, min_samples_split=2, max_features=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features  # used by random forest
        self.tree = None

    def fit(self, X, y):
        self.tree = self._build_tree(X, y, depth=0)

    def _entropy(self, y):
        counts = np.bincount(y)
        probs = counts[counts > 0] / len(y)
        return -np.sum(probs * np.log2(probs))

    def _information_gain(self, y, left_idx, right_idx):
        n = len(y)
        n_left = len(left_idx)
        n_right = len(right_idx)
        if n_left == 0 or n_right == 0:
            return 0.0
        h_parent = self._entropy(y)
        h_left = self._entropy(y[left_idx])
        h_right = self._entropy(y[right_idx])
        return h_parent - (n_left / n) * h_left - (n_right / n) * h_right

    def _best_split(self, X, y):
        n_samples, n_features = X.shape
        best_gain = -1.0
        best_feature = None
        best_threshold = None

        # Feature subsampling for random forest
        if self.max_features is not None and self.max_features < n_features:
            feature_indices = np.random.choice(n_features, self.max_features, replace=False)
        else:
            feature_indices = range(n_features)

        for feat in feature_indices:
            values = X[:, feat]
            sorted_unique = np.unique(values)
            if len(sorted_unique) < 2:
                continue

            # Midpoints between consecutive unique values
            thresholds = (sorted_unique[:-1] + sorted_unique[1:]) / 2.0

            for t in thresholds:
                left_idx = np.where(values <= t)[0]
                right_idx = np.where(values > t)[0]

                if len(left_idx) == 0 or len(right_idx) == 0:
                    continue

                gain = self._information_gain(y, left_idx, right_idx)
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feat
                    best_threshold = t

        return best_feature, best_threshold

    def _build_tree(self, X, y, depth):
        n_samples = len(y)

        # Majority class for this node (used as prediction if leaf)
        counts = Counter(y)
        majority = counts.most_common(1)[0][0]

        # Stopping conditions
        if (depth >= self.max_depth or
                n_samples < self.min_samples_split or
                len(counts) == 1):
            return {'leaf': True, 'label': majority}

        feature, threshold = self._best_split(X, y)
        if feature is None:
            return {'leaf': True, 'label': majority}

        left_mask = X[:, feature] <= threshold
        right_mask = ~left_mask

        left_subtree = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_subtree = self._build_tree(X[right_mask], y[right_mask], depth + 1)

        return {
            'leaf': False,
            'feature': feature,
            'threshold': threshold,
            'left': left_subtree,
            'right': right_subtree
        }

    def _predict_one(self, x, node):
        if node['leaf']:
            return node['label']
        if x[node['feature']] <= node['threshold']:
            return self._predict_one(x, node['left'])
        else:
            return self._predict_one(x, node['right'])

    def predict(self, X):
        return np.array([self._predict_one(x, self.tree) for x in X])


# ─── Tests ───────────────────────────────────────────────────────────────────

def test_entropy_pure():
    dt = DecisionTreeClassifier()
    y = np.array([1, 1, 1, 1])
    assert dt._entropy(y) == 0.0, "Pure node should have entropy 0"


def test_entropy_uniform():
    dt = DecisionTreeClassifier()
    y = np.array([0, 1])
    assert abs(dt._entropy(y) - 1.0) < 1e-9, "Binary uniform should have entropy 1.0"


def test_entropy_skewed():
    dt = DecisionTreeClassifier()
    y = np.array([0, 0, 0, 1])
    expected = -(0.75 * np.log2(0.75) + 0.25 * np.log2(0.25))
    assert abs(dt._entropy(y) - expected) < 1e-9


def test_information_gain():
    dt = DecisionTreeClassifier()
    y = np.array([0, 0, 0, 1, 1, 1])
    left_idx = np.array([0, 1, 2])   # all class 0
    right_idx = np.array([3, 4, 5])  # all class 1
    ig = dt._information_gain(y, left_idx, right_idx)
    assert abs(ig - 1.0) < 1e-9, "Perfect split should have IG = parent entropy = 1.0"


def test_simple_separable():
    X = np.array([[0, 0], [1, 0], [2, 0],
                  [10, 0], [11, 0], [12, 0]], dtype=float)
    y = np.array([0, 0, 0, 1, 1, 1])

    dt = DecisionTreeClassifier(max_depth=3)
    dt.fit(X, y)
    preds = dt.predict(X)
    assert list(preds) == [0, 0, 0, 1, 1, 1], f"Expected perfect fit, got {list(preds)}"


def test_xor_pattern():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([0, 1, 1, 0])

    dt = DecisionTreeClassifier(max_depth=5)
    dt.fit(X, y)
    preds = dt.predict(X)
    assert list(preds) == [0, 1, 1, 0], f"Tree should memorize XOR, got {list(preds)}"


def test_multiclass():
    np.random.seed(42)
    c0 = np.random.randn(20, 2) + np.array([0, 0])
    c1 = np.random.randn(20, 2) + np.array([10, 0])
    c2 = np.random.randn(20, 2) + np.array([0, 10])
    X = np.vstack([c0, c1, c2])
    y = np.array([0]*20 + [1]*20 + [2]*20)

    dt = DecisionTreeClassifier(max_depth=10)
    dt.fit(X, y)
    preds = dt.predict(X)
    acc = np.mean(preds == y)
    assert acc > 0.95, f"Should fit well-separated clusters, got acc={acc:.2f}"


def test_max_depth_1():
    X = np.array([[1], [2], [3], [10], [11], [12]], dtype=float)
    y = np.array([0, 0, 0, 1, 1, 1])

    dt = DecisionTreeClassifier(max_depth=1)
    dt.fit(X, y)
    preds = dt.predict(X)
    assert list(preds) == [0, 0, 0, 1, 1, 1]


def test_predict_unseen():
    X_train = np.array([[0], [1], [10], [11]], dtype=float)
    y_train = np.array([0, 0, 1, 1])

    dt = DecisionTreeClassifier(max_depth=5)
    dt.fit(X_train, y_train)

    X_test = np.array([[0.5], [5.0], [10.5]], dtype=float)
    preds = dt.predict(X_test)
    assert preds[0] == 0, "Close to class 0 cluster"
    assert preds[2] == 1, "Close to class 1 cluster"


if __name__ == "__main__":
    tests = [test_entropy_pure, test_entropy_uniform, test_entropy_skewed,
             test_information_gain, test_simple_separable, test_xor_pattern,
             test_multiclass, test_max_depth_1, test_predict_unseen]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print("Done.")

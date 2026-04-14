"""
Day 9 -- ML Coding Exercise 2: Preprocessing Pipeline
SOLUTION
"""

import numpy as np


def split_data(X, y, train_frac=0.6, val_frac=0.2, seed=42):
    """
    Split data into train, validation, and test sets.

    The remaining fraction (1 - train_frac - val_frac) goes to test.
    Shuffle the data before splitting using the given seed.

    Args:
        X: features, shape (n, d)
        y: targets, shape (n,)
        train_frac: fraction for training
        val_frac: fraction for validation
        seed: random seed for reproducibility

    Returns:
        X_train, y_train, X_val, y_val, X_test, y_test
    """
    n = X.shape[0]
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)

    train_end = int(n * train_frac)
    val_end = train_end + int(n * val_frac)

    train_idx = idx[:train_end]
    val_idx = idx[train_end:val_end]
    test_idx = idx[val_end:]

    return (X[train_idx], y[train_idx],
            X[val_idx], y[val_idx],
            X[test_idx], y[test_idx])


def fit_imputer(X_train):
    """
    Compute column means from training data (ignoring NaNs).

    Args:
        X_train: shape (n, d), may contain NaN values

    Returns:
        means: shape (d,), the mean of each column (ignoring NaNs)
    """
    return np.nanmean(X_train, axis=0)


def apply_imputer(X, means):
    """
    Replace NaN values with the corresponding column mean.

    Args:
        X: shape (n, d), may contain NaN values
        means: shape (d,), learned column means

    Returns:
        X_imputed: shape (n, d), with NaNs replaced
    """
    X_out = X.copy()
    nan_mask = np.isnan(X_out)
    # For each column, fill NaNs with the learned mean
    for col in range(X_out.shape[1]):
        X_out[nan_mask[:, col], col] = means[col]
    return X_out


def fit_scaler(X_train):
    """
    Compute column mean and standard deviation from training data.

    Args:
        X_train: shape (n, d), should not contain NaN values

    Returns:
        mean: shape (d,)
        std: shape (d,) -- use ddof=0 (population std)
    """
    return X_train.mean(axis=0), X_train.std(axis=0)


def apply_scaler(X, mean, std):
    """
    Standardize: X_scaled = (X - mean) / std.

    For columns where std == 0, leave them as (X - mean) to avoid
    division by zero.

    Args:
        X: shape (n, d)
        mean: shape (d,)
        std: shape (d,)

    Returns:
        X_scaled: shape (n, d)
    """
    X_centered = X - mean
    # Avoid division by zero for constant columns
    safe_std = std.copy()
    safe_std[safe_std == 0] = 1.0
    return X_centered / safe_std


def build_pipeline(X, y, train_frac=0.6, val_frac=0.2, seed=42):
    """
    Full preprocessing pipeline with NO data leakage.

    Steps:
        1. Split data into train/val/test
        2. Fit imputer on X_train, apply to all splits
        3. Fit scaler on X_train (after imputing), apply to all splits

    Args:
        X: raw features, shape (n, d), may contain NaNs
        y: targets, shape (n,)
        train_frac, val_frac, seed: passed to split_data

    Returns:
        X_train, y_train, X_val, y_val, X_test, y_test
        (all preprocessed, no NaNs, standardized)
    """
    # 1. Split first — before any preprocessing
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(
        X, y, train_frac, val_frac, seed
    )

    # 2. Fit imputer on training data only, apply to all
    means = fit_imputer(X_train)
    X_train = apply_imputer(X_train, means)
    X_val = apply_imputer(X_val, means)
    X_test = apply_imputer(X_test, means)

    # 3. Fit scaler on training data only, apply to all
    mean, std = fit_scaler(X_train)
    X_train = apply_scaler(X_train, mean, std)
    X_val = apply_scaler(X_val, mean, std)
    X_test = apply_scaler(X_test, mean, std)

    return X_train, y_train, X_val, y_val, X_test, y_test


# --- Tests -------------------------------------------------------------------

def test_split_sizes():
    """Split should produce correct sizes."""
    X = np.random.randn(100, 5)
    y = np.random.randn(100)
    Xt, yt, Xv, yv, Xte, yte = split_data(X, y, 0.6, 0.2)
    assert Xt.shape[0] == 60, f"Expected 60 train, got {Xt.shape[0]}"
    assert Xv.shape[0] == 20, f"Expected 20 val, got {Xv.shape[0]}"
    assert Xte.shape[0] == 20, f"Expected 20 test, got {Xte.shape[0]}"


def test_split_no_overlap():
    """Train, val, test should cover all indices with no overlap."""
    n = 50
    X = np.arange(n).reshape(n, 1).astype(float)
    y = np.arange(n).astype(float)
    Xt, yt, Xv, yv, Xte, yte = split_data(X, y, 0.6, 0.2)
    all_vals = sorted(np.concatenate([Xt.ravel(), Xv.ravel(), Xte.ravel()]))
    expected = sorted(range(n))
    assert all_vals == expected, "Split should cover all data points exactly once"


def test_split_is_shuffled():
    """Data should be shuffled before splitting."""
    X = np.arange(100).reshape(100, 1).astype(float)
    y = np.arange(100).astype(float)
    Xt, _, _, _, _, _ = split_data(X, y, 0.6, 0.2)
    assert not np.all(np.diff(Xt.ravel()) == 1), \
        "Data should be shuffled before splitting"


def test_imputer_fills_nans():
    """Imputer should replace NaNs with column means."""
    X_train = np.array([[1, 2],
                        [3, np.nan],
                        [5, 8]], dtype=float)
    means = fit_imputer(X_train)
    assert np.allclose(means, [3.0, 5.0]), f"Expected [3.0, 5.0], got {means}"

    X_test = np.array([[np.nan, 4],
                       [2, np.nan]], dtype=float)
    X_filled = apply_imputer(X_test, means)
    expected = np.array([[3.0, 4.0],
                         [2.0, 5.0]])
    assert np.allclose(X_filled, expected), f"Expected {expected}, got {X_filled}"


def test_imputer_no_nans_passthrough():
    """If no NaNs, imputer should not change values."""
    X = np.array([[1, 2], [3, 4]], dtype=float)
    means = fit_imputer(X)
    X_out = apply_imputer(X, means)
    assert np.allclose(X_out, X), "No NaNs should mean no changes"


def test_scaler_standardizes():
    """Scaler should produce zero mean and unit variance on training data."""
    rng = np.random.RandomState(0)
    X_train = rng.randn(100, 3) * 5 + 10
    mean, std = fit_scaler(X_train)
    X_scaled = apply_scaler(X_train, mean, std)
    assert np.allclose(X_scaled.mean(axis=0), 0, atol=1e-10), \
        f"Mean should be ~0, got {X_scaled.mean(axis=0)}"
    assert np.allclose(X_scaled.std(axis=0), 1, atol=1e-10), \
        f"Std should be ~1, got {X_scaled.std(axis=0)}"


def test_scaler_zero_std():
    """Columns with zero std should not produce NaN or Inf."""
    X = np.array([[5, 1], [5, 2], [5, 3]], dtype=float)
    mean, std = fit_scaler(X)
    X_scaled = apply_scaler(X, mean, std)
    assert not np.any(np.isnan(X_scaled)), "Should not produce NaN"
    assert not np.any(np.isinf(X_scaled)), "Should not produce Inf"
    assert np.allclose(X_scaled[:, 0], 0), "Constant column should become 0"


def test_pipeline_no_leakage():
    """
    The pipeline must fit on training data only.
    """
    rng = np.random.RandomState(42)
    n, d = 1000, 3
    X = rng.randn(n, d) * np.array([1, 10, 100]) + np.array([0, 50, -200])
    mask = rng.rand(n, d) < 0.05
    X[mask] = np.nan
    y = rng.randn(n)

    Xt, yt, Xv, yv, Xte, yte = build_pipeline(X, y, 0.6, 0.2, seed=42)

    assert np.allclose(Xt.mean(axis=0), 0, atol=0.05), \
        f"Train mean should be ~0, got {Xt.mean(axis=0)}"
    assert np.allclose(Xt.std(axis=0), 1, atol=0.05), \
        f"Train std should be ~1, got {Xt.std(axis=0)}"

    assert not np.any(np.isnan(Xt)), "Train should have no NaNs"
    assert not np.any(np.isnan(Xv)), "Val should have no NaNs"
    assert not np.any(np.isnan(Xte)), "Test should have no NaNs"


def test_pipeline_output_sizes():
    """Pipeline should preserve split sizes."""
    X = np.random.randn(200, 4)
    y = np.random.randn(200)
    Xt, yt, Xv, yv, Xte, yte = build_pipeline(X, y, 0.7, 0.15)
    assert Xt.shape == (140, 4), f"Train shape wrong: {Xt.shape}"
    assert Xv.shape == (30, 4), f"Val shape wrong: {Xv.shape}"
    assert Xte.shape == (30, 4), f"Test shape wrong: {Xte.shape}"


if __name__ == "__main__":
    tests = [test_split_sizes, test_split_no_overlap, test_split_is_shuffled,
             test_imputer_fills_nans, test_imputer_no_nans_passthrough,
             test_scaler_standardizes, test_scaler_zero_std,
             test_pipeline_no_leakage, test_pipeline_output_sizes]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print("Done.")

"""
Day 5 -- ML Coding Exercise 4: Max Pooling from Scratch (10 min)

Max pooling slides a window over the input and takes the maximum value
in each window. It reduces spatial dimensions while keeping the
strongest activations.

A 2x2 max pool with stride 2 (the most common setting) halves both
height and width.

Output size: same formula as convolution with K=pool_size, P=0:
    H_out = (H - pool_size) // stride + 1

Implement:
- max_pool2d: single-channel max pooling
- max_pool2d_multichannel: apply max pooling independently to each channel

Run: python 04_max_pooling.py
"""

import numpy as np


def max_pool2d(X, pool_size=2, stride=2):
    """
    2D max pooling on a single-channel input.

    Args:
        X: input, shape (H, W)
        pool_size: int, size of the pooling window
        stride: int, step size

    Returns:
        output, shape (H_out, W_out)
    """
    H, W = X.shape
    H_out = (H - pool_size) // stride + 1
    W_out = (W - pool_size) // stride + 1

    out = np.zeros((H_out, W_out))
    for i in range(H_out):
        for j in range(W_out):
            patch = X[i*stride:i*stride+pool_size, j*stride:j*stride+pool_size]
            out[i, j] = np.max(patch)
    return out


def max_pool2d_multichannel(X, pool_size=2, stride=2):
    """
    Apply max pooling independently to each channel.

    Args:
        X: input, shape (C, H, W)
        pool_size: int
        stride: int

    Returns:
        output, shape (C, H_out, W_out)
    """
    C = X.shape[0]
    first = max_pool2d(X[0], pool_size, stride)
    H_out, W_out = first.shape
    out = np.zeros((C, H_out, W_out))
    out[0] = first
    for c in range(1, C):
        out[c] = max_pool2d(X[c], pool_size, stride)
    return out


# --- Tests -------------------------------------------------------------------

def test_pool_basic():
    """2x2 max pool on a 4x4 input -> 2x2 output."""
    X = np.array([[1, 2, 3, 4],
                  [5, 6, 7, 8],
                  [9, 10, 11, 12],
                  [13, 14, 15, 16]], dtype=float)
    out = max_pool2d(X, pool_size=2, stride=2)
    expected = np.array([[6, 8],
                         [14, 16]], dtype=float)
    assert np.allclose(out, expected), f"Expected {expected}, got {out}"


def test_pool_shape():
    """Check output shape formula."""
    X = np.random.randn(6, 8)
    out = max_pool2d(X, pool_size=2, stride=2)
    assert out.shape == (3, 4), f"Expected (3,4), got {out.shape}"


def test_pool_stride_1():
    """Pool with stride 1 produces overlapping windows."""
    X = np.array([[1, 3, 2],
                  [4, 6, 5],
                  [7, 9, 8]], dtype=float)
    out = max_pool2d(X, pool_size=2, stride=1)
    # (3-2)//1 + 1 = 2 -> 2x2 output
    expected = np.array([[6, 6],
                         [9, 9]], dtype=float)
    assert np.allclose(out, expected), f"Expected {expected}, got {out}"


def test_pool_3x3():
    """3x3 pool window."""
    X = np.arange(1, 37, dtype=float).reshape(6, 6)
    out = max_pool2d(X, pool_size=3, stride=3)
    expected = np.array([[15, 18],
                         [33, 36]], dtype=float)
    assert np.allclose(out, expected), f"Expected {expected}, got {out}"


def test_multichannel_pool():
    """Max pool applied independently per channel."""
    C = 3
    X = np.random.randn(C, 4, 4)
    out = max_pool2d_multichannel(X, pool_size=2, stride=2)
    assert out.shape == (C, 2, 2), f"Expected ({C},2,2), got {out.shape}"
    # Verify each channel matches single-channel result
    for c in range(C):
        single = max_pool2d(X[c], pool_size=2, stride=2)
        assert np.allclose(out[c], single), f"Channel {c} mismatch"


if __name__ == "__main__":
    tests = [test_pool_basic, test_pool_shape, test_pool_stride_1,
             test_pool_3x3, test_multichannel_pool]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print("Done.")

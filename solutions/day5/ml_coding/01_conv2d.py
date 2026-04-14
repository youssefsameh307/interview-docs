"""
Day 5 -- ML Coding Exercise 1: 2D Convolution from Scratch (25 min)

A 2D convolution slides a kernel K (shape kH x kW) over an input X
(shape H x W) and computes a dot product at each position:

    out[i, j] = sum over m,n of X[i*S+m, j*S+n] * K[m, n]

where S is the stride. Padding adds P zeros around the border of X
before sliding. The output spatial size is:

    H_out = (H - kH + 2P) // S + 1
    W_out = (W - kW + 2P) // S + 1

Implement:
- conv2d: single-channel 2D convolution with padding and stride
- conv2d_multichannel: multi-channel convolution
  Input shape:  (C_in, H, W)
  Kernel shape: (C_out, C_in, kH, kW)
  Output shape: (C_out, H_out, W_out)
  Each output channel is the sum of convolutions across all input channels
  with that filter, plus a bias.

Run: python 01_conv2d.py
"""

import numpy as np


def conv2d(X, K, padding=0, stride=1):
    """
    2D convolution on a single-channel input.

    Args:
        X: input, shape (H, W)
        K: kernel, shape (kH, kW)
        padding: int, number of zeros to pad on each side
        stride: int, step size of the sliding window

    Returns:
        output, shape (H_out, W_out)
    """
    if padding > 0:
        X = np.pad(X, padding, mode='constant', constant_values=0)

    H, W = X.shape
    kH, kW = K.shape
    H_out = (H - kH) // stride + 1
    W_out = (W - kW) // stride + 1

    out = np.zeros((H_out, W_out))
    for i in range(H_out):
        for j in range(W_out):
            patch = X[i*stride:i*stride+kH, j*stride:j*stride+kW]
            out[i, j] = np.sum(patch * K)
    return out


def conv2d_multichannel(X, filters, biases, padding=0, stride=1):
    """
    Multi-channel 2D convolution.

    Args:
        X: input, shape (C_in, H, W)
        filters: kernel weights, shape (C_out, C_in, kH, kW)
        biases: shape (C_out,)
        padding: int
        stride: int

    Returns:
        output, shape (C_out, H_out, W_out)
    """
    C_out = filters.shape[0]
    C_in = X.shape[0]

    # Compute output spatial size from channel 0
    kH, kW = filters.shape[2], filters.shape[3]
    H = X.shape[1] + 2 * padding
    W = X.shape[2] + 2 * padding
    H_out = (H - kH) // stride + 1
    W_out = (W - kW) // stride + 1

    out = np.zeros((C_out, H_out, W_out))
    for f in range(C_out):
        for c in range(C_in):
            out[f] += conv2d(X[c], filters[f, c], padding=padding, stride=stride)
        out[f] += biases[f]
    return out


# --- Tests -------------------------------------------------------------------

def test_conv2d_identity():
    """A 1x1 kernel of value 1 should return the input unchanged."""
    X = np.array([[1, 2, 3],
                  [4, 5, 6],
                  [7, 8, 9]], dtype=float)
    K = np.array([[1.0]])
    out = conv2d(X, K)
    assert np.allclose(out, X), f"Identity kernel failed: {out}"


def test_conv2d_no_padding():
    """3x3 kernel on 4x4 input with no padding -> 2x2 output."""
    X = np.ones((4, 4), dtype=float)
    K = np.ones((3, 3), dtype=float)
    out = conv2d(X, K, padding=0, stride=1)
    assert out.shape == (2, 2), f"Expected (2,2), got {out.shape}"
    assert np.allclose(out, 9.0), f"Expected all 9s, got {out}"


def test_conv2d_same_padding():
    """3x3 kernel with padding=1 on 5x5 input -> 5x5 output."""
    X = np.random.randn(5, 5)
    K = np.random.randn(3, 3)
    out = conv2d(X, K, padding=1, stride=1)
    assert out.shape == (5, 5), f"Expected (5,5), got {out.shape}"


def test_conv2d_stride():
    """Stride 2 should halve spatial dimensions (approximately)."""
    X = np.ones((6, 6), dtype=float)
    K = np.ones((3, 3), dtype=float)
    out = conv2d(X, K, padding=0, stride=2)
    # (6 - 3) // 2 + 1 = 2
    assert out.shape == (2, 2), f"Expected (2,2), got {out.shape}"


def test_conv2d_known_values():
    """Hand-computable example."""
    X = np.array([[1, 2, 3],
                  [4, 5, 6],
                  [7, 8, 9]], dtype=float)
    K = np.array([[1, 0],
                  [0, -1]], dtype=float)
    out = conv2d(X, K, padding=0, stride=1)
    # out[0,0] = 1*1 + 2*0 + 4*0 + 5*(-1) = -4
    # out[0,1] = 1*2 + 0*3 + 0*5 + (-1)*6 = -4
    # out[1,0] = 1*4 + 0*5 + 0*7 + (-1)*8 = -4
    # out[1,1] = 1*5 + 0*6 + 0*8 + (-1)*9 = -4
    expected = np.array([[-4, -4], [-4, -4]], dtype=float)
    assert np.allclose(out, expected), f"Expected {expected}, got {out}"


def test_multichannel_shape():
    """Multi-channel conv should produce correct output shape."""
    C_in, H, W = 3, 8, 8
    C_out, kH, kW = 16, 3, 3
    X = np.random.randn(C_in, H, W)
    filters = np.random.randn(C_out, C_in, kH, kW)
    biases = np.zeros(C_out)
    out = conv2d_multichannel(X, filters, biases, padding=1, stride=1)
    assert out.shape == (C_out, H, W), f"Expected ({C_out},{H},{W}), got {out.shape}"


def test_multichannel_bias():
    """Bias should be added to each output channel."""
    C_in, H, W = 1, 3, 3
    C_out = 2
    X = np.zeros((C_in, H, W))
    filters = np.zeros((C_out, C_in, 1, 1))
    biases = np.array([5.0, -3.0])
    out = conv2d_multichannel(X, filters, biases, padding=0, stride=1)
    assert np.allclose(out[0], 5.0), f"Channel 0 should be 5.0, got {out[0]}"
    assert np.allclose(out[1], -3.0), f"Channel 1 should be -3.0, got {out[1]}"


if __name__ == "__main__":
    tests = [test_conv2d_identity, test_conv2d_no_padding,
             test_conv2d_same_padding, test_conv2d_stride,
             test_conv2d_known_values, test_multichannel_shape,
             test_multichannel_bias]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print("Done.")

"""
Day 8 -- ML Coding Exercise 2: Dropout Layer (10 min)

Inverted Dropout:
    Training:
        mask = (np.random.rand(*z.shape) > p)   # p = drop probability
        out  = z * mask / (1 - p)                # scale surviving activations

    Inference (training=False):
        out = z                                   # no dropout, no scaling needed

The 1/(1-p) scaling during training ensures E[out] = z, so inference
requires no modification.

Backward pass:
    dz = dout * mask / (1 - p)

Implement:
- Dropout: forward (train + eval mode), backward

Run: python 02_dropout.py
"""

import numpy as np


class Dropout:
    def __init__(self, p=0.5):
        self.p = p
        self.training = True
        self.mask = None

    def forward(self, z):
        if not self.training:
            return z

        if self.p == 1.0:
            self.mask = np.zeros_like(z, dtype=bool)
            return np.zeros_like(z)

        self.mask = np.random.rand(*z.shape) > self.p
        out = z * self.mask / (1 - self.p)
        return out

    def backward(self, dout):
        if self.p == 1.0:
            return np.zeros_like(dout)
        return dout * self.mask / (1 - self.p)


# --- Tests -------------------------------------------------------------------

def test_forward_shape():
    dp = Dropout(p=0.5)
    z = np.random.randn(8, 4)
    out = dp.forward(z)
    assert out.shape == (8, 4), f"Expected (8,4), got {out.shape}"


def test_forward_zeros():
    dp = Dropout(p=1.0)
    z = np.random.randn(10, 5)
    out = dp.forward(z)
    assert np.allclose(out, 0.0), "With p=1.0, all outputs should be 0"


def test_forward_no_dropout():
    dp = Dropout(p=0.0)
    z = np.random.randn(10, 5)
    out = dp.forward(z)
    assert np.allclose(out, z), "With p=0.0, output should equal input"


def test_forward_expected_value():
    np.random.seed(42)
    dp = Dropout(p=0.5)
    z = np.ones((10000, 10)) * 3.0
    out = dp.forward(z)
    assert np.allclose(out.mean(), 3.0, atol=0.2), \
        f"Expected mean ~3.0, got {out.mean():.3f}"


def test_eval_mode():
    dp = Dropout(p=0.5)
    dp.training = False
    z = np.random.randn(5, 3)
    out = dp.forward(z)
    assert np.allclose(out, z), "In eval mode, output should equal input"


def test_backward_shape():
    dp = Dropout(p=0.5)
    z = np.random.randn(8, 4)
    dp.forward(z)
    dout = np.random.randn(8, 4)
    dz = dp.backward(dout)
    assert dz.shape == (8, 4), f"Expected (8,4), got {dz.shape}"


def test_backward_mask_consistency():
    np.random.seed(42)
    dp = Dropout(p=0.5)
    z = np.random.randn(10, 5)
    out = dp.forward(z)
    dout = np.ones_like(z)
    dz = dp.backward(dout)
    zero_mask = (out == 0.0)
    assert np.allclose(dz[zero_mask], 0.0), \
        "Gradient should be 0 where units were dropped"


if __name__ == "__main__":
    tests = [test_forward_shape, test_forward_zeros, test_forward_no_dropout,
             test_forward_expected_value, test_eval_mode, test_backward_shape,
             test_backward_mask_consistency]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print("Done.")

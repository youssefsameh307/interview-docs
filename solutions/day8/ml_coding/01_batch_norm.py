"""
Day 8 -- ML Coding Exercise 1: Batch Normalization Forward + Backward (25 min)

Batch Normalization normalizes activations per-feature across the batch:
    mu    = mean(z, axis=0)           shape: (D,)
    var   = var(z, axis=0)            shape: (D,)
    z_hat = (z - mu) / sqrt(var + eps)
    out   = gamma * z_hat + beta

gamma and beta are learnable (shape D). eps prevents division by zero.

During training, also update running statistics:
    running_mean = (1 - momentum) * running_mean + momentum * mu
    running_var  = (1 - momentum) * running_var  + momentum * var

During inference (training=False), use running statistics instead of
batch statistics.

Backward pass is non-trivial because mu and var depend on all inputs.
The gradients:
    dz_hat = dout * gamma
    dvar   = sum(dz_hat * (z - mu) * -0.5 * (var + eps)^(-3/2), axis=0)
    dmu    = sum(dz_hat * -1/sqrt(var+eps), axis=0) + dvar * mean(-2*(z-mu), axis=0)
    dz     = dz_hat / sqrt(var+eps) + dvar * 2*(z-mu)/N + dmu/N
    dgamma = sum(dout * z_hat, axis=0)
    dbeta  = sum(dout, axis=0)

Implement:
- BatchNorm1d: forward (train + eval mode), backward

Run: python 01_batch_norm.py
"""

import numpy as np


class BatchNorm1d:
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        self.eps = eps
        self.momentum = momentum
        self.gamma = np.ones(num_features)
        self.beta = np.zeros(num_features)
        self.running_mean = np.zeros(num_features)
        self.running_var = np.ones(num_features)
        self.training = True
        self.cache = {}

    def forward(self, z):
        if self.training:
            mu = z.mean(axis=0)
            var = z.var(axis=0)

            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mu
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var
        else:
            mu = self.running_mean
            var = self.running_var

        z_hat = (z - mu) / np.sqrt(var + self.eps)
        out = self.gamma * z_hat + self.beta

        self.cache = {'z': z, 'z_hat': z_hat, 'mu': mu, 'var': var}
        return out

    def backward(self, dout):
        z = self.cache['z']
        z_hat = self.cache['z_hat']
        mu = self.cache['mu']
        var = self.cache['var']
        N = z.shape[0]

        self.dgamma = np.sum(dout * z_hat, axis=0)
        self.dbeta = np.sum(dout, axis=0)

        dz_hat = dout * self.gamma
        inv_std = 1.0 / np.sqrt(var + self.eps)

        dvar = np.sum(dz_hat * (z - mu) * -0.5 * (var + self.eps) ** (-1.5), axis=0)
        dmu = np.sum(dz_hat * -inv_std, axis=0) + dvar * np.mean(-2.0 * (z - mu), axis=0)
        dz = dz_hat * inv_std + dvar * 2.0 * (z - mu) / N + dmu / N

        return dz


# --- Tests -------------------------------------------------------------------

def test_forward_shape():
    bn = BatchNorm1d(4)
    z = np.random.randn(8, 4)
    out = bn.forward(z)
    assert out.shape == (8, 4), f"Expected (8,4), got {out.shape}"


def test_forward_normalized():
    bn = BatchNorm1d(4)
    z = np.random.randn(100, 4) * 5 + 3
    out = bn.forward(z)
    assert np.allclose(out.mean(axis=0), 0.0, atol=1e-6), \
        f"Mean should be ~0, got {out.mean(axis=0)}"
    assert np.allclose(out.var(axis=0), 1.0, atol=0.1), \
        f"Var should be ~1, got {out.var(axis=0)}"


def test_forward_learnable():
    bn = BatchNorm1d(2)
    bn.gamma = np.array([2.0, 3.0])
    bn.beta = np.array([1.0, -1.0])
    z = np.random.randn(50, 2)
    out = bn.forward(z)
    assert np.allclose(out.mean(axis=0), bn.beta, atol=0.1)
    assert np.allclose(out.std(axis=0), bn.gamma, atol=0.2)


def test_eval_mode():
    bn = BatchNorm1d(2)
    for _ in range(100):
        z = np.random.randn(32, 2) * 2 + 5
        bn.forward(z)

    bn.training = False
    z_test = np.random.randn(4, 2) * 2 + 5
    out = bn.forward(z_test)
    assert out.shape == (4, 2)
    assert np.allclose(bn.running_mean, 5.0, atol=0.5), f"Running mean: {bn.running_mean}"
    assert np.allclose(bn.running_var, 4.0, atol=1.0), f"Running var: {bn.running_var}"


def test_running_stats_update():
    bn = BatchNorm1d(2)
    z = np.ones((10, 2)) * 3.0
    bn.forward(z)
    assert bn.running_mean[0] > 0, f"Running mean should have moved: {bn.running_mean}"


def test_backward_shape():
    bn = BatchNorm1d(4)
    z = np.random.randn(8, 4)
    bn.forward(z)
    dout = np.random.randn(8, 4)
    dz = bn.backward(dout)
    assert dz.shape == (8, 4), f"Expected (8,4), got {dz.shape}"


def test_backward_numerical_gradient():
    np.random.seed(42)
    D = 3
    N = 5
    bn = BatchNorm1d(D)
    z = np.random.randn(N, D)
    bn.forward(z)
    dout = np.random.randn(N, D)
    dz = bn.backward(dout)

    eps = 1e-5
    dz_num = np.zeros_like(z)
    for i in range(N):
        for j in range(D):
            z_plus = z.copy()
            z_plus[i, j] += eps
            bn2 = BatchNorm1d(D)
            bn2.gamma = bn.gamma.copy()
            bn2.beta = bn.beta.copy()
            out_plus = bn2.forward(z_plus)

            z_minus = z.copy()
            z_minus[i, j] -= eps
            bn3 = BatchNorm1d(D)
            bn3.gamma = bn.gamma.copy()
            bn3.beta = bn.beta.copy()
            out_minus = bn3.forward(z_minus)

            dz_num[i, j] = np.sum((out_plus - out_minus) * dout) / (2 * eps)

    assert np.allclose(dz, dz_num, atol=1e-4), \
        f"Backward gradient does not match numerical gradient.\nMax diff: {np.max(np.abs(dz - dz_num))}"


if __name__ == "__main__":
    tests = [test_forward_shape, test_forward_normalized, test_forward_learnable,
             test_eval_mode, test_running_stats_update, test_backward_shape,
             test_backward_numerical_gradient]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print("Done.")

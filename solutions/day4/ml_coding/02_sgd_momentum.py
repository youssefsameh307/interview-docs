"""
Day 4 — Solution: SGD with Momentum

The velocity vector accumulates past gradients with exponential decay.
Consistent directions build up; oscillating directions cancel.

v_t = β * v_{t-1} + η * g_t
θ_t = θ_{t-1} - v_t

On an ill-conditioned quadratic (eigenvalues differ by a large factor),
vanilla SGD needs a tiny learning rate to avoid diverging along the
high-curvature direction, which makes it slow along the low-curvature
direction. Momentum smooths out the oscillations, allowing faster
effective progress.
"""

import numpy as np


class SGDMomentum:
    def __init__(self, lr=0.01, momentum=0.9):
        self.lr = lr
        self.momentum = momentum
        self.velocities = {}

    def step(self, params, grads):
        for name in params:
            if name not in self.velocities:
                self.velocities[name] = np.zeros_like(params[name])

            self.velocities[name] = (self.momentum * self.velocities[name]
                                     + self.lr * grads[name])
            params[name] = params[name] - self.velocities[name]


class VanillaSGD:
    def __init__(self, lr=0.01):
        self.lr = lr

    def step(self, params, grads):
        for name in params:
            params[name] = params[name] - self.lr * grads[name]


def rosenbrock_grads(params):
    x = params['x']
    y = params['y']
    dx = -2*(1 - x) + 100 * 2 * (y - x**2) * (-2*x)
    dy = 100 * 2 * (y - x**2)
    return {'x': dx, 'y': dy}


def quadratic_grads(params):
    return {'x': 100 * params['x'], 'y': 2 * params['y']}


# ─── Tests ───────────────────────────────────────────────────────────────────

def test_vanilla_sgd_basic():
    params = {'x': np.float64(5.0), 'y': np.float64(3.0)}
    opt = VanillaSGD(lr=0.005)
    initial_val = 50 * params['x']**2 + params['y']**2

    for _ in range(100):
        grads = quadratic_grads(params)
        opt.step(params, grads)

    final_val = 50 * params['x']**2 + params['y']**2
    assert final_val < initial_val * 0.01, f"Should reduce loss, got {final_val:.4f} vs {initial_val:.4f}"


def test_momentum_basic():
    params = {'x': np.float64(5.0), 'y': np.float64(3.0)}
    opt = SGDMomentum(lr=0.005, momentum=0.9)

    for _ in range(100):
        grads = quadratic_grads(params)
        opt.step(params, grads)

    assert abs(params['x']) < 0.1, f"x should be near 0, got {params['x']:.4f}"
    assert abs(params['y']) < 0.1, f"y should be near 0, got {params['y']:.4f}"


def test_momentum_faster_than_sgd():
    np.random.seed(42)
    n_steps = 200

    params_sgd = {'x': np.float64(5.0), 'y': np.float64(3.0)}
    opt_sgd = VanillaSGD(lr=0.005)
    for _ in range(n_steps):
        grads = quadratic_grads(params_sgd)
        opt_sgd.step(params_sgd, grads)
    loss_sgd = 50 * params_sgd['x']**2 + params_sgd['y']**2

    params_mom = {'x': np.float64(5.0), 'y': np.float64(3.0)}
    opt_mom = SGDMomentum(lr=0.005, momentum=0.9)
    for _ in range(n_steps):
        grads = quadratic_grads(params_mom)
        opt_mom.step(params_mom, grads)
    loss_mom = 50 * params_mom['x']**2 + params_mom['y']**2

    assert loss_mom < loss_sgd, f"Momentum ({loss_mom:.6f}) should beat SGD ({loss_sgd:.6f})"


def test_zero_momentum_equals_sgd():
    params_sgd = {'x': np.float64(3.0), 'y': np.float64(4.0)}
    params_mom = {'x': np.float64(3.0), 'y': np.float64(4.0)}
    opt_sgd = VanillaSGD(lr=0.01)
    opt_mom = SGDMomentum(lr=0.01, momentum=0.0)

    for _ in range(50):
        g1 = quadratic_grads(params_sgd)
        g2 = quadratic_grads(params_mom)
        opt_sgd.step(params_sgd, g1)
        opt_mom.step(params_mom, g2)

    assert np.allclose(params_sgd['x'], params_mom['x']), "Zero momentum should match vanilla SGD"
    assert np.allclose(params_sgd['y'], params_mom['y'])


def test_velocity_initialization():
    opt = SGDMomentum(lr=0.1, momentum=0.9)
    params = {'w': np.array([1.0, 2.0])}
    grads = {'w': np.array([0.5, 0.5])}
    opt.step(params, grads)
    assert np.allclose(params['w'], [0.95, 1.95]), f"Got {params['w']}"


if __name__ == "__main__":
    tests = [test_vanilla_sgd_basic, test_momentum_basic,
             test_momentum_faster_than_sgd, test_zero_momentum_equals_sgd,
             test_velocity_initialization]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print("Done.")

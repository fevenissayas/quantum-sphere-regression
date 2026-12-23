"""MSE training with parameter-shift gradients."""

import time
from dataclasses import dataclass, field

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

from .models import build_qnode


@dataclass
class RunResult:
    model: str
    seed: int
    params: list
    train_curve: list = field(default_factory=list)
    test_curve: list = field(default_factory=list)
    param_curve: list = field(default_factory=list)
    final_train: float = float("nan")
    final_test: float = float("nan")
    seconds: float = 0.0


def mse(pred, y):
    return pnp.mean((pred - y) ** 2)


def predict(spec, params, theta, phi):
    return np.asarray(build_qnode(spec)(theta, phi, pnp.array(params, requires_grad=False)))


def train(spec, data, steps=150, lr=0.1, seed=0, init=None, optimizer="adam", eval_every=5):
    """Initial angles are U[0, 2pi) unless init is given."""
    qnode = build_qnode(spec)
    rng = np.random.default_rng(seed)
    p0 = rng.uniform(0.0, 2 * np.pi, spec.param_shape) if init is None else np.reshape(init, spec.param_shape)
    params = pnp.array(p0, dtype=float, requires_grad=True)

    th_tr, ph_tr, y_tr = (pnp.array(a, requires_grad=False) for a in (data.theta_train, data.phi_train, data.y_train))

    def cost(p):
        return mse(qnode(th_tr, ph_tr, p), y_tr)

    def test_mse(p):
        return float(np.mean((np.asarray(qnode(data.theta_test, data.phi_test, p)) - data.y_test) ** 2))

    opt = qml.AdamOptimizer(lr) if optimizer == "adam" else qml.GradientDescentOptimizer(lr)
    result = RunResult(model=spec.name, seed=seed, params=[])
    start = time.perf_counter()
    for step in range(steps):
        if step % eval_every == 0:
            result.test_curve.append((step, test_mse(params)))
        result.param_curve.append(np.asarray(params).ravel().tolist())
        params, c = opt.step_and_cost(cost, params)
        result.train_curve.append(float(c))
    result.final_train = float(cost(params))
    result.final_test = test_mse(params)
    result.train_curve.append(result.final_train)
    result.test_curve.append((steps, result.final_test))
    result.params = np.asarray(params).ravel().tolist()
    result.param_curve.append(result.params)
    result.seconds = time.perf_counter() - start
    return result

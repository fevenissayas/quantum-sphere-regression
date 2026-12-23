"""Circuits compared in the project: angle vs Bloch encodings (slide 35)."""

import functools
import operator
from dataclasses import dataclass
from typing import Callable, Tuple

import pennylane as qml


def bloch_encode(theta, phi, wire):
    """RZ(phi) RY(theta)|0>, whose <X>, <Y>, <Z> are x, y, z."""
    qml.RY(theta, wires=wire)
    qml.RZ(phi, wires=wire)


def z_string(wires):
    return functools.reduce(operator.matmul, [qml.PauliZ(w) for w in wires])


@dataclass(frozen=True)
class ModelSpec:
    name: str
    label: str
    encoding: str
    theta_copies: int
    phi_copies: int
    n_wires: int
    param_shape: Tuple[int, ...]
    body: Callable

    @property
    def n_params(self):
        return int(functools.reduce(operator.mul, self.param_shape, 1))


def build_qnode(spec, diff_method="parameter-shift"):
    dev = qml.device("default.qubit", wires=spec.n_wires)
    return qml.QNode(spec.body, dev, diff_method=diff_method)


def _angle_sep(theta, phi, w):
    qml.RY(theta, wires=0)
    qml.RY(phi, wires=1)
    qml.RY(w[0], wires=0)
    return qml.expval(z_string([0, 1]))


def _bloch_1(theta, phi, w):
    bloch_encode(theta, phi, 0)
    qml.RY(w[0], wires=0)
    return qml.expval(qml.PauliZ(0))


def _bloch_2(theta, phi, w):
    bloch_encode(theta, phi, 0)
    bloch_encode(theta, phi, 1)
    qml.RY(w[0], wires=0)
    return qml.expval(z_string([0, 1]))


def _bloch_2_z0(theta, phi, w):
    bloch_encode(theta, phi, 0)
    bloch_encode(theta, phi, 1)
    qml.RY(w[0], wires=0)
    return qml.expval(qml.PauliZ(0))


def angle_general(theta_copies, layers=2):
    """theta on the first theta_copies wires, phi on the last, then entangling layers."""
    n = theta_copies + 1

    def body(theta, phi, w):
        for q in range(theta_copies):
            qml.RY(theta, wires=q)
        qml.RY(phi, wires=n - 1)
        qml.StronglyEntanglingLayers(w, wires=range(n))
        return qml.expval(z_string(list(range(n))))

    tag = "sep" if theta_copies == 1 else "par"
    return ModelSpec(f"angle_{tag}_general", f"Angle, {theta_copies}x theta, general ansatz",
                     "angle", theta_copies, 1, n, (layers, n, 3), body)


def bloch_2_general(layers=2):
    def body(theta, phi, w):
        bloch_encode(theta, phi, 0)
        bloch_encode(theta, phi, 1)
        qml.StronglyEntanglingLayers(w, wires=range(2))
        return qml.expval(qml.PauliZ(0))

    return ModelSpec("bloch_2_general", "Bloch, 2 copies, general ansatz", "bloch", 2, 2, 2, (layers, 2, 3), body)


MODELS = {
    spec.name: spec
    for spec in [
        ModelSpec("angle_sep", "A. Separate angles (slide 35)", "angle", 1, 1, 2, (1,), _angle_sep),
        angle_general(theta_copies=1),
        angle_general(theta_copies=2),
        ModelSpec("bloch_1", "B. One Bloch copy (slide 35)", "bloch", 1, 1, 1, (1,), _bloch_1),
        ModelSpec("bloch_2", "C. Two Bloch copies (slide 35)", "bloch", 2, 2, 2, (1,), _bloch_2),
        ModelSpec("bloch_2_z0", "C, first wire only (readout control)", "bloch", 2, 2, 2, (1,), _bloch_2_z0),
        bloch_2_general(),
    ]
}

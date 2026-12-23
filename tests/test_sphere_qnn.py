"""Checks of the analytic claims in REPORT.md."""

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

from sphere_qnn.analysis import (
    ENCODING_GATES,
    capacity_floor,
    fourier_check,
    harmonic_energy,
    predicted_spectrum,
    real_sph_harm,
    sphere_grid,
)
from sphere_qnn.data import TARGETS, make_dataset, to_cartesian
from sphere_qnn.models import MODELS, bloch_encode, build_qnode

RNG = np.random.default_rng(123)
THETA = np.arccos(RNG.uniform(-1, 1, 20))
PHI = RNG.uniform(0, 2 * np.pi, 20)
X, Y, Z = to_cartesian(THETA, PHI)


def test_bloch_encoding_gives_cartesian_coordinates():
    @qml.qnode(qml.device("default.qubit", wires=1))
    def bloch(theta, phi):
        bloch_encode(theta, phi, 0)
        return [qml.expval(qml.PauliX(0)), qml.expval(qml.PauliY(0)), qml.expval(qml.PauliZ(0))]

    np.testing.assert_allclose(np.array(bloch(THETA, PHI)), [X, Y, Z], atol=1e-12)


def test_closed_forms_of_slide_35_circuits():
    w = 0.7
    cases = {
        "angle_sep": np.cos(THETA + w) * np.cos(PHI),
        "bloch_1": Z * np.cos(w) - X * np.sin(w),
        "bloch_2": Z**2 * np.cos(w) - X * Z * np.sin(w),
        "bloch_2_z0": Z * np.cos(w) - X * np.sin(w),
    }
    for name, expected in cases.items():
        got = build_qnode(MODELS[name])(THETA, PHI, np.array([w]))
        np.testing.assert_allclose(got, expected, atol=1e-12, err_msg=name)


def test_two_copies_represent_xz_exactly():
    got = build_qnode(MODELS["bloch_2"])(THETA, PHI, np.array([-np.pi / 2]))
    np.testing.assert_allclose(got, X * Z, atol=1e-12)


def test_parameter_shift_matches_backprop():
    spec = MODELS["bloch_2_general"]
    w = pnp.array(RNG.uniform(0, 2 * np.pi, spec.param_shape), requires_grad=True)
    th, ph = pnp.array(THETA, requires_grad=False), pnp.array(PHI, requires_grad=False)
    y = pnp.array(X * Z, requires_grad=False)
    grads = []
    for method in ["parameter-shift", "backprop"]:
        qnode = build_qnode(spec, diff_method=method)
        grads.append(qml.grad(lambda p: pnp.mean((qnode(th, ph, p) - y) ** 2))(w))
    np.testing.assert_allclose(grads[0], grads[1], atol=1e-10)


def test_symmetric_training_set_gives_zero_gradient_at_pi_over_2():
    data = make_dataset("xz", n_train=128, seed=0, symmetric=True)
    qnode = build_qnode(MODELS["bloch_2"])
    th = pnp.array(data.theta_train, requires_grad=False)
    ph = pnp.array(data.phi_train, requires_grad=False)
    y = pnp.array(data.y_train, requires_grad=False)
    w = pnp.array([np.pi / 2], requires_grad=True)
    g = qml.grad(lambda p: pnp.mean((qnode(th, ph, p) - y) ** 2))(w)
    assert abs(g[0]) < 1e-12


def test_real_harmonics_are_orthonormal():
    theta, phi, w = sphere_grid()
    basis = [real_sph_harm(l, m, theta, phi) for l in range(4) for m in range(-l, l + 1)]
    gram = np.array([[np.sum(w * a * b) for b in basis] for a in basis])
    np.testing.assert_allclose(gram, np.eye(len(basis)), atol=1e-10)


def test_target_is_pure_degree_two():
    theta, phi, w = sphere_grid()
    energy = harmonic_energy(TARGETS["xz"](*to_cartesian(theta, phi)), theta, phi, w)
    np.testing.assert_allclose(energy[2], 1.0, atol=1e-10)


def test_capacity_floors():
    assert abs(capacity_floor(MODELS["bloch_1"], "xz") - 1 / 15) < 1e-10
    assert capacity_floor(MODELS["bloch_2"], "xz") < 1e-12
    assert capacity_floor(MODELS["angle_par_general"], "xz") < 1e-12


def test_fourier_support_matches_eigenvalue_differences():
    for name, (n, gens) in ENCODING_GATES.items():
        omega = [int(round(f)) for f in predicted_spectrum(gens)]
        coef = fourier_check(n, gens, trials=10)
        assert np.delete(coef, omega).max() < 1e-12, name
        assert coef[max(omega)] > 1e-3, name

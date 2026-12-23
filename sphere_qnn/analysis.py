"""Expressivity analysis: harmonic content, encoding capacity, Fourier spectra of gates."""

import itertools
from math import factorial

import numpy as np
from scipy.special import lpmv

from .data import TARGETS, to_cartesian


def sphere_grid(n_z=24, n_phi=48):
    """Gauss-Legendre in z, uniform in phi; weights sum to 4pi."""
    z, wz = np.polynomial.legendre.leggauss(n_z)
    phi = 2 * np.pi * np.arange(n_phi) / n_phi
    Z, PHI = np.meshgrid(z, phi, indexing="ij")
    W = np.outer(wz, np.full(n_phi, 2 * np.pi / n_phi))
    return np.arccos(Z).ravel(), PHI.ravel(), W.ravel()


def real_sph_harm(l, m, theta, phi):
    am = abs(m)
    norm = np.sqrt((2 * l + 1) / (4 * np.pi) * factorial(l - am) / factorial(l + am))
    P = lpmv(am, l, np.cos(theta))
    if m == 0:
        return norm * P
    if m > 0:
        return np.sqrt(2) * norm * P * np.cos(m * phi)
    return np.sqrt(2) * norm * P * np.sin(am * phi)


def harmonic_energy(values, theta, phi, weights, lmax=4):
    """Fraction of ||f||^2 in each degree l = 0..lmax."""
    total = np.sum(weights * values**2)
    energy = []
    for l in range(lmax + 1):
        c = [np.sum(weights * values * real_sph_harm(l, m, theta, phi)) for m in range(-l, l + 1)]
        energy.append(float(np.sum(np.square(c))))
    return np.array(energy) / total if total > 0 else np.zeros(lmax + 1)


def feature_span(spec, theta, phi):
    """Functions Tr[A rho(r)] reachable by an arbitrary observable A."""
    if spec.encoding == "bloch":
        x, y, z = to_cartesian(theta, phi)
        factors = [[np.ones_like(theta), x, y, z]] * spec.theta_copies
    else:
        theta_wire = [np.ones_like(theta), np.sin(theta), np.cos(theta)]
        phi_wire = [np.ones_like(phi), np.sin(phi), np.cos(phi)]
        factors = [theta_wire] * spec.theta_copies + [phi_wire] * spec.phi_copies
    return np.stack([np.prod(combo, axis=0) for combo in itertools.product(*factors)], axis=1)


def capacity_floor(spec, target):
    """Population MSE of the best linear readout of the encoding."""
    theta, phi, w = sphere_grid()
    g = TARGETS[target](*to_cartesian(theta, phi))
    F = feature_span(spec, theta, phi)
    sw = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(F * sw[:, None], g * sw, rcond=None)
    return float(np.sum(w * (g - F @ coef) ** 2) / np.sum(w))


_I = np.eye(2)
_Y = np.array([[0, -1j], [1j, 0]])


def _kron_all(mats):
    out = np.array([[1.0 + 0j]])
    for m in mats:
        out = np.kron(out, m)
    return out


def parallel_generator(n, scale=0.5):
    return sum(_kron_all([_Y * scale if k == q else _I for k in range(n)]) for q in range(n))


ENCODING_GATES = {
    "RY(x), one copy": (1, [parallel_generator(1)]),
    "RY(2x), one rescaled gate": (1, [parallel_generator(1, scale=1.0)]),
    "RY(x) W RY(x), re-uploading": (1, [parallel_generator(1), parallel_generator(1)]),
    "RY(x) on 2 wires, parallel": (2, [parallel_generator(2)]),
    "RY(x) on 3 wires, parallel": (3, [parallel_generator(3)]),
}


def predicted_spectrum(generators):
    """Non-negative sums of eigenvalue differences, one per encoding block."""
    omega = {0.0}
    for H in generators:
        lam = np.linalg.eigvalsh(H)
        diffs = {round(a - b, 9) for a in lam for b in lam}
        omega = {round(o + d, 9) for o in omega for d in diffs}
    return sorted(f for f in omega if f >= 0)


def _haar_unitary(d, rng):
    A = (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) / np.sqrt(2)
    Q, R = np.linalg.qr(A)
    return Q * (np.diag(R) / np.abs(np.diag(R)))


def _random_observable(d, rng):
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return (A + A.conj().T) / 2


def fourier_check(n_qubits, generators, trials=50, n_points=32, seed=0):
    """Max |c_k| of f(x) = <M> over random circuits W_0 S(x) W_1 ... |0> and observables M."""
    rng = np.random.default_rng(seed)
    d = 2**n_qubits
    xs = 2 * np.pi * np.arange(n_points) / n_points
    eig = [np.linalg.eigh(H) for H in generators]
    max_coef = np.zeros(n_points // 2 + 1)
    for _ in range(trials):
        Ws = [_haar_unitary(d, rng) for _ in range(len(generators) + 1)]
        M = _random_observable(d, rng)
        f = np.empty(n_points)
        for i, x in enumerate(xs):
            psi = Ws[0][:, 0]
            for (lam, V), W in zip(eig, Ws[1:]):
                psi = W @ ((V * np.exp(-1j * x * lam)) @ V.conj().T @ psi)
            f[i] = np.real(psi.conj() @ M @ psi)
        max_coef = np.maximum(max_coef, np.abs(np.fft.rfft(f)) / n_points)
    return max_coef

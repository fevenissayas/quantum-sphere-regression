"""Expressivity analysis: harmonic content and encoding capacity."""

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


"""Uniform spherical dataset for a degree-two harmonic target."""

from dataclasses import dataclass

import numpy as np

TARGETS = {"xz": lambda x, y, z: x * z}


def to_cartesian(theta, phi):
    return np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)


def sample_sphere(n, rng):
    """Uniform over area: z ~ U[-1, 1], phi ~ U[0, 2pi)."""
    z = rng.uniform(-1.0, 1.0, n)
    phi = rng.uniform(0.0, 2 * np.pi, n)
    return np.arccos(z), phi


@dataclass
class Dataset:
    target: str
    theta_train: np.ndarray
    phi_train: np.ndarray
    y_train: np.ndarray
    theta_test: np.ndarray
    phi_test: np.ndarray
    y_test: np.ndarray


def make_dataset(target="xz", n_train=128, n_test=1024, seed=0, symmetric=False):
    """symmetric=True pairs each training point with its mirror across x = 0 (slide 33)."""
    g = TARGETS[target]
    rng = np.random.default_rng(seed)
    if symmetric:
        th, ph = sample_sphere(n_train // 2, rng)
        theta_tr = np.concatenate([th, th])
        phi_tr = np.concatenate([ph, np.mod(np.pi - ph, 2 * np.pi)])
    else:
        theta_tr, phi_tr = sample_sphere(n_train, rng)
    theta_te, phi_te = sample_sphere(n_test, rng)
    return Dataset(
        target=target,
        theta_train=theta_tr,
        phi_train=phi_tr,
        y_train=g(*to_cartesian(theta_tr, phi_tr)),
        theta_test=theta_te,
        phi_test=phi_te,
        y_test=g(*to_cartesian(theta_te, phi_te)),
    )

# -*- coding: utf-8 -*-
"""Noise floors for cross-covariance matrices.

A "noise floor" is the size (largest singular value) that a cross-covariance
matrix of two *unrelated* populations would reach just from finite-sample
estimation error. Singular values below it cannot be told apart from noise.

Two estimates are provided:

* analytic: random-matrix edge  (sqrt(p) + sqrt(q)) for a p x q matrix of
  independent unit-variance entries (Davidson & Szarek 2001; Vershynin 2018,
  High-Dimensional Probability, Sec. 4.4; asymptotics: Bai & Yin 1993).
  Assumes independent samples and white signals (see ``effective_n``).
* shuffle: top singular value of the cross-covariance after circularly shifting
  one region in time; preserves autocorrelation of each region and destroys
  their coupling.

All cross-covariances here are "sum type", C = R1^T R2 (no division by the number
of samples), the same convention used by ``cCS``.
"""

import numpy as np

from ._linalg import robust_svd


def analytic_noise_floor(n_samples, n_features_1, n_features_2, std_1, std_2,
                         effective_n=None):
    """Analytic noise floor of the sum-type cross-covariance R1^T R2.

    For independent, white signals the entries of R1^T R2 have standard
    deviation sqrt(n_samples) * std_1 * std_2, and the largest singular value of
    such a matrix is about (sqrt(p) + sqrt(q)) times that. With autocorrelated
    samples, the effective number of independent samples ``effective_n`` replaces
    ``n_samples`` inside the square root of the estimation error:
    floor = n_samples * std_1 * std_2 * (sqrt(p) + sqrt(q)) / sqrt(effective_n).

    Parameters
    ----------
    n_samples : int
        Number of samples T of the condition.
    n_features_1, n_features_2 : int
        Number of features p (region 1) and q (region 2).
    std_1, std_2 : float
        Root-mean-square column standard deviation of region 1 and region 2
        (same units as the data). For unit-norm columns this is 1/sqrt(T).
    effective_n : float or None
        Effective number of independent samples. ``None`` means ``n_samples``.

    Returns
    -------
    float
        Noise floor in the units of R1^T R2 (data units squared, or
        correlation units when columns have unit norm).
    """
    if effective_n is None:
        effective_n = n_samples
    edge = np.sqrt(n_features_1) + np.sqrt(n_features_2)
    return float(n_samples * std_1 * std_2 * edge / np.sqrt(effective_n))


def random_circular_shift(data, rng, min_fraction=0.1):
    """Circularly shift ``data`` along time by a random lag.

    Parameters
    ----------
    data : ndarray, shape (n_samples, n_features)
    rng : numpy.random.Generator
    min_fraction : float
        The shift is drawn uniformly from [min_fraction * n_samples,
        (1 - min_fraction) * n_samples] so the shifted copy is never nearly
        aligned with the original.

    Returns
    -------
    ndarray, shape (n_samples, n_features)
        Row-rolled copy of ``data`` (same units).
    """
    n_samples = data.shape[0]
    lowest = max(1, int(min_fraction * n_samples))
    highest = max(lowest + 1, n_samples - lowest + 1)
    return np.roll(data, int(rng.integers(lowest, highest)), axis=0)


def shuffle_noise_floor(region1, region2, n_shuffles, rng):
    """Noise floor from circularly shifting region 2 relative to region 1.

    Parameters
    ----------
    region1 : ndarray, shape (n_samples, p)
    region2 : ndarray, shape (n_samples, q)
        Same rows as ``region1`` (simultaneous samples), same units as used for
        the cross-covariance being floored.
    n_shuffles : int
        Number of random circular shifts.
    rng : numpy.random.Generator
        Source of the random shifts (seed it for reproducibility).

    Returns
    -------
    float
        Mean over shuffles of the largest singular value of
        region1^T shift(region2), in the units of region1^T region2.
    """
    top_singular_values = np.empty(n_shuffles)
    for index in range(n_shuffles):
        shifted = random_circular_shift(region2, rng)
        top_singular_values[index] = robust_svd(region1.T @ shifted, compute_uv=False)[0]
    return float(top_singular_values.mean())

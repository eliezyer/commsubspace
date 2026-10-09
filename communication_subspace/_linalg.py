# -*- coding: utf-8 -*-
"""Small linear-algebra helpers shared by the contrastive communication subspace."""

import numpy as np


def psd_inverse_sqrt_factor(matrix, relative_tolerance):
    """Whitening factor F of a PSD matrix on its numerical range: F^T M F = I.

    With M = Q diag(lambda) Q^T, F = Q_r diag(lambda_r)^(-1/2) where only the
    eigenvalues above ``relative_tolerance * max(lambda)`` are kept (numerical rank,
    the same condition-number rule as ``numpy.linalg.matrix_rank``). Directions in
    which M is numerically zero are left out, so no ridge is needed.

    Parameters
    ----------
    matrix : ndarray, shape (m, m)
        Symmetric positive semi-definite matrix (units: those of the matrix).
    relative_tolerance : float
        Relative eigenvalue cutoff in (0, 1).

    Returns
    -------
    ndarray, shape (m, r)
        Factor with r = numerical rank of ``matrix``; columns are Q_r / sqrt(lambda_r).
        Units: 1 / sqrt(units of ``matrix``).
    """
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    kept = eigenvalues > relative_tolerance * eigenvalues.max()
    return eigenvectors[:, kept] / np.sqrt(eigenvalues[kept])


def floored_polar_roots(matrix, floor):
    """Square roots sqrt(M M^T) and sqrt(M^T M) of a rectangular matrix via its SVD.

    Taking the SVD of ``M`` directly (instead of eigen-decomposing M M^T) keeps small
    singular values accurate: forming M M^T squares the round-off error, so a true
    singular value of 1e-12 would be reported as about 1e-8.

    Parameters
    ----------
    matrix : ndarray, shape (m, n)
        Real matrix (e.g. a cross-covariance between region 1 and region 2).
    floor : float
        Lower bound applied to every eigenvalue of both roots, including those of
        directions outside the range of ``matrix`` (whose singular value is 0). Same
        units as the singular values of ``matrix``. ``0`` gives the plain roots.

    Returns
    -------
    left_root : ndarray, shape (m, m)
        U diag(max(s, floor)) U^T, equal to sqrt(M M^T) when floor = 0.
    right_root : ndarray, shape (n, n)
        V diag(max(s, floor)) V^T, equal to sqrt(M^T M) when floor = 0.
    """
    left_vectors, singular_values, right_vectors_t = np.linalg.svd(matrix, full_matrices=True)
    n_rows, n_cols = matrix.shape
    left_values = np.full(n_rows, 0.0)
    left_values[:singular_values.size] = singular_values
    right_values = np.full(n_cols, 0.0)
    right_values[:singular_values.size] = singular_values
    left_root = (left_vectors * np.maximum(left_values, floor)) @ left_vectors.T
    right_root = (right_vectors_t.T * np.maximum(right_values, floor)) @ right_vectors_t
    return left_root, right_root

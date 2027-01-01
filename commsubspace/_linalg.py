# -*- coding: utf-8 -*-
"""Small linear-algebra helpers shared by the contrastive communication subspace."""

import numpy as np
import scipy.linalg


def classical_svd(matrix, full_matrices=True, compute_uv=True):
    """SVD by LAPACK's classical routine (gesvd): slower than numpy's, and it converges where that fails."""
    return scipy.linalg.svd(matrix, full_matrices=full_matrices, compute_uv=compute_uv,
                            lapack_driver='gesvd', check_finite=False)


def classical_eigh(matrix):
    """Symmetric eigen-decomposition by LAPACK's classical routine (syev); eigenvalues ascending, as numpy."""
    return scipy.linalg.eigh(matrix, driver='ev', check_finite=False)


def _repeated(fast, classical, matrix, name):
    """Result of ``fast()``; if it does not converge, of ``classical()``.

    numpy's divide-and-conquer routines give up on rare finite matrices met in real recordings; the
    classical routines solve those. Values that are not finite, which numpy reports in the same words
    ("did not converge") or not at all, are an error that names its cause.

    fast, classical : callables without arguments. matrix : what they decompose. name : for messages.
    """
    if not np.all(np.isfinite(matrix)):         # numpy's eigensolver returns NaN for these without an error
        raise np.linalg.LinAlgError(f"{name}: the matrix has values that are not finite (NaN or infinite). "
                                    "Check the data for missing values.")
    try:
        return fast()
    except np.linalg.LinAlgError:
        pass
    try:
        return classical()
    except np.linalg.LinAlgError as error:
        raise np.linalg.LinAlgError(f"{name}: both of LAPACK's routines failed on a finite matrix of shape "
                                    f"{np.shape(matrix)} ({error}).") from error


def robust_svd(matrix, full_matrices=True, compute_uv=True):
    """``numpy.linalg.svd``, repeated with LAPACK's classical routine if it does not converge.

    Where numpy's routine converges the result is numpy's, bit for bit.

    Parameters
    ----------
    matrix : ndarray, shape (m, n)
    full_matrices, compute_uv : bool
        As in ``numpy.linalg.svd``.

    Returns
    -------
    (U, s, Vt) as ``numpy.linalg.svd``, or s alone if ``compute_uv`` is False.
    """
    return _repeated(lambda: np.linalg.svd(matrix, full_matrices=full_matrices, compute_uv=compute_uv),
                     lambda: classical_svd(matrix, full_matrices, compute_uv), matrix, "SVD")


def robust_eigh(matrix):
    """``numpy.linalg.eigh`` of a symmetric matrix, repeated with the classical routine if it does not converge.

    matrix : ndarray, shape (m, m). Returns (eigenvalues ascending (m,), eigenvectors in columns (m, m)).
    """
    return _repeated(lambda: np.linalg.eigh(matrix), lambda: classical_eigh(matrix), matrix,
                     "Symmetric eigen-decomposition")


def numerical_rank(matrix):
    """Rank by the rule of ``numpy.linalg.matrix_rank``: singular values above max(shape) * eps * the largest.

    matrix : ndarray, shape (m, n). Returns int. (numpy's function runs the fast SVD itself, unguarded.)
    """
    singular_values = robust_svd(matrix, compute_uv=False)
    return int(np.sum(singular_values > singular_values.max() * max(matrix.shape) * np.finfo(float).eps))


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
    eigenvalues, eigenvectors = robust_eigh(matrix)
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
    left_vectors, singular_values, right_vectors_t = robust_svd(matrix, full_matrices=True)
    n_rows, n_cols = matrix.shape
    left_values = np.full(n_rows, 0.0)
    left_values[:singular_values.size] = singular_values
    right_values = np.full(n_cols, 0.0)
    right_values[:singular_values.size] = singular_values
    left_root = (left_vectors * np.maximum(left_values, floor)) @ left_vectors.T
    right_root = (right_vectors_t.T * np.maximum(right_values, floor)) @ right_vectors_t
    return left_root, right_root

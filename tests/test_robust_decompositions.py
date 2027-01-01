# -*- coding: utf-8 -*-
"""Tests: a decomposition that LAPACK's fast routine gives up on is repeated with the classical routine.

numpy's SVD (gesdd, divide and conquer) and symmetric eigensolver (syevd) fail to converge on rare finite
matrices met in real recordings ("SVD did not converge"). The classical routines (gesvd, syev) solve the
same problems, more slowly. Every decomposition of the package has to fall back on them, so that no fit of
``cCS``, ``CrossDecomposition`` or ``ReducedRankRegress`` stops, or silently drops a candidate floor, for
that reason. Where the fast routine converges, results must stay exactly as they were.
"""

import inspect
import warnings

import numpy as np
import pytest

import commsubspace
from commsubspace import CrossDecomposition, ReducedRankRegress, cCS
from commsubspace import _floor_selection as selection
from commsubspace import _linalg, _noise_floor
from commsubspace import communication_subspace, contrastive_communication_subspace

FAST_SVD, FAST_EIGH = np.linalg.svd, np.linalg.eigh
UNGUARDED_CALLS = ("linalg.svd(", "linalg.eigh(", "linalg.matrix_rank(", "import svd", "import eigh")


# ---------------------------------------------------------------- data and helpers
@pytest.fixture
def matrix():
    """A (9, 6) matrix with distinct singular values."""
    return np.random.default_rng(0).standard_normal((9, 6))


@pytest.fixture
def symmetric():
    """A (7, 7) symmetric positive definite matrix."""
    half = np.random.default_rng(1).standard_normal((20, 7))
    return half.T @ half


@pytest.fixture
def data():
    """Two regions (8 and 6 units) in conditions A and B; A has a shared signal that B lacks."""
    rng = np.random.default_rng(2)
    shared_a, shared_both = rng.standard_normal((300, 1)), rng.standard_normal((560, 1))
    load = [rng.standard_normal((1, n)) for n in (8, 6, 8, 6)]
    noise = [rng.standard_normal((n, p)) for n, p in ((300, 8), (300, 6), (260, 8), (260, 6))]
    a1 = noise[0] + shared_a @ load[0] + shared_both[:300] @ load[2]
    a2 = noise[1] + shared_a @ load[1] + shared_both[:300] @ load[3]
    b1 = noise[2] + shared_both[300:] @ load[2]
    b2 = noise[3] + shared_both[300:] @ load[3]
    return a1, a2, b1, b2


@pytest.fixture
def fast_routines_fail(monkeypatch):
    """numpy's SVD and symmetric eigensolver refuse every matrix; returns the list of what they refused."""
    refused = []

    def refuse(name):
        def routine(matrix, *args, **options):
            refused.append((name, np.shape(matrix)))
            raise np.linalg.LinAlgError(f"{name} did not converge")
        return routine
    monkeypatch.setattr(np.linalg, "svd", refuse("SVD"))
    monkeypatch.setattr(np.linalg, "eigh", refuse("Eigenvalues"))
    return refused


def same_up_to_sign(found, expected, atol=1e-8):
    """Columns agree up to the sign of each column."""
    signs = np.sign(np.sum(found * expected, axis=0))
    np.testing.assert_allclose(found * signs, expected, atol=atol)


def fitted(model, data):
    """Fit a cCS model without printing or warnings about the data."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return model.fit(*data)


# ---------------------------------------------------------------- the two guarded routines
@pytest.mark.parametrize("options", [dict(), dict(full_matrices=False), dict(compute_uv=False)])
def test_robust_svd_is_numpys_svd_where_that_converges(matrix, options):
    """No fallback, no change: bit for bit what numpy returns."""
    found, expected = _linalg.robust_svd(matrix, **options), FAST_SVD(matrix, **options)
    if options.get("compute_uv", True):
        for part, reference in zip(found, expected):
            np.testing.assert_array_equal(part, reference)
    else:
        np.testing.assert_array_equal(found, expected)


@pytest.mark.parametrize("full_matrices", [True, False])
def test_robust_svd_uses_the_classical_routine_when_the_fast_one_fails(matrix, fast_routines_fail, full_matrices):
    left, values, right_t = _linalg.robust_svd(matrix, full_matrices=full_matrices)
    assert fast_routines_fail == [("SVD", matrix.shape)]
    assert left.shape == ((9, 9) if full_matrices else (9, 6)) and right_t.shape == (6, 6)
    np.testing.assert_allclose(values, FAST_SVD(matrix, compute_uv=False), rtol=1e-12)
    np.testing.assert_allclose((left[:, :6] * values) @ right_t, matrix, atol=1e-12)
    np.testing.assert_allclose(left.T @ left, np.eye(left.shape[1]), atol=1e-12)


def test_robust_svd_without_vectors_uses_the_classical_routine_too(matrix, fast_routines_fail):
    values = _linalg.robust_svd(matrix, compute_uv=False)
    assert fast_routines_fail and values.shape == (6,)
    np.testing.assert_allclose(values, FAST_SVD(matrix, compute_uv=False), rtol=1e-12)


def test_robust_eigh_is_numpys_eigh_where_that_converges(symmetric):
    for part, reference in zip(_linalg.robust_eigh(symmetric), FAST_EIGH(symmetric)):
        np.testing.assert_array_equal(part, reference)


def test_robust_eigh_uses_the_classical_routine_when_the_fast_one_fails(symmetric, fast_routines_fail):
    values, vectors = _linalg.robust_eigh(symmetric)
    assert fast_routines_fail == [("Eigenvalues", symmetric.shape)]
    np.testing.assert_allclose(values, FAST_EIGH(symmetric)[0], rtol=1e-12)        # ascending, as numpy
    np.testing.assert_allclose((vectors * values) @ vectors.T, symmetric, atol=1e-10)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_values_that_are_not_finite_are_named_as_the_cause(matrix, symmetric, bad):
    """numpy reports NaN or infinite input as "did not converge"; the message has to say what is wrong."""
    matrix[2, 3] = symmetric[1, 1] = bad
    with pytest.raises(np.linalg.LinAlgError, match="not finite"):
        _linalg.robust_svd(matrix)
    with pytest.raises(np.linalg.LinAlgError, match="not finite"):
        _linalg.robust_eigh(symmetric)


def test_a_matrix_that_both_routines_refuse_is_an_error_that_says_so(matrix, fast_routines_fail, monkeypatch):
    def refuse(*args, **options):
        raise np.linalg.LinAlgError("SVD did not converge")
    monkeypatch.setattr(_linalg, "classical_svd", refuse)
    with pytest.raises(np.linalg.LinAlgError, match="both"):
        _linalg.robust_svd(matrix)


def test_numerical_rank_is_numpys_rule_and_survives_a_failing_fast_routine(matrix, request):
    """``numpy.linalg.matrix_rank`` runs the fast SVD itself; the package counts singular values by the same rule."""
    deficient = matrix @ np.diag([1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    expected = [np.linalg.matrix_rank(matrix), np.linalg.matrix_rank(deficient)]
    assert expected == [6, 4]
    assert [_linalg.numerical_rank(matrix), _linalg.numerical_rank(deficient)] == expected
    request.getfixturevalue("fast_routines_fail")
    assert [_linalg.numerical_rank(matrix), _linalg.numerical_rank(deficient)] == expected


# ---------------------------------------------------------------- every fit of the package
@pytest.mark.parametrize("module", [communication_subspace, contrastive_communication_subspace, _noise_floor])
def test_no_module_calls_an_unguarded_decomposition(module):
    """Outside ``_linalg`` (and the guarded fast path of ``_floor_selection``) no code calls LAPACK directly."""
    source = inspect.getsource(module)
    assert [call for call in UNGUARDED_CALLS if call in source] == []


@pytest.mark.parametrize("settings", [
    dict(method="difference"), dict(method="normalized_index"), dict(method="normalized_difference"),
    dict(method="ratio"), dict(method="normalized_index", noise_floor="shuffle", n_shuffles=5),
    dict(method="normalized_index", noise_floor="none"), dict(method="normalized_index", max_basis_dim=4)])
def test_ccs_fits_the_same_when_the_fast_routines_fail(data, settings, request):
    expected = fitted(cCS(**settings), data)
    refused = request.getfixturevalue("fast_routines_fail")
    found = fitted(cCS(**settings), data)
    assert refused
    assert found.noise_floor_ == pytest.approx(expected.noise_floor_, rel=1e-10)
    np.testing.assert_allclose(found.contrast_values_, expected.contrast_values_, atol=1e-8)
    same_up_to_sign(found.region1_loadings_[:, :2], expected.region1_loadings_[:, :2], atol=1e-6)
    same_up_to_sign(found.region2_loadings_[:, :2], expected.region2_loadings_[:, :2], atol=1e-6)


def test_the_floor_chosen_by_cross_validation_is_the_same_and_no_candidate_is_dropped(data, request):
    settings = dict(method="normalized_index", noise_floor="cv", cv_folds=3, cv_multipliers=(0.5, 2.0, 8.0),
                    max_basis_dim=5)                           # a truncated basis is solved by the package's solver
    expected = fitted(cCS(**settings), data)
    request.getfixturevalue("fast_routines_fail")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)         # "left out of the choice" would be an error here
        found = cCS(**settings).fit(*data)
    assert found.noise_floor_multiplier_ == expected.noise_floor_multiplier_
    np.testing.assert_allclose(found.cv_results_["score"], expected.cv_results_["score"], atol=1e-8)


@pytest.mark.parametrize("method", ["covariance", "correlation"])
def test_cross_decomposition_fits_the_same_when_the_fast_routines_fail(data, method, request):
    expected = CrossDecomposition(method=method).fit(data[0], data[1])
    refused = request.getfixturevalue("fast_routines_fail")
    found = CrossDecomposition(method=method).fit(data[0], data[1])
    assert refused
    np.testing.assert_allclose(found.singular_values_, expected.singular_values_, atol=1e-8)
    same_up_to_sign(found.x_weights_[:, :2], expected.x_weights_[:, :2], atol=1e-6)
    same_up_to_sign(found.y_weights_[:, :2], expected.y_weights_[:, :2], atol=1e-6)


def test_reduced_rank_regression_fits_the_same_when_the_fast_routines_fail(data, request):
    expected = ReducedRankRegress(rank=2).fit(data[0], data[1])
    refused = request.getfixturevalue("fast_routines_fail")
    found = ReducedRankRegress(rank=2).fit(data[0], data[1])
    assert refused
    np.testing.assert_allclose(found.B, expected.B, atol=1e-8)


def test_a_decomposition_that_fails_while_the_basis_is_sought_is_reported(data, monkeypatch):
    """``LinAlgError`` is a ``ValueError``: it must not be taken for "the data span no basis" and pass silently."""
    assert issubclass(np.linalg.LinAlgError, ValueError)

    def refuse(self, *args):
        raise np.linalg.LinAlgError("SVD did not converge")
    monkeypatch.setattr(cCS, "_find_support_basis", refuse)
    covariances = [data[0].T @ data[1], data[2].T @ data[3]]
    with pytest.warns(RuntimeWarning, match="left out"):
        assert selection._in_support_basis(cCS(method="normalized_index"), covariances, (1.0, 1.0)) is None


def test_the_version_is_unchanged_by_this_module():
    """Guard against an accidental edit of the public interface while the routines are replaced."""
    assert commsubspace.__all__ == ["cCS", "CrossDecomposition", "ReducedRankRegress", "__version__"]

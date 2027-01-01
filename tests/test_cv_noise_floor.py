# -*- coding: utf-8 -*-
"""Tests of ``noise_floor='cv'``: the noise floor of cCS chosen by cross-validation.

The floor is chosen among multiples of the analytic floor (the "dial"), with "no normalization"
(``numpy.inf``) at its far end. For every candidate, the model is fitted on the training rows of each
condition and scored on a held-out contiguous block by the correlation between the two regions' scores
in condition A and in condition B, for the leading component(s). The score of a candidate is the size of
its mean held-out coupling in A minus the size of that in B (``cv_score='absolute'``, the default), so
that coupling in B counts against a candidate whatever its sign.

The reference in these tests is a brute-force loop over folds and candidates that uses only the public
interface of ``cCS``. ``noise_floor='cv'`` has to give the same numbers, and it has to be much faster.

Candidates without any floor (multiplier 0) are tested with equal numbers of units in the two regions only.
With unequal numbers the package's leading contrast values are exactly 1 and equal at a zero floor, so its
leading loadings are not determined (they change when the data change in the 13th digit).
"""

import contextlib
import io
import time
import warnings

import numpy as np
import pytest

from commsubspace import cCS
from commsubspace import _floor_selection as selection

GENERALIZED = ("normalized_index", "normalized_difference", "ratio")
FAR_ABOVE_ANY_SINGULAR_VALUE = 1e9  # times the largest one: a floor this high normalizes nothing
CV_META_KEYS = ("noise_floor_multiplier", "cv_folds", "cv_gap", "cv_components", "cv_multipliers", "cv_score")
BASIS_SETTINGS = [dict(max_basis_dim=5), dict(basis_truncation="noise_floor"), dict(condition_number_tol=1e-3)]


# ---------------------------------------------------------------- simulated recordings
def recording_with_signal(seed=0, n_a=420, n_b=380, p=12, q=9, shared=1.0, specific=0.8):
    """Two regions (p and q units) in two conditions (n_a and n_b samples).

    Both conditions have one slow signal in common (same loadings, strength `shared`); condition A has a
    second signal of its own (strength `specific`). Strengths are relative to unit-variance noise per unit.
    Units have unequal scales and means. Returns the four arrays (region 1 in A, region 2 in A, region 1
    in B, region 2 in B) and A's own signal, (n_a,).
    """
    rng = np.random.default_rng(seed)
    weights = [(rng.standard_normal(p), rng.standard_normal(q)) for _ in range(2)]
    scale = (rng.uniform(0.5, 3.0, p), rng.uniform(0.5, 3.0, q))
    offset = (rng.uniform(-2.0, 2.0, p), rng.uniform(-2.0, 2.0, q))

    def condition(n_samples, own_strength):
        slow = np.cumsum(rng.standard_normal(n_samples))
        slow = (slow - slow.mean()) / slow.std()
        own = rng.standard_normal(n_samples)
        regions = []
        for side, size in enumerate((p, q)):
            activity = (shared * np.outer(slow, weights[0][side]) + own_strength * np.outer(own, weights[1][side])
                        + rng.standard_normal((n_samples, size)))
            regions.append(activity * scale[side] + offset[side])
        return regions[0], regions[1], own

    region1_a, region2_a, signal = condition(n_a, specific)
    region1_b, region2_b, _ = condition(n_b, 0.0)
    return (region1_a, region2_a, region1_b, region2_b), signal


def recording(**settings):
    return recording_with_signal(**settings)[0]


@pytest.fixture
def data():
    return recording()


@pytest.fixture
def square_data():
    """Equal numbers of units in the two regions: the only case in which a zero floor is well defined."""
    return recording(seed=3, p=9, q=9)


def quiet_fit(model, arrays):
    """Fit without the package's message about normalization."""
    with contextlib.redirect_stdout(io.StringIO()):
        return model.fit(*arrays)


def unit_norm_z_scores(array):
    """What the package does to an array when normalize=True."""
    z = (array - array.mean(0)) / array.std(0)
    return z / np.linalg.norm(z, axis=0)


def cosines(a, b):
    """Absolute cosine between matching columns."""
    return np.abs(np.sum(a * b, axis=0)) / (np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0))


# ---------------------------------------------------------------- the brute-force reference
def split(n_samples, n_folds, gap, fold):
    """(training rows, held-out rows) of one fold: contiguous blocks, `gap` rows dropped on each side."""
    rows = np.arange(n_samples)
    held_out = np.array_split(rows, n_folds)[fold]
    excluded = (rows >= held_out[0] - gap) & (rows <= held_out[-1] + gap)
    return rows[~excluded], held_out


def analytic_floor(region1, region2, normalize, effective_n=None):
    """The package's analytic floor of one condition, for the data as the fit sees them."""
    n, p = region1.shape
    q = region2.shape[1]
    edge = np.sqrt(p) + np.sqrt(q)
    effective_n = n if effective_n is None else effective_n
    if normalize:
        return edge / np.sqrt(effective_n)
    spread = [np.sqrt(np.mean(np.var(region, axis=0))) for region in (region1, region2)]
    return n * spread[0] * spread[1] * edge / np.sqrt(effective_n)


def held_out_scores(model, train, test, normalize):
    """Region scores of held-out rows, in the space of the fit: scaled with the training statistics."""
    if not normalize:
        return [rows @ loadings for rows, loadings in zip(test, (model.region1_loadings_, model.region2_loadings_))]
    return [((rows - fitted.mean(0)) / fitted.std(0)) @ loadings
            for rows, fitted, loadings in zip(test, train, (model.region1_loadings_, model.region2_loadings_))]


def fold_floors(train, lengths, normalize, effective_n):
    """Analytic floors of the training rows of A and B; an effective sample size shrinks with the rows."""
    floors = []
    for index, total in enumerate(lengths):
        region1, region2 = train[2 * index], train[2 * index + 1]
        given = None if effective_n is None else effective_n[index]
        effective = None if given is None else given * len(region1) / total
        floors.append(analytic_floor(region1, region2, normalize, effective))
    return floors


def floor_that_normalizes_nothing(arrays, normalize):
    """A floor far above every singular value of the cross-covariances a fit of these arrays computes.

    With normalize=True these are correlations of unit-norm columns, and no singular value exceeds
    sqrt(p q). Without it they are sums of products and can be of any size.
    """
    if normalize:
        return FAR_ABOVE_ANY_SINGULAR_VALUE
    largest = max(np.linalg.norm(np.asarray(arrays[first], dtype=float).T @ np.asarray(arrays[first + 1], dtype=float), 2)
                  for first in (0, 2))
    return FAR_ABOVE_ANY_SINGULAR_VALUE * max(largest, 1.0)


def fit_at(arrays, method, normalize, floors, multiplier, n_leading, **options):
    """Plain fit at a multiple of `floors`; None if the package refuses or gives too few components.

    A component without contrast (next to the largest one) does not count: its direction is arbitrary.
    """
    floor = ((floor_that_normalizes_nothing(arrays, normalize),) * 2 if np.isinf(multiplier)
             else (multiplier * floors[0], multiplier * floors[1]))
    try:
        model = quiet_fit(cCS(method=method, normalize=normalize, noise_floor=floor, **options), arrays)
    except ValueError:      # nothing left in the support basis (basis_truncation='noise_floor')
        return None
    if model.N_dim < n_leading or np.any(model.contrast_values_[:n_leading] <= 1e-6 * model.contrast_values_.max()):
        return None
    return model


def held_out_correlation(first, second):
    """Correlation between the scores of the two regions on a held-out block; 0 if either does not vary.

    Scores that do not vary show no coupling. Rounding leaves differences of about 1e-16 between scores
    that are equal, which a correlation would turn into 1, -1 or NaN.
    """
    if any(np.ptp(scores) <= 1e-9 * np.abs(scores).max() for scores in (first, second)):
        return 0.0
    return np.corrcoef(first, second)[0, 1]


def brute_force(arrays, method, normalize, n_folds, gap, multipliers, n_leading, effective_n=None, **options):
    """Held-out coupling of the leading components by full fits.

    gap : rows dropped on each side of a held-out block, one number or (in A, in B).
    Returns (coupling in A, coupling in B), each (fold, floor, component); NaN where the package refuses
    the floor or returns fewer components than asked for.
    """
    r1a, r2a, r1b, r2b = arrays
    gap_a, gap_b = np.broadcast_to(gap, 2)
    coupling = np.full((2, n_folds, len(multipliers), n_leading), np.nan)
    for fold in range(n_folds):
        train_a, test_a = split(len(r1a), n_folds, gap_a, fold)
        train_b, test_b = split(len(r1b), n_folds, gap_b, fold)
        train = (r1a[train_a], r2a[train_a], r1b[train_b], r2b[train_b])
        floors = fold_floors(train, (len(r1a), len(r1b)), normalize, effective_n)
        for index, multiplier in enumerate(multipliers):
            model = fit_at(train, method, normalize, floors, multiplier, n_leading, **options)
            if model is None:
                continue
            for row, (test, fitted) in enumerate((((r1a[test_a], r2a[test_a]), train[:2]),
                                                  ((r1b[test_b], r2b[test_b]), train[2:]))):
                first, second = held_out_scores(model, fitted, test, normalize)
                coupling[row, fold, index] = [held_out_correlation(first[:, k], second[:, k])
                                              for k in range(n_leading)]
    return coupling


def cross_validated(arrays, method, normalize, n_folds, gap, multipliers, n_leading, effective_n=None, **options):
    """The same quantity from noise_floor='cv'; returns the fitted model."""
    return quiet_fit(cCS(method=method, normalize=normalize, noise_floor="cv", cv_folds=n_folds, cv_gap=gap,
                         cv_multipliers=multipliers, cv_components=n_leading, effective_n=effective_n,
                         **options), arrays)


def assert_same_as_brute_force(arrays, **settings):
    model = cross_validated(arrays, **settings)
    expected_a, expected_b = brute_force(arrays, **settings)
    np.testing.assert_allclose(model.cv_results_["coupling_A"], expected_a, atol=1e-6)
    np.testing.assert_allclose(model.cv_results_["coupling_B"], expected_b, atol=1e-6)
    return model


# ---------------------------------------------------------------- blocks and sums
@pytest.mark.parametrize("n_samples, n_folds", [(10, 2), (11, 3), (100, 5), (7, 7)])
def test_blocks_are_contiguous_and_cover_every_sample_once(n_samples, n_folds):
    blocks = selection.contiguous_blocks(n_samples, n_folds)
    rows = np.concatenate([np.arange(n_samples)[block] for block in blocks])
    assert len(blocks) == n_folds
    np.testing.assert_array_equal(rows, np.arange(n_samples))
    np.testing.assert_array_equal([len(np.arange(n_samples)[block]) for block in blocks],
                                  [len(part) for part in np.array_split(np.arange(n_samples), n_folds)])


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("gap", [0, 7])
def test_training_cross_covariance_of_a_fold_equals_the_one_computed_from_its_rows(data, normalize, gap):
    """The sums of the training rows come from block sums; the result must be that of the rows themselves."""
    region1, region2 = data[0], data[1]
    n_folds = 4
    folds = selection.fold_moments(region1, region2, n_folds, gap)
    for fold in range(n_folds):
        rows, held_out = split(len(region1), n_folds, gap, fold)
        expected1, expected2 = region1[rows], region2[rows]
        if normalize:
            expected1, expected2 = unit_norm_z_scores(expected1), unit_norm_z_scores(expected2)
        training = selection.training_cross_covariance(folds[fold].train, normalize)
        np.testing.assert_allclose(training.cross_cov, expected1.T @ expected2, rtol=1e-9, atol=1e-9)
        np.testing.assert_array_equal(np.arange(len(region1))[folds[fold].test], held_out)
        assert folds[fold].train.n == len(rows)


def test_sums_stay_accurate_when_the_units_have_a_large_offset(data):
    """Values far from zero must not cost digits: the sums are taken about each unit's mean."""
    region1, region2 = data[0] + 1e7, data[1] - 3e6
    folds = selection.fold_moments(region1, region2, 4, 0)
    rows, _ = split(len(region1), 4, 0, 1)
    training = selection.training_cross_covariance(folds[1].train, True)
    expected = unit_norm_z_scores(region1[rows]).T @ unit_norm_z_scores(region2[rows])
    np.testing.assert_allclose(training.cross_cov, expected, atol=1e-8)


def test_a_unit_that_is_constant_in_the_training_rows_gets_zero_weight_instead_of_nan(data):
    region1, region2 = data[0].copy(), data[1]
    region1[:, 3] = 1.5
    training = selection.training_cross_covariance(selection.fold_moments(region1, region2, 3, 0)[0].train, True)
    assert np.all(np.isfinite(training.cross_cov))
    np.testing.assert_array_equal(training.cross_cov[3], 0.0)


def test_a_unit_that_is_silent_in_the_training_rows_of_one_fold_does_not_break_the_choice(data):
    """Five folds of 84 rows in A: a unit that fires in the first block only is constant when it is held out."""
    arrays = [array.copy() for array in data]
    arrays[0][84:, 5] = 0.0
    model = quiet_fit(cCS(method="normalized_index", noise_floor="cv", cv_multipliers=(1.0, 4.0)), arrays)
    assert np.all(np.isfinite(model.cv_results_["coupling_A"]))
    assert np.all(np.isfinite(model.cv_results_["coupling_B"]))


# ---------------------------------------------------------------- the leading singular triplets
ROUTES = [dict(FULL_SVD_BELOW=10 ** 6),                           # a full SVD
          dict(FULL_SVD_BELOW=0, PARTIAL_EIGH_FROM=10 ** 6),       # every eigenvector of the smaller Gram matrix
          dict(FULL_SVD_BELOW=0, PARTIAL_EIGH_FROM=0)]             # its leading eigenvectors only


def take(monkeypatch, route):
    """Set the sizes that decide how the triplets are computed."""
    for name, value in route.items():
        monkeypatch.setattr(selection, name, value)


@pytest.mark.parametrize("route", ROUTES)
def test_top_singular_triplets_equal_those_of_a_full_svd(monkeypatch, route):
    """Every route gives the same triplets."""
    take(monkeypatch, route)
    rng = np.random.default_rng(1)
    for shape in ((40, 30), (30, 40)):
        matrix = rng.standard_normal(shape)
        left, values, right = selection.top_singular_triplets(matrix, 5)
        u, s, vt = np.linalg.svd(matrix, full_matrices=False)
        np.testing.assert_allclose(values, s[:5], rtol=1e-10)
        np.testing.assert_allclose(cosines(left, u[:, :5]), 1.0, atol=1e-10)
        np.testing.assert_allclose(cosines(right, vt[:5].T), 1.0, atol=1e-10)
        np.testing.assert_allclose(np.sum(left * (matrix @ right), axis=0), values, rtol=1e-10)


@pytest.mark.parametrize("route", ROUTES)
def test_top_singular_triplets_leave_out_directions_in_which_the_matrix_is_numerically_zero(monkeypatch, route):
    take(monkeypatch, route)
    rng = np.random.default_rng(2)
    matrix = rng.standard_normal((40, 3)) @ rng.standard_normal((3, 30))     # rank 3
    left, values, right = selection.top_singular_triplets(matrix, 6)
    assert values.shape == (3,) and left.shape == (40, 3) and right.shape == (30, 3)
    np.testing.assert_allclose(values, np.linalg.svd(matrix, compute_uv=False)[:3], rtol=1e-10)


def test_small_gram_matrices_are_decomposed_in_full_and_large_ones_in_part(monkeypatch):
    """Asking for a few eigenvectors only pays for a large matrix: for a small one the whole decomposition is as fast."""
    asked, decompose = [], selection.eigh

    def recording_eigh(matrix, **options):
        asked.append((matrix.shape[0], "subset_by_index" in options))
        return decompose(matrix, **options)
    monkeypatch.setattr(selection, "eigh", recording_eigh)
    take(monkeypatch, dict(FULL_SVD_BELOW=0, PARTIAL_EIGH_FROM=50))
    rng = np.random.default_rng(4)
    for shape in ((40, 60), (70, 60)):
        matrix = rng.standard_normal(shape)
        values = selection.top_singular_triplets(matrix, 5)[1]
        np.testing.assert_allclose(values, np.linalg.svd(matrix, compute_uv=False)[:5], rtol=1e-10)
    assert asked == [(40, False), (60, True)]


# ---------------------------------------------------------------- one fold: same components as a plain fit
SHAPES = [dict(p=12, q=9), dict(p=7, q=15), dict(p=40, q=36),
          dict(n_a=30, n_b=26, p=20, q=24),          # about as many samples as units
          dict(n_a=30, n_b=26, p=70, q=24)]          # more units than samples: the support basis is smaller
DIAL = (0.25, 1.0, 2.0, 6.0, np.inf)


def components_and_plain_fits(arrays, multipliers, method="normalized_index", n_leading=2, **options):
    """Triples (multiplier, components from the selection module, plain fit or None), one per candidate."""
    floors = [analytic_floor(arrays[0], arrays[1], True), analytic_floor(arrays[2], arrays[3], True)]
    template = cCS(method=method, noise_floor="cv", **options)
    training = [selection.training_cross_covariance(selection.moments(region1, region2), True)
                for region1, region2 in (arrays[:2], arrays[2:])]
    found = selection.leading_components(template, training[0].cross_cov, training[1].cross_cov,
                                         [(m * floors[0], m * floors[1]) for m in multipliers], n_leading)
    plain = [fit_at(arrays, method, True, floors, m, n_leading, **options) for m in multipliers]
    return list(zip(multipliers, found, plain))


def assert_components_equal_plain_fits(triples, n_leading=2):
    for multiplier, components, plain in triples:
        if plain is None:
            assert components is None, f"floor x{multiplier}: the package does not give {n_leading} components"
            continue
        for mine, theirs in zip(components, (plain.region1_loadings_, plain.region2_loadings_)):
            assert mine.shape == (theirs.shape[0], n_leading)
            np.testing.assert_allclose(cosines(mine, theirs[:, :n_leading]), 1.0, atol=1e-7,
                                       err_msg=f"floor x{multiplier}")
            np.testing.assert_allclose(np.linalg.norm(mine, axis=0), 1.0, atol=1e-12)


@pytest.mark.parametrize("method", GENERALIZED)
@pytest.mark.parametrize("shape", SHAPES)
def test_leading_components_at_every_floor_equal_those_of_a_plain_fit(method, shape):
    """Along the whole dial: same loadings as fit(), up to sign."""
    assert_components_equal_plain_fits(components_and_plain_fits(recording(seed=3, **shape), DIAL, method))


@pytest.mark.parametrize("shape", SHAPES)
def test_leading_components_do_not_depend_on_how_the_triplets_are_computed(monkeypatch, shape):
    """Force the route through the Gram matrix, with few candidates, on problems that are small."""
    monkeypatch.setattr(selection, "FULL_SVD_BELOW", 0)
    monkeypatch.setattr(selection, "EXTRA_CANDIDATES", 1)
    assert_components_equal_plain_fits(components_and_plain_fits(recording(seed=3, **shape), DIAL))


@pytest.mark.parametrize("extra_candidates", [16, 0])
def test_leading_components_are_the_first_ones_dominant_in_a_even_when_b_has_the_stronger_coupling(
        monkeypatch, extra_candidates):
    """With the second signal in B, the largest contrast is B-dominant, and fit() puts it last.

    With no extra candidates the two largest contrasts hold one A-dominant component only, so the
    search has to go on to the rest.
    """
    monkeypatch.setattr(selection, "EXTRA_CANDIDATES", extra_candidates)
    arrays = recording(seed=4, specific=1.5)
    swapped = arrays[2:] + arrays[:2]
    plain = quiet_fit(cCS(method="normalized_index"), swapped)
    assert plain.dominance_[-1] < 0 and plain.contrast_values_[-1] > plain.contrast_values_[0]
    assert_components_equal_plain_fits(components_and_plain_fits(swapped, DIAL))


@pytest.mark.parametrize("options", BASIS_SETTINGS)
def test_leading_components_honour_settings_that_change_the_support_basis(square_data, options):
    triples = components_and_plain_fits(square_data, (0.0, 0.25, 1.0, 2.0, 6.0, np.inf), **options)
    assert_components_equal_plain_fits(triples)
    if "basis_truncation" in options:
        assert triples[-1][2] is None, "with nothing normalized, no direction lies above the floor"


def test_no_floor_at_all_can_be_a_candidate(square_data):
    assert_components_equal_plain_fits(components_and_plain_fits(square_data, (0.0, 1.0)))


def test_the_default_settings_never_need_the_package_solver(data, monkeypatch):
    """The whole dial of the default settings is solved from the decompositions shared within a fold."""
    def refuse(*args, **kwargs):
        raise AssertionError("the solver of the package was called")
    monkeypatch.setattr(selection, "generic_components", refuse)
    for method in GENERALIZED:
        quiet_fit(cCS(method=method, noise_floor="cv"), data)


def test_settings_that_change_the_support_basis_go_to_the_package_solver(data, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the shared decompositions were used although the support basis is truncated")
    monkeypatch.setattr(selection, "fast_components", refuse)
    quiet_fit(cCS(method="normalized_index", noise_floor="cv", max_basis_dim=5), data)


# ---------------------------------------------------------------- the whole cross-validation
@pytest.mark.parametrize("method", GENERALIZED)
@pytest.mark.parametrize("normalize", [True, False])
def test_held_out_coupling_of_every_fold_and_floor_equals_brute_force(data, method, normalize):
    assert_same_as_brute_force(data, method=method, normalize=normalize, n_folds=3, gap=4,
                               multipliers=(0.5, 1.0, 3.0, 12.0, np.inf), n_leading=2)


def test_held_out_coupling_equals_brute_force_when_b_has_the_stronger_coupling():
    arrays = recording(seed=4, specific=1.5)
    assert_same_as_brute_force(arrays[2:] + arrays[:2], method="normalized_index", normalize=True, n_folds=4,
                               gap=0, multipliers=(0.25, 1.0, 4.0, np.inf), n_leading=2)


@pytest.mark.parametrize("options", BASIS_SETTINGS)
def test_held_out_coupling_equals_brute_force_with_settings_that_change_the_support_basis(square_data, options):
    model = assert_same_as_brute_force(square_data, method="normalized_index", normalize=True, n_folds=3, gap=0,
                                       multipliers=(0.0, 0.5, 2.0, np.inf), n_leading=2, **options)
    if "basis_truncation" in options:       # nothing is above an infinite floor, so that end cannot be chosen
        assert np.all(np.isnan(model.cv_results_["coupling_A"][:, -1]))
        assert np.isfinite(model.noise_floor_multiplier_)


def test_an_effective_sample_size_rescales_the_unit_of_the_dial_in_every_fold(data):
    effective = (140.0, 95.0)       # a third and a quarter of the samples of A and B
    model = assert_same_as_brute_force(data, method="normalized_index", normalize=True, n_folds=3, gap=0,
                                       multipliers=(1.0, 3.0), n_leading=1, effective_n=effective)
    plain = quiet_fit(cCS(method="normalized_index", effective_n=effective), data)
    np.testing.assert_allclose(model.noise_floor_, model.noise_floor_multiplier_ * np.array(plain.noise_floor_))


def test_the_chosen_floor_has_the_largest_held_out_coupling_specific_to_a_and_is_used_for_the_fit(data):
    multipliers = (0.5, 1.0, 2.0, 4.0, 8.0, np.inf)
    model = quiet_fit(cCS(method="normalized_index", noise_floor="cv", cv_multipliers=multipliers), data)
    results = model.cv_results_
    in_a, in_b = (np.abs(results[key].mean(axis=0)) for key in ("coupling_A", "coupling_B"))   # mean over folds first
    difference = (in_a - in_b).mean(axis=-1)
    np.testing.assert_allclose(results["score"], difference)
    np.testing.assert_array_equal(results["multipliers"], multipliers)
    assert results["coupling_A"].shape == (5, len(multipliers), 1)          # five folds, one component by default
    chosen = int(np.argmax(difference))
    assert model.noise_floor_multiplier_ == multipliers[chosen]

    # The candidates are multiples of the analytic floor of the data that are fitted.
    floors = np.array([analytic_floor(data[0], data[1], True), analytic_floor(data[2], data[3], True)])
    assert results["floors"].shape == (len(multipliers), 2)
    np.testing.assert_allclose(results["floors"][:-1], np.outer(multipliers[:-1], floors))
    np.testing.assert_allclose(model.noise_floor_, results["floors"][chosen])

    # The fit is the plain fit at the chosen floor.
    refit = quiet_fit(cCS(method="normalized_index", noise_floor=model.noise_floor_), data)
    np.testing.assert_allclose(model.region1_loadings_, refit.region1_loadings_)
    np.testing.assert_allclose(model.region2_loadings_, refit.region2_loadings_)
    np.testing.assert_allclose(model.contrast_values_, refit.contrast_values_)
    assert model.meta_["noise_floor"] == "cv"
    assert model.meta_["noise_floor_multiplier"] == model.noise_floor_multiplier_
    assert model.meta_["cv_folds"] == 5 and model.meta_["cv_gap"] == 0 and model.meta_["cv_components"] == 1
    assert model.meta_["cv_score"] == "absolute"


def test_among_candidates_with_the_same_score_the_largest_floor_is_chosen(data):
    """Floors above every singular value all give the components of 'difference', hence the same score.

    In the fit on all the data the smaller of these floors need not be above every singular value any more.
    The largest one is, so the fit that is returned is the one that was scored.
    """
    model = quiet_fit(cCS(method="normalized_index", noise_floor="cv", cv_multipliers=(500.0, np.inf, 5000.0)), data)
    score = model.cv_results_["score"]
    assert score[0] == score[1] == score[2]
    assert np.isinf(model.noise_floor_multiplier_)
    plain = quiet_fit(cCS(method="difference"), data)
    np.testing.assert_allclose(cosines(model.region1_loadings_[:, :2], plain.region1_loadings_[:, :2]), 1.0, atol=1e-8)


def test_the_best_candidate_is_the_largest_floor_among_those_with_the_best_score():
    multipliers = np.array([0.5, 1.0, 4.0, np.inf])
    assert selection.best_candidate(np.array([0.1, 0.3, 0.2, 0.2]), multipliers) == 1
    assert selection.best_candidate(np.array([0.1, 0.3, 0.3, 0.2]), multipliers) == 2
    assert selection.best_candidate(np.array([0.3, 0.3 - 1e-15, 0.1, 0.3 + 1e-15]), multipliers) == 3    # rounding
    assert selection.best_candidate(np.array([0.3, 0.3 - 1e-9, 0.1, 0.1]), multipliers) == 0            # a difference
    assert selection.best_candidate(np.array([np.nan, 0.3, np.nan, 0.3]), multipliers) == 3
    assert selection.best_candidate(np.array([0.3, 0.3, 0.3]), np.array([4.0, 16.0, 1.0])) == 1         # in any order
    with pytest.raises(ValueError, match="no candidate floor"):
        selection.best_candidate(np.array([np.nan, np.nan]), multipliers[:2])


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_candidates_that_differ_by_rounding_only_count_as_the_same(seed):
    """With one direction in the support basis every floor gives the same component: the last digit must not decide."""
    model = quiet_fit(cCS(method="normalized_index", noise_floor="cv", max_basis_dim=1), recording(seed=seed))
    assert np.ptp(model.cv_results_["score"]) < 1e-12
    assert np.isinf(model.noise_floor_multiplier_)


def test_the_default_candidates_span_the_dial_from_a_quarter_of_the_analytic_floor_to_no_normalization(data):
    model = quiet_fit(cCS(method="normalized_index", noise_floor="cv"), data)
    multipliers = model.cv_results_["multipliers"]
    np.testing.assert_array_equal(multipliers, selection.DEFAULT_MULTIPLIERS)
    assert multipliers[0] == 0.25 and 1.0 in multipliers and np.isinf(multipliers[-1])
    assert np.all(np.diff(multipliers[:-1]) > 0)


def test_no_normalization_is_a_candidate_and_gives_the_plain_difference_of_the_cross_covariances(data):
    """Only the far end of the dial is offered, so the fit must be the SVD of A - B."""
    model = quiet_fit(cCS(method="normalized_index", noise_floor="cv", cv_multipliers=(np.inf,)), data)
    plain = quiet_fit(cCS(method="difference"), data)
    assert np.isinf(model.noise_floor_multiplier_)
    np.testing.assert_allclose(cosines(model.region1_loadings_[:, :3], plain.region1_loadings_[:, :3]), 1.0, atol=1e-8)
    np.testing.assert_allclose(cosines(model.region2_loadings_[:, :3], plain.region2_loadings_[:, :3]), 1.0, atol=1e-8)

    # The floor that is reported is the smallest one that normalizes nothing: the largest singular value.
    normalized = [unit_norm_z_scores(array) for array in data]
    largest = [np.linalg.norm(normalized[0].T @ normalized[1], 2), np.linalg.norm(normalized[2].T @ normalized[3], 2)]
    np.testing.assert_allclose(model.noise_floor_, largest)
    np.testing.assert_allclose(model.cv_results_["floors"][0], largest)


def test_a_weak_signal_that_only_a_has_is_found_and_the_chosen_floor_is_inside_the_dial():
    """A strong slow signal is common to both conditions; a weaker one exists in A only.

    At a zero floor and without normalization the first component of the package misses the weak signal
    (its scores correlate with it at 0.13 or less); in between it follows it (0.9).
    """
    arrays, signal = recording_with_signal(seed=11, n_a=3000, n_b=3000, p=30, q=25, shared=2.0, specific=0.5)
    model = quiet_fit(cCS(method="normalized_index", noise_floor="cv"), arrays)
    results = model.cv_results_
    chosen = int(np.argmax(results["score"]))
    assert np.isfinite(model.noise_floor_multiplier_)
    assert results["coupling_A"][:, chosen].mean() > 0.3
    assert abs(results["coupling_B"][:, chosen].mean()) < 0.1
    assert results["score"][chosen] > results["score"][-1] + 0.1        # clearly better than no normalization
    for scores in (model.region1_scores_condA, model.region2_scores_condA):
        assert abs(np.corrcoef(scores[:, 0], signal)[0, 1]) > 0.7


def test_spike_counts_given_as_integers_are_accepted(data):
    counts = [np.round(4 * array).astype(np.int64) for array in data]
    settings = dict(method="normalized_index", noise_floor="cv", cv_multipliers=(1.0, 4.0))
    from_integers = quiet_fit(cCS(**settings), counts)
    from_floats = quiet_fit(cCS(**settings), [array.astype(float) for array in counts])
    np.testing.assert_allclose(from_integers.cv_results_["score"], from_floats.cv_results_["score"])


# ---------------------------------------------------------------- a gap for each condition
def test_the_gap_can_be_given_for_each_condition(data):
    """A trial can have more rows in one condition than in the other, so the gap can be a pair of row counts."""
    settings = dict(method="normalized_index", normalize=True, n_folds=3, multipliers=(1.0, 4.0), n_leading=1)
    model = assert_same_as_brute_force(data, gap=(9, 2), **settings)
    assert model.meta_["cv_gap"] == (9, 2)
    exchanged = cross_validated(data, gap=(2, 9), **settings)
    assert not np.allclose(model.cv_results_["coupling_A"], exchanged.cv_results_["coupling_A"], atol=1e-6)


# ---------------------------------------------------------------- decompositions that fail
def test_an_svd_that_does_not_converge_is_repeated_with_the_classical_routine(data, monkeypatch):
    """LAPACK's divide-and-conquer SVD fails on rare finite matrices; its classical routine solves the same problem."""
    template = cCS(method="normalized_index", noise_floor="cv", cv_multipliers=(0.5, 2.0, np.inf))
    expected = selection.cross_validate(template, *data)
    reliable, refused = selection.svd, []

    def unreliable(matrix, *args, **options):
        if options.get("lapack_driver", "gesdd") == "gesdd":
            refused.append(matrix.shape)
            raise np.linalg.LinAlgError("SVD did not converge")
        return reliable(matrix, *args, **options)
    monkeypatch.setattr(selection, "svd", unreliable)
    found = selection.cross_validate(template, *data)
    assert refused
    np.testing.assert_allclose(found["coupling_A"], expected["coupling_A"], atol=1e-8)
    np.testing.assert_allclose(found["coupling_B"], expected["coupling_B"], atol=1e-8)
    np.testing.assert_allclose(found["floors"], expected["floors"])


@pytest.mark.parametrize("route", ROUTES[1:])
def test_top_singular_triplets_come_from_a_full_svd_when_the_eigensolver_fails(monkeypatch, route):
    def fail(*args, **options):
        raise np.linalg.LinAlgError("the eigenvalue computation did not converge")
    take(monkeypatch, route)
    monkeypatch.setattr(selection, "eigh", fail)
    matrix = np.random.default_rng(3).standard_normal((40, 30))
    left, values, right = selection.top_singular_triplets(matrix, 5)
    np.testing.assert_allclose(values, np.linalg.svd(matrix, compute_uv=False)[:5], rtol=1e-10)
    np.testing.assert_allclose(np.sum(left * (matrix @ right), axis=0), values, rtol=1e-10)


def test_a_candidate_whose_fit_fails_numerically_is_left_out_with_a_warning(square_data, monkeypatch):
    """A truncated basis is solved by the package's own solver. If that fails at one candidate, the others are compared."""
    floor = analytic_floor(square_data[0], square_data[1], True)
    solve = cCS._compute_contrastive_covariance

    def failing_at_the_middle_candidate(self, cov_A, cov_B, floors):
        if 1.5 * floor < floors[0] < 4 * floor:      # twice the floor of the training rows, which is a little higher
            raise np.linalg.LinAlgError("SVD did not converge")
        return solve(self, cov_A, cov_B, floors)
    monkeypatch.setattr(cCS, "_compute_contrastive_covariance", failing_at_the_middle_candidate)
    model = cCS(method="normalized_index", noise_floor="cv", cv_folds=3, cv_multipliers=(0.5, 2.0, 8.0), max_basis_dim=5)
    with pytest.warns(RuntimeWarning, match="left out"):
        quiet_fit(model, square_data)
    score = model.cv_results_["score"]
    assert np.isnan(score[1]) and np.all(np.isfinite(score[[0, 2]]))
    assert model.noise_floor_multiplier_ in (0.5, 8.0)


# ---------------------------------------------------------------- coupling that spans fewer directions than units
FEW_DIRECTIONS = [dict(n_a=48, n_b=42, p=110, q=130),      # fewer rows than units in both regions
                  dict(n_a=48, n_b=42, p=110, q=30),       # ... in one region
                  dict(n_a=400, n_b=360, p=8, q=90),       # a large region beside a small one
                  dict(n_a=400, n_b=360, p=90, q=8)]


def record_factor_sizes(monkeypatch):
    """List that receives the size of every matrix the selection module factors by Cholesky from now on."""
    sizes, factor = [], selection.cholesky

    def recording_factor(matrix, *args, **options):
        sizes.append(matrix.shape[0])
        return factor(matrix, *args, **options)
    monkeypatch.setattr(selection, "cholesky", recording_factor)
    return sizes


def test_with_fewer_rows_than_units_the_candidates_are_solved_in_the_span_of_the_training_rows(monkeypatch):
    """A cross-covariance is a sum over rows: 40 and 36 rows give at most 76 directions with coupling per region."""
    arrays = recording(seed=5, n_a=40, n_b=36, p=120, q=150)
    sizes = record_factor_sizes(monkeypatch)
    quiet_fit(cCS(method="normalized_index", noise_floor="cv", cv_folds=3, cv_multipliers=(0.5, 2.0)), arrays)
    assert sizes and max(sizes) <= 76


def test_a_large_region_beside_a_small_one_is_solved_in_the_span_of_its_coupling(monkeypatch):
    """With 8 units in region 1 each cross-covariance has rank 8 at most: 16 directions of region 2 hold both."""
    arrays = recording(seed=5, n_a=400, n_b=360, p=8, q=90)
    sizes = record_factor_sizes(monkeypatch)
    quiet_fit(cCS(method="normalized_index", noise_floor="cv", cv_folds=3, cv_multipliers=(0.5, 2.0)), arrays)
    assert sizes and max(sizes) <= 16


@pytest.mark.parametrize("shape", FEW_DIRECTIONS)
@pytest.mark.parametrize("method", GENERALIZED)
@pytest.mark.parametrize("normalize", [True, False])
def test_held_out_coupling_equals_brute_force_when_coupling_spans_fewer_directions_than_units(shape, method, normalize):
    assert_same_as_brute_force(recording(seed=6, **shape), method=method, normalize=normalize, n_folds=3, gap=1,
                               multipliers=(0.5, 1.0, 3.0, np.inf), n_leading=2)


def test_a_unit_that_is_constant_in_the_training_rows_is_no_obstacle_in_the_span_of_the_rows():
    """Five folds of 12 rows in A: a unit that fires in the first block only is constant when that block is held out."""
    arrays = [array.copy() for array in recording(seed=8, n_a=60, n_b=55, p=150, q=140)]
    arrays[0][12:, 5] = 0.0
    model = quiet_fit(cCS(method="normalized_index", noise_floor="cv", cv_multipliers=(1.0, 4.0)), arrays)
    assert np.all(np.isfinite(model.cv_results_["coupling_A"])) and np.all(np.isfinite(model.cv_results_["coupling_B"]))


# ---------------------------------------------------------------- held-out blocks in which nothing varies
SILENT_BLOCK = slice(152, 228)      # the third of five blocks of condition B (380 rows)


def with_silent_block(seed, silent):
    """A recording in which a held-out block of B does not vary in region 1, in region 2 or in both."""
    arrays = [array.copy() for array in recording(seed=seed, p=6, q=5)]
    if silent in ("both regions", "region 1"):
        arrays[2][SILENT_BLOCK] = 0.0
    if silent in ("both regions", "region 2"):
        arrays[3][SILENT_BLOCK] = 0.0
    if silent == "a repeated row":
        arrays[2][SILENT_BLOCK] = arrays[2][SILENT_BLOCK.start]
        arrays[3][SILENT_BLOCK] = arrays[3][SILENT_BLOCK.start]
    return arrays


@pytest.mark.parametrize("silent", ["both regions", "region 1", "region 2", "a repeated row"])
@pytest.mark.parametrize("normalize", [True, False])
def test_a_held_out_block_in_which_the_scores_do_not_vary_counts_as_no_coupling(silent, normalize):
    """Rounding must not turn such a block into a correlation of 1, -1 or NaN."""
    settings = dict(method="normalized_index", normalize=normalize, n_folds=5, gap=0,
                    multipliers=(0.5, 1.0, 2.0, 4.0, np.inf), n_leading=2)
    for seed in (71, 72, 73):
        arrays = with_silent_block(seed, silent)
        with pytest.warns(RuntimeWarning, match="1 of 10 held-out blocks"):
            model = cross_validated(arrays, **settings)
        np.testing.assert_array_equal(model.cv_results_["coupling_B"][2], 0.0)
        assert np.all(np.isfinite(model.cv_results_["score"]))
        expected_a, expected_b = brute_force(arrays, **settings)          # the other blocks are scored as ever
        np.testing.assert_allclose(model.cv_results_["coupling_A"], expected_a, atol=1e-6)
        np.testing.assert_allclose(model.cv_results_["coupling_B"], expected_b, atol=1e-6)


def test_an_ordinary_fit_raises_no_warning(data):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quiet_fit(cCS(method="normalized_index", noise_floor="cv"), data)


# ---------------------------------------------------------------- folds that cannot give the components asked for
def test_a_fold_without_the_components_asked_for_is_reported_as_such():
    """Region 1 has two units; one is active in the first block only, so the first fold trains on one unit."""
    rng = np.random.default_rng(0)
    arrays = [rng.standard_normal(shape) for shape in ((200, 2), (200, 4), (200, 2), (200, 4))]
    arrays[0][40:, 1] = 0.0
    arrays[2][40:, 1] = 0.0
    with pytest.raises(ValueError, match="no candidate floor"):
        quiet_fit(cCS(method="normalized_index", noise_floor="cv", cv_components=2), arrays)
    model = quiet_fit(cCS(method="normalized_index", noise_floor="cv", cv_components=1), arrays)
    assert np.all(np.isfinite(model.cv_results_["score"]))


def test_components_without_any_contrast_are_not_scored():
    """Eight training rows of A give its cross-covariance at most seven directions: an eighth component is arbitrary."""
    arrays = recording(seed=5, n_a=12, n_b=300, p=9, q=9)
    settings = dict(method="ratio", noise_floor="cv", cv_folds=3, cv_multipliers=(1.0, 4.0))
    with pytest.raises(ValueError, match="no candidate floor"):
        quiet_fit(cCS(cv_components=8, **settings), arrays)
    model = quiet_fit(cCS(cv_components=2, **settings), arrays)
    assert np.all(np.isfinite(model.cv_results_["score"]))


def test_a_held_out_block_needs_three_rows():
    """With two rows every correlation is 1 or -1."""
    template = cCS(method="normalized_index", noise_floor="cv", cv_folds=20)
    with pytest.raises(ValueError, match="cv_folds"):
        selection.validated_settings(template, (40, 4), (40, 3), (40, 4), (40, 3))
    assert selection.validated_settings(template, (60, 4), (60, 3), (60, 4), (60, 3)).n_folds == 20


# ---------------------------------------------------------------- settings
@pytest.mark.parametrize("settings, message", [
    (dict(condition_number_tol=1.5), "condition_number_tol must be in"),
    (dict(max_basis_dim=0), "max_basis_dim must be at least 1"),
    (dict(basis_truncation="none"), "basis_truncation must be"),
])
def test_invalid_settings_of_the_fit_are_reported_as_a_plain_fit_reports_them(data, settings, message):
    for noise_floor in ("analytic", "cv"):
        with pytest.raises(ValueError, match=message):
            quiet_fit(cCS(method="normalized_index", noise_floor=noise_floor, **settings), data)


def test_an_effective_sample_size_for_one_condition_leaves_the_other_at_its_sample_count(data):
    model = assert_same_as_brute_force(data, method="normalized_index", normalize=True, n_folds=3, gap=0,
                                       multipliers=(1.0, 3.0), n_leading=1, effective_n=(140.0, None))
    unit = [analytic_floor(data[0], data[1], True, 140.0), analytic_floor(data[2], data[3], True)]
    np.testing.assert_allclose(model.noise_floor_, model.noise_floor_multiplier_ * np.array(unit))


def test_the_results_do_not_share_memory_with_the_settings(data):
    multipliers = np.array([0.5, 2.0, 8.0])
    model = quiet_fit(cCS(method="normalized_index", noise_floor="cv", cv_multipliers=multipliers), data)
    multipliers *= 10
    np.testing.assert_array_equal(model.cv_results_["multipliers"], [0.5, 2.0, 8.0])


def test_the_gap_of_each_condition_can_be_an_array(data):
    settings = dict(method="normalized_index", noise_floor="cv", cv_multipliers=(1.0, 4.0))
    from_array = quiet_fit(cCS(cv_gap=np.array([7, 1]), **settings), data)
    from_tuple = quiet_fit(cCS(cv_gap=(7, 1), **settings), data)
    np.testing.assert_array_equal(from_array.cv_results_["score"], from_tuple.cv_results_["score"])
    assert from_array.meta_["cv_gap"] == (7, 1) and all(type(gap) is int for gap in from_array.meta_["cv_gap"])


@pytest.mark.parametrize("condition, array", [("A", 0), ("A", 1), ("B", 2), ("B", 3)])
def test_a_unit_that_never_varies_in_a_condition_is_named_before_the_cross_validation(data, condition, array):
    """With normalize=True such a unit cannot be z-scored, and the fit on all the data would fail on it."""
    arrays = [region.copy() for region in data]
    arrays[array][:, 4] = 3.0
    with pytest.raises(ValueError, match=f"constant in condition {condition}"):
        quiet_fit(cCS(method="normalized_index", noise_floor="cv"), arrays)
    model = quiet_fit(cCS(method="normalized_index", noise_floor="cv", normalize=False, cv_multipliers=(1.0, 4.0)), arrays)
    assert np.all(np.isfinite(model.cv_results_["score"]))            # nothing is z-scored without normalize


# ---------------------------------------------------------------- values far from the rest
EXTREME = dict(method="normalized_index", normalize=True, n_folds=4, gap=0, multipliers=(0.25, 1.0, 3.0, 12.0, np.inf),
               n_leading=1)


def assert_close_to_brute_force(arrays, atol, **settings):
    model = cross_validated(arrays, **settings)
    expected_a, expected_b = brute_force(arrays, **settings)
    np.testing.assert_allclose(model.cv_results_["coupling_A"], expected_a, atol=atol)
    np.testing.assert_allclose(model.cv_results_["coupling_B"], expected_b, atol=atol)


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("n_samples, value", [(420, 1e5), (420, 1e7), (420, 1e8), (420, 1e10),
                                              (4000, 1e6), (4000, 1e8), (40000, 1e9)])
def test_an_extreme_value_in_a_held_out_block_does_not_cost_its_fold_the_digits(n_samples, value, normalize):
    """The sums of the training rows come by subtraction; a value that dwarfs the rest must not swamp them.

    How many digits the subtraction costs depends on the value and on the number of rows, so both vary.
    """
    arrays = [array.copy() for array in recording(seed=21, n_a=n_samples, n_b=n_samples)]
    arrays[0][7, 3] = value
    assert_close_to_brute_force(arrays, 1e-9, **dict(EXTREME, normalize=normalize))


@pytest.mark.parametrize("shift", [1e3, 1e5, 1e7])
def test_a_block_far_from_the_others_does_not_cost_the_other_folds_their_digits(shift):
    arrays = [array.copy() for array in recording(seed=21)]
    arrays[0][:105] += shift            # the first of four blocks of A
    assert_close_to_brute_force(arrays, 1e-9, **EXTREME)


# ---------------------------------------------------------------- constant in the training rows, with many rows
def active_in_one_row(n_samples, base, active=1.0, seed=0, p=20, q=15):
    """One condition in which unit 3 of region 1 stays at `base` except in one row of the second of five blocks."""
    rng = np.random.default_rng(seed)
    shared = rng.standard_normal((n_samples, 1))
    region1 = rng.poisson(2.0, (n_samples, p)) + shared
    region2 = rng.standard_normal((n_samples, q)) + shared
    region1[:, 3] = base
    region1[n_samples // 5 + 17, 3] += active
    return region1, region2


@pytest.mark.parametrize("n_samples", [1_000, 10_000, 100_000])
@pytest.mark.parametrize("base", [0.0, 1.5, 0.1, 1e3])
def test_a_unit_that_is_constant_in_the_training_rows_has_no_weight_however_many_rows_there_are(n_samples, base):
    """Its variance in the training rows is zero. Sums by subtraction give it as a difference of large
    numbers, which rounding can leave positive: the unit would get a weight of billions instead of none."""
    region1, region2 = active_in_one_row(n_samples, base)
    fold = selection.fold_moments(region1, region2, 5, 0)[1]
    training = selection.training_cross_covariance(selection.training_sums(fold, region1, region2), True)
    assert training.weight_1[3] == 0.0
    np.testing.assert_array_equal(training.cross_cov[3], 0.0)
    assert training.mean_1[3] == pytest.approx(base, rel=1e-12, abs=1e-12)


def scaled_by_hand(training_rows, rows):
    """`rows` as normalize=True scales them with the statistics of `training_rows`.

    A unit that is constant in the training rows becomes a column of zeros.
    """
    varies = ~np.all(training_rows == training_rows[0], axis=0)
    scaled = np.zeros(rows.shape)
    spread = training_rows[:, varies].std(0) * np.sqrt(len(training_rows))  # the norm of the centred column
    scaled[:, varies] = (rows[:, varies] - training_rows[:, varies].mean(0)) / spread
    return scaled


def brute_force_with_columns_of_zeros(arrays, method, n_folds, multipliers):
    """The reference loop for normalize=True when units are constant in the training rows of a fold.

    A plain fit cannot z-score such a unit. Here every fold is scaled by hand and fitted with
    normalize=False, so that the unit is a column of zeros in that fold. Returns the held-out coupling of
    the first component in A and in B, each (fold, floor, 1).
    """
    coupling = np.full((2, n_folds, len(multipliers), 1), np.nan)
    for fold in range(n_folds):
        rows = [split(len(arrays[2 * condition]), n_folds, 0, fold) for condition in range(2)]
        train = [scaled_by_hand(arrays[i][rows[i // 2][0]], arrays[i][rows[i // 2][0]]) for i in range(4)]
        test = [scaled_by_hand(arrays[i][rows[i // 2][0]], arrays[i][rows[i // 2][1]]) for i in range(4)]
        floors = [analytic_floor(train[first], train[first + 1], False) for first in (0, 2)]
        for index, multiplier in enumerate(multipliers):
            model = fit_at(train, method, False, floors, multiplier, 1)
            for condition in range(2):
                first = test[2 * condition] @ model.region1_loadings_[:, 0]
                second = test[2 * condition + 1] @ model.region2_loadings_[:, 0]
                coupling[condition, fold, index, 0] = held_out_correlation(first, second)
    return coupling


@pytest.mark.parametrize("method", GENERALIZED)
@pytest.mark.parametrize("n_samples", [600, 30_000])
def test_a_unit_that_is_constant_in_the_training_rows_of_a_fold_is_a_column_of_zeros_in_that_fold(method, n_samples):
    """Units that fire in one block only, in both regions and both conditions, against the loop scaled by hand."""
    rng = np.random.default_rng(n_samples)
    arrays = [rng.poisson(1.5, (n_samples, size)) + rng.standard_normal((n_samples, 1)) for size in (9, 7, 9, 7)]
    arrays[1] = arrays[1] + 0.5 * arrays[0][:, :1]
    blocks = selection.contiguous_blocks(n_samples, 5)
    for array, unit, block, base in ((arrays[0], 2, 1, 0.0), (arrays[1], 4, 3, 2.5), (arrays[2], 0, 0, 0.0),
                                     (arrays[3], 6, 4, 0.1), (arrays[0], 8, 1, 1e3)):
        array[:, unit] = base
        active = rng.choice(np.arange(blocks[block].start, blocks[block].stop), size=4, replace=False)
        array[active, unit] += rng.poisson(1.0, 4) + 1.0
    multipliers = (0.5, 1.0, 3.0, np.inf)
    model = quiet_fit(cCS(method=method, noise_floor="cv", cv_multipliers=multipliers), arrays)
    expected = brute_force_with_columns_of_zeros(arrays, method, 5, multipliers)
    np.testing.assert_allclose(model.cv_results_["coupling_A"], expected[0], atol=1e-9)
    np.testing.assert_allclose(model.cv_results_["coupling_B"], expected[1], atol=1e-9)


@pytest.mark.parametrize("n_samples, base", [(10_000, 0.0), (10_000, 1.5), (100_000, 0.1)])
def test_what_a_unit_does_in_a_held_out_block_does_not_matter_if_it_is_constant_in_the_training_rows(n_samples, base):
    """With no weight in that fold the unit adds nothing to the held-out scores, however active it is there."""
    condition_b = active_in_one_row(n_samples, 0.5, seed=1)
    condition_b[0][:, 3] = np.random.default_rng(2).standard_normal(n_samples)
    settings = dict(method="normalized_index", noise_floor="cv", cv_multipliers=(1.0, 4.0, np.inf))
    held_out = []
    for active in (1.0, 3.0, 50.0):
        model = quiet_fit(cCS(**settings), (*active_in_one_row(n_samples, base, active), *condition_b))
        held_out.append(np.stack([model.cv_results_["coupling_A"][1], model.cv_results_["coupling_B"][1]]))
    np.testing.assert_allclose(held_out[1], held_out[0], atol=1e-9)
    np.testing.assert_allclose(held_out[2], held_out[0], atol=1e-9)


def test_sums_are_taken_from_the_rows_again_only_where_digits_were_lost(data, monkeypatch):
    again = []
    from_rows = selection.sums_of_rows
    monkeypatch.setattr(selection, "sums_of_rows", lambda *args: again.append(1) or from_rows(*args))
    settings = dict(method="normalized_index", noise_floor="cv", cv_multipliers=(1.0, 4.0))
    quiet_fit(cCS(**settings), data)
    silent = [array.copy() for array in data]
    silent[0][84:, 5] = 0.0             # constant in the training rows of the first fold: no digits lost
    quiet_fit(cCS(**settings), silent)
    assert not again
    extreme = [array.copy() for array in data]
    extreme[0][7, 3] = 1e9              # in the first of five blocks of A
    quiet_fit(cCS(**settings), extreme)
    assert len(again) == 1


# ---------------------------------------------------------------- floors that are tiny next to the coupling
def test_floors_that_are_tiny_next_to_the_coupling_are_left_to_the_package_solver(square_data, monkeypatch):
    """Far below the coupling the package inverts the denominators on their numerical range only."""
    handed_over = []
    generic = selection.generic_components

    def spy(template, cross_cov_A, cross_cov_B, floors, n_leading):
        handed_over.append(len(floors))
        return generic(template, cross_cov_A, cross_cov_B, floors, n_leading)
    monkeypatch.setattr(selection, "generic_components", spy)
    quiet_fit(cCS(method="normalized_index", noise_floor="cv", cv_multipliers=(1e-9, 1e-7, 1.0, 4.0)), square_data)
    assert handed_over == [2] * 5       # two of the four candidates, in each of the five folds


def test_held_out_coupling_equals_brute_force_at_tiny_floors(square_data):
    assert_same_as_brute_force(square_data, method="normalized_index", normalize=True, n_folds=3, gap=0,
                               multipliers=(1e-9, 1e-7, 1e-5, 1.0), n_leading=2)


# ---------------------------------------------------------------- speed
def best_time(function, repeats=3):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return min(times)


def test_choosing_among_fifteen_floors_costs_a_few_plain_fits_not_seventy_five():
    """Five folds times fifteen floors is 75 fits by brute force. The choice must cost far less."""
    arrays = recording(seed=5, n_a=30000, n_b=30000, p=60, q=50)
    plain = best_time(lambda: quiet_fit(cCS(method="normalized_index"), arrays))
    chosen = best_time(lambda: quiet_fit(cCS(method="normalized_index", noise_floor="cv"), arrays))
    assert chosen < 8 * plain, f"cross-validated fit {chosen:.2f} s, plain fit {plain:.2f} s"


def test_choosing_stays_cheap_when_decompositions_dominate():
    """Many units and few samples: the cost is in the decompositions, which the floors of a fold share."""
    arrays = recording(seed=6, n_a=1500, n_b=1500, p=300, q=280)
    plain = best_time(lambda: quiet_fit(cCS(method="normalized_index"), arrays), repeats=2)
    chosen = best_time(lambda: quiet_fit(cCS(method="normalized_index", noise_floor="cv"), arrays), repeats=2)
    assert chosen < 20 * plain, f"cross-validated fit {chosen:.2f} s, plain fit {plain:.2f} s"


def test_choosing_costs_a_few_plain_fits_when_there_are_fewer_rows_than_units():
    arrays = recording(seed=7, n_a=150, n_b=150, p=500, q=450)
    plain = best_time(lambda: quiet_fit(cCS(method="normalized_index"), arrays))
    chosen = best_time(lambda: quiet_fit(cCS(method="normalized_index", noise_floor="cv"), arrays))
    assert chosen < 6 * plain, f"cross-validated fit {chosen:.2f} s, plain fit {plain:.2f} s"


def test_choosing_costs_a_few_plain_fits_when_one_region_is_much_larger_than_the_other():
    arrays = recording(seed=7, n_a=3000, n_b=3000, p=30, q=800)
    plain = best_time(lambda: quiet_fit(cCS(method="normalized_index"), arrays))
    chosen = best_time(lambda: quiet_fit(cCS(method="normalized_index", noise_floor="cv"), arrays))
    assert chosen < 5 * plain, f"cross-validated fit {chosen:.2f} s, plain fit {plain:.2f} s"



# ---------------------------------------------------------------- what is refused, what is left alone
def test_the_difference_method_has_no_floor_to_choose(data):
    with pytest.raises(ValueError, match="difference"):
        quiet_fit(cCS(method="difference", noise_floor="cv"), data)


@pytest.mark.parametrize("settings, message", [
    (dict(cv_folds=1), "cv_folds"),
    (dict(cv_folds=2.5), "cv_folds"),
    (dict(cv_folds=400), "cv_folds"),               # condition B has 380 samples
    (dict(cv_gap=-1), "cv_gap"),
    (dict(cv_gap=1.5), "cv_gap"),
    (dict(cv_gap=300), "cv_gap"),                   # nothing would be left to train on
    (dict(cv_gap=(1, 2, 3)), "cv_gap"),             # one number, or one per condition
    (dict(cv_gap=(1.5, 2)), "cv_gap"),
    (dict(cv_gap=(0, -1)), "cv_gap"),
    (dict(cv_gap=(0, 300)), "cv_gap"),              # nothing would be left to train on in B
    (dict(cv_multipliers=()), "cv_multipliers"),
    (dict(cv_multipliers=(1.0, -2.0)), "cv_multipliers"),
    (dict(cv_multipliers=(1.0, np.nan)), "cv_multipliers"),
    (dict(cv_score="largest"), "cv_score"),
    (dict(cv_score=None), "cv_score"),
    (dict(cv_components=0), "cv_components"),
    (dict(cv_components=10), "cv_components"),      # region 2 has 9 units
    (dict(cv_folds=150), "cv_folds"),               # blocks of two rows: every correlation would be 1 or -1
    (dict(cv_multipliers={0.5, 1.0}), "cv_multipliers"),        # not a sequence
    (dict(cv_multipliers="auto"), "cv_multipliers"),
    (dict(cv_components=2, max_basis_dim=1), "cv_components"),  # a fit with one direction has one component
    (dict(effective_n=0), "effective_n"),
    (dict(effective_n=-5.0), "effective_n"),
    (dict(effective_n=np.nan), "effective_n"),
    (dict(effective_n=(100.0, -1.0)), "effective_n"),
    (dict(effective_n=(0, 100.0)), "effective_n"),
    (dict(effective_n=(1.0, 2.0, 3.0)), "effective_n"),
    (dict(effective_n="many"), "effective_n"),
])
def test_settings_that_cannot_work_are_refused_with_their_name(data, settings, message):
    with pytest.raises(ValueError, match=message):
        quiet_fit(cCS(method="normalized_index", noise_floor="cv", **settings), data)


def test_data_with_missing_values_are_refused_before_any_decomposition(data):
    arrays = [array.copy() for array in data]
    arrays[1][17, 2] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        quiet_fit(cCS(method="normalized_index", noise_floor="cv"), arrays)


def test_the_default_fit_is_untouched_and_has_no_cross_validation_results(data):
    model = quiet_fit(cCS(method="normalized_index"), data)
    floors = (analytic_floor(data[0], data[1], True), analytic_floor(data[2], data[3], True))
    np.testing.assert_allclose(model.noise_floor_, floors)
    assert model.meta_["noise_floor"] == "analytic"
    assert not hasattr(model, "cv_results_") and not hasattr(model, "noise_floor_multiplier_")
    assert not any(key in model.meta_ for key in CV_META_KEYS)


def test_a_later_fit_with_a_fixed_floor_drops_the_cross_validation_results(data):
    model = quiet_fit(cCS(method="normalized_index", noise_floor="cv", cv_multipliers=(1.0, 4.0)), data)
    model.noise_floor = "analytic"
    quiet_fit(model, data)
    assert not hasattr(model, "cv_results_") and not hasattr(model, "noise_floor_multiplier_")
    assert not any(key in model.meta_ for key in CV_META_KEYS)


def test_score_and_shuffle_null_use_the_chosen_floor(data):
    model = quiet_fit(cCS(method="normalized_index", noise_floor="cv", cv_multipliers=(1.0, 4.0)), data)
    with contextlib.redirect_stdout(io.StringIO()):
        null = model.shuffle_null(*data, n_shuffles=3)
        values = model.score(*data)
    assert null.shape == (3, model.N_dim) and np.all(np.isfinite(null))
    np.testing.assert_allclose(values, model.contrast_values_, rtol=1e-6, atol=1e-9)


# ---------------------------------------------------------------- found by the second audit of the branch
def test_settings_given_as_numpy_integers_are_stored_as_plain_integers(data):
    """The metadata is meant to be saved with the result; json refuses numpy integers."""
    import json
    model = quiet_fit(cCS(method="normalized_index", noise_floor="cv", cv_folds=np.int64(4), cv_components=np.int64(2)), data)
    assert type(model.meta_["cv_folds"]) is int and type(model.meta_["cv_components"]) is int
    choice = {key: model.meta_[key] for key in ("cv_folds", "cv_gap", "cv_components", "cv_multipliers")}
    assert json.loads(json.dumps(choice))["cv_folds"] == 4


def test_single_precision_data_without_normalization_are_scored_as_in_double_precision():
    """The sums over the rows are taken in double precision whatever the data are stored in.

    With a mean of 57 standard deviations the held-out coupling of single-precision data was off by 2e-4.
    """
    rng = np.random.default_rng(11)
    shared = rng.standard_normal((3000, 1))
    arrays = [57.0 + block for block in (shared + rng.standard_normal((3000, 14)), shared + rng.standard_normal((3000, 11)),
                                         rng.standard_normal((2600, 14)), rng.standard_normal((2600, 11)))]
    single = [block.astype(np.float32) for block in arrays]
    double = [block.astype(np.float64) for block in single]                   # the same values
    fits = [quiet_fit(cCS(method="normalized_index", normalize=False, noise_floor="cv"), blocks) for blocks in (single, double)]
    for key in ("coupling_A", "coupling_B"):
        assert np.allclose(fits[0].cv_results_[key], fits[1].cv_results_[key], atol=1e-9, equal_nan=True)


# ---------------------------------------------------------------- the score counts coupling in B whatever its sign
def opposite_sign_recording(seed=3, n_samples=2000, p=10, q=8, in_b=0.7):
    """One signal couples the two regions in A and, with the opposite sign and somewhat weaker, in B.

    in_b : size of the signal in B relative to A. The package puts a component first only if its coupling
    is larger in A than in B in size. With equal sizes that is decided by chance in every fold, and the
    first component is then the planted one in some folds and noise in others.
    """
    rng = np.random.default_rng(seed)
    load_1, load_2 = rng.standard_normal(p), rng.standard_normal(q)

    def condition(size, sign):
        signal = size * rng.standard_normal(n_samples)
        return (np.outer(signal, load_1) + rng.standard_normal((n_samples, p)),
                sign * np.outer(signal, load_2) + rng.standard_normal((n_samples, q)))

    return (*condition(1.0, 1.0), *condition(in_b, -1.0))


def test_the_score_is_the_size_of_the_coupling_in_a_minus_the_size_of_the_coupling_in_b():
    coupling_a = np.array([[[0.3], [0.30]], [[0.5], [0.40]]])               # (folds, candidates, components)
    coupling_b = np.array([[[-0.2], [0.10]], [[-0.4], [0.00]]])
    np.testing.assert_allclose(selection.selection_score(coupling_a, coupling_b, "absolute"), [0.4 - 0.3, 0.35 - 0.05])
    np.testing.assert_allclose(selection.selection_score(coupling_a, coupling_b, "signed"), [0.4 + 0.3, 0.35 - 0.05])


def test_coupling_whose_sign_changes_from_block_to_block_does_not_count():
    """The mean over the blocks is taken before the absolute value, so noise around zero stays zero."""
    coupling_a = np.array([[[0.4]], [[-0.4]]])
    coupling_b = np.array([[[0.1]], [[0.1]]])
    np.testing.assert_allclose(selection.selection_score(coupling_a, coupling_b, "absolute"), [-0.1])


def test_the_score_is_averaged_over_the_components_after_the_absolute_values():
    coupling_a = np.array([[[0.4, -0.2]], [[0.4, -0.2]]])
    coupling_b = np.array([[[-0.1, 0.0]], [[-0.1, 0.0]]])
    np.testing.assert_allclose(selection.selection_score(coupling_a, coupling_b, "absolute"), [(0.3 + 0.2) / 2])


def test_a_candidate_that_was_not_fitted_in_a_fold_has_no_score_under_either_rule():
    coupling_a = np.array([[[0.4], [np.nan]], [[0.4], [0.3]]])
    coupling_b = np.zeros((2, 2, 1))
    for kind in ("absolute", "signed"):
        score = selection.selection_score(coupling_a, coupling_b, kind)
        assert score[0] == pytest.approx(0.4) and np.isnan(score[1])


def test_coupling_of_opposite_sign_in_b_is_not_rewarded_unless_the_signed_score_is_asked_for():
    """The contrast finds the signal that has opposite signs in A and B; held out it is nearly as strong in B.

    The signed score of earlier versions (coupling in A minus in B) counts that as nearly twice the coupling.
    The default score counts only what A has more than B.
    """
    arrays = opposite_sign_recording()
    model = quiet_fit(cCS(method="normalized_index", noise_floor="cv"), arrays)
    signed = quiet_fit(cCS(method="normalized_index", noise_floor="cv", cv_score="signed"), arrays)
    for key in ("coupling_A", "coupling_B"):                                # the folds and the fits are the same
        np.testing.assert_array_equal(model.cv_results_[key], signed.cv_results_[key])
    in_a, in_b = (model.cv_results_[key].mean(axis=0)[:, 0] for key in ("coupling_A", "coupling_B"))
    assert np.all(in_a > 0.5) and np.all(in_b < -0.5)                       # the planted coupling, held out
    np.testing.assert_allclose(model.cv_results_["score"], np.abs(in_a) - np.abs(in_b))
    np.testing.assert_allclose(signed.cv_results_["score"], in_a - in_b)
    assert np.all(model.cv_results_["score"] < 0.3) and np.all(signed.cv_results_["score"] > 1.0)
    assert model.meta_["cv_score"] == "absolute" and signed.meta_["cv_score"] == "signed"

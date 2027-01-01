# -*- coding: utf-8 -*-
"""Choosing the noise floor of the contrastive communication subspace by cross-validation.

``cCS(noise_floor='cv')`` chooses the noise floor among multiples of the analytic floor (the "dial",
from a quarter of the analytic floor to no normalization at all). Each condition is cut into contiguous
blocks. For every fold and every candidate, the components are fitted on the rows outside the held-out
block and scored on that block: the correlation between the scores of region 1 and of region 2, in
condition A and in condition B, for the leading component(s). The score of a candidate is the size of
its mean coupling in A minus the size of its mean coupling in B (``selection_score``): coupling in B
counts against a candidate whatever its sign. The candidate with the largest score is chosen; among
candidates with the same score, the largest floor.

A loop of plain fits would pass over the data and decompose the cross-covariances once per fold and
candidate. Here the same numbers are obtained with much less work:

1. One pass over the data gives the sums of every block (``fold_moments``). The cross-covariance of
   the training rows of a fold follows by subtraction (``training_cross_covariance``). Units for
   which a subtraction would lose digits are looked up in the rows (``training_sums``).
2. Within a fold, the singular value decompositions of the cross-covariances are computed once and
   shared by all candidates. The floor only changes how the singular values enter the denominators.
3. For each candidate, only the leading components are computed, from a Cholesky factor of each
   denominator (``fast_components``).
4. Held-out rows are projected on the leading components of all candidates at once
   (``held_out_coupling``).
5. If a region has more units than the two conditions together have training rows, or more than
   twice the units of the other region, the cross-covariances have coupling in fewer directions
   than the region has units. Steps 2 and 3 then work inside the span of those directions
   (``coupled_spans``).

Settings that truncate the support basis (``max_basis_dim``, ``basis_truncation='noise_floor'``,
``condition_number_tol``) and candidates whose floor is zero or tiny next to the coupling are solved
by the solver of ``cCS`` itself (``generic_components``): the same numbers as a loop of plain fits,
with step 1 only.

Where the loop of plain fits has no answer, the rules here are:
- a unit that is constant in the training rows of a fold is a column of zeros in that fold (a plain
  fit on those rows cannot z-score it);
- a held-out block in which the scores of a component do not vary has coupling 0 (a correlation is
  not defined there; rounding would make it 1, -1 or NaN);
- a candidate that cannot give the components asked for in a fold, or only components without
  contrast (their direction is arbitrary), has no score and is not chosen.

Units: cross-covariances are "sum type" (R1^T R2), as everywhere in the package; floors are in the units
of the cross-covariance of the data as fitted (correlation units when ``normalize=True``).

Numerical limits: values whose squares leave the range of double precision (below about 1e-150 or
above about 1e150 in magnitude) are not supported; with ``normalize=False`` products of two sums of
squares are formed, and the range is about 1e-70 to 1e70. With ``normalize=False`` the fit works on
sums of products about zero, here as in a plain fit, so a value that dwarfs the others costs both the
same digits (a mean of 5,000 standard deviations: about 1e-7 in the held-out coupling). Two tests
use fixed tolerances and can err at extremes (found by an audit, not repaired): a held-out block is
called flat (``FLAT_SCORE``) when the units of a region differ in scale by a factor of 1e10 or more,
and a unit that is constant in a whole condition can escape ``CONSTANT_UNIT`` beyond about two
million rows, unless its value is a short binary fraction such as 0 or 1.5.
"""

import copy
import warnings
from collections import namedtuple
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky, eigh, qr, solve_triangular, svd

from ._noise_floor import analytic_noise_floor

# The candidates of the dial, in multiples of the analytic floor. numpy.inf: nothing is normalized.
DEFAULT_MULTIPLIERS = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 64.0, np.inf)

GENERALIZED_METHODS = ('ratio', 'normalized_difference', 'normalized_index')

# A matrix whose smaller side is below this gets a full SVD; larger ones get the leading triplets only,
# from the eigenvectors of the smaller Gram matrix.
FULL_SVD_BELOW = 64
# From this size on, only the leading eigenvectors of the Gram matrix are computed. Below it the whole
# decomposition is as fast or faster (the reduction to tridiagonal form dominates both).
PARTIAL_EIGH_FROM = 384
# Triplets computed beyond the wanted components, because components dominant in B are skipped.
EXTRA_CANDIDATES = 16
# Singular values at most this fraction of the largest one are treated as zero.
NEGLIGIBLE = 1e-6
# The Gram matrix squares the range of the singular values; below this fraction of the largest one the
# triplets it gives are not accurate enough, and a full SVD is used.
GRAM_RANGE = 1e-2
# A unit whose variance is at most this fraction of its mean square about the origin of its sums is
# constant. Sound only for sums that have lost no digits (see ``training_sums``).
CONSTANT_UNIT = 1e-12
# The training rows of a fold must hold at least this fraction of a unit's sum of squares in the whole
# condition (about its mean). Below it the sums by subtraction have lost digits: their rounding error is
# about machine precision times the sums of the whole condition, so the relative error of the unit's
# variance in the training rows is about machine precision divided by this fraction.
LOST_DIGITS = 1e-4
# Floors at most this fraction of the largest singular value are left to the solver of the package.
SMALL_FLOOR = 1e-6
# Scores whose range is at most this fraction of (largest row norm) x (norm of the weights) do not vary:
# rounding alone moves a score by a multiple of machine precision of that product.
FLAT_SCORE = 1e-10
# Scores of candidates closer than this are the same score (candidates that give the same components).
SAME_SCORE = 1e-12

Spectrum = namedtuple('Spectrum', 'left values right')  # economy SVD: (p, r), (r,) descending, (q, r)
Settings = namedtuple('Settings', 'multipliers n_folds gaps n_leading score')  # gaps: (rows in A, rows in B)
# How the held-out coupling in A and in B becomes the score of a candidate (``selection_score``).
SCORES = ('absolute', 'signed')


# ----------------------------------------------------------------------
# SUMS OVER SAMPLES
# ----------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class Moments:
    """Sums over a set of simultaneous samples of region 1 (p units) and region 2 (q units).

    The sums are taken about a fixed origin per unit (the mean of the condition), so that values far
    from zero cost no digits. Sums of different sets with the same origin add and subtract.
    """
    n: int                 # number of samples
    origin_1: np.ndarray   # (p,), data units
    origin_2: np.ndarray   # (q,)
    sum_1: np.ndarray      # (p,), sum of (x - origin_1)
    sum_2: np.ndarray      # (q,)
    square_1: np.ndarray   # (p,), sum of (x - origin_1)^2 per unit
    square_2: np.ndarray   # (q,)
    cross: np.ndarray      # (p, q), sum of (x - origin_1) (y - origin_2)^T

    def __add__(self, other):
        return self._combined(other, 1)

    def __sub__(self, other):
        return self._combined(other, -1)

    def _combined(self, other, sign):
        return Moments(self.n + sign * other.n, self.origin_1, self.origin_2,
                       self.sum_1 + sign * other.sum_1, self.sum_2 + sign * other.sum_2,
                       self.square_1 + sign * other.square_1, self.square_2 + sign * other.square_2,
                       self.cross + sign * other.cross)


def moments(region1, region2, origin_1=None, origin_2=None):
    """Sums of the rows of region1 (n, p) and region2 (n, q); the origin defaults to the column means.

    Everything is taken in double precision, whatever the data are stored in.
    """
    region1, region2 = np.asarray(region1, dtype=float), np.asarray(region2, dtype=float)
    origin_1 = np.mean(region1, axis=0) if origin_1 is None else np.asarray(origin_1, dtype=float)
    origin_2 = np.mean(region2, axis=0) if origin_2 is None else np.asarray(origin_2, dtype=float)
    centered_1 = region1 - origin_1
    centered_2 = region2 - origin_2
    return Moments(centered_1.shape[0], origin_1, origin_2, centered_1.sum(axis=0), centered_2.sum(axis=0),
                   np.einsum('ij,ij->j', centered_1, centered_1), np.einsum('ij,ij->j', centered_2, centered_2),
                   centered_1.T @ centered_2)


def contiguous_blocks(n_samples, n_folds):
    """Slices of ``n_folds`` consecutive blocks that cover the samples (sizes as ``numpy.array_split``)."""
    sizes = np.full(n_folds, n_samples // n_folds)
    sizes[:n_samples % n_folds] += 1
    stops = np.cumsum(sizes)
    return [slice(int(stop - size), int(stop)) for size, stop in zip(sizes, stops)]


@dataclass(frozen=True, eq=False)
class Fold:
    """One fold of one condition: the held-out block, and the sums that give those of the training rows."""
    test: slice         # rows of the held-out block
    total: Moments      # all rows of the condition
    excluded: Moments   # the held-out block and the ``gap`` rows on each side of it
    kept: tuple         # two slices: the training rows before and after the excluded rows

    @property
    def train(self):
        """Sums of the rows that are left to train on."""
        return self.total - self.excluded


def fold_moments(region1, region2, n_folds, gap):
    """Folds of one condition from one pass over its data.

    region1 : (n, p); region2 : (n, q), rows in temporal order.
    gap : number of rows left out of the training rows on each side of the held-out block.
    Returns a list of ``n_folds`` ``Fold``.
    """
    origin = np.mean(region1, axis=0), np.mean(region2, axis=0)
    blocks = contiguous_blocks(len(region1), n_folds)
    held_out = [moments(region1[block], region2[block], *origin) for block in blocks]
    total = held_out[0]
    for block_sums in held_out[1:]:
        total = total + block_sums
    return [_fold(block, block_sums, total, region1, region2, gap, origin)
            for block, block_sums in zip(blocks, held_out)]


def _fold(block, block_sums, total, region1, region2, gap, origin):
    """The fold that holds out one block: the sums of the ``gap`` rows on each side are added to its own."""
    n_samples = len(region1)
    before = slice(max(block.start - gap, 0), block.start)
    after = slice(block.stop, min(block.stop + gap, n_samples))
    excluded = block_sums
    if gap > 0:
        excluded = (block_sums + moments(region1[before], region2[before], *origin)
                    + moments(region1[after], region2[after], *origin))
    return Fold(block, total, excluded, (slice(0, before.start), slice(after.stop, n_samples)))


def training_sums(fold, region1, region2):
    """Sums of the rows a fold trains on.

    They come by subtraction: the sums of all rows minus those of the excluded rows. That is exact
    enough unless the excluded rows hold nearly all of a unit's variation in the condition (it is
    silent outside the held-out block; the block has a value that dwarfs the rest, or lies far from
    the other blocks). The variance of such a unit in the training rows is a small difference of
    large sums, and rounding decides it. These units are looked up in the rows: one that is constant
    there gets its exact sums; if one of them varies, the sums of the fold are taken from its rows.
    """
    sums = fold.train
    doubtful = _doubtful_units(sums, fold.total)
    if not (np.any(doubtful[0]) or np.any(doubtful[1])):
        return sums
    constants = [_constant_values(region, fold.kept, units) for region, units in zip((region1, region2), doubtful)]
    if constants[0] is None or constants[1] is None:
        return sums_of_rows(fold, region1, region2)
    return _with_constant_units(sums, doubtful, constants)


def _doubtful_units(sums, total):
    """Units whose variance in the rows behind ``sums`` cannot be trusted; boolean (p,) and (q,).

    sums : of the training rows, by subtraction; total : of all rows of the condition, same origin.
    """
    doubtful = []
    for square, unit_sum, of_condition in ((sums.square_1, sums.sum_1, total.square_1),
                                           (sums.square_2, sums.sum_2, total.square_2)):
        about_own_mean = square - unit_sum ** 2 / sums.n  # sum of squares of the training rows about their mean
        doubtful.append(about_own_mean < LOST_DIGITS * of_condition)
    return doubtful


def _constant_values(region, kept, units):
    """The value each of the given units keeps over the kept rows, (k,); None if one of them varies."""
    values = np.concatenate([np.asarray(region[rows])[:, units] for rows in kept])
    if not np.all(values == values[0]):
        return None
    return values[0].astype(float)


def _with_constant_units(sums, units, values):
    """``sums`` with the exact sums of units that are constant in the rows behind them.

    units : boolean (p,) and (q,); values : the constant of each of these units, data units.
    A unit at the constant c has the offset d = c - origin in every row: its sum is n d, its sum of
    squares n d^2, and its sum of products with any other unit d times that unit's sum.
    """
    offset_1, offset_2 = values[0] - sums.origin_1[units[0]], values[1] - sums.origin_2[units[1]]
    sum_1, sum_2 = sums.sum_1.copy(), sums.sum_2.copy()
    square_1, square_2, cross = sums.square_1.copy(), sums.square_2.copy(), sums.cross.copy()
    sum_1[units[0]], square_1[units[0]] = sums.n * offset_1, sums.n * offset_1 ** 2
    sum_2[units[1]], square_2[units[1]] = sums.n * offset_2, sums.n * offset_2 ** 2
    cross[units[0], :] = np.outer(offset_1, sum_2)
    cross[:, units[1]] = np.outer(sum_1, offset_2)
    return Moments(sums.n, sums.origin_1, sums.origin_2, sum_1, sum_2, square_1, square_2, cross)


def sums_of_rows(fold, region1, region2):
    """Sums of the rows a fold trains on, taken from the rows themselves about their own means."""
    rows_1, rows_2 = (np.concatenate([np.asarray(region[rows], dtype=float) for rows in fold.kept])
                      for region in (region1, region2))
    return moments(rows_1, rows_2, _own_origin(rows_1), _own_origin(rows_2))


def _own_origin(rows):
    """Column means; for a constant column its value itself, so that its sums are exactly zero."""
    origin = rows.mean(axis=0)
    constant = np.all(rows == rows[0], axis=0)
    origin[constant] = rows[0, constant]
    return origin


# ----------------------------------------------------------------------
# WHAT A FIT ON THE TRAINING ROWS STARTS FROM
# ----------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class Training:
    """Cross-covariance and scaling of a set of training rows of one condition, as ``fit`` would see them."""
    cross_cov: np.ndarray  # (p, q), units of the fit (correlation units if normalized)
    weight_1: np.ndarray   # (p,), factor per unit that takes data of region 1 to the space of the fit
    weight_2: np.ndarray   # (q,)   (1 / standard deviation if normalized, 0 for a constant unit; else 1)
    mean_1: np.ndarray     # (p,), mean of the training rows, data units
    mean_2: np.ndarray     # (q,)
    n: int                 # number of training rows
    spread_1: float        # root-mean-square column standard deviation of region 1 in the space of the fit
    spread_2: float


def training_cross_covariance(sums, normalize):
    """The cross-covariance ``fit`` would compute from the rows behind ``sums``, without those rows.

    normalize=True : columns are z-scored and scaled to unit norm, so the result is the correlation
    matrix of the rows. A unit that is constant in these rows gets weight 0 (``fit`` would give NaN).
    normalize=False : the plain sum of products R1^T R2.
    """
    mean_1, mean_2 = sums.sum_1 / sums.n, sums.sum_2 / sums.n  # about the origin
    variance_1 = _unit_variance(sums.square_1, mean_1, sums.n)
    variance_2 = _unit_variance(sums.square_2, mean_2, sums.n)
    means = sums.origin_1 + mean_1, sums.origin_2 + mean_2      # data units
    if not normalize:
        return Training(_products_about_zero(sums), np.ones_like(mean_1), np.ones_like(mean_2), *means, sums.n,
                        float(np.sqrt(variance_1.mean())), float(np.sqrt(variance_2.mean())))
    weight_1, weight_2 = _inverse_root(variance_1), _inverse_root(variance_2)
    centered = sums.cross - sums.n * np.outer(mean_1, mean_2)
    correlation = centered * np.outer(weight_1, weight_2) / sums.n
    # A unit-norm column has standard deviation 1 / sqrt(n); a constant unit is a column of zeros.
    spread_1 = float(np.sqrt(np.mean(weight_1 > 0) / sums.n))
    spread_2 = float(np.sqrt(np.mean(weight_2 > 0) / sums.n))
    return Training(correlation, weight_1, weight_2, *means, sums.n, spread_1, spread_2)


def _unit_variance(square, mean, n_samples):
    """Variance of each unit from its sums about the origin; exactly 0 for a constant unit.

    For a constant unit the two terms are equal up to rounding of their own size, which the threshold
    absorbs. (``training_sums`` has replaced sums that rounding of larger numbers had spoilt.)
    """
    mean_square = square / n_samples
    variance = mean_square - mean ** 2
    variance[variance <= CONSTANT_UNIT * mean_square] = 0.0
    return variance


def _inverse_root(variance):
    """1 / sqrt(variance) per unit, and 0 where the variance is 0."""
    weight = np.zeros_like(variance)
    live = variance > 0
    weight[live] = 1.0 / np.sqrt(variance[live])
    return weight


def _products_about_zero(sums):
    """Sum of products x y^T of the rows, (p, q), from the sums about the origin."""
    return (sums.cross + np.outer(sums.origin_1, sums.sum_2) + np.outer(sums.sum_1, sums.origin_2)
            + sums.n * np.outer(sums.origin_1, sums.origin_2))


def candidate_floors(template, training_A, training_B, multipliers, fractions=(1.0, 1.0)):
    """(tau_A, tau_B) of every candidate: multiples of the analytic floor of each condition.

    fractions : share of each condition's samples that the training rows are; an effective sample
    size given to ``cCS`` shrinks with it. A multiplier of ``numpy.inf`` gives infinite floors.
    """
    effective = _effective_sizes(template.effective_n)
    unit = []
    for training, effective_n, fraction in zip((training_A, training_B), effective, fractions):
        p, q = training.cross_cov.shape
        unit.append(analytic_noise_floor(training.n, p, q, training.spread_1, training.spread_2,
                                         None if effective_n is None else effective_n * fraction))
    return [(np.inf, np.inf) if np.isinf(m) else (m * unit[0], m * unit[1]) for m in multipliers]


def _effective_sizes(effective_n):
    """(effective n of A, of B) from the ``effective_n`` setting of ``cCS``; None means the sample count."""
    if effective_n is None:
        return (None, None)
    if np.isscalar(effective_n):
        return (effective_n, effective_n)
    return tuple(effective_n)


# ----------------------------------------------------------------------
# THE DIRECTIONS IN WHICH THE TRAINING ROWS CAN HAVE COUPLING
# ----------------------------------------------------------------------
def coupled_spans(trainings, folds, arrays, normalize):
    """Bases of the directions of each region in which the training rows of a fold can have coupling.

    trainings, folds : (of condition A, of condition B), ``Training`` and ``Fold`` of the same rows;
    arrays : the data (region 1 in A, region 2 in A, region 1 in B, region 2 in B).

    Returns (basis of region 1, basis of region 2) for ``leading_components``: orthonormal columns,
    or None for a region where these directions are not known to be fewer than its units.
    """
    matrices = [training.cross_cov for training in trainings]
    spans = []
    for region in (0, 1):
        row_sets = [[arrays[2 * condition + region][rows] for rows in fold.kept]
                    for condition, fold in enumerate(folds)]
        # The rows as the fit sees them: about the mean of the training rows if it normalizes.
        origins = [(training.mean_1, training.mean_2)[region] if normalize else 0.0 for training in trainings]
        weights = [(training.weight_1, training.weight_2)[region] for training in trainings]
        spans.append(_region_span(row_sets, origins, weights,
                                  [matrix if region == 0 else matrix.T for matrix in matrices]))
    return tuple(spans)


def _region_span(row_sets, origins, weights, matrices):
    """Orthonormal basis (units, r) of every direction of one region that can have coupling, or None.

    Two sets of vectors span these directions: the training rows of both conditions, scaled as the fit
    scales them (a cross-covariance is a sum over rows), and the columns of the two cross-covariances
    (as many as the other region has units). The smaller set is used if it has fewer vectors than the
    region has units (measured: this pays as soon as it is the case); otherwise None, which stands for
    all units.

    row_sets : per condition, the blocks of training rows of this region, each (n, units);
    origins, weights : per condition, what is subtracted from a row and the factor per unit;
    matrices : the two cross-covariances with the units of this region along the rows.
    """
    n_units = matrices[0].shape[0]
    n_rows = sum(len(block) for blocks in row_sets for block in blocks)
    n_columns = sum(matrix.shape[1] for matrix in matrices)
    if min(n_rows, n_columns) >= n_units:
        return None
    if n_columns <= n_rows:
        spanning = np.hstack(matrices)
    else:
        spanning = np.hstack([((np.asarray(block, dtype=float) - origin) * weight).T
                              for blocks, origin, weight in zip(row_sets, origins, weights) for block in blocks])
    return qr(spanning, mode='economic', check_finite=False)[0]


def _inside(cross_cov, basis_1, basis_2):
    """B1^T C B2: a cross-covariance in the coordinates of two bases; None stands for all units."""
    if basis_1 is not None:
        cross_cov = basis_1.T @ cross_cov
    if basis_2 is not None:
        cross_cov = cross_cov @ basis_2
    return cross_cov


def _outside(loadings, basis):
    """Loadings in the coordinates of a basis, back on the units; None stands for all units."""
    return loadings if basis is None else basis @ loadings


# ----------------------------------------------------------------------
# THE LEADING COMPONENTS AT EVERY CANDIDATE FLOOR
# ----------------------------------------------------------------------
def leading_components(template, cross_cov_A, cross_cov_B, floors, n_leading, spans=(None, None)):
    """Loadings of the first ``n_leading`` components of a fit, for every pair of floors.

    template : cCS, its settings are used (method, support basis); it is not modified.
    cross_cov_A, cross_cov_B : (p, q), as ``fit`` computes them.
    floors : list of (tau_A, tau_B); infinite floors mean that nothing is normalized.
    spans : from ``coupled_spans``; bases that hold every direction with coupling (None: all units).

    Returns a list with one entry per pair of floors: (loadings_1 (p, n_leading), loadings_2
    (q, n_leading)), unit-norm columns in the order of ``fit``; None where ``fit`` would refuse the
    floor or return fewer components.
    """
    if not _support_basis_is_complete(template):
        return generic_components(template, cross_cov_A, cross_cov_B, floors, n_leading)
    found = _fast_inside(spans, template.method, cross_cov_A, cross_cov_B, floors, n_leading)
    unsolved = [index for index, components in enumerate(found) if components is None]
    if unsolved:
        solved = generic_components(template, cross_cov_A, cross_cov_B, [floors[i] for i in unsolved], n_leading)
        for index, components in zip(unsolved, solved):
            found[index] = components
    return found


def _support_basis_is_complete(template):
    """True if the support basis of a fit holds every direction with coupling in either condition.

    With a positive floor the leading components are then the same whether the problem is solved
    inside the basis (as ``fit`` does) or in the space of all units (as ``fast_components`` does).
    """
    return (template.max_basis_dim is None and template.condition_number_tol is None
            and template._resolved_basis_truncation() == 'condition_number')


def _unit_columns(matrix):
    """Columns scaled to unit norm."""
    return matrix / np.linalg.norm(matrix, axis=0)


def _couplings(loadings_1, loadings_2, cross_cov):
    """u^T C v of each pair of columns; (k,)."""
    return np.sum(loadings_1 * (cross_cov @ loadings_2), axis=0)


def _signed_sigma(contrast_values, loadings_1, loadings_2, cross_cov_A, cross_cov_B):
    """sigma * sign(dominance) of each component, the key by which ``fit`` orders them (descending).

    dominance = (|a| - |b|) / (|a| + |b|) with a = u^T A v and b = u^T B v; it does not depend on the
    scale of the loadings. Positive: the coupling of the component is stronger in A.
    """
    coupling_A = np.abs(_couplings(loadings_1, loadings_2, cross_cov_A))
    coupling_B = np.abs(_couplings(loadings_1, loadings_2, cross_cov_B))
    with np.errstate(divide='ignore', invalid='ignore'):
        dominance = (coupling_A - coupling_B) / (coupling_A + coupling_B)
    return contrast_values * np.sign(dominance)


# ---- the fast solver: decompositions shared by the candidates of a fold ----
def _fast_inside(spans, method, cross_cov_A, cross_cov_B, floors, n_leading):
    """``fast_components`` in the coordinates of bases that hold every direction with coupling.

    With a positive floor the components are the same as in the space of all units: outside the bases
    the numerator is zero and the denominators are multiples of the identity.
    """
    inside = [_inside(cross_cov, *spans) for cross_cov in (cross_cov_A, cross_cov_B)]
    found = fast_components(method, *inside, floors, n_leading)
    return [pair if pair is None else (_outside(pair[0], spans[0]), _outside(pair[1], spans[1])) for pair in found]


def fast_components(method, cross_cov_A, cross_cov_B, floors, n_leading):
    """Leading components at every pair of floors from one SVD per condition.

    Solves in the space of the rows and columns of the two matrices (all units, or the coordinates of
    ``coupled_spans``), which gives the components of ``fit`` when the support basis is complete and
    the floor positive. Returns a list like ``leading_components``; None where this solver cannot
    answer (no floor; or too few components dominant in A while the cross-covariances are rank
    deficient, so that the order of the remaining components is not determined).
    """
    numerator = cross_cov_A if method == 'ratio' else cross_cov_A - cross_cov_B
    # Conditions whose floored singular values make the denominators, with the index of their floor.
    in_denominator = [(_spectrum(cross_cov_B), 1)]
    if method == 'normalized_index':
        in_denominator.insert(0, (_spectrum(cross_cov_A), 0))
    return [_components_at(numerator, cross_cov_A, cross_cov_B,
                           [(spectrum, pair[index]) for spectrum, index in in_denominator], n_leading)
            for pair in floors]


def _svd(matrix, **options):
    """``scipy.linalg.svd``; if its routine does not converge, LAPACK's classical routine is used.

    The default divide-and-conquer routine (gesdd) fails on rare finite matrices. The classical one
    (gesvd) solves the same problem, more slowly.
    """
    try:
        return svd(matrix, check_finite=False, **options)
    except np.linalg.LinAlgError:
        return svd(matrix, check_finite=False, lapack_driver='gesvd', **options)


def _spectrum(matrix):
    """Economy SVD of a (p, q) matrix as a ``Spectrum``."""
    left, values, right_t = _svd(matrix, full_matrices=False)
    return Spectrum(left, values, right_t.T)


def _components_at(numerator, cross_cov_A, cross_cov_B, floored, n_leading):
    """Leading components at one pair of floors.

    floored : list of (Spectrum, floor) for the conditions in the denominator.
    Returns (loadings_1, loadings_2) or None.
    """
    factors = _denominator_factors(floored)
    if factors is None:
        return None
    whitened = _whiten(numerator, *factors)
    # First the largest contrasts only; if too few of them are dominant in A, all contrasts.
    n_contrasts = min(numerator.shape)
    for count in dict.fromkeys((min(n_leading + EXTRA_CANDIDATES, n_contrasts), n_contrasts)):
        left, values, right = top_singular_triplets(whitened, count)
        loadings_1, loadings_2 = _unwhiten(left, factors[0]), _unwhiten(right, factors[1])
        signed = _signed_sigma(values, loadings_1, loadings_2, cross_cov_A, cross_cov_B)
        first = _first_in_fit_order(signed, n_leading, complete=values.size == n_contrasts)
        if first is not None:
            return _unit_columns(loadings_1[:, first]), _unit_columns(loadings_2[:, first])
    return None


def _first_in_fit_order(signed_sigma, n_leading, complete):
    """Indices of the first ``n_leading`` components of ``fit`` among the largest contrasts, or None.

    signed_sigma : (k,), of the k largest contrasts. ``fit`` orders all components by signed sigma,
    descending. A contrast that is not among the k largest is smaller than each of them, so it can only
    come before one of them that is not dominant in A. The first ``n_leading`` are therefore known if
    they are all dominant in A, or if the k contrasts are all there are (``complete``).
    """
    first = np.argsort(-signed_sigma, kind='stable')[:n_leading]
    if complete or (first.size == n_leading and np.all(signed_sigma[first] > 0)):
        return first
    return None


def _denominator_factors(floored):
    """Lower Cholesky factors (L_x, L_y) of the two denominators at one pair of floors.

    The denominators are Sx = sum_c U_c max(s_c, tau_c) U_c^T and Sy = sum_c V_c max(s_c, tau_c) V_c^T
    over the conditions c in the denominator. Returns (None, None) when both are multiples of the
    identity (no singular value above its floor: nothing is normalized), and None when the floors are
    zero or tiny next to the largest singular value: ``fit`` then inverts the denominators on their
    numerical range only, which a Cholesky factor does not reproduce.
    """
    base = sum(floor for _, floor in floored)  # every direction gets at least the floors
    if not np.isfinite(base):
        return (None, None)
    largest = sum(max(spectrum.values[0], floor) for spectrum, floor in floored)
    if base <= SMALL_FLOOR * largest:
        return None
    if not any(np.any(spectrum.values > floor) for spectrum, floor in floored):
        return (None, None)
    try:
        return (_factor(base, [(spectrum.left, spectrum.values, floor) for spectrum, floor in floored]),
                _factor(base, [(spectrum.right, spectrum.values, floor) for spectrum, floor in floored]))
    except np.linalg.LinAlgError:
        return None


def _factor(base, parts):
    """Lower Cholesky factor of base * I + sum over parts of W diag(s - tau) W^T over the s above tau.

    parts : list of (vectors (m, r), values (r,), floor).
    """
    size = parts[0][0].shape[0]
    matrix = np.zeros((size, size))
    matrix.flat[::size + 1] = base
    for vectors, values, floor in parts:
        above = values > floor
        half = vectors[:, above] * np.sqrt(values[above] - floor)
        matrix += half @ half.T
    return cholesky(matrix, lower=True, overwrite_a=True, check_finite=False)


def _whiten(matrix, lower_x, lower_y):
    """L_x^-1 M L_y^-T; a factor that is None stands for the identity."""
    if lower_x is not None:
        matrix = solve_triangular(lower_x, matrix, lower=True, check_finite=False)
    if lower_y is not None:
        matrix = solve_triangular(lower_y, matrix.T, lower=True, check_finite=False).T
    return matrix


def _unwhiten(vectors, lower):
    """L^-T applied to the columns; None stands for the identity."""
    if lower is None:
        return vectors
    return solve_triangular(lower, vectors, lower=True, trans='T', check_finite=False)


def top_singular_triplets(matrix, count):
    """The ``count`` largest singular triplets of a matrix, largest first.

    Triplets whose singular value is negligible next to the largest one are left out.

    Returns
    -------
    left : (m, k), values : (k,), right : (n, k), with k <= count and left^T M right = diag(values).
    """
    smaller = min(matrix.shape)
    triplets = None
    if count < smaller and smaller >= FULL_SVD_BELOW:
        triplets = _triplets_from_gram(matrix, count)
    if triplets is None or triplets[1][-1] < GRAM_RANGE * triplets[1][0]:
        left, values, right_t = _svd(matrix, full_matrices=False)
        triplets = left[:, :count], values[:count], right_t[:count].T
    left, values, right = triplets
    kept = values > NEGLIGIBLE * values[0]
    return left[:, kept], values[kept], right[:, kept]


def _triplets_from_gram(matrix, count):
    """Leading singular triplets from the eigenvectors of the smaller of M M^T and M^T M.

    This costs a fraction of a full SVD. Accurate for singular values that are not small next to the
    largest one (the caller checks this). None if the eigensolver fails.
    """
    wide = matrix.shape[0] <= matrix.shape[1]
    gram = matrix @ matrix.T if wide else matrix.T @ matrix
    try:
        eigenvalues, vectors = _leading_eigenpairs(gram, count)
    except np.linalg.LinAlgError:
        return None
    values = np.sqrt(np.clip(eigenvalues[::-1], 0.0, None))  # largest first
    vectors = vectors[:, ::-1]
    with np.errstate(divide='ignore', invalid='ignore'):
        other = (matrix.T @ vectors if wide else matrix @ vectors) / values
    return (vectors, values, other) if wide else (other, values, vectors)


def _leading_eigenpairs(gram, count):
    """The ``count`` largest eigenvalues (ascending) and their eigenvectors of a symmetric matrix."""
    size = gram.shape[0]
    if size >= PARTIAL_EIGH_FROM:
        return eigh(gram, subset_by_index=(size - count, size - 1), check_finite=False)
    eigenvalues, vectors = eigh(gram, check_finite=False, driver='evd')
    return eigenvalues[size - count:], vectors[:, size - count:]


# ---- the solver of the package, once per candidate ----
def generic_components(template, cross_cov_A, cross_cov_B, floors, n_leading):
    """Leading components at every pair of floors with the solver of ``cCS`` itself.

    Used for settings that truncate the support basis and for candidates without a floor.
    Returns a list like ``leading_components``.
    """
    solver = copy.copy(template)  # its fitted attributes are scratch space
    covariances = (cross_cov_A, cross_cov_B)
    if solver._resolved_basis_truncation() == 'noise_floor':
        # The basis keeps the directions above the floor: one basis per floor, none for an infinite floor.
        return [_solve_in_basis(solver, _in_support_basis(solver, covariances, pair), covariances, pair, n_leading)
                if np.all(np.isfinite(pair)) else None for pair in floors]
    support = _in_support_basis(solver, covariances, (0.0, 0.0))  # the basis does not depend on the floor
    found = []
    for pair in floors:
        if not np.all(np.isfinite(pair)):  # nothing normalized: any floor above all singular values does this
            pair = no_normalization_floors(*covariances)
        found.append(_solve_in_basis(solver, support, covariances, pair, n_leading))
    return found


def no_normalization_floors(cross_cov_A, cross_cov_B):
    """The smallest floors that normalize nothing: the largest singular value of each cross-covariance."""
    return tuple(float(_svd(matrix, compute_uv=False)[0]) for matrix in (cross_cov_A, cross_cov_B))


def _in_support_basis(solver, covariances, floors):
    """Support bases and the two cross-covariances inside them; None if ``cCS`` finds no basis."""
    try:
        basis_1, basis_2 = solver._find_support_basis(*covariances, floors)
    except np.linalg.LinAlgError as error:      # a ValueError too: it has to be caught before "no basis"
        return _left_out(floors, error)
    except ValueError:
        return None
    return basis_1, basis_2, [basis_1.T @ cross_cov @ basis_2 for cross_cov in covariances]


def _left_out(floors, error):
    """Warn that a decomposition of ``cCS`` failed at these floors; returns None (no components)."""
    warnings.warn(f"noise_floor='cv': the fit at the floors ({floors[0]:.4g}, {floors[1]:.4g}) failed numerically "
                  f"in one fold ({error}); this candidate is left out of the choice.", RuntimeWarning, stacklevel=2)
    return None


def _solve_in_basis(solver, support, covariances, floors, n_leading):
    """Solve as ``fit`` does and return the first ``n_leading`` components in its order.

    support : from ``_in_support_basis``. Returns None without a basis, with fewer components, with
    a component without contrast among them, or if a decomposition fails (with a warning).
    """
    if support is None:
        return None
    basis_1, basis_2, projected = support
    try:
        vectors_1, vectors_2 = solver._compute_contrastive_covariance(*projected, floors)
    except np.linalg.LinAlgError as error:
        return _left_out(floors, error)
    if solver.N_dim < n_leading:
        return None
    loadings_1, loadings_2 = _unit_columns(basis_1 @ vectors_1), _unit_columns(basis_2 @ vectors_2)
    contrast = solver.contrast_values_
    signed = _signed_sigma(contrast, loadings_1, loadings_2, *covariances)
    first = np.argsort(-signed, kind='stable')[:n_leading]  # the order of fit()
    if np.any(contrast[first] <= NEGLIGIBLE * contrast.max()):  # no contrast: the direction is arbitrary
        return None
    return loadings_1[:, first], loadings_2[:, first]


# ----------------------------------------------------------------------
# SCORING ON THE HELD-OUT BLOCK
# ----------------------------------------------------------------------
def held_out_coupling(components, n_leading, training, block, region1, region2):
    """Correlation between the scores of the two regions on the held-out block of one condition.

    components : list over candidates of (loadings_1, loadings_2) or None, from ``leading_components``.
    training : Training of this condition's training rows (their mean and scaling are applied to the block).
    block : slice, the held-out rows; region1, region2 : all rows of the condition, (n, p) and (n, q).

    Returns (coupling, flat). coupling : (n_candidates, n_leading); NaN for a candidate without components,
    and 0 where the scores of a component do not vary over the block. flat : whether that happened.
    """
    solved = [index for index, pair in enumerate(components) if pair is not None]
    coupling = np.full((len(components), n_leading), np.nan)
    if not solved:
        return coupling, False
    scores, flat = [], False
    for region, mean, weight, side in ((region1, training.mean_1, training.weight_1, 0),
                                       (region2, training.mean_2, training.weight_2, 1)):
        rows = np.asarray(region[block], dtype=float) - mean
        weights = np.hstack([components[index][side] for index in solved]) * weight[:, None]
        scores.append(rows @ weights)
        flat = flat | _flat(scores[-1], rows, weights)
    correlation = _column_correlations(*scores)
    correlation[flat] = 0.0
    coupling[solved] = correlation.reshape(len(solved), -1)
    return coupling, bool(np.any(flat))


def _flat(scores, rows, weights):
    """Columns of ``scores = rows @ weights`` that do not vary over the rows; boolean (k,).

    Scores that are equal still differ by rounding, by a multiple of machine precision of the norm of
    a row times the norm of a column of weights. A correlation would turn that into 1, -1 or NaN.
    """
    largest_row = np.sqrt(np.einsum('ij,ij->i', rows, rows).max())
    return np.ptp(scores, axis=0) <= FLAT_SCORE * largest_row * np.linalg.norm(weights, axis=0)


def _column_correlations(first, second):
    """Pearson correlation between matching columns (not defined where a column is constant)."""
    first = first - first.mean(axis=0)
    second = second - second.mean(axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.sum(first * second, axis=0) / np.sqrt(np.sum(first ** 2, axis=0) * np.sum(second ** 2, axis=0))


# ----------------------------------------------------------------------
# THE CROSS-VALIDATION
# ----------------------------------------------------------------------
def cross_validate(template, region1_A, region2_A, region1_B, region2_B):
    """Held-out coupling of the leading components for every fold and candidate floor.

    template : cCS with ``noise_floor='cv'``; its settings are used and it is not modified.
    region{1,2}_{A,B} : the data as given to ``fit`` (not normalized), rows in temporal order.

    Returns
    -------
    dict with
        'multipliers' : (n_candidates,), the candidates in multiples of the analytic floor
        'floors'      : (n_candidates, 2), (tau_A, tau_B) of each candidate for a fit on all the data
        'coupling_A', 'coupling_B' : (n_folds, n_candidates, n_components), held-out correlation between
                        the two regions' scores in each condition (0 where the scores do not vary)
        'score'       : (n_candidates,), ``selection_score`` of the two with ``template.cv_score``;
                        NaN for a candidate that could not be fitted in every fold
    """
    arrays = tuple(np.asarray(array) for array in (region1_A, region2_A, region1_B, region2_B))
    settings = validated_settings(template, *(array.shape for array in arrays))
    folds_A = fold_moments(arrays[0], arrays[1], settings.n_folds, settings.gaps[0])
    folds_B = fold_moments(arrays[2], arrays[3], settings.n_folds, settings.gaps[1])
    _refuse_missing_values(folds_A[0].total, folds_B[0].total)
    if template.normalize:
        _refuse_constant_units(folds_A[0].total, 'A')
        _refuse_constant_units(folds_B[0].total, 'B')
    found = [_fold_coupling(template, settings, fold_A, fold_B, arrays) for fold_A, fold_B in zip(folds_A, folds_B)]
    coupling = np.stack([in_fold for in_fold, _ in found], axis=1)  # (2, folds, candidates, components)
    _warn_of_flat_blocks(sum(flat for _, flat in found), 2 * settings.n_folds)
    return {
        'multipliers': settings.multipliers,
        'floors': _floors_on_all_data(template, settings, folds_A[0].total, folds_B[0].total),
        'coupling_A': coupling[0],
        'coupling_B': coupling[1],
        'score': selection_score(coupling[0], coupling[1], settings.score),
    }


def selection_score(coupling_A, coupling_B, kind='absolute'):
    """Score of every candidate floor from its held-out coupling in the two conditions.

    coupling_A, coupling_B : (n_folds, n_candidates, n_components), held-out correlation between the two
        regions' scores in each condition.
    kind : 'absolute' : |mean over the folds of coupling_A| - |mean over the folds of coupling_B|, averaged
               over the components. Coupling in B counts against a candidate whatever its sign. The mean
               over the folds is taken before the absolute value, so that coupling whose sign changes from
               block to block (noise around zero) counts as none.
           'signed' : mean over folds and components of coupling_A - coupling_B. Coupling of opposite sign
               in B then counts in favour of a candidate, as it does in the objective that is fitted.

    Returns (n_candidates,); NaN for a candidate that could not be fitted in every fold.
    """
    in_A, in_B = np.mean(coupling_A, axis=0), np.mean(coupling_B, axis=0)  # (candidates, components)
    if kind == 'absolute':
        in_A, in_B = np.abs(in_A), np.abs(in_B)
    return np.mean(in_A - in_B, axis=-1)


def best_candidate(score, multipliers):
    """Index of the candidate to use: the largest score, and among equal scores the largest floor.

    Candidates that could not be fitted in every fold (NaN) are skipped. Candidates whose floors lie
    above every singular value in every fold all give the components of "no normalization" and so the
    same score. On all the data the smaller of these floors may no longer lie above every singular
    value; the largest one does, so the fit that is returned is the one that was scored. Scores closer
    than ``SAME_SCORE`` count as equal: such candidates give the same components up to rounding.
    """
    if np.all(np.isnan(score)):
        raise ValueError("noise_floor='cv': no candidate floor could be fitted and scored in every fold "
                         "(a fold may give fewer components with contrast than cv_components).")
    with np.errstate(invalid='ignore'):
        tied = np.flatnonzero(score >= np.nanmax(score) - SAME_SCORE)  # a comparison with NaN is False
    return int(tied[np.argmax(np.asarray(multipliers)[tied])])


def _fold_coupling(template, settings, fold_A, fold_B, arrays):
    """Held-out coupling of one fold.

    Returns (coupling (2, n_candidates, n_components): in A and in B; the number of the two held-out
    blocks in which the scores of a component do not vary).
    """
    training_A = training_cross_covariance(training_sums(fold_A, arrays[0], arrays[1]), template.normalize)
    training_B = training_cross_covariance(training_sums(fold_B, arrays[2], arrays[3]), template.normalize)
    fractions = (training_A.n / fold_A.total.n, training_B.n / fold_B.total.n)
    floors = candidate_floors(template, training_A, training_B, settings.multipliers, fractions)
    spans = coupled_spans((training_A, training_B), (fold_A, fold_B), arrays, template.normalize)
    components = leading_components(template, training_A.cross_cov, training_B.cross_cov, floors,
                                    settings.n_leading, spans)
    in_A, flat_A = held_out_coupling(components, settings.n_leading, training_A, fold_A.test, arrays[0], arrays[1])
    in_B, flat_B = held_out_coupling(components, settings.n_leading, training_B, fold_B.test, arrays[2], arrays[3])
    return np.stack([in_A, in_B]), int(flat_A) + int(flat_B)


def _warn_of_flat_blocks(count, total):
    """One warning per fit if the scores of a component did not vary in some held-out blocks."""
    if count:
        warnings.warn(f"noise_floor='cv': in {count} of {total} held-out blocks the scores of a component do not "
                      "vary (for example no activity in the block); the coupling there is counted as 0.",
                      RuntimeWarning, stacklevel=5)


def _floors_on_all_data(template, settings, total_A, total_B):
    """(tau_A, tau_B) that each candidate means for a fit on all the data; (n_candidates, 2)."""
    all_A = training_cross_covariance(total_A, template.normalize)
    all_B = training_cross_covariance(total_B, template.normalize)
    floors = np.array(candidate_floors(template, all_A, all_B, settings.multipliers))
    unbounded = ~np.isfinite(floors[:, 0])
    if np.any(unbounded):  # nothing normalized: report the smallest floors that do this
        floors[unbounded] = no_normalization_floors(all_A.cross_cov, all_B.cross_cov)
    return floors


def _refuse_missing_values(*sums):
    """Raise if the data behind the sums hold NaN or infinite values."""
    for total in sums:
        if not (np.all(np.isfinite(total.cross)) and np.all(np.isfinite(total.square_1))
                and np.all(np.isfinite(total.square_2))):
            raise ValueError("The data contain NaN or infinite values.")


def _refuse_constant_units(total, condition):
    """Raise if a unit does not vary in a whole condition: with normalize=True it cannot be z-scored."""
    for region, square, unit_sum in ((1, total.square_1, total.sum_1), (2, total.square_2, total.sum_2)):
        constant = np.flatnonzero(_unit_variance(square, unit_sum / total.n, total.n) == 0)
        if constant.size:
            raise ValueError(f"{constant.size} unit(s) of region {region} are constant in condition {condition} "
                             f"(the first one has index {constant[0]}): with normalize=True they cannot be "
                             "z-scored. Leave them out, or use normalize=False.")


# ----------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------
def validated_settings(template, shape_1A, shape_2A, shape_1B, shape_2B):
    """Check the cross-validation settings of ``template`` against the shapes of the data.

    Returns ``Settings(multipliers (n,), n_folds, gaps, n_leading, score)``; raises ValueError naming the
    setting.
    """
    if template.method == 'difference':
        raise ValueError("noise_floor='cv' needs a method with a noise floor; method='difference' has none.")
    if template.method not in GENERALIZED_METHODS:
        raise ValueError(f"Unknown method '{template.method}' selected.")
    lengths = (shape_1A[0], shape_1B[0])
    n_folds = _validated_folds(template.cv_folds, lengths)
    gaps = _validated_gaps(template.cv_gap, lengths, n_folds)
    available = min(shape_1A[1], shape_2A[1])  # components a fit can give
    if template.max_basis_dim is not None:
        available = min(available, template.max_basis_dim)
    n_leading = _validated_components(template.cv_components, available)
    _validate_effective_n(template.effective_n)
    return Settings(_validated_multipliers(template.cv_multipliers), n_folds, gaps, n_leading,
                    _validated_score(template.cv_score))


def _is_integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _validated_folds(cv_folds, lengths):
    if not _is_integer(cv_folds) or cv_folds < 2:
        raise ValueError("cv_folds must be an integer of at least 2.")
    if min(lengths) // cv_folds < 3:  # between two samples every correlation is 1 or -1
        raise ValueError(f"cv_folds={cv_folds} leaves fewer than 3 samples in a held-out block "
                         f"(the conditions have {lengths[0]} and {lengths[1]} samples).")
    return int(cv_folds)


def _validated_gaps(cv_gap, lengths, n_folds):
    """(gap in A, gap in B) from one number of samples or one per condition."""
    gaps = (cv_gap, cv_gap) if _is_integer(cv_gap) else cv_gap
    if isinstance(gaps, np.ndarray):
        gaps = gaps.tolist()
    if not (isinstance(gaps, (tuple, list)) and len(gaps) == 2 and all(_is_integer(gap) and gap >= 0 for gap in gaps)):
        raise ValueError("cv_gap must be a non-negative integer (a number of samples), or a pair of them "
                         "(for condition A and for condition B).")
    for gap, n_samples in zip(gaps, lengths):
        for block in contiguous_blocks(n_samples, n_folds):
            excluded = min(block.stop + gap, n_samples) - max(block.start - gap, 0)
            if n_samples - excluded < 2:
                raise ValueError(f"cv_gap={cv_gap} leaves fewer than 2 samples to train on in a fold.")
    return (int(gaps[0]), int(gaps[1]))


def _validated_score(cv_score):
    if not isinstance(cv_score, str) or cv_score not in SCORES:
        raise ValueError(f"cv_score must be 'absolute' or 'signed', not {cv_score!r}.")
    return cv_score


def _validated_components(cv_components, n_available):
    if not _is_integer(cv_components) or not 1 <= cv_components <= n_available:
        raise ValueError(f"cv_components must be an integer from 1 to the number of components a fit can give "
                         f"({n_available}: the units of the smaller region, or max_basis_dim).")
    return int(cv_components)


def _validated_multipliers(cv_multipliers):
    """The candidates as a new float array, (n_candidates,)."""
    try:
        multipliers = np.array(DEFAULT_MULTIPLIERS if cv_multipliers is None else cv_multipliers, dtype=float)
    except (TypeError, ValueError):
        multipliers = np.empty((0, 0))  # not a sequence of numbers: refused below
    if multipliers.ndim != 1 or multipliers.size == 0 or np.any(np.isnan(multipliers)) or np.any(multipliers < 0):
        raise ValueError("cv_multipliers must be a non-empty sequence of non-negative multiples of the "
                         "analytic floor (numpy.inf: no normalization).")
    return multipliers


def _validate_effective_n(effective_n):
    """Raise unless ``effective_n`` is None, a positive number, or one of these for each condition."""
    try:
        sizes = _effective_sizes(effective_n)
        valid = len(sizes) == 2 and all(size is None or (np.isfinite(size) and size > 0) for size in sizes)
    except (TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError("effective_n must be None, a positive number, or a pair of these "
                         "(for condition A and for condition B).")

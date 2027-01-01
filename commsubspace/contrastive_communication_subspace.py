# -*- coding: utf-8 -*-

"""
Contrastive communication subspace (cCS) between two regions across two conditions.

Given simultaneous recordings of region 1 (p features) and region 2 (q features) in
condition A and condition B, cCS finds pairs of directions (u, v) whose coupling
(cross-covariance) differs most between the conditions. Four objectives are available
(A and B below are the cross-covariance matrices of the two conditions, p x q):
    'difference'            : A - alpha * B                      (SVD)
    'ratio'                 : A / B                              (generalized eigenproblem)
    'normalized_difference' : (A - B) / B                        (generalized eigenproblem)
    'normalized_index'      : (A - B) / (A + B)                  (generalized eigenproblem)

Arrays are samples x features, i.e. (n_samples, n_features). Conditions may have
different numbers of samples; region 1 and region 2 must have the same samples
within a condition.

Support basis
-------------
The problem is solved inside a "support basis": left singular vectors of [A B]
(region 1) and of [A^T B^T] (region 2). Any direction with coupling in either
condition, of either sign, lies inside it. By default the basis is truncated
by numerical rank (condition number; ``basis_truncation='condition_number'``,
tolerance ``max(shape) * eps`` like ``numpy.linalg.matrix_rank``).

Noise floor (on by default)
---------------------------
``noise_floor`` ('analytic' by default; 'shuffle', 'none', 'cv', or a number) puts a
lower bound on the singular values that enter the denominators of the generalized
objectives, so directions that are pure noise in one condition cannot reach large
contrast values. With 'none' the denominators are used as estimated. With 'cv' the
floor is chosen for the data at hand, by cross-validation among multiples of the
analytic floor (see ``_floor_selection``). See the class docstring.

Component order
---------------
Components are sorted by signed sigma, sigma * sign(dominance_), descending:
components whose coupling is stronger in A come first, in decreasing sigma;
components stronger in B come last, the one with the largest sigma at the very end.
A component whose coupling flips sign between conditions has |a| ~ |b|, so its
dominance_ is near 0 and its sign, hence its position (front or end), is arbitrary.

Attributes set by ``fit`` (trailing underscore = fitted):
    region1_loadings_, region2_loadings_ : unit-norm loadings, (p, N_dim) and (q, N_dim),
        expressed in the normalized space of the data used in ``fit``
    contrast_values_, sigma_ : objective value per component (sigma), (N_dim,); same array
    dominance_ : (|a| - |b|) / (|a| + |b|) per component, (N_dim,), in [-1, 1], where
        a = u^T A v and b = u^T B v are its couplings in A and B (normalized data);
        > 0: coupling stronger in A, < 0: stronger in B
    sign_reversal_ : bool, (N_dim,); True where a * b < 0 (coupling flips sign between
        conditions; dominance_ is then near 0 although sigma can be large)
    signed_sigma_ : sigma * sign(dominance_) per component, (N_dim,), units of sigma;
        the sort key of the components (non-increasing): > 0 for A-dominant,
        < 0 for B-dominant components
    All component-wise attributes are sorted by sigma * sign(dominance_), descending
        (A-dominant first by sigma, B-dominant last; see "Component order").
    region{1,2}_scores_cond{A,B} : fitted data projected on the loadings, (n_samples, N_dim)
    region1_basis_, region2_basis_ : orthonormal support bases, (p, m1) and (q, m2)
    basis_dims_ : (m1, m2)
    noise_floor_ : (tau_A, tau_B), units of the cross-covariance used in the fit
    noise_floor_multiplier_, cv_results_ : only with ``noise_floor='cv'``: the chosen multiple
        of the analytic floor, and the held-out coupling of every candidate (see the class docstring)
    N_dim : number of components returned, min(m1, m2)
    objective_ : text description of the objective
    meta_ : dict with parameters, seed and analysis version

@author: Eliezyer de Oliveira
"""

import copy
import warnings

import numpy as np
from numpy.linalg import norm
from scipy.stats import zscore

from ._floor_selection import best_candidate, cross_validate
from ._linalg import floored_polar_roots, psd_inverse_sqrt_factor
from ._linalg import robust_svd as svd  # numpy's SVD, with the classical routine as fallback
from ._noise_floor import (analytic_noise_floor, random_circular_shift,
                           shuffle_noise_floor)

# 0.3.0: components sorted by dominance_ instead of contrast value.
# 0.4.0: components sorted by signed sigma (sigma * sign(dominance_)); noise_floor
#        defaults to 'analytic' instead of 'none'.
ANALYSIS_VERSION = "cCS-0.4.0"

_METHODS = ('difference', 'ratio', 'normalized_difference', 'normalized_index')
_NOISE_FLOOR_MODES = ('analytic', 'shuffle', 'none')


class cCS:
    """
    Contrastive Communication Subspace via Cross-Decomposition.

    Parameters
    ----------
    method : {'difference', 'ratio', 'normalized_difference', 'normalized_index'}
        Contrastive objective (see module docstring).
    normalize : bool
        If True, each region in each condition is z-scored and scaled to unit
        column norm before computation (cross-covariances become correlations).
    alpha : float
        Weight of condition B in the 'difference' method.
    max_cond_number : float or None
        Deprecated and ignored; kept so old calls do not break.
    basis_truncation : {'condition_number', 'noise_floor'}
        How support-basis directions are selected.
        'condition_number' (default): numerical rank only. Keep directions whose
        singular value s_k satisfies s_k / s_max > condition_number_tol, i.e.
        condition number below 1 / condition_number_tol.
        'noise_floor': additionally drop directions whose singular value is below
        sqrt(tau_A^2 + tau_B^2), with tau taken from ``noise_floor``. This is
        conservative and can discard weak but real dimensions; it has no effect
        when ``noise_floor='none'``.
    condition_number_tol : float or None
        Relative tolerance in (0, 1) for 'condition_number'. None (default) uses
        the usual numerical-rank tolerance max(shape) * eps of
        ``numpy.linalg.matrix_rank`` / MATLAB ``rank``.
    truncate_basis : bool
        Legacy switch. False is an alias of basis_truncation='condition_number'
        (used for null fits on shuffled data).
    max_basis_dim : int or None
        Maximum number of support-basis dimensions kept per region (largest
        singular values first); also caps ``N_dim``. None means no cap.
    effective_n : None, float or (float, float)
        Effective number of independent samples per condition for the 'analytic'
        noise floor (use for autocorrelated data). None means the number of
        samples.
    n_shuffles : int
        Number of circular shifts for the 'shuffle' noise floor and the default
        for ``shuffle_null``.
    random_state : int
        Seed of the random generator used by the shuffle procedures.
    noise_floor : {'analytic', 'shuffle', 'none', 'cv'}, float or (float, float)
        Lower bound ("floor") on the singular values of each condition's
        cross-covariance as they enter the denominators of the generalized
        objectives ('ratio', 'normalized_difference', 'normalized_index'); it does
        not change the numerator, the support basis (unless
        ``basis_truncation='noise_floor'``) or the 'difference' method.
        'analytic' (default since 0.4.0): floor from a random-matrix estimate of
        the cross-covariance estimation error, see ``_noise_floor``. It is a
        coarse, global estimate that assumes independent samples (set
        ``effective_n`` for autocorrelated data, otherwise the floor is too low)
        and can penalize weak but real directions.
        'none' (default up to 0.3.0): denominators are used as estimated;
        directions in which a denominator is numerically zero
        (``condition_number_tol`` rule) are left out of the solution.
        'shuffle': floor from circularly shifted data (``n_shuffles`` shifts,
        seeded).
        A float, or a (tau_A, tau_B) pair, is used as given, in the units of the
        cross-covariance R1^T R2 of the (normalized) data.
        'cv': the floor is chosen by cross-validation among multiples of the analytic
        floor (``cv_multipliers``). Each condition is cut into ``cv_folds`` contiguous
        blocks of rows, so rows must be in temporal order. For every fold and candidate,
        the components are fitted on the rows outside the held-out block (scaled with
        their own statistics if ``normalize``) and the first ``cv_components`` of them
        are scored on the block: the correlation between the scores of region 1 and of
        region 2, in condition A and in condition B. The score of a candidate is the
        size of its mean coupling in A minus the size of its mean coupling in B
        (``cv_score``). The candidate with the largest
        score is used for the fit on all the data; among candidates with the same
        score, the largest floor (floors above every singular value in every fold all
        give the components of no normalization, and ``numpy.inf`` is the one that also
        does so on all the data). The result is that of a loop of fits over folds and
        candidates, at a small fraction of its cost (the sums of the data and the
        decompositions are shared). Where that loop has no answer: a unit that is
        constant in the training rows of a fold has weight 0 in that fold, and a
        held-out block in which the scores of a component do not vary counts as no
        coupling (0), with a warning. Not for method='difference'.
    cv_folds : int
        Number of contiguous held-out blocks per condition (``noise_floor='cv'``);
        a block must have at least 3 rows.
    cv_gap : int or (int, int)
        Number of rows left out of the training rows on each side of the held-out
        block; use it when neighbouring rows are correlated (smoothed or slow signals,
        rows of one trial). A pair gives the number for condition A and for condition B,
        for conditions whose trials have unequal numbers of rows.
    cv_multipliers : sequence of float or None
        Candidates, in multiples of the analytic floor of each condition (which takes
        ``effective_n`` into account). ``numpy.inf`` stands for no normalization at
        all: the components are then the singular vectors of the numerator (for
        'normalized_index' and 'normalized_difference' those of method='difference'
        with alpha=1). 0 stands for no floor. None (default) uses 0.25, 0.5, 1, 1.5,
        2, 3, 4, 6, 8, 12, 16, 24, 32, 64 and ``numpy.inf``.
    cv_components : int
        Number of leading components whose held-out coupling is averaged in the score.
        Every fold must give that many components with contrast.
    cv_score : 'absolute' or 'signed'
        How the held-out coupling becomes the score of a candidate. 'absolute' (default):
        the absolute value of the mean coupling in A over the folds, minus that in B,
        averaged over the components. Coupling in B counts against a candidate whatever
        its sign; the mean over the folds is taken first, so that coupling whose sign
        changes from block to block counts as none. 'signed': the mean of the coupling
        in A minus that in B. The objective of cCS is a difference of cross-covariances,
        so a component can have coupling of opposite sign in the two conditions; the
        signed score counts that as twice the coupling, the absolute score as none.

    With ``noise_floor='cv'``, ``fit`` also sets
        noise_floor_multiplier_ : float, the chosen candidate in multiples of the
            analytic floor. If it is ``numpy.inf`` (no normalization), ``noise_floor_``
            holds the largest singular value of each cross-covariance, which is the
            smallest floor that normalizes nothing.
        cv_results_ : dict with
            'multipliers' (n_candidates,);
            'floors' (n_candidates, 2), tau_A and tau_B of each candidate for the fit
            on all the data;
            'coupling_A' and 'coupling_B' (cv_folds, n_candidates, cv_components),
            the held-out correlation between the two regions' scores;
            'score' (n_candidates,), the score of each candidate, see ``cv_score``
            (NaN for a candidate that could not be fitted in every fold,
            or that gave fewer components with contrast than ``cv_components``; such a
            candidate is not chosen).
        ``meta_`` then also holds the chosen multiple and the cross-validation settings
        (``numpy.inf`` is kept as a float).
    """

    # ------------------------------------------------------------------
    # USER-FACING METHODS
    # ------------------------------------------------------------------
    def __init__(self, method='difference', normalize=True, alpha=1.0,
                 max_cond_number=None, basis_truncation='condition_number',
                 condition_number_tol=None, truncate_basis=True, max_basis_dim=None,
                 effective_n=None, n_shuffles=50, random_state=0, noise_floor='analytic',
                 cv_folds=5, cv_gap=0, cv_multipliers=None, cv_components=1, cv_score='absolute'):
        if max_cond_number is not None:
            warnings.warn("max_cond_number is deprecated and ignored; regularization is "
                          "now controlled by noise_floor.", DeprecationWarning, stacklevel=2)
        self.method = method
        self.normalize = normalize
        self.alpha = alpha
        self.max_cond_number = max_cond_number
        self.noise_floor = noise_floor
        self.effective_n = effective_n
        self.n_shuffles = n_shuffles
        self.random_state = random_state
        self.truncate_basis = truncate_basis
        self.max_basis_dim = max_basis_dim
        self.basis_truncation = basis_truncation
        self.condition_number_tol = condition_number_tol
        self.cv_folds = cv_folds
        self.cv_gap = cv_gap
        self.cv_multipliers = cv_multipliers
        self.cv_components = cv_components
        self.cv_score = cv_score

    def fit(self, region1_conditionA, region2_conditionA, region1_conditionB, region2_conditionB):
        """
        Compute the contrastive subspace.

        Parameters
        ----------
        region1_conditionA : ndarray, (n_samples_A, p)
        region2_conditionA : ndarray, (n_samples_A, q)
        region1_conditionB : ndarray, (n_samples_B, p)
        region2_conditionB : ndarray, (n_samples_B, q)
            Activity (e.g. firing rates); same units within a region.

        Returns
        -------
        self : cCS
            Fitted instance (loadings, scores and other fitted attributes set).

        Example
        -------
        ccs = cCS(method='normalized_index').fit(r1_A, r2_A, r1_B, r2_B)
        """
        data = self._normalize_all(region1_conditionA, region2_conditionA,
                                   region1_conditionB, region2_conditionB)
        # With noise_floor='cv' the floor is chosen on the data as given: each fold normalizes its own rows.
        floors = self._cross_validated_floors(region1_conditionA, region2_conditionA,
                                              region1_conditionB, region2_conditionB)
        self._fit_normalized(*data, floors=floors)
        return self

    def score(self, region1_conditionA, region2_conditionA, region1_conditionB, region2_conditionB):
        """
        Evaluate the fitted components on held-out data.

        Each condition of the held-out data is normalized with its own statistics
        (the same per-condition treatment ``fit`` applies). The objective is
        evaluated in the full feature space with the fitted noise floor.

        Parameters
        ----------
        region1_conditionA, region1_conditionB : ndarray, (n_samples, p)
        region2_conditionA, region2_conditionB : ndarray, (n_samples, q)

        Returns
        -------
        ndarray, (N_dim,)
            Held-out objective value of each component, in the same units as
            ``contrast_values_``.
        """
        data = self._normalize_all(region1_conditionA, region2_conditionA,
                                   region1_conditionB, region2_conditionB)
        region1_A, region2_A, region1_B, region2_B = data
        cross_cov_A = region1_A.T @ region2_A
        cross_cov_B = region1_B.T @ region2_B
        loadings_1, loadings_2 = self.region1_loadings_, self.region2_loadings_

        if self.method == 'difference':
            numerator_matrix = cross_cov_A - self.alpha * cross_cov_B
            return np.sum(loadings_1 * (numerator_matrix @ loadings_2), axis=0)

        numerator_matrix, Sx, Sy = self._generalized_terms(cross_cov_A, cross_cov_B, self.noise_floor_)
        numerator = np.sum(loadings_1 * (numerator_matrix @ loadings_2), axis=0)
        energy_1 = np.sum(loadings_1 * (Sx @ loadings_1), axis=0)
        energy_2 = np.sum(loadings_2 * (Sy @ loadings_2), axis=0)
        return numerator / np.sqrt(energy_1 * energy_2)

    def shuffle_null(self, region1_conditionA, region2_conditionA, region1_conditionB,
                     region2_conditionB, n_shuffles=None, random_state=None):
        """
        Null distribution of ``contrast_values_`` from circular-shift surrogates.

        In each shuffle, region 2 is circularly shifted in time (independently in
        each condition, preserving each region's autocorrelation), which destroys
        inter-regional coupling. The model is refit on the surrogate with the
        fitted noise floors but without support-basis truncation, so the null
        reflects the spectrum of unrelated data. The fitted model is not modified.

        Parameters
        ----------
        region{1,2}_condition{A,B} : ndarray
            The same data (shapes as in ``fit``) the model was fit on.
        n_shuffles : int or None
            Number of surrogates; None uses the constructor value.
        random_state : int or None
            Seed; None uses the constructor value.

        Returns
        -------
        ndarray, (n_shuffles, N_dim)
            Surrogate objective values (sigma) for the first ``N_dim`` components,
            each surrogate sorted by its own signed sigma like the fit
            (zero-padded if a surrogate has fewer components).
        """
        n_shuffles = self.n_shuffles if n_shuffles is None else n_shuffles
        random_state = self.random_state if random_state is None else random_state
        region1_A, region2_A, region1_B, region2_B = self._normalize_all(
            region1_conditionA, region2_conditionA, region1_conditionB, region2_conditionB)
        rng = np.random.default_rng(random_state)

        null_values = np.zeros((n_shuffles, self.N_dim))
        for shuffle_index in range(n_shuffles):
            surrogate = copy.copy(self)
            surrogate.truncate_basis = False
            surrogate._fit_normalized(
                region1_A, random_circular_shift(region2_A, rng),
                region1_B, random_circular_shift(region2_B, rng),
                floors=self.noise_floor_)
            kept = min(self.N_dim, surrogate.N_dim)
            null_values[shuffle_index, :kept] = surrogate.contrast_values_[:kept]
        return null_values

    def transform(self, *, region1_data, region2_data):
        """
        Project new data onto the computed contrastive subspace.

        Parameters
        ----------
        region1_data : ndarray, (n_samples, p)
        region2_data : ndarray, (n_samples, q)
            Data must already be in the normalized space used for fitting.

        Returns
        -------
        tuple of ndarray
            Projected data, (n_samples, N_dim) for region 1 and for region 2.
        """
        region1_proj = region1_data @ self.region1_loadings_
        region2_proj = region2_data @ self.region2_loadings_
        return region1_proj, region2_proj

    def fit_transform(self, *, region1_conditionA, region2_conditionA, region1_conditionB, region2_conditionB):
        """
        Fit the model and immediately return projected scores.

        Returns
        -------
        tuple of ndarray, each (n_samples, N_dim)
            Scores for (region 1 A, region 2 A, region 1 B, region 2 B).
        """
        self.fit(
            region1_conditionA=region1_conditionA,
            region2_conditionA=region2_conditionA,
            region1_conditionB=region1_conditionB,
            region2_conditionB=region2_conditionB
        )
        return (self.region1_scores_condA, self.region2_scores_condA,
                self.region1_scores_condB, self.region2_scores_condB)

    # ------------------------------------------------------------------
    # HELPER METHODS (not part of the public interface)
    # ------------------------------------------------------------------
    def _validate_and_normalize(self, X):
        """Z-score columns and scale to unit column norm if ``normalize``; (n, f) -> (n, f)."""
        if self.normalize:
            print("Normalizing data using z-score.")
            X_norm = zscore(X, axis=0)
            return X_norm / norm(X_norm, axis=0)
        return X

    def _normalize_all(self, region1_A, region2_A, region1_B, region2_B):
        """Normalize the four arrays and check their shapes; returns the four arrays."""
        data = tuple(self._validate_and_normalize(x)
                     for x in (region1_A, region2_A, region1_B, region2_B))
        self._check_shapes(*data)
        return data

    @staticmethod
    def _check_shapes(region1_A, region2_A, region1_B, region2_B):
        """Check that input arrays have compatible shapes."""
        if region1_A.shape[1] != region1_B.shape[1]:
            raise ValueError("Region 1 must have the same number of features in conditions A and B.")
        if region2_A.shape[1] != region2_B.shape[1]:
            raise ValueError("Region 2 must have the same number of features in conditions A and B.")
        if region1_A.shape[0] != region2_A.shape[0]:
            raise ValueError("Region 1 and 2 must have the same number of samples in conditions A.")
        if region1_B.shape[0] != region2_B.shape[0]:
            raise ValueError("Region 1 and 2 must have the same number of samples in conditions B.")

    def _chooses_noise_floor(self):
        """True if the noise floor is chosen by cross-validation (noise_floor='cv')."""
        return isinstance(self.noise_floor, str) and self.noise_floor == 'cv'

    def _cross_validated_floors(self, region1_A, region2_A, region1_B, region2_B):
        """Choose the noise floor by cross-validation if ``noise_floor='cv'``.

        Sets ``cv_results_`` and ``noise_floor_multiplier_`` (and removes them otherwise, so that
        a refit with another setting does not keep those of an earlier fit).

        Returns
        -------
        (tau_A, tau_B) for the fit on all the data, or None if the floor is not chosen here.
        """
        for stale in ('cv_results_', 'noise_floor_multiplier_'):
            self.__dict__.pop(stale, None)
        if not self._chooses_noise_floor():
            return None
        self._validate_fit_settings()  # the same messages as a fit at a fixed floor, before any work
        results = cross_validate(self, region1_A, region2_A, region1_B, region2_B)
        chosen = best_candidate(results['score'], results['multipliers'])
        self.cv_results_ = results
        self.noise_floor_multiplier_ = float(results['multipliers'][chosen])
        return (float(results['floors'][chosen, 0]), float(results['floors'][chosen, 1]))

    def _fit_normalized(self, region1_A, region2_A, region1_B, region2_B, floors):
        """Fit on already-normalized data.

        floors : None (estimate from the data) or (tau_A, tau_B).
        """
        self._validate_fit_settings()
        cross_cov_A = region1_A.T @ region2_A  # (p, q), sum over samples
        cross_cov_B = region1_B.T @ region2_B
        if floors is None:
            floors = self._resolve_noise_floor(region1_A, region2_A, region1_B, region2_B)
        self.noise_floor_ = floors

        self.region1_basis_, self.region2_basis_ = self._find_support_basis(
            cross_cov_A, cross_cov_B, floors)
        self.basis_dims_ = (self.region1_basis_.shape[1], self.region2_basis_.shape[1])

        projected_A = self.region1_basis_.T @ cross_cov_A @ self.region2_basis_  # (m1, m2)
        projected_B = self.region1_basis_.T @ cross_cov_B @ self.region2_basis_
        contrast_vectors_1, contrast_vectors_2 = self._compute_contrastive_covariance(
            projected_A, projected_B, floors)

        self._set_loadings_and_scores(contrast_vectors_1, contrast_vectors_2,
                                      region1_A, region2_A, region1_B, region2_B)
        self.meta_ = self._build_meta()

    def _set_loadings_and_scores(self, contrast_vectors_1, contrast_vectors_2,
                                 region1_A, region2_A, region1_B, region2_B):
        """Map components back to feature space (unit norm), project the fit data, and
        sort all components by signed sigma, sigma * sign(dominance_), descending
        (A-dominant first in sigma order, B-dominant last, the largest-sigma one at the end)."""
        loadings_1 = self.region1_basis_ @ contrast_vectors_1  # (p, N_dim)
        loadings_2 = self.region2_basis_ @ contrast_vectors_2  # (q, N_dim)
        self.region1_loadings_ = loadings_1 / norm(loadings_1, axis=0)
        self.region2_loadings_ = loadings_2 / norm(loadings_2, axis=0)
        self.region1_scores_condA = region1_A @ self.region1_loadings_
        self.region2_scores_condA = region2_A @ self.region2_loadings_
        self.region1_scores_condB = region1_B @ self.region1_loadings_
        self.region2_scores_condB = region2_B @ self.region2_loadings_

        # Coupling of each component in A and B (u^T A v, u^T B v), from the scores.
        coupling_A = np.sum(self.region1_scores_condA * self.region2_scores_condA, axis=0)
        coupling_B = np.sum(self.region1_scores_condB * self.region2_scores_condB, axis=0)
        self.dominance_ = (np.abs(coupling_A) - np.abs(coupling_B)) / (np.abs(coupling_A) + np.abs(coupling_B))
        self.sign_reversal_ = coupling_A * coupling_B < 0

        # Reorder every component-wise output by signed sigma, descending.
        signed_sigma = self.contrast_values_ * np.sign(self.dominance_)
        order = np.argsort(-signed_sigma, kind='stable')
        for name in ('region1_loadings_', 'region2_loadings_', 'region1_scores_condA', 'region2_scores_condA',
                     'region1_scores_condB', 'region2_scores_condB', 'contrast_values_', 'dominance_',
                     'sign_reversal_'):
            setattr(self, name, getattr(self, name)[..., order])
        self.sigma_ = self.contrast_values_
        self.signed_sigma_ = self.contrast_values_ * np.sign(self.dominance_)  # (N_dim,) sort key, in fitted order

    def _build_meta(self):
        """Metadata describing how the fitted result was produced."""
        meta = self._base_meta()
        if hasattr(self, 'noise_floor_multiplier_'):  # the floor was chosen by cross-validation
            meta.update({
                'noise_floor_multiplier': self.noise_floor_multiplier_,
                'cv_folds': int(self.cv_folds),
                'cv_gap': tuple(int(gap) for gap in self.cv_gap) if np.ndim(self.cv_gap) else int(self.cv_gap),
                'cv_components': int(self.cv_components),
                'cv_score': str(self.cv_score),
                'cv_multipliers': tuple(float(m) for m in self.cv_results_['multipliers']),
            })
        return meta

    def _base_meta(self):
        """Parameters, seed and analysis version of the fit."""
        return {
            'generated_by': 'commsubspace.cCS',
            'analysis_version': ANALYSIS_VERSION,
            'method': self.method,
            'normalize': self.normalize,
            'alpha': self.alpha,
            'noise_floor': self.noise_floor,
            'noise_floor_values': self.noise_floor_,
            'effective_n': self.effective_n,
            'n_shuffles': self.n_shuffles,
            'random_state': self.random_state,
            'truncate_basis': self.truncate_basis,
            'basis_truncation': self._resolved_basis_truncation(),
            'condition_number_tol': self.condition_number_tol,
            'max_basis_dim': self.max_basis_dim,
            'basis_dims': self.basis_dims_,
            'units': 'cross-covariance of normalized data (correlation units if normalize=True)',
        }

    # ---- noise floor -------------------------------------------------
    def _resolve_noise_floor(self, region1_A, region2_A, region1_B, region2_B):
        """Return (tau_A, tau_B) in the units of R1^T R2 (see ``noise_floor`` parameter)."""
        spec = self.noise_floor
        if isinstance(spec, str):
            if spec not in _NOISE_FLOOR_MODES:
                raise ValueError(f"Unknown noise_floor '{spec}'; use one of {_NOISE_FLOOR_MODES}, 'cv', "
                                 "a float, or a (tau_A, tau_B) pair.")
            if spec == 'none':
                return (0.0, 0.0)
            if spec == 'analytic':
                return self._analytic_floors(region1_A, region2_A, region1_B, region2_B)
            return self._shuffle_floors(region1_A, region2_A, region1_B, region2_B)
        floors = (spec, spec) if np.isscalar(spec) else tuple(spec)
        if len(floors) != 2 or min(floors) < 0:
            raise ValueError("noise_floor must be a non-negative float or a pair of them.")
        return (float(floors[0]), float(floors[1]))

    def _analytic_floors(self, region1_A, region2_A, region1_B, region2_B):
        """Analytic noise floor of each condition from sample counts and column spread."""
        if self.effective_n is None:
            effective = (None, None)
        elif np.isscalar(self.effective_n):
            effective = (self.effective_n, self.effective_n)
        else:
            effective = tuple(self.effective_n)
        floors = []
        for region1, region2, effective_n in ((region1_A, region2_A, effective[0]),
                                              (region1_B, region2_B, effective[1])):
            floors.append(analytic_noise_floor(
                region1.shape[0], region1.shape[1], region2.shape[1],
                self._rms_column_std(region1), self._rms_column_std(region2), effective_n))
        return tuple(floors)

    def _shuffle_floors(self, region1_A, region2_A, region1_B, region2_B):
        """Circular-shift noise floor of each condition (seeded)."""
        rng = np.random.default_rng(self.random_state)
        return (shuffle_noise_floor(region1_A, region2_A, self.n_shuffles, rng),
                shuffle_noise_floor(region1_B, region2_B, self.n_shuffles, rng))

    @staticmethod
    def _rms_column_std(data):
        """Root-mean-square of the column standard deviations; (n, f) -> float."""
        return float(np.sqrt(np.mean(np.var(data, axis=0))))

    # ---- support basis ------------------------------------------------
    def _resolved_basis_truncation(self):
        """'noise_floor' or 'condition_number' (truncate_basis=False means the latter)."""
        if not self.truncate_basis:
            return 'condition_number'
        return self.basis_truncation

    def _validate_fit_settings(self):
        """Raise ValueError for an unknown method or an invalid setting of the support basis."""
        if self.method not in _METHODS:
            raise ValueError(f"Unknown method '{self.method}' selected.")
        if self.max_basis_dim is not None and self.max_basis_dim < 1:
            raise ValueError("max_basis_dim must be at least 1 (or None).")
        self._validate_basis_truncation()

    def _validate_basis_truncation(self):
        """Raise ValueError for an unknown basis_truncation or an invalid tolerance."""
        if self.basis_truncation not in ('noise_floor', 'condition_number'):
            raise ValueError("basis_truncation must be 'noise_floor' or 'condition_number'.")
        tolerance = self.condition_number_tol
        if tolerance is not None and not 0.0 < tolerance < 1.0:
            raise ValueError("condition_number_tol must be in (0, 1) or None.")

    def _find_support_basis(self, cross_cov_A, cross_cov_B, floors):
        """Orthonormal bases of the coupling support of either condition.

        Region 1: left singular vectors of [A B]  (p x 2q).
        Region 2: left singular vectors of [A^T B^T]  (q x 2p).
        If basis_truncation is 'noise_floor', directions with singular value below
        sqrt(tau_A^2 + tau_B^2) (an upper bound on the noise edge of the
        concatenation) are dropped. At most ``max_basis_dim`` leading directions
        are kept per region.

        Returns
        -------
        (ndarray (p, m1), ndarray (q, m2))
        """
        use_noise_floor = self._resolved_basis_truncation() == 'noise_floor'
        threshold = float(np.hypot(*floors)) if use_noise_floor else 0.0
        basis_1 = self._leading_left_singular_vectors(np.hstack([cross_cov_A, cross_cov_B]), threshold)
        basis_2 = self._leading_left_singular_vectors(np.hstack([cross_cov_A.T, cross_cov_B.T]), threshold)
        return basis_1, basis_2

    def _leading_left_singular_vectors(self, matrix, threshold):
        """Left singular vectors with singular value above ``threshold`` and above
        the numerical rank tolerance max(shape) * eps * s_max, at most
        ``max_basis_dim`` of them (largest singular values first)."""
        left_vectors, singular_values, _ = svd(matrix, full_matrices=False)
        relative_tolerance = (self.condition_number_tol if self.condition_number_tol is not None
                              else max(matrix.shape) * np.finfo(float).eps)
        rank_tolerance = relative_tolerance * singular_values.max()
        kept = singular_values > max(threshold, rank_tolerance)
        if not np.any(kept):
            if self._resolved_basis_truncation() == 'noise_floor':
                raise ValueError("No coupling above the noise floor in either condition; "
                                 "lower the noise floor (noise_floor='none' or a smaller value), "
                                 "use basis_truncation='condition_number', or use more data.")
            raise ValueError("The cross-covariance of both conditions is numerically zero.")
        kept_vectors = left_vectors[:, kept]  # singular values are sorted descending
        return kept_vectors if self.max_basis_dim is None else kept_vectors[:, :self.max_basis_dim]

    # ---- contrastive covariance --------------------------------------
    def _generalized_terms(self, cross_cov_A, cross_cov_B, floors):
        """Numerator matrix and denominator matrices (Sx, Sy) of the ratio objectives.

        Works on any pair of cross-covariances (in a basis or in the full space).
        Returns (C1, Sx, Sy) with shapes (a, b), (a, a), (b, b).
        """
        floor_A, floor_B = floors
        sqrt_BBt, sqrt_BtB = floored_polar_roots(cross_cov_B, floor_B)
        if self.method == 'ratio':
            return cross_cov_A, sqrt_BBt, sqrt_BtB
        if self.method == 'normalized_difference':
            return cross_cov_A - cross_cov_B, sqrt_BBt, sqrt_BtB
        # normalized_index: both conditions in the denominator
        sqrt_AAt, sqrt_AtA = floored_polar_roots(cross_cov_A, floor_A)
        return cross_cov_A - cross_cov_B, sqrt_AAt + sqrt_BBt, sqrt_AtA + sqrt_BtB

    def _compute_contrastive_covariance(self, projected_A, projected_B, floors):
        """Solve the contrastive problem inside the support basis.

        projected_A, projected_B : ndarray (m1, m2), cross-covariances in the basis.
        Sets contrast_values_, objective_, N_dim.

        Returns
        -------
        (ndarray (m1, N_dim), ndarray (m2, N_dim)) : component vectors in the basis.
        """
        if self.method == 'difference':
            self.objective_ = "Cross-Cov(A) - alpha * Cross-Cov(B)"
            U, S, Vt = svd(projected_A - self.alpha * projected_B, full_matrices=False)
            vectors_1, vectors_2, values = U, Vt.T, S
        else:
            vectors_1, vectors_2, values = self._solve_generalized(projected_A, projected_B, floors)
        self.N_dim = values.size
        self.contrast_values_ = values
        return vectors_1, vectors_2

    def _solve_generalized(self, projected_A, projected_B, floors):
        """Solve N1 z = lambda N0 z with N1 = [[0, C], [C^T, 0]], N0 = blockdiag(Sx, Sy), z = [u; v].

        Because N0 is block diagonal this is the SVD of the whitened numerator
        Sx^(-1/2) C Sy^(-1/2): the singular values are the positive eigenvalues
        (components with coupling larger in A than in B) and u = Sx^(-1/2) a,
        v = Sy^(-1/2) b for the singular vectors (a, b). Sx and Sy are inverted on
        their numerical range only (relative eigenvalue tolerance
        ``condition_number_tol``, default max(shape) * eps); directions in which a
        denominator is numerically zero are left out and no ridge is added.

        Returns
        -------
        (ndarray (m1, k), ndarray (m2, k), ndarray (k,)) with
        k = min(rank(Sx), rank(Sy)), values in decreasing order.
        """
        self.objective_ = {
            'ratio': "Cross-Cov(A) / Cross-Cov(B)",
            'normalized_difference': "(Cross-Cov(A) - Cross-Cov(B)) / Cross-Cov(B)",
            'normalized_index': "(Cross-Cov(A) - Cross-Cov(B)) / (Cross-Cov(A) + Cross-Cov(B))",
        }[self.method]
        numerator, Sx, Sy = self._generalized_terms(projected_A, projected_B, floors)
        factor_x = psd_inverse_sqrt_factor(Sx, self._relative_rank_tolerance(Sx.shape[0]))
        factor_y = psd_inverse_sqrt_factor(Sy, self._relative_rank_tolerance(Sy.shape[0]))

        whitened_numerator = factor_x.T @ numerator @ factor_y  # (r1, r2)
        U, S, Vt = svd(whitened_numerator, full_matrices=False)
        return factor_x @ U, factor_y @ Vt.T, S

    def _relative_rank_tolerance(self, size):
        """Relative tolerance of the numerical-rank rule (condition_number_tol or max(shape) * eps)."""
        if self.condition_number_tol is not None:
            return self.condition_number_tol
        return size * np.finfo(float).eps

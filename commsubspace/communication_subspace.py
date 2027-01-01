# file for common methods used in communication subspace analysis
#
# Conventions: data arrays are (n_samples, n_features); X is the source/predictor
# population and Y the target population. Units are those of the input data unless
# a method states that it standardizes (z-scores) first.

import warnings

import numpy as np
from scipy.stats import zscore
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV
from sklearn.model_selection import KFold

from ._linalg import numerical_rank, robust_eigh, robust_svd


def _column_statistics(data, ddof):
    """Column means and standard deviations of ``data``, (n, f) -> two (f,) arrays.

    Columns with zero spread get std = 1 so standardizing them yields zeros and
    never NaN.
    """
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0, ddof=ddof)
    return mean, np.where(std == 0, 1.0, std)


def _as_2d_float(data):
    """Convert to a float array and turn a 1-D vector into a single column, (n,) -> (n, 1)."""
    data = np.asarray(data, dtype=float)
    return data.reshape(-1, 1) if data.ndim == 1 else data


def select_rank_one_standard_error(fold_scores, ranks_vec):
    """One-standard-error rule for choosing a rank from cross-validated scores.

    Parameters
    ----------
    fold_scores : ndarray, (n_folds, n_ranks)
        Cross-validated score (e.g. R^2) of every candidate rank in every fold.
    ranks_vec : sequence of int, length n_ranks
        Rank evaluated in each column of ``fold_scores``.

    Returns
    -------
    int
        Smallest rank whose mean score is within one standard error (std over
        folds / sqrt(n_folds), evaluated at the best-scoring rank) of the best
        mean score.
    """
    fold_scores = np.asarray(fold_scores, dtype=float)
    mean_scores = fold_scores.mean(axis=0)
    standard_errors = fold_scores.std(axis=0) / np.sqrt(fold_scores.shape[0])
    best_index = int(np.argmax(mean_scores))
    threshold = mean_scores[best_index] - standard_errors[best_index]
    qualifying = [rank for rank, mean in zip(ranks_vec, mean_scores) if mean >= threshold]
    return min(qualifying)


class CrossDecomposition:
    """
    A simplified cross-decomposition class supporting two methods:
    - 'covariance' (equivalent to PLS-SVD)
    - 'correlation' (equivalent to CCA)

    Parameters
    ----------
    method : {'covariance', 'correlation'}
    scale : bool
        If True, X and Y are standardized (mean 0, std 1, ddof=1) with statistics
        estimated in ``fit``; the same training statistics are reused by every
        later ``transform``/``score`` call.
    n_components : int or np.inf
        Requested number of components. ``np.inf`` (default) means "as many as the
        data supports". This hyperparameter is never modified by ``fit``; the number
        actually used is ``n_components_``.

    Attributes
    ----------
    x_weights_ : ndarray, (n_features_x, n_components_)
        Weights (loadings) of X, in the (standardized, if scale) units of X.
    y_weights_ : ndarray, (n_features_y, n_components_)
    singular_values_ : ndarray, (n_components_,)
        Singular values of the cross-covariance (covariance method) or canonical
        correlations (correlation method), computed on the training data.
    n_components_ : int
        Number of components kept, min(requested, rank of X, rank of Y).
    x_mean_, x_std_, y_mean_, y_std_ : ndarray, (n_features,)
        Training mean / std (ddof=1) used for standardization.

    Notes
    -----
    - The number of dimensions returned is limited by the rank of X and Y.
    - The correlation method is unregularized: with fewer samples than features
      the canonical correlations are inflated (a warning is issued).

    Example Usage
    -------------
    >>> X = np.random.randn(100, 5)   # 5 features
    >>> Y = np.random.randn(100, 4)   # 4 features

    >>> model = CrossDecomposition(method='covariance', scale=True)
    >>> model.fit(X, Y)
    >>> X_scores, Y_scores = model.transform(X, Y)
    >>> print(X_scores.shape, Y_scores.shape)  # (100, 4), (100, 4)
    """

    # ------------------------------------------------------------------
    # USER-FACING METHODS
    # ------------------------------------------------------------------
    def __init__(self, method='covariance', scale=True, n_components=np.inf):
        self.method = method
        self.scale = scale
        self.n_components = n_components
        self.is_fitted_ = False

    def fit(self, X, Y):
        """
        Fit the cross-decomposition model on X and Y.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features_x)
        Y : ndarray of shape (n_samples, n_features_y)

        Returns
        -------
        self : object
            Fitted model instance.
        """
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        self.x_mean_, self.x_std_ = _column_statistics(X, ddof=1)
        self.y_mean_, self.y_std_ = _column_statistics(Y, ddof=1)

        Xs = self._standardize(X, self.x_mean_, self.x_std_) if self.scale else X
        Ys = self._standardize(Y, self.y_mean_, self.y_std_) if self.scale else Y

        max_dimension = int(min(numerical_rank(Xs), numerical_rank(Ys)))
        self.n_components_ = self._resolve_n_components(max_dimension)

        method = self.method.lower()
        if method == 'correlation':
            x_weights, y_weights, singular_values = self._fit_correlation(Xs, Ys)
        elif method == 'covariance':
            x_weights, y_weights, singular_values = self._fit_covariance(Xs, Ys)
        else:
            raise ValueError("Unsupported method '{}'. Use 'correlation' or 'covariance'.".format(self.method))

        self.x_weights_ = x_weights[:, :self.n_components_]
        self.y_weights_ = y_weights[:, :self.n_components_]
        self.singular_values_ = singular_values[:self.n_components_]
        self.is_fitted_ = True
        return self

    def transform(self, X, Y=None, scale=None):
        """
        Project data X (and optionally Y) onto the latent components.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features_x)
        Y : ndarray of shape (n_samples, n_features_y), optional
        scale : bool or None
            Standardize with the *training* statistics before projecting.
            ``None`` (default) follows the ``scale`` setting used in ``fit``.

        Returns
        -------
        X_scores : ndarray of shape (n_samples, n_components_)
            The scores for X in the new latent space.
        Y_scores : ndarray of shape (n_samples, n_components_), optional
            The scores for Y in the new latent space (returned only if Y is provided).
        """
        self._check_fitted()
        use_scale = self.scale if scale is None else scale
        X = np.asarray(X, dtype=float)
        if use_scale:
            X = self._standardize(X, self.x_mean_, self.x_std_)
        X_scores = X @ self.x_weights_
        if Y is None:
            return X_scores

        Y = np.asarray(Y, dtype=float)
        if use_scale:
            Y = self._standardize(Y, self.y_mean_, self.y_std_)
        return X_scores, Y @ self.y_weights_

    def score(self, X, Y):
        """
        Pearson correlation between the X and Y scores of each component.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features_x)
        Y : ndarray of shape (n_samples, n_features_y)

        Returns
        -------
        ndarray of shape (n_components_,)
            Correlation of the projected scores, per component, for both methods
            (dimensionless). Scores are projected following the ``scale`` setting.
        """
        X_scores, Y_scores = self.transform(X, Y)
        X_centered = X_scores - X_scores.mean(axis=0)
        Y_centered = Y_scores - Y_scores.mean(axis=0)
        covariance = np.sum(X_centered * Y_centered, axis=0)
        spread = np.sqrt(np.sum(X_centered ** 2, axis=0) * np.sum(Y_centered ** 2, axis=0))
        return covariance / spread

    # ------------------------------------------------------------------
    # HELPER METHODS
    # ------------------------------------------------------------------
    def _check_fitted(self):
        #  method to check if the model has been fitted.
        if not self.is_fitted_:
            raise RuntimeError("The model must be fitted before calling transform().")

    @staticmethod
    def _standardize(data, mean, std):
        """(data - mean) / std with stored training statistics; (n, f) -> (n, f)."""
        return (data - mean) / std

    def _resolve_n_components(self, max_dimension):
        """Number of components to keep; warns only if the user asked for too many."""
        if np.isinf(self.n_components):
            return max_dimension
        if self.n_components > max_dimension:
            warnings.warn("The number of components is higher than the rank of the data, "
                          "reducing the components to: {}".format(max_dimension))
            return max_dimension
        return int(self.n_components)

    def _fit_covariance(self, Xs, Ys):
        """PLS-SVD: SVD of the cross-covariance of (scaled) data.

        Returns weights (n_features_x, k), (n_features_y, k) and singular values (k,),
        with k = min(n_features_x, n_features_y); singular values are those of
        Xs^T Ys / (n_samples - 1).
        """
        U, S, Vt = robust_svd(Xs.T @ Ys, full_matrices=False)
        return U, Vt.T, S / (Xs.shape[0] - 1)

    def _fit_correlation(self, Xs, Ys):
        """CCA: SVD of the whitened cross-covariance.

        Returns weights (n_features_x, k), (n_features_y, k) and canonical
        correlations (k,), with k = min(n_features_x, n_features_y).
        """
        n_samples = Xs.shape[0]
        if n_samples - 1 < max(Xs.shape[1], Ys.shape[1]):
            warnings.warn("Fewer samples than features: the canonical correlations are "
                          "inflated (rank-deficient covariance matrices); interpret with care.")
        Sigma_XY = (Xs.T @ Ys) / (n_samples - 1)
        inv_sqrt_x = self._inverse_sqrt_covariance(Xs)
        inv_sqrt_y = self._inverse_sqrt_covariance(Ys)

        U, s, Vt = robust_svd(inv_sqrt_x @ Sigma_XY @ inv_sqrt_y, full_matrices=False)
        return inv_sqrt_x @ U, inv_sqrt_y @ Vt.T, s

    @staticmethod
    def _inverse_sqrt_covariance(data):
        """C^(-1/2) of the sample covariance of ``data``; (n, f) -> (f, f).

        Eigenvalues are floored at 1e-12 to avoid division by zero.
        """
        # TODO: add a tol parameter.
        covariance = (data.T @ data) / (data.shape[0] - 1)
        eigvals, eigvecs = robust_eigh(covariance)
        eigvals = np.where(eigvals < 1e-12, 1e-12, eigvals)
        return eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T


class ReducedRankRegress:
    """
    Reduced Rank Regression
        - X is an n-by-d matrix of features.
        - Y is an n-by-p matrix of targets.
        - rank is a rank constraint (never modified by ``fit``; see ``rank_``).
        - ridge_init: boolean parameter for intiate the weights with ridge regression
        - scale: if True, X and Y are z-scored (ddof=0) with training statistics
          estimated in ``fit`` and reused by ``predict`` and ``score``.

    Attributes
    ----------
    B : ndarray, (d, p)
        Rank-constrained coefficients in standardized units (if scale) mapping
        standardized X to standardized Y. Alias: ``coef_``.
    B_ : ndarray, (d, rank_)
        Predictive dimensions: standardized X @ B_ gives the latent scores.
        Alias: ``predictive_dims_``.
    rank_ : int
        Rank actually used, min(rank, p).
    x_mean_, x_std_, y_mean_, y_std_ : ndarray
        Training statistics used for standardization.
    """

    @staticmethod
    def data_for_test(nsamples=10000, nfeatures=100, ntargets=40, rank=5, noise_sigma=1,
                      random_state=None):
        """Create synthetic data with a rank-``rank`` linear relation.

        Returns
        -------
        X : ndarray, (nsamples, nfeatures)
        Y : ndarray, (nsamples, ntargets)
        """
        rng = np.random.default_rng(random_state)
        X = rng.standard_normal((nsamples, nfeatures))
        B = np.dot(rng.standard_normal((nfeatures, rank)), rng.standard_normal((rank, ntargets)))
        Y = np.dot(X, B) + (rng.standard_normal((nsamples, ntargets)) * noise_sigma)
        return X, Y

    # ------------------------------------------------------------------
    # USER-FACING METHODS
    # ------------------------------------------------------------------
    def __init__(self, rank, ridge_init=True, scale=True):
        self.rank = rank
        self.ridge_init = ridge_init
        self.scale = scale

    def __str__(self):
        return 'Reduced Rank Regressor (rank = {})'.format(self.rank)

    def fit(self, X, Y):
        """Fit the reduced-rank model.

        Parameters
        ----------
        X : ndarray, (n_samples, n_features)  (a 1-D vector is treated as one feature)
        Y : ndarray, (n_samples, n_targets)

        Returns
        -------
        self
        """
        X, Y = _as_2d_float(X), _as_2d_float(Y)
        self.x_mean_, self.x_std_ = _column_statistics(X, ddof=0)
        self.y_mean_, self.y_std_ = _column_statistics(Y, ddof=0)
        if self.scale:
            X = (X - self.x_mean_) / self.x_std_
            Y = (Y - self.y_mean_) / self.y_std_

        full_coefficients, Yhat = self._fit_full_regression(X, Y)
        directions = self._principal_directions(Yhat)  # (n_targets, n_targets), rows

        self.rank_ = self._resolve_rank(directions.shape[0])
        top_directions = directions[:self.rank_, :]
        self.B = np.linalg.multi_dot((full_coefficients.T, top_directions.T, top_directions))
        self.B_ = np.dot(full_coefficients.T, top_directions.T)
        return self

    def predict(self, X):
        """Predict Y from X.

        Parameters
        ----------
        X : ndarray, (n_samples, n_features)

        Returns
        -------
        ndarray, (n_samples, n_targets)
            Predictions in the original units of Y (training statistics are used
            to standardize X and to undo the standardization of Y).
        """
        X = _as_2d_float(X)
        if self.scale:
            X = (X - self.x_mean_) / self.x_std_
        prediction = np.dot(X, self.B)
        if self.scale:
            prediction = prediction * self.y_std_ + self.y_mean_
        return prediction

    def score(self, X, Y):
        """R^2 of the model on (X, Y), pooled over targets.

        With ``scale=True`` both X and Y are standardized with the training
        statistics first, so R^2 is measured in standardized units (every target
        counts equally), consistent with ``get_best_rank``.

        Parameters
        ----------
        X : ndarray, (n_samples, n_features)
        Y : ndarray, (n_samples, n_targets)

        Returns
        -------
        float
        """
        X, Y = _as_2d_float(X), _as_2d_float(Y)
        if self.scale:
            X = (X - self.x_mean_) / self.x_std_
            Y = (Y - self.y_mean_) / self.y_std_
        Yhat = np.dot(X, self.B)
        rss = np.sum(np.square(Yhat - Y))
        tss = np.sum(np.square(Y - np.mean(Y, axis=0)))
        return 1 - (rss / tss)

    def get_ridge_lambda(self, X, dMaxShrink=np.arange(0.5, 1, 0.01), scale=True):
        """Ridge penalty grid from the largest eigenvalue of the (z-scored) X Gram matrix."""
        m = np.mean(X, axis=0)
        s = np.std(X, axis=0)

        #exclude neurons that are zeroed variance
        idxs = s != 0
        if np.sum(idxs) > 0:
            X = X[:, idxs]
            m = m[idxs]

        if scale:
            Z = zscore(X)
        else:
            Z = X - m

        #determining lambda
        d, _ = robust_eigh(np.dot(Z.T, Z))
        dMax = max(d)
        return np.divide(dMax * (1 - dMaxShrink), dMaxShrink)

    def get_best_rank(self, X, Y, ranks_vec):
        """Cross-validated choice of the rank (5 contiguous folds, one-SE rule).

        Each test fold is standardized with the statistics of its training folds.

        Parameters
        ----------
        X : ndarray, (n_samples, n_features)
        Y : ndarray, (n_samples, n_targets)
        ranks_vec : sequence of int
            Candidate ranks.

        Returns
        -------
        best_rank : int
        best_score : float
            Mean cross-validated R^2 of ``best_rank``.
        rsquare : ndarray, (n_folds, n_ranks)
            R^2 of each candidate rank in each fold.
        """
        X, Y = _as_2d_float(X), _as_2d_float(Y)
        fold_scores = [self._score_ranks_on_fold(X[train], Y[train], X[test], Y[test], ranks_vec)
                       for train, test in KFold().split(X)]
        rsquare = np.vstack(fold_scores)

        best_rank = select_rank_one_standard_error(rsquare, ranks_vec)
        best_index = list(ranks_vec).index(best_rank)

        self.best_rank_ = best_rank
        self.best_rank_score_ = rsquare.mean(axis=0)[best_index]
        self.best_rank_scores_ = rsquare
        return self.best_rank_, self.best_rank_score_, rsquare

    # aliases with scikit-learn style names
    @property
    def coef_(self):
        return self.B

    @property
    def predictive_dims_(self):
        return self.B_

    # ------------------------------------------------------------------
    # HELPER METHODS
    # ------------------------------------------------------------------
    def _fit_full_regression(self, X, Y):
        """Full-rank ridge (or OLS) fit.

        Returns
        -------
        coefficients : ndarray, (n_targets, n_features)   (scikit-learn ``coef_`` layout)
        Yhat : ndarray, (n_samples, n_targets)  fitted values on the training data
        """
        if self.ridge_init:
            alphas = self.get_ridge_lambda(X)
            best_alpha = RidgeCV(alphas=alphas, cv=KFold(), fit_intercept=False).fit(X, Y).alpha_
            model = Ridge(alpha=best_alpha, fit_intercept=False).fit(X, Y)
        else:
            model = LinearRegression(fit_intercept=False).fit(X, Y)
        return model.coef_, model.predict(X)

    @staticmethod
    def _principal_directions(Yhat):
        """Principal directions of the fitted values, as rows sorted by decreasing variance.

        Yhat : (n_samples, n_targets) -> (n_targets, n_targets)
        Uses an eigen-decomposition of the covariance instead of an SVD for speed.
        """
        covariance = np.dot(Yhat.T, Yhat) / (Yhat.shape[0] - 1)
        eigenvalues, eigenvectors = robust_eigh(covariance)
        order = np.argsort(eigenvalues)[::-1]
        return eigenvectors[:, order].T

    def _resolve_rank(self, n_targets):
        """Rank actually used; warns if the requested rank exceeds the number of targets."""
        if self.rank > n_targets:
            warnings.warn("The number of components is higher than the rank of the data, "
                          "reducing the components to: {}".format(n_targets))
            return n_targets
        return self.rank

    def _score_ranks_on_fold(self, X_train, Y_train, X_test, Y_test, ranks_vec):
        """R^2 on the test fold of the model at every candidate rank.

        Standardization (if ``scale``) uses the training fold only.
        Returns ndarray (n_ranks,).
        """
        if self.scale:
            x_mean, x_std = _column_statistics(X_train, ddof=0)
            y_mean, y_std = _column_statistics(Y_train, ddof=0)
            X_train, X_test = (X_train - x_mean) / x_std, (X_test - x_mean) / x_std
            Y_train, Y_test = (Y_train - y_mean) / y_std, (Y_test - y_mean) / y_std
        # missing values are treated as zero signal (as in the original implementation)
        X_train, X_test = np.nan_to_num(X_train), np.nan_to_num(X_test)
        Y_train, Y_test = np.nan_to_num(Y_train), np.nan_to_num(Y_test)

        full_coefficients, Yhat = self._fit_full_regression(X_train, Y_train)
        directions = self._principal_directions(Yhat)

        total_ss = np.sum(np.square(Y_test - np.mean(Y_test, axis=0)))
        scores = []
        for rank in ranks_vec:
            B = np.linalg.multi_dot((full_coefficients.T, directions[:rank].T, directions[:rank]))
            residual_ss = np.sum(np.square(np.dot(X_test, B) - Y_test))
            scores.append(1 - residual_ss / total_ss)
        return np.array(scores)

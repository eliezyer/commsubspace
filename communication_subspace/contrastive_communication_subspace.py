# -*- coding: utf-8 -*-

"""
Set of classes to calculate contrastive communication subspace (cCS) using different objective functions
    v1 : (Ra - alpha*Rb),
    v2 : (Ra/Rb), 
    v3 : (Ra-Rb)/Rb),
    v4 : ((Ra-Rb)/(Ra+Rb)).

The algorthim assumes you put samples in the rows and features in the columns,
as in n x p where n is the sample number and p is the feature number

The method fit returns the following fields:
loadings_ : loadings of the gcPCs
gcPCA_values_ : similar to eigenvalue, what is the gcPCA value according to the method you picked.
Ra_scores_ : Ra projected into the gcPCA vectors (loadings_)
Rb_scores_ : Rb projected into the gcPCA vectors (loadings_)
objetive_function_ : Objective function based on the method you picked.
@author: Eliezyer de Oliveira
"""

import numpy as np
import warnings
from numpy.linalg import svd, norm, inv, cond
from scipy.stats import zscore
from scipy.linalg import eigh

class cCS:
    """
    Contrastive Communication Subspace via Cross-Decomposition.

    Parameters:
    -----------
    method : {'difference', 'ratio', 'normalized_difference', 'normalized_index'}
        Method to compute contrastive subspace.
    normalize : bool
        If True, data will be normalized (z-score) before computation.
    alpha : float
        Parameter used only in the 'difference' method.
    max_cond_number : float
        Maximum allowed condition number for matrix inversion.
    """

    """TO DO
    [ ]add a method for doing fit for multiple alphas and returning multiple models """

    def __init__(self, method='difference', normalize=True, alpha=1.0, max_cond_number=1e13):
        self.method = method
        self.normalize = normalize
        self.alpha = alpha
        self.max_cond_number = max_cond_number

    def _validate_and_normalize(self, X):
        """Normalize data using z-score."""
        if self.normalize:
            print("Normalizing data using z-score.")
            X_norm = zscore(X, axis=0)
            return X_norm / norm(X_norm, axis=0)
        return X

    def fit(self, region1_conditionA, region2_conditionA, region1_conditionB, region2_conditionB):
        """
        Compute the contrastive subspace explicitly specifying each input.

        Parameters:
        -----------
        region1_conditionA : ndarray
            Data from Region 1, Condition A.
        region2_conditionA : ndarray
            Data from Region 2, Condition A.
        region1_conditionB : ndarray
            Data from Region 1, Condition B.
        region2_conditionB : ndarray
            Data from Region 2, Condition B.

        Example:
        --------
        ccs.fit(
            region1_conditionA=data_r1_A,
            region2_conditionA=data_r2_A,
            region1_conditionB=data_r1_B,
            region2_conditionB=data_r2_B
        )
        """

        # Validate and normalize inputs
        self.region1_condA = self._validate_and_normalize(region1_conditionA)
        self.region2_condA = self._validate_and_normalize(region2_conditionA)
        self.region1_condB = self._validate_and_normalize(region1_conditionB)
        self.region2_condB = self._validate_and_normalize(region2_conditionB)

        self._check_shapes()

        # Finding joint basis to compute contrastive covariance
        self._find_joint_basis()

        # Calculating covariance matrices (projected into the joint basis)
        n_samples_A = self.region1_condA.shape[0]
        n_samples_B = self.region1_condB.shape[0]
        cross_cov_A = (self.region1_condA@self.Uorig).T @ (self.region2_condA@self.Vorig) / (n_samples_A-1)
        cross_cov_B = (self.region1_condB@self.Uorig).T @ (self.region2_condB@self.Vorig) / (n_samples_B-1)

        # Contrastive covariance based on selected method
        self._compute_contrastive_covariance(cross_cov_A, cross_cov_B)

        # Project loadings into the original space (and unit norm)
        temp_region1_loadings = self.Uorig @ self.U_contrast
        temp_region2_loadings = self.Vorig @ self.V_contrast
        self.region1_loadings_ = temp_region1_loadings/norm(temp_region1_loadings, axis=0)
        self.region2_loadings_ = temp_region2_loadings/norm(temp_region2_loadings, axis=0)

        # Compute scores
        self.region1_scores_condA = self.region1_condA @ self.region1_loadings_
        self.region2_scores_condA = self.region2_condA @ self.region2_loadings_
        self.region1_scores_condB = self.region1_condB @ self.region1_loadings_
        self.region2_scores_condB = self.region2_condB @ self.region2_loadings_

    def _compute_contrastive_covariance(self, cross_cov_A, cross_cov_B):
        """Compute contrastive covariance based on method."""
        flag_RQ = False
        #TODO: [ ] figure out a better way to identify the rank to be extracted
        m = self.N_dim
        if self.method == 'difference':
            contrast_cov = cross_cov_A - self.alpha * cross_cov_B
            self.objective_ = "Cov(A) - alpha * Cov(B)"
            U_contrast, S_contrast, Vt_contrast = svd(contrast_cov, full_matrices=False)
            V_contrast = Vt_contrast.T

            self.objective_ = "Cross-Cov(A) - alpha * Cross-Cov(B)"

        # the methods below need to be fixed with the new method
        elif self.method == 'ratio':
            flag_RQ = True
            # building N1 and N0 matrices for ratio method
            
            Ub, Sb, VbT = svd(cross_cov_B, full_matrices=False)

            sqrtmBBt = Ub * Sb @ Ub.T
            sqrtmBtB = VbT * Sb @ VbT.T

            Sx = sqrtmBBt
            Sy = sqrtmBtB


            temp_N1 = cross_cov_A
            # temp_N0 = cross_cov_B

            # squared_N0 = temp_N0 @ temp_N0.T
            # squared_N0T = temp_N0.T @ temp_N0
            

            # TODO: [ ] fix the objective string here
            self.objective_ = "Cross-Cov(A) / Cross-Cov(B)"

        elif self.method == 'normalized_difference':
            flag_RQ = True
            # building Sx and Sy
            Ub, Sb, VbT = svd(cross_cov_B, full_matrices=False)

            sqrtmBBt = Ub * Sb @ Ub.T
            sqrtmBtB = VbT * Sb @ VbT.T

            Sx = sqrtmBBt
            Sy = sqrtmBtB
            
            temp_N1 = cross_cov_A - cross_cov_B
            # temp_N0 = cross_cov_B

            # squared_N0 = temp_N0 @ temp_N0.T
            # squared_N0T = temp_N0.T @ temp_N0

            # TODO: [ ] fix the objective string here
            self.objective_ = "( Cross-Cov(A) - Cross-Cov(B) )/ Cross-Cov(B)"

        elif self.method == 'normalized_index':
            flag_RQ = True
            
            temp_N1 = cross_cov_A - cross_cov_B
            # building Sx and Sy
            # take notes on this later: A = UaSaVaT, so (AAt)^(1/2) = UaSaUat and (AtA)^(1/2) = VaSaVat
            Ua, Sa, VaT = svd(cross_cov_A, full_matrices=False)
            Ub, Sb, VbT = svd(cross_cov_B, full_matrices=False)

            sqrtmAAt = Ua * Sa @ Ua.T
            sqrtmBBt = Ub * Sb @ Ub.T
            sqrtmAtA = VaT * Sa @ VaT.T
            sqrtmBtB = VbT * Sb @ VbT.T

            Sx = sqrtmAAt + sqrtmBBt
            Sy = sqrtmAtA + sqrtmBtB

            # temp_N0 = cross_cov_A + cross_cov_B

            # squared_N0 = temp_N0 @ temp_N0.T
            # squared_N0T = temp_N0.T @ temp_N0
            
            # TODO: [ ] fix the objective string here
            self.objective_ = "(Cross-Cov(A) - Cross-Cov(B)) / (Cross-Cov(A) + Cross-Cov(B))"
        else:
            raise ValueError(f"Unknown method '{self.method}' selected.")
        
        if flag_RQ:
            # Building N1 and N0 matrices
            N1 = np.block([[np.zeros((m, m)), temp_N1],
                    [temp_N1.T, np.zeros((m, m))]])
            
            # N0 = np.block([[squared_N0, np.zeros((m, m))],
                            # [np.zeros((m, m)), squared_N0T]])
            N0 = np.block([[Sx, np.zeros((m, m))],
                             [np.zeros((m, m)), Sy]])
            
            # Regularize N0 if needed
            # N0_reg = self._regularize(N0)
            eps = 1e-6 # TODO: the ._regularize method is not working well, need to figure out if cond number is too high
            N0_reg = N0 + eps * np.eye(N0.shape[0])

            # Solve generalized eigenvalue problem
            eigvals, eigvecs = eigh(N1, N0_reg)

            # I'm removing the sqrtm of N0_reg because eigh already return in the correct space
            # get the sqrtm of N0_reg
            # evals, evecs = eigh(N0_reg)
            # M = evecs @ (np.sqrt(evals) * evecs.T)
            # M = (evecs * np.sqrt(evals)) @ evecs.T)
            # Minv = np.linalg.pinv(M)

            # Sort eigenvalues and eigenvectors in descending order (by raw value)
            sorted_indices = np.argsort(eigvals)[::-1]

            eigvals_sorted = eigvals[sorted_indices]
            # feat_eigvecs_sorted = Minv @ eigvecs[:, sorted_indices]
            feat_eigvecs_sorted = eigvecs[:, sorted_indices]

            # separate the U and V parts, throwing away the duplicates
            U_contrast = feat_eigvecs_sorted[:m, :m]
            V_contrast = feat_eigvecs_sorted[m:, :m]
            S_contrast = eigvals_sorted[:m]
            
        # Store results
        self.U_contrast = U_contrast
        self.V_contrast = V_contrast
        self.contrast_values_ = S_contrast
    
    def _find_joint_basis(self):
        """Find joint basis across conditions."""
        concatenated_region1 = np.concatenate((self.region1_condA, self.region1_condB), axis=0)
        concatenated_region2 = np.concatenate((self.region2_condA, self.region2_condB), axis=0)
        R1R2 = concatenated_region1.T @ concatenated_region2  # this is the cross-covariance
        max_dim = int(np.min((self.region1_condA.shape[0], self.region2_condA.shape[0])))

        # joint basis
        U, S, Vt = svd(R1R2, full_matrices=False)

        #tolerance for rank-deficiency
        tol = max(R1R2.shape) * np.finfo(S.max()).eps
        

        if sum(S > tol) < max_dim:
            warnings.warn('Input data is rank-deficient! Discarding dimensions.')
            max_dim = sum(S > tol)  # the number of gcPCs we can return
        
        # Set number of dimensions to return (so far we don't need this because it is not the same as gcPCA)
        # if sum(np.char.equal(self.method, ['difference', 'ratio', 'normalized_difference', 'normalized_index'])) & ~np.isinf(self.Ncalc):
        #     warnings.warn('Ncalc is only relevant if using orthogonal communication subspace. Will calculate full set of communication subspace.')
        #     print(str(max_dim) + ' dimensions will be returned.')
        # elif sum(np.char.equal(self.method, ['v2.1', 'v3.1', 'v4.1'])):
        #     max_dim = int(np.min((self.Ncalc, max_dim)))  # either the requested by user or maximum rank there can be
        #     print(str(max_dim) + ' dimensions will be returned.')

        V = Vt.T.copy()
        self.N_dim = max_dim
        self.Uorig = U[:, :max_dim]
        self.Vorig = V[:, :max_dim]


    def _regularize(self, matrix):
        """Regularize matrix inversion if ill-conditioned."""
        if cond(matrix) > self.max_cond_number:
            warnings.warn('Matrix ill-conditioned; regularizing.')
            regularization_term = np.eye(matrix.shape[0]) * np.max(matrix) / self.max_cond_number
            return matrix + regularization_term
        return matrix

    def _check_shapes(self):
        """Check that input arrays have compatible shapes."""
        if self.region1_condA.shape[1] != self.region1_condB.shape[1]:
            raise ValueError("Region 1 must have the same number of features in conditions A and B.")
        if self.region2_condA.shape[1] != self.region2_condB.shape[1]:
            raise ValueError("Region 2 must have the same number of features in conditions A and B.")
        if self.region1_condA.shape[0] != self.region2_condA.shape[0]:
            raise ValueError("Region 1 and 2 must have the same number of samples in conditions A.")
        if self.region1_condB.shape[0] != self.region2_condB.shape[0]:
            raise ValueError("Region 1 and 2 must have the same number of samples in conditions B.")

    def transform(self, *, region1_data, region2_data):
        """
        Project new data onto the computed contrastive subspace.

        Parameters:
        -----------
        region1_data : ndarray
            New data for Region 1.
        region2_data : ndarray
            New data for Region 2.

        Returns:
        --------
        tuple of ndarray
            Projected data for Region 1 and Region 2.
        """
        region1_proj = region1_data @ self.region1_loadings_
        region2_proj = region2_data @ self.region2_loadings_
        return region1_proj, region2_proj

    def fit_transform(self, *, region1_conditionA, region2_conditionA, region1_conditionB, region2_conditionB):
        """
        Fit the model and immediately return projected scores.

        Returns:
        --------
        tuple of ndarray
            Scores for Region 1 and Region 2 in both conditions.
        """
        self.fit(
            region1_conditionA=region1_conditionA,
            region2_conditionA=region2_conditionA,
            region1_conditionB=region1_conditionB,
            region2_conditionB=region2_conditionB
        )
        return (self.region1_scores_condA, self.region2_scores_condA,
                self.region1_scores_condB, self.region2_scores_condB)

# -*- coding: utf-8 -*-

"""
Created on Thu May  4 17:52:12 2023

Set of classes to do different contrastive methods in foreground (Ra) and
background (Rb) that you want to compare, it's implemented here:
    v1 : contrastive PCA (Ra - alpha*Rb),
    v2 : ratio contrastive PCA (Ra/Rb), 
    v3 : normalized contrastive PCA ((Ra-Rb)/Rb),
    v4 : index normalized contrastive PCA ((Ra-Rb)/(Ra+Rb)).

The original versions do not return orthogonal dimensions, for that you have to use 
v2.1, v3.1 and v4.1 for each method respectively. Be aware this method is much slower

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

class ContrastiveCommunicationSubspace:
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
        """Normalize data using z-score normalization."""
        if self.normalize:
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
        cov_A = (self.region1_condA@self.Uorig).T @ (self.region2_condA@self.Vorig) / (n_samples_A-1)
        cov_B = (self.region1_condB@self.Uorig).T @ (self.region2_condB@self.Vorig) / (n_samples_B-1)

        # Contrastive covariance based on selected method
        self._compute_contrastive_covariance(cov_A, cov_B)

        # Project loadings into the original space (this will be different for different methods, remember M matrix)
        self.region1_loadings_ = self.Uorig @ self.U_contrast
        self.region2_loadings_ = self.Vorig @ self.V_contrast

        # Compute scores
        self.region1_scores_condA = self.region1_condA @ self.region1_loadings_
        self.region2_scores_condA = self.region2_condA @ self.region2_loadings_
        self.region1_scores_condB = self.region1_condB @ self.region1_loadings_
        self.region2_scores_condB = self.region2_condB @ self.region2_loadings_

    def _compute_contrastive_covariance(self, cov_A, cov_B):
        """Compute contrastive covariance based on method."""
        if self.method == 'difference':
            contrast_cov = cov_A - self.alpha * cov_B
            self.objective_ = "Cov(A) - alpha * Cov(B)"
        elif self.method == 'ratio':
            contrast_cov = cov_A @ inv(self._regularize(cov_B))  # this is not correct, needs to be fixed
            self.objective_ = "Cov(A) / Cov(B)"
        elif self.method == 'normalized_difference':
            contrast_cov = (cov_A - cov_B) @ inv(self._regularize(cov_B)) # this is not correct, needs to be fixed
            self.objective_ = "(Cov(A) - Cov(B)) / Cov(B)"
        elif self.method == 'normalized_index':
            denominator = self._regularize(cov_A + cov_B) # this is not correct, needs to be fixed
            contrast_cov = (cov_A - cov_B) @ inv(denominator)
            self.objective_ = "(Cov(A) - Cov(B)) / (Cov(A) + Cov(B))"
        else:
            raise ValueError(f"Unknown method '{self.method}' selected.")

        # Eigen-decomposition for contrastive directions
        U_contrast, S_contrast, Vt_contrast = svd(contrast_cov, full_matrices=False)
        self.U_contrast = U_contrast
        self.V_contrast = Vt_contrast.T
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
    


# original code below:
#
# import warnings
# import numpy as np
# import numpy.linalg as LA
#
# # %% class for generalized contrastive PCA
# class gcCS():
#
#     """TO DO
#     [ ]add a method for doing fit for multiple alphas and returning multiple models """
#
#     def __init__(self, method='v4',
#                  Ncalc=np.inf,
#                  Nshuffle=0,
#                  normalize_flag=True,
#                  alpha=1,
#                  alpha_null=0.975,
#                  cond_number=10**13):
#
#         self.method = method
#         self.Nshuffle = Nshuffle
#         self.normalize_flag = normalize_flag
#         self.alpha = alpha
#         self.alpha_null = alpha_null
#         self.cond_number = cond_number
#         self.Ncalc = Ncalc
#         self.Ra1 = None
#         self.Ra2 = None
#         self.Rb1 = None
#         self.Rb2 = None
#
#     def normalize(self):
#         """ Normalize the data to zscore and norm. """
#         from scipy import stats
#
#         Ra1_temp = np.divide(stats.zscore(self.Ra1),
#                             LA.norm(stats.zscore(self.Ra1), axis=0))
#         Ra2_temp = np.divide(stats.zscore(self.Ra2),
#                             LA.norm(stats.zscore(self.Ra2), axis=0))
#         Rb1_temp = np.divide(stats.zscore(self.Rb1),
#                             LA.norm(stats.zscore(self.Rb1), axis=0))
#         Rb2_temp = np.divide(stats.zscore(self.Rb2),
#                             LA.norm(stats.zscore(self.Rb2), axis=0))
#
#         if np.sum(np.sum(np.square(Ra1_temp - self.Ra1)) >
#                   (0.01*np.square(Ra1_temp))):
#             warnings.warn("Ra1 was not normalized properly - normalizing now")
#             self.Ra1 = Ra1_temp
#         if np.sum(np.sum(np.square(Ra2_temp - self.Ra2)) >
#                   (0.01*np.square(Ra2_temp))):
#             warnings.warn("Ra2 was not normalized properly - normalizing now")
#             self.Ra2 = Ra2_temp
#
#         if np.sum(np.sum(np.square(Rb1_temp - self.Rb1)) >
#                   (0.01*np.square(Rb1_temp))):
#             warnings.warn("Rb1 was not normalized properly - normalizing now")
#             self.Rb1 = Rb1_temp
#         if np.sum(np.sum(np.square(Rb2_temp - self.Rb2)) >
#                   (0.01*np.square(Rb2_temp))):
#             warnings.warn("Rb2 was not normalized properly - normalizing now")
#             self.Rb2 = Rb2_temp
#
#     def inspect_inputs(self):
#         """ Inspect the input data for multiple criterias, as number of
#         features, normalization and number of gcPCs possible to get vs
#         number of gcPCs requested by the user."""
#
#         # Test that inputs have the same number of features
#         na1,na2,nb1,nb2 = self.Ra1.shape[1],self.Ra2.shape[1],self.Rb1.shape[1],self.Rb2.shape[1]
#         ma1,ma2,mb1,mb2 = self.Ra1.shape[0],self.Ra2.shape[0],self.Rb1.shape[0],self.Rb2.shape[0]
#         if not(na1==na2==nb1==nb2):
#             raise ValueError("The data provided have different numbers of features")
#         if ma1!=mb1:
#             raise ValueError("The data condition 1 have different numbers of samples")
#         if ma2!=mb2:
#             raise ValueError("The data condition 2 have different numbers of samples")
#
#         # Normalization step
#         if self.normalize_flag:
#             self.normalize()
#
#         # discard dimensions if necessary
#         # whichever dataset has less datapoints dictate the amount of dimensions on the output
#         max_dim = int(np.min((self.Ra1.shape, self.Rb1.shape, self.Ra2.shape, self.Rb2.shape)))
#
#         # SVD on the combined dataset to discard dimensions with near-zero variance
#         Ra_cat = np.concatenate((self.Ra1,self.Ra2),axis=0)
#         Rb_cat = np.concatenate((self.Rb1,self.Rb2),axis=0)
#         RaRb = Ra_cat.T.dot(Rb_cat)  # this is the cross-covariance
#         u, Sab, v = LA.svd(RaRb, full_matrices=False)
#         tol = max(RaRb.shape) * np.finfo(Sab.max()).eps
#
#         if sum(Sab > tol) < max_dim:
#             warnings.warn('Input data is rank-deficient! Discarding dimensions; cannot shuffle.')
#             max_dim = sum(Sab > tol)  # the number of gcPCs we can return
#
#         # Set number of gcPCs to return
#         if sum(np.char.equal(self.method, ['v1', 'v2', 'v3', 'v4'])) & ~np.isinf(self.Ncalc):
#             warnings.warn('Ncalc is only relevant if using orthogonal communication subspace. Will calculate full set of communication subspace.')
#             print(str(max_dim) + ' dimensions will be returned.')
#         elif sum(np.char.equal(self.method, ['v2.1', 'v3.1', 'v4.1'])):
#             max_dim = int(np.min((self.Ncalc, max_dim)))  # either the requested by user or maximum rank there can be
#             print(str(max_dim) + ' dimensions will be returned.')
#
#         U = u.copy()
#         V = v.T.copy()
#         self.N_dim = max_dim
#         self.Uorig = U[:, :max_dim]
#         self.Vorig = V[:, :max_dim]
#
#     def fit(self, Ra1,Ra2,Rb1,Rb2):
#
#         # Assigning data to class
#         self.Ra1 = Ra1
#         self.Ra2 = Ra2
#         self.Rb1 = Rb1
#         self.Rb2 = Rb2
#
#         # inspecting whether the inputs are normalized and dimensionality to use
#         self.inspect_inputs()
#
#         U = self.Uorig.copy()
#         V = self.Vorig.copy()  # V shrinks every round, but Vorig is the first-round's J
#
#
#         # in orthogonal gcCCA, we iterate multiple times
#         if sum(np.char.equal(self.method, ['v2.1', 'v3.1', 'v4.1'])):
#             n_iter = self.N_dim
#         else:
#             n_iter = 1
#
#         # Covariance matrices
#         Ra1Rb1 = self.Ra1.T.dot(self.Ra1)
#         Ra2Rb2 = self.Ra2.T.dot(self.Rb2)
#
#         # solving contrastive communication subspace
#         if self.method == 'v1':  # similar to cPCA, but cross decomposition
#             alpha = self.alpha
#             URa1Rb1V = LA.multi_dot((U.T, Ra1Rb1, V))
#             URa2Rb2V = LA.multi_dot((U.T, Ra2Rb2, V))
#             sigma = URa1Rb1V - alpha*URa2Rb2V
#
#             # getting eigenvalues and eigenvectors
#             ud, sd, vd = np.linalg.svd(sigma, full_matrices=False)
#
#             Ra_loadings = U.dot(ud)
#             Rb_loadings = V.dot(vd.T)
#             s_total = sd
#             obj_info = 'R1 - alpha * R2'
#         else:
#
#             denom_well_conditioned = False
#             for idx in np.arange(n_iter):
#                 # define numerator and denominator according to the method requested
#                 URa1Rb1V = LA.multi_dot((U.T, Ra1Rb1, V))
#                 URa2Rb2V = LA.multi_dot((U.T, Ra2Rb2, V))
#
#                 if sum(np.char.equal(self.method, ['v2', 'v2.1'])):
#                     numerator = URa1Rb1V
#                     denominator = URa2Rb2V
#                     obj_info = 'Ra / Rb'
#                 elif sum(np.char.equal(self.method, ['v3', 'v3.1'])):
#                     numerator = URa1Rb1V - URa2Rb2V
#                     denominator = URa2Rb2V
#                     obj_info = '(Ra-Rb) / Rb'
#                 elif sum(np.char.equal(self.method, ['v4', 'v4.1'])):
#                     numerator = URa1Rb1V - URa2Rb2V
#                     denominator = URa1Rb1V + URa2Rb2V
#                     obj_info = '(Ra-Rb) / (Ra+Rb)'
#                 else:
#                     raise ValueError('Version input not recognized, please pick between v1-v4')
#
#                 if not denom_well_conditioned:
#                     if LA.cond(denominator) > self.cond_number:
#                         warnings.warn('Denominator is ill-conditioned, fixing it. ' +
#                                       'Be aware that gcPCA values will be' +
#                                       'slightly smaller')
#
#                         w = LA.eigvals(denominator)
#                         w = w[np.argsort(w)[::-1]]
#                         alpha = w[0]/self.cond_number - w[-1]
#                         denominator = denominator + np.eye(denominator.shape[0])*alpha
#                         denom_well_conditioned = True
#                     else:
#                         denom_well_conditioned = True
#
#                 # Solving gcPCA
#                 # can't use eigendecomposition if it's
#                 # can you do square root of a matrix with svd?
#                 # d, e = LA.eig(denominator)
#                 # M = e * np.sqrt(d) @ e.T  # getting square root matrix M
#                 ud, sd, vd = np.linalg.svd(denominator, full_matrices=False)
#                 B = ud*np.sqrt(sd)
#                 C = vd*np.sqrt(sd)
#
#                 sigma = LA.multi_dot((LA.inv(B).T, numerator, LA.inv(C)))
#                 # Getting eigenvectors
#                 u_sigma,s_sigma,v_sigma = LA.svd(sigma, full_matrices=False)
#
#                 Ra_load_temp = LA.multi_dot((U, LA.inv(B), u_sigma))
#                 Ra_load_temp = np.divide(Ra_load_temp, LA.norm(Ra_load_temp, axis=0))
#
#                 Rb_load_temp = LA.multi_dot((V, LA.inv(C), v_sigma))
#                 Rb_load_temp = np.divide(Rb_load_temp, LA.norm(Rb_load_temp, axis=0))
#
#                 Ra_loadings = Ra_load_temp
#                 Rb_loadings = Rb_load_temp
#
#                 # Copy results to X
#                 # if idx == 0:
#                 #     x = x_temp
#                 #     x_orth = np.expand_dims(x_temp[:, 0], axis=1)
#                 # else:
#                 #     x_add = np.expand_dims(x_temp[:, 0], axis=1)
#                 #     x_orth = np.hstack((x_orth, x_add))
#
#                 # shrinking J (find an orthonormal basis for the subspace of J orthogonal
#                 # to the X vectors we have already collected)
#                 #j, _, _ = LA.svd(self.Jorig - LA.multi_dot((x_orth, x_orth.T, self.Jorig)), full_matrices=False)
#                 #J = j[:, :n_iter-(idx+1)]
#
#             # getting orthogonal loadings if it was method requested
#             #if sum(np.char.equal(self.method, ['v2.1', 'v3.1', 'v4.1'])):
#             #    x = x_orth
#
#             # getting the eigenvalue of contrastive CS
#             R1_var = Ra_loadings.T@Ra1Rb1@Rb_loadings
#             R2_var = Ra_loadings.T@Ra2Rb2@Rb_loadings
#
#             if sum(np.char.equal(self.method, ['v2', 'v2.1'])):
#                 numerator_orig = R1_var
#                 denominator_orig = R2_var
#             elif sum(np.char.equal(self.method, ['v3', 'v3.1'])):
#                 numerator_orig = R1_var - R2_var
#                 denominator_orig = R2_var
#             elif sum(np.char.equal(self.method, ['v4', 'v4.1'])):
#                 numerator_orig = R1_var - R2_var
#                 denominator_orig = R1_var + R2_var
#             # Stop = LA.multi_dot((X.T, numerator_orig, X))
#             # Sbot = LA.multi_dot((X.T, denominator_orig, X))
#             s_total = np.divide(np.diagonal(numerator_orig), np.diagonal(denominator_orig))
#
#         self.Ra_loadings_ = Ra_loadings
#         self.Rb_loadings_ = Rb_loadings
#
#         temp = np.dot(self.Ra1, Ra_loadings)
#         self.Ra1_scores_ = np.divide(temp,LA.norm(temp,axis=0))
#         self.Ra1_values_ = LA.norm(temp,axis=0)
#
#         temp = np.dot(self.Ra2, Ra_loadings)
#         self.Ra2_scores_ = np.divide(temp, LA.norm(temp, axis=0))
#         self.Ra2_values_ = LA.norm(temp, axis=0)
#
#         temp = np.dot(self.Rb1, Rb_loadings)
#         self.Rb1_scores_ = np.divide(temp, LA.norm(temp, axis=0))
#         self.Rb1_values_ = LA.norm(temp, axis=0)
#
#         temp = np.dot(self.Rb2, Rb_loadings)
#         self.Rb2_scores_ = np.divide(temp, LA.norm(temp, axis=0))
#         self.Rb2_values_ = LA.norm(temp, axis=0)
#
#         self.objective_function_ = obj_info
#         self.objective_values_ = s_total
#
#
#         # Shuffling to define a null distribution
#         if self.Nshuffle > 0:
#             self.null_distribution()
#
#     def null_distribution(self):
#         import copy
#         """THIS IS CURRENTLY NOT CORRECT, FIX IT LATER"""
#         """The current null method is by shuffling the samples within a
#         feature of both B and A dataset"""
#
#         # variable for the null
#         null_gcpca_values = []
#         # copying the object to do null
#         copy_obj = copy.deepcopy(self)
#         copy_obj.Nshuffle = 0  # Removing the shuffle so it doesnt stuck
#         # loop of multiple different nshuffle
#         for ns in np.arange(self.Nshuffle):
#             na = self.Ra.shape[0]
#             nb = self.Rb.shape[0]
#             p = self.Rb.shape[1]
#             Ra = self.Ra.copy()
#             Rb = self.Rb.copy()
#
#             for b in np.arange(p):
#                 Ra[:, b] = self.Ra[np.random.permutation(np.arange(na)), b]
#                 Rb[:, b] = self.Rb[np.random.permutation(np.arange(nb)), b]
#             # running the fit model again to get the null objective
#             copy_obj.fit(Ra, Rb)
#             null_gcpca_values.append(copy_obj.gcPCA_values_)
#         self.null_gcPCA_values_ = np.vstack(null_gcpca_values)
#
#     def transform(self, Ra, Rb):
#         try:
#             x = self.loadings_
#             Ra_transf = np.dot(Ra, x)
#             Rb_transf = np.dot(Rb, x)
#             self.Ra_transformed_ = Ra_transf
#             self.Rb_transformed_ = Rb_transf
#         except:
#             print('Loadings not defined, you have to first fit the model')
#     def fit_transform(self, Ra, Rb):
#         self.fit(Ra, Rb)
#         self.transform(Ra, Rb)
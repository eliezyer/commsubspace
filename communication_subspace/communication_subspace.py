# file for common methods used in communication subspace analysis

import numpy as np
from sklearn.model_selection import KFold


import warnings
class CrossDecomposition:
    """
    A simplified cross-decomposition class supporting two methods:
    - 'covariance' (equivalent to PLS-SVD)
    - 'correlation' (equivalent to CCA)

    Attributes
    ----------
    x_weights_ : np.ndarray
        The weights (loadings) for X (shape: n_features_x x n_features_x).
    y_weights_ : np.ndarray
        The weights (loadings) for Y (shape: n_features_y x n_features_y).

    Notes
    -----
    - If scale=True, each column of X and Y is standardized (mean=0, std=1) before
      extracting the weights. These means and stds are stored, so any subsequent
      call to transform will apply the same scaling.
    - The number of dimensions returned are determined by the rank of either X and Y data, it will be determined by the script itself

    Example Usage
    -------------
    >>> X = np.random.randn(100, 5)   # 5 features
    >>> Y = np.random.randn(100, 4)   # 4 features

    >>> model = CrossDecomposition(method='covariance', scale=True)
    >>> model.fit(X, Y)
    >>> X_scores, Y_scores = model.transform(X, Y)
    >>> print(X_scores.shape, Y_scores.shape)  # (100, 4), (100, 4)
    """

    def __init__(self, method='covariance', scale=True, n_components=np.inf):
        self.method = method
        self.scale = scale
        self.n_components = n_components
        self.is_fitted_ = False

    def _check_fitted(self):
        #  method to check if the model has been fitted.
        if not self.is_fitted_:
            raise RuntimeError("The model must be fitted before calling transform().")

    def _standardize(self, X):
        """
        Compute means and standard deviations (per column) for X, store them internally,
        and return standardized X.
        """
        mean_X_ = np.mean(X, axis=0)
        std_X_ = np.std(X, axis=0, ddof=1)  # sample std dev
        # Protect against division by zero (in case any std=0)
        std_X_ = np.where(std_X_ == 0, 1.0, std_X_)
        return (X - mean_X_) / std_X_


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

        # convert inputs to arrays
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)

        # z-score the data
        if self.scale:
            Xs = self._standardize(X)
            Ys = self._standardize(Y)
        else:
            Xs = X
            Ys = Y
        
        n_samples = Xs.shape[0]
        max_dimension = np.min([np.linalg.matrix_rank(Xs), np.linalg.matrix_rank(Ys)])
        if max_dimension< self.n_components:
            warnings.warn("The number of components is higher than the rank of the data, reducing the components to: {}".format(max_dimension))
            self.n_components = max_dimension


        # Sample cross-covariance
        Sigma_XY = (Xs.T @ Ys) / (n_samples - 1)

        # fit with the chosen method
        if self.method.lower() == 'correlation':
            # whitening the cross covariance matrix

            # sample covariance
            Sigma_XX = (Xs.T @ Xs) / (n_samples - 1)
            Sigma_YY = (Ys.T @ Ys) / (n_samples - 1)
        
            # eigen-decomposition of Sigma_XX and Sigma_YY
            eigvals_x, eigvecs_x = np.linalg.eigh(Sigma_XX)
            eigvals_y, eigvecs_y = np.linalg.eigh(Sigma_YY)

            # ensure they are positive and non-zero to avoid numerical issues
            # TODO: add a tol parameter.
            eigvals_x = np.where(eigvals_x < 1e-12, 1e-12, eigvals_x)
            eigvals_y = np.where(eigvals_y < 1e-12, 1e-12, eigvals_y)

            # inverse sqrt matrix
            inv_sqrt_x = eigvecs_x @ np.diag(1.0 / np.sqrt(eigvals_x)) @ eigvecs_x.T
            inv_sqrt_y = eigvecs_y @ np.diag(1.0 / np.sqrt(eigvals_y)) @ eigvecs_y.T

            # whitten matrix
            Sigma_XY_whiten = inv_sqrt_x @ Sigma_XY @ inv_sqrt_y
            U, s, Vt = np.linalg.svd(Sigma_XY_whiten, full_matrices=False)

            # bringing the weights back to original space
            x_weights = inv_sqrt_x @ U[:, :max_dimension]
            y_weights = inv_sqrt_y @ Vt.T[:, :max_dimension]

        elif self.method.lower() == 'covariance':
            Sxy = Xs.T @ Ys  # cross-covariance (already scaled if scale=True)
            U, S, Vt = np.linalg.svd(Sxy, full_matrices=False)

            x_weights = U[:, :max_dimension]  # left singular vectors (loadings for X)
            y_weights = Vt.T[:, :max_dimension]  # right singular vectors (loadings for Y)
        else:
            raise ValueError("Unsupported method '{}'. Use 'correlation' or 'covariance'.".format(self.method))
        
        # saving weights to the object
        self.x_weights_ = x_weights[:, :self.n_components]
        self.y_weights_ = y_weights[:, :self.n_components]

        self.is_fitted_ = True
        return self

    def transform(self, X, Y=None, scale=True):
        """
        Project data X (and optionally Y) onto the latent components.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features_x)
        Y : ndarray of shape (n_samples, n_features_y), optional
        scale: bool, default=True, standardize the data before transformation

        Returns
        -------
        X_scores : ndarray of shape (n_samples, n_components)
            The scores for X in the new latent space.
        Y_scores : ndarray of shape (n_samples, n_components), optional
            The scores for Y in the new latent space (returned only if Y is provided).
        """

        # check if the method has been fitted
        self._check_fitted()

        # scale the inputs
        if scale:
            X = self._standardize(X)
            if Y is not None:
                Y = self._standardize(Y)
        
        # projecting X to X dimensions
        X_scores = X @ self.x_weights_
        # if Y is provided, project it to Y dimensions
        if Y is not None:
            Y_scores = Y @ self.y_weights_
            return X_scores, Y_scores
        else:
            return X_scores

    def score(self,X,Y):
        """ function to calculate the prediction performance of the model, using r^2 in covariance and r in correlation"""
        X_scores, Y_scores = self.transform(X,Y)
        # calculating the criterion for correlation or covariance
        if self.method.lower() == 'correlation':
            X_scores_norm = X_scores / np.linalg.norm(X_scores,axis=0)
            Y_scores_norm = Y_scores / np.linalg.norm(Y_scores,axis=0)

            if self.n_components>1:
                cross_correlation = X_scores_norm.T@Y_scores_norm
                criterion = np.diag(cross_correlation)
            elif self.n_components==1:
                cross_correlation = X_scores_norm.T@Y_scores_norm
                criterion = cross_correlation
        elif self.method.lower() == 'covariance':
            # using rho as a criterion
            # TODO : get the rho as a correlation, then multiply by the variance that dimension explains
            X_scores_norm = X_scores / np.linalg.norm(X_scores,axis=0)
            Y_scores_norm = Y_scores / np.linalg.norm(Y_scores,axis=0)

            cross_covariance = X_scores_norm.T@Y_scores_norm
            if self.n_components>1:
                criterion = np.diag(cross_covariance)
            elif self.n_components==1:
                criterion = cross_covariance

        return criterion

class ReducedRankRegress:
    """
    Reduced Rank Regression
        - X is an n-by-d matrix of features.
        - Y is an n-by-p matrix of targets.
        - rank is a rank constraint.
        - ridge_init: boolean parameter for intiate the weights with ridge regression
    """
    
    def data_for_test(nsamples=10000,nfeatures=100,ntargets=40,rank=5,noise_sigma=1):
        """creating data for testing the class functionality"""
        X = np.random.randn(nsamples,nfeatures)
        B = np.dot(np.random.randn(nfeatures,rank), np.random.randn(rank,ntargets))
        Y = np.dot(X,B) + (np.random.randn(nsamples,ntargets) * noise_sigma)
        return X, Y
    
    def __init__(self,rank,ridge_init=True,scale=True):
        self.rank = rank
        self.ridge_init = ridge_init
        self.scale = scale
        
    def fit(self, X, Y):
        from sklearn.linear_model import LinearRegression,Ridge,RidgeCV
        from scipy.stats import zscore
        rank = self.rank
        ridge_init = self.ridge_init
        scale = self.scale
        
        # preparaing the data
        if np.size(np.shape(X)) == 1:
            X = np.reshape(X, (-1, 1))
        if np.size(np.shape(Y)) == 1:
            Y = np.reshape(Y, (-1, 1))
            
        if scale:
            X = zscore(X)
            Y = zscore(Y)
            
        #get the weights through ridge or reg linear regression
        if ridge_init:
            #initiating lambda and picking best model
            alphas = self.get_ridge_lambda(X)
            
            #temporary ridge model to get best alpha
            temp_ridge_mdl = RidgeCV(alphas=alphas,cv=KFold(),fit_intercept=False).fit(X,Y)
            alpha = temp_ridge_mdl.alpha_
            
            #final ridge model
            ridge_mdl = Ridge(alpha=alpha,fit_intercept=False).fit(X,Y)
            Bfull = ridge_mdl.coef_
            Yhat = ridge_mdl.predict(X)
        else:
            ols_mdl = LinearRegression(fit_intercept=False).fit(X,Y)
            Bfull = ols_mdl.coef_
            Yhat = ols_mdl.predict(X)
        
        #predict Y from the full rank beta matrix
        # _,_,V = np.linalg.svd(Yhat,full_matrices=False)
        # using eigen decomposition instead of svd for speed
        C = np.dot(Yhat.T,Yhat)/(Yhat.shape[0]-1)
        d,V = np.linalg.eigh(C)
        #sorting the eigenvalues and eigenvectors
        idx = np.argsort(d)[::-1]
        d = d[idx]
        V = V[:,idx].T # for later matching and swapping with SVD if needed

        # checking if rank is bigger than V
        if rank > V.shape[0]:
            warnings.warn("The number of components is higher than the rank of the data, reducing the components to: {}".format(V.shape[0]))
            rank = V.shape[0]
            self.rank = rank
            
        
        #reduce the betas matrix to the desired rank
        #LATER ON add a error message if it tries to go to a higher rank than the beta matrix itself
        self.B = np.linalg.multi_dot((Bfull.T,V[:rank,:].T,V[:rank,:]))
        #self.B = np.dot(np.dot(V[:rank,:].T,V[:rank,:]),Bfull)
        self.B_ = np.dot(Bfull.T,
                        (V[:rank,:].T)) 
        
    def __str__(self):
        return 'Reduced Rank Regressor (rank = {})'.format(self.rank)
    
    def predict(self, X):
        
        """Predict Y from X."""
        if np.size(np.shape(X)) == 1:
            X = np.reshape(X, (-1, 1))
        if self.scale:
            from scipy.stats import zscore
            X = zscore(X)
        return np.dot(X, self.B)
        #return np.dot(self.B,np.linalg.pinv(X))
    
    def score(self,X,Y):
        
        Yhat = np.dot(X,self.B)
        rss = np.sum(np.square(Yhat-Y))
        tss = np.sum(np.square(Y - np.mean(Y,axis=0)))
        score = 1 - ( rss/tss )
        
        return score
    
    def get_ridge_lambda(self,X, dMaxShrink = np.arange(0.5,1,0.01), scale = True):
    
        from scipy.stats import zscore
        
        m = np.mean(X,axis=0)
        s = np.std(X,axis=0)
        
        #exclude neurons that are zeroed variance
        idxs = s!=0 
        if np.sum(idxs)>0:
            X = X[:,idxs]
            m = m[idxs]
        
        n,_ = X.shape
        
        if scale:
            Z = zscore(X)
        else:
            Z = X - m
        
        #determining lambda
        d,_ = np.linalg.eigh(np.dot(Z.T,Z))
        dMax = max(d)
        Lambda = np.divide(dMax*(1-dMaxShrink),dMaxShrink)
        
        return Lambda
    
    def get_best_rank(self,X,Y,ranks_vec):
        """ Using cross-validated method, finds the best best rank to use for 
        Reduced Rank Regression"""
        from sklearn.linear_model import LinearRegression,Ridge,RidgeCV
        from sklearn.model_selection import KFold
        from scipy.stats import zscore
        
        kcv = KFold()
        ridge_init = self.ridge_init
        scale = self.scale
        
        # preparaing the data
        if np.size(np.shape(X)) == 1:
            X = np.reshape(X, (-1, 1))
        if np.size(np.shape(Y)) == 1:
            Y = np.reshape(Y, (-1, 1))
        
        scores = []
        for train_ind,test_ind in kcv.split(X):
            
            if scale:
                Xtrain,Xtest = zscore(X[train_ind,:]),zscore(X[test_ind,:])
                Ytrain,Ytest = zscore(Y[train_ind,:]),zscore(Y[test_ind,:])
            else:
                Xtrain,Xtest = X[train_ind,:],X[test_ind,:]
                Ytrain,Ytest = Y[train_ind,:],Y[test_ind,:]
            
            #removing nan cells 
            Xtrain[np.isnan(Xtrain)] = 0
            Xtest[np.isnan(Xtest)]   = 0
            Ytrain[np.isnan(Ytrain)] = 0
            Ytest[np.isnan(Ytest)]   = 0
            
            #get the weights through ridge or reg linear regression
            if ridge_init:
                #initiating lambda and picking best model
                alphas = self.get_ridge_lambda(Xtrain)
                
                #temporary ridge model to get best alpha
                temp_ridge_mdl = RidgeCV(alphas=alphas,cv=KFold(),fit_intercept=False).fit(Xtrain,Ytrain)
                alpha = temp_ridge_mdl.alpha_
                
                #final ridge model
                ridge_mdl = Ridge(alpha=alpha,fit_intercept=False).fit(Xtrain,Ytrain)
                Bfull = ridge_mdl.coef_
                Yhat = ridge_mdl.predict(Xtrain)
            else:
                ols_mdl = LinearRegression(fit_intercept=False).fit(Xtrain,Ytrain)
                Bfull = ols_mdl.coef_
                Yhat = ols_mdl.predict(Xtrain)
            
            #get the PCs from predicted Y so we can reduce rank of the B
            _,_,V = np.linalg.svd(Yhat,full_matrices=False)
            
            #
            B = []
            for rank in ranks_vec:
                B.append(np.linalg.multi_dot((Bfull.T,V[:rank,:].T,V[:rank,:])))
                
            Yhat = np.dot(Xtest,B)
            #temp1,temp2,temp3 = Yhat.shape
            #Yhat = np.reshape(Yhat,(temp1,temp3,temp2));
            
            #preparing Ytest to make the rsquared computation faster
            n_ranks = len(ranks_vec)
            Ytest2 = np.tile(Ytest,(1,n_ranks))
            Ytest2 = np.reshape(Ytest2,(Ytest.shape[0],n_ranks,Ytest.shape[1]))
            
            #calculating rsquared
            rss = np.sum(np.square(Yhat-Ytest2),axis=(0,2))
            mean_aux = np.mean(Ytest2,axis=(0,2)).reshape((-1,1))
            tss = np.sum(np.square(Ytest2 - mean_aux),axis=(0,2))
            res = np.divide(rss,tss)
            
            scores.append(1-res)
        
        #picking best model an return arguments/ranks etc
        rsquare = np.vstack(scores)
        mu = rsquare.mean(axis=0)
        err = rsquare.std(axis=0)/np.sqrt(rsquare.shape[1])
        
        best_model_idx = np.argwhere(mu>=(mu.max()-err))[0];
        best_rank = ranks_vec[best_model_idx[0]]
        best_score = mu[best_model_idx[0]]
        
        self.best_rank_ = best_rank
        self.best_rank_score_ = best_score
        self.best_rank_scores_= rsquare
        
        return best_rank,best_score,rsquare
# -*- coding: utf-8 -*-
"""
Created on Thu Feb 22 20:00:53 2024

@author: fermi

Making synthetic data for communication subspace change
"""

import numpy as np
from scipy.linalg import orth
import matplotlib.pyplot as plt
from scipy.stats import zscore
N_samples = 1000
N_features = 100
N_shared_factors = 5  # 3 shared factors have high variance in both condition,
 # 2 have low variance in both conditions and most changing in variance

all_factors = orth(np.random.randn(N_samples,(2*N_features)-N_shared_factors))

# cs across two conditions where one dimension changes variance
shared_time_factors = all_factors[:,:N_shared_factors]

# A condition factors concatenated with shared
# temp = orth(np.random.randn(N_samples,N_features-N_shared_factors))
a_factors = np.concatenate((shared_time_factors[:, :3],
                            all_factors[:, 5:42],
                            shared_time_factors[:, 3:5],
                            all_factors[:, 42:N_features]), axis=1)

# B condition factors concatenated with shared
# temp = orth(np.random.randn(N_samples,N_features-N_shared_factors))
# b_factors = np.concatenate((shared_time_factors[:,:3],
#                             all_factors[:,N_features:(2*N_features)-N_shared_factors],
#                             shared_time_factors[:,3:5]),axis=1)
b_factors = np.concatenate((shared_time_factors[:, :3],
                            all_factors[:, N_features:N_features+40],
                            shared_time_factors[:, 3:5],
                            all_factors[:, N_features+40:(2*N_features)-N_shared_factors]), axis=1)

Wa = orth(np.random.randn(N_features,N_features))
Wb = orth(np.random.randn(N_features,N_features))

temp = (np.linspace(0,stop=10,num=N_features)[::-1]+10**-4)
Sa1,Sa2,Sb1,Sb2 = temp.copy(),temp.copy(),temp.copy(),temp.copy()
# instead of changing the variance, change the amount of correlation
# Sa2[40],Sb2[40] = 1.5*Sa2[40],1.5*Sb2[40]
individual_factor_noise_a1 = np.concatenate((np.random.randn(a_factors.shape[0],39)*0.2,
    np.random.randn(a_factors.shape[0],2),
np.random.randn(a_factors.shape[0],59)*0.2),axis=1)
individual_factor_noise_b1 = np.concatenate((np.random.randn(a_factors.shape[0],39)*0.2,
    np.random.randn(a_factors.shape[0],2),
np.random.randn(a_factors.shape[0],59)*0.2),axis=1)
data_a1 = (a_factors+individual_factor_noise_a1)*Sa1@Wa.T
data_a2 = a_factors*Sa2@Wa.T
data_b1 = (b_factors+individual_factor_noise_b1)*Sb1@Wb.T
data_b2 = b_factors*Sb2@Wb.T

# plot for covariance factors
plt.figure()
plt.subplot(121)
plt.imshow(((a_factors+individual_factor_noise_a1)*Sa1).T.dot((b_factors+individual_factor_noise_b1)*Sb1))
plt.subplot(122)
plt.imshow((a_factors*Sa2).T.dot(b_factors*Sb2))
# test communication subspace with canonical correlation analysis
from sklearn.cross_decomposition import PLSSVD
cca_mdl = PLSSVD(n_components=N_features)

cca_mdl.fit((data_a2),(data_b2))
corr_mtx = np.corrcoef(cca_mdl.x_scores_.T, a_factors.T)
# corr_mtx = np.corrcoef((data_a2@cca_mdl.x_loadings_).T,a_factors.T)
plt.imshow(corr_mtx[N_features:,:N_features])
plt.figure()
for a in  range(N_shared_factors+2):
    plt.subplot(1,7,a+1)
    plt.plot(corr_mtx[N_features:,:N_shared_factors+2][:,a],label='shared factor %d'%(a+1))
    plt.title('shared factor %d'%(a+1))
    plt.xlabel('a factors')
    plt.ylabel('cca correlation')
    plt.legend()


# testing for contrastive cs
from contrastive_communication_subspace import gcCS

gc_cs_mdl = gcCS(method='v1', normalize_flag=False)
gc_cs_mdl.fit(Ra1=data_a1, Ra2=data_a2, Rb1=data_b1, Rb2=data_b2)  # CHANGE THIS TO INPUT A LIST WITH INPUTS!!!!!

corr_mtx = np.corrcoef(gc_cs_mdl.Ra2_scores_.T, a_factors.T)
# corr_mtx = np.corrcoef((data_a2@cca_mdl.x_loadings_).T,a_factors.T)
plt.figure()
plt.imshow(corr_mtx)  # < APENAS PARA CHECAR A MATRIX INTEIRA, PARECE Q 2 FATORES N SAO SELECIONADOS EM GERAL(CCA TBM)
plt.figure()
plt.imshow(corr_mtx[gc_cs_mdl.Ra2_scores_.shape[1]:, :gc_cs_mdl.Ra2_scores_.shape[1]])
plt.figure()
N_gcpcs = gc_cs_mdl.Ra2_scores_.shape[1]
for a in  range(N_shared_factors+2):
    plt.subplot(1, 7, a+1)
    plt.plot(corr_mtx[N_gcpcs:, :N_shared_factors+2][:, a], label='shared factor %d'%(a+1))
    plt.title('shared factor %d'%(a+1))
    plt.xlabel('a factors')
    plt.ylabel('cca correlation')
    plt.legend()

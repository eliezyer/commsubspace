region1_condA = np.random.randn(100000,100)
region2_condA = np.random.randn(100000,50)
region1_condB = np.random.randn(130000,100)
region2_condB = np.random.randn(130000,50)


cross_cov_A = (region1_condA.T @ region2_condA) / (region1_condA.shape[0]-1)
cross_cov_B = (region1_condB.T @ region2_condB) / (region1_condB.shape[0]-1)


temp_N1 = cross_cov_A - cross_cov_B
temp_N0 = cross_cov_A + cross_cov_B

squared_N0 = temp_N0 @ temp_N0.T
squared_N0T = temp_N0.T @ temp_N0
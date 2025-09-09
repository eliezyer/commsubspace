# -*- coding: utf-8 -*-
"""
Structured latent trajectories for illustrating contrastive communication subspace (gcCS)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import svd, orth
from contrastive_communication_subspace import gcCS  # your method

# --- Parameters ---
n_samples = 1000
n_features = 50
n_shared_dims = 3     # shared communication dimensions
n_changed_dims = 2    # changing communication dims
noise_level = 0.2

np.random.seed(42)
t = np.linspace(0, 10*np.pi, n_samples)  # time axis for latent trajectories

# --- Step 1: Create orthogonal bases for X and Y ---
basis_X = orth(np.random.randn(n_features, n_features))
basis_Y = orth(np.random.randn(n_features, n_features))

# --- Step 2: Define structured latent trajectories ---
# Shared latent trajectories (sine/cosine patterns)
shared_latents = np.column_stack([
    np.sin(0.5 * t),          # shared factor 1
    np.cos(0.7 * t),          # shared factor 2
    np.sin(1.1 * t + 0.5)     # shared factor 3
])

# Changing latent trajectories (modulated between A and B)
changing_latents_A = np.column_stack([
    0.2 * np.sin(1.5 * t),    # weak in A
    0.2 * np.cos(2.0 * t)     # weak in A
])

changing_latents_B = np.column_stack([
    1.5 * np.sin(1.5 * t),    # strong in B
    1.5 * np.cos(2.0 * t)     # strong in B
])

# Add noise latent dims (orthogonal, random trajectories)
n_noise_dims = n_features - (n_shared_dims + n_changed_dims)
noise_latents_A = np.random.randn(n_samples, n_noise_dims)
noise_latents_B = np.random.randn(n_samples, n_noise_dims)

# Assemble latent matrices
latents_A = np.hstack([shared_latents, changing_latents_A, noise_latents_A])
latents_B = np.hstack([shared_latents, changing_latents_B, noise_latents_B])

# --- Step 3: Map latents to X and Y ---
# X and Y are related by a simple linear mapping + noise
Y_latents_A = latents_A @ np.diag([1]*n_shared_dims + [1]*n_changed_dims + [0]*n_noise_dims)
Y_latents_B = latents_B @ np.diag([1]*n_shared_dims + [1]*n_changed_dims + [0]*n_noise_dims)

# Add some noise
Y_latents_A += np.random.randn(*Y_latents_A.shape) * noise_level
Y_latents_B += np.random.randn(*Y_latents_B.shape) * noise_level

# Project into feature space
X_a = latents_A @ basis_X.T
Y_a = Y_latents_A @ basis_Y.T
X_b = latents_B @ basis_X.T
Y_b = Y_latents_B @ basis_Y.T

# --- Step 4: Compute cross-covariance matrices ---
C_a = X_a.T @ Y_a / n_samples
C_b = X_b.T @ Y_b / n_samples
delta_C = C_b - C_a

# --- Step 5: SVD of ΔC ---
U, S, Vt = svd(delta_C)

# --- Step 6: Run gcCS ---
gc_cs_mdl = gcCS(method='v1', normalize_flag=False)
gc_cs_mdl.fit(Ra1=X_a, Ra2=X_b, Rb1=Y_a, Rb2=Y_b)

# --- Step 7: Visualization ---
plt.figure(figsize=(18, 5))

# Plot latent trajectories
plt.subplot(1, 3, 1)
plt.title("Shared Latents (All Conditions)")
for i in range(n_shared_dims):
    plt.plot(shared_latents[:, i], label=f'Shared Dim {i+1}')
plt.legend()
plt.xlabel("Time")
plt.ylabel("Amplitude")

plt.subplot(1, 3, 2)
plt.title("Changing Latents Condition A (weak)")
for i in range(n_changed_dims):
    plt.plot(changing_latents_A[:, i], label=f'Changing Dim {i+1} (A)')
plt.legend()
plt.xlabel("Time")

plt.subplot(1, 3, 3)
plt.title("Changing Latents Condition B (strong)")
for i in range(n_changed_dims):
    plt.plot(changing_latents_B[:, i], label=f'Changing Dim {i+1} (B)')
plt.legend()
plt.xlabel("Time")
plt.tight_layout()
plt.show()

#%%
# Plot ΔC and singular values
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.title("Difference (C_b - C_a)")
plt.imshow(delta_C, aspect='auto', cmap='bwr')
plt.colorbar()

plt.subplot(1, 2, 2)
plt.title("Singular Values of ΔC")
plt.plot(S, 'o-')
plt.axvline(n_changed_dims - 0.5, color='r', linestyle='--', label='True rank')
plt.xlabel("Component")
plt.ylabel("Singular Value")
plt.legend()
plt.tight_layout()
plt.show()

# Compare gcCS scores with true changing latents
corr_mtx = np.corrcoef(gc_cs_mdl.Ra2_scores_.T, changing_latents_B.T)
plt.figure(figsize=(8, 6))
plt.title("gcCS Scores Correlation with True Changing Latents")
plt.imshow(corr_mtx[gc_cs_mdl.Ra2_scores_.shape[1]:, :gc_cs_mdl.Ra2_scores_.shape[1]],
           aspect='auto', cmap='viridis')
plt.colorbar(label='Correlation')
plt.xlabel("gcCS Components")
plt.ylabel("True Changing Latents")
plt.show()

# %%
import matplotlib.cm as cm

# Color by time
colors = cm.viridis(np.linspace(0, 1, n_samples))

plt.figure(figsize=(8, 8))
plt.title("Changing Latents in 2D Space (Time-colored)")

plt.scatter(changing_latents_A[:, 0], changing_latents_A[:, 1], 
            c=colors, cmap='Blues', label='Condition A', alpha=0.5, s=5)
plt.scatter(changing_latents_B[:, 0], changing_latents_B[:, 1], 
            c=colors, cmap='Reds', label='Condition B', alpha=0.7, s=5)

plt.xlabel("Changing Dim 1 (latent space)")
plt.ylabel("Changing Dim 2 (latent space)")
plt.legend()
plt.grid(True)
plt.colorbar(label='Time')
plt.show()


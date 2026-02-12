import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.datasets import load_breast_cancer

# ✅ Step 3 — Load Dataset
print("--- Step 3: Loading Dataset ---")
data = load_breast_cancer()
X = data.data
y = data.target

print("Original Shape:", X.shape)
# Dataset has: 569 samples × 30 features

# ✅ Step 4 — Standardize the Data (Very Important)
print("\n--- Step 4: Standardizing Data ---")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ✅ Step 5 — Apply PCA
print("\n--- Step 5: Applying PCA ---")
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print("Reduced Shape:", X_pca.shape)

# ✅ Step 6 — Check How Much Information We Kept
print("\n--- Step 6: Information Retention ---")
print("Explained Variance Ratio:", pca.explained_variance_ratio_)
print("Total Variance Retained:", sum(pca.explained_variance_ratio_))

# ✅ Step 7 — Visualize the PCA Result
print("\n--- Step 7: Visualizing Results ---")
plt.figure(figsize=(10, 7))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='viridis', edgecolor='k', s=60)
plt.colorbar(scatter, label='Target Class (Malignant/Benign)')
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA: Dimensionality Reduction (30 Features to 2)")
plt.grid(True, linestyle='--', alpha=0.6)

# Save the plot
plt.savefig('output_plot.png')
print("Plot saved as 'output_plot.png'")

# Show interpretation for console users
print("\n--- Step 8: Interpretation ---")
print("Data reduced from 30 features to 2 principal components.")
print("The scatter plot shows how these two components separate the two classes.")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.datasets import load_breast_cancer

# Step 3 - Load Dataset
data = load_breast_cancer()
X = data.data
y = data.target

print("Original Shape:", X.shape)

# Step 4 - Standardize the Data (Very Important)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 5 - Apply PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print("Reduced Shape:", X_pca.shape)

# Step 6 - Check How Much Information We Kept
print("Explained Variance Ratio:", pca.explained_variance_ratio_)
print("Total Variance Retained:", sum(pca.explained_variance_ratio_))

# Step 7 - Visualize the PCA Result
plt.figure(figsize=(8,6))
scatter = plt.scatter(X_pca[:,0], X_pca[:,1], c=y, cmap='viridis', alpha=0.7)
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA Dimensionality Reduction (Breast Cancer Dataset)")
plt.colorbar(scatter, label='Target (0=Malignant, 1=Benign)')
plt.grid(True, linestyle='--', alpha=0.6)

# Save the plot
plt.savefig('output_plot.png')
print("Successfully saved the plot as 'output_plot.png'")
plt.show()

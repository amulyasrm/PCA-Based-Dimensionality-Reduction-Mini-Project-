# PCA-Based Dimensionality Reduction

This project demonstrates the application of Principal Component Analysis (PCA) to reduce the dimensionality of a high-dimensional dataset while retaining the maximum possible variance.

## 🚀 Goal
The primary objective is to reduce a dataset with 30 features into just 2 principal components, making it easier to visualize and interpret while minimizing information loss.

## 📂 Project Structure
- `pca_project.py`: The main Python script that performs data preprocessing, PCA, and visualization.
- `output_plot.png`: The visual representation of the data after dimensionality reduction.
- `README.md`: Project documentation.

## 🛠️ Step-by-Step Implementation
1. **Standardize Data**: Ensured all features have a mean of 0 and variance of 1, as PCA is sensitive to the scale of the data.
2. **Apply PCA**: Used `scikit-learn` to project the 30-dimensional data onto 2 principal components.
3. **Analyze Variance**: Calculated the explained variance ratio to understand how much information was preserved.
4. **Visualize Result**: Created a scatter plot to show the separation between classes in the reduced 2D space.

## 📊 Results
- **Original Features**: 30
- **Reduced Features**: 2
- **Total Variance Retained**: ~63.2%

## 🎓 Interview Quick Prep
- **Why PCA?** To reduce dimensionality, remove redundancy, and visualize high-dimensional data.
- **Why Standardization?** PCA is variance-indexed; without scaling, features with larger magnitudes would dominate the results.
- **What are Principal Components?** Orthogonal axes that capture the directions of maximum variance in the data.

## 📝 Resume Highlight
*Applied PCA to reduce high-dimensional data, retaining maximum variance (~63%) using eigen decomposition principles for the Breast Cancer Wisconsin dataset.*

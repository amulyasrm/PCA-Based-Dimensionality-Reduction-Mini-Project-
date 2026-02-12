# PCA-Based Dimensionality Reduction

## 🚀 Overview
This project demonstrates **Principal Component Analysis (PCA)**, a powerful linear algebra technique used to reduce the dimensionality of high-featured datasets. We reduce the **Breast Cancer Dataset** from **30 features to just 2 principal components** while retaining approximately **63% of the original variance**.

## 📊 Key Concepts
- **Dimensionality Reduction**: Simplifying complex datasets while keeping the most important information.
- **Maximized Variance**: PCA finds the directions (Principal Components) along which the data varies the most.
- **Standardization**: Essential for PCA to ensure all features contribute equally based on their variance, not their scale.

## 🛠️ Implementation Steps
1. **Load Data**: Used the Scikit-learn Breast Cancer dataset (569 samples, 30 features).
2. **Standardization**: Applied `StandardScaler` to normalize the data.
3. **PCA Application**: Reduced the feature space to $k=2$ components.
4. **Variance Analysis**: Calculated the Explained Variance Ratio to quantify information retention.
5. **Visualization**: Created a scatter plot of the two principal components.

## 📈 Results
- **Original Dimensions**: 30
- **Reduced Dimensions**: 2
- **Variance Retained**: ~63.2%
- **Observation**: Even with only 2 components, the data points show clear separation between the two classes (Malignant/Benign).

## 📁 Project Structure
```
PCA-Based-Dimensionality-Reduction/
├── pca_project.py    # Main implementation script
├── output_plot.png   # Visualization of the 2D projection
└── README.md         # Project documentation
```

## 💡 Interview Talk Tracks
- **Why PCA?** To handle the "Curse of Dimensionality" and remove noise/redundancy.
- **Why scale data?** PCA is sensitive to variances of the initial variables; if one feature has a large scale, it will dominate the components.
- **What are components?** They are linear combinations of the original features that are orthogonal to each other.

## 🛠️ How to Run
```bash
pip install pandas numpy matplotlib scikit-learn
python pca_project.py
```

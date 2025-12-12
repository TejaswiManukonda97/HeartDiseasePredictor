import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# ==========================
# 1. Load & Preprocess Data
# ==========================
print("Loading data...")
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
column_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
                'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'num']
df = pd.read_csv(url, names=column_names, na_values="?")

# Imputation
df['ca'] = df['ca'].fillna(df['ca'].mode()[0])
df['thal'] = df['thal'].fillna(df['thal'].mode()[0])

# Drop target column (Clustering is unsupervised)
df_clean = df.drop(columns=['num'])

# Encoding
df_encoded = pd.get_dummies(df_clean, columns=['cp', 'restecg', 'slope', 'thal'], drop_first=True)
X = df_encoded

# ==========================
# 2. Clustering & PCA
# ==========================
print("Running K-Means and PCA...")
# Scale data (Crucial for K-Means)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Run K-Means (K=2)
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

# Run PCA to reduce to 2D for visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Create a DataFrame just for plotting
plot_df = pd.DataFrame(data=X_pca, columns=['PC1', 'PC2'])
plot_df['Cluster'] = clusters

# ==========================
# 3. Generate Plot
# ==========================
print("Generating plot...")
plt.figure(figsize=(10, 8))

# Plot points colored by Cluster ONLY (No True Labels)
sns.scatterplot(
    x='PC1', 
    y='PC2', 
    hue='Cluster', # Color points based on the cluster K-Means found
    data=plot_df, 
    palette='viridis', 
    s=100, 
    alpha=0.8,
    edgecolor='w'
)

# Get centroids and plot them
centroids_pca = pca.transform(kmeans.cluster_centers_)
plt.scatter(centroids_pca[:, 0], centroids_pca[:, 1], s=300, c='red', marker='X', label='Centroids')

plt.title('K-Means Clustering (2D PCA Projection)', fontsize=14)
plt.xlabel(f'Principal Component 1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)', fontsize=12)
plt.ylabel(f'Principal Component 2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)', fontsize=12)
plt.legend(title='K-Means Cluster', loc='upper right')
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()

plt.savefig("plots/cluster_plot.png", dpi=300)
print("✅ Clustering plot saved as 'cluster_plot.png'")
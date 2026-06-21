import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA

# 1. Load and Prepare Data
print("Loading data...")
df = pd.read_csv("Personalized_Diet_Recommendations.csv")
# Drop ID and Target
X = df.drop(columns=['Patient_ID', 'Recommended_Meal_Plan'], errors='ignore')

# Simple preprocessing: Encode text to numbers, fill missing with 0
for col in X.columns:
    if X[col].dtype == 'object':
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))
    X[col] = X[col].fillna(0)

# Scale data (important for clustering)
X_scaled = StandardScaler().fit_transform(X)

# 2. Calculate Inertia (Elbow Method)
print("\nCalculating Inertia (Elbow Method):")
inertias = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)
    print(f"K={k}: {kmeans.inertia_:.2f}")

# 3. Apply K-Means (using K=4)
print("\nApplying K-Means with K=4...")
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

# Generate Labels based on BMI (using original df)
labels_map = {}
for i in range(4):
    # Calculate mean BMI for this cluster
    mean_bmi = df.iloc[clusters == i]['BMI'].mean()
    
    if mean_bmi < 23:
        desc = "Lean"
    elif mean_bmi < 26:
        desc = "Healthy Weight"
    elif mean_bmi < 30:
        desc = "Overweight"
    else:
        desc = "Obese"
    labels_map[i] = f"{desc} (BMI ~{mean_bmi:.1f})"

# 4. Visualize Clusters (2D Graph)
print("Generating 2D Graph...")
# Reduce to 2 dimensions so we can plot it
pca = PCA(n_components=2)
X_2d = pca.fit_transform(X_scaled)

plt.figure(figsize=(14, 6))

# Plot 1: Elbow Curve
plt.subplot(1, 2, 1)
plt.plot(range(1, 11), inertias, 'bo-', markersize=8)
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method')
plt.grid(True)

# Plot 2: Clusters
plt.subplot(1, 2, 2)
# Plot each cluster separately to create a proper legend
colors = ['#2ca02c', '#d62728', '#1f77b4', '#ff7f0e'] # Green, Red, Blue, Orange
for i in range(4):
    mask = clusters == i
    plt.scatter(X_2d[mask, 0], X_2d[mask, 1], 
                c=colors[i], 
                label=labels_map[i], 
                alpha=0.6)

plt.title('K-Means Clusters (2D PCA)')
plt.xlabel('Component 1')
plt.ylabel('Component 2')
plt.legend(title="Cluster Profiles")
plt.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
print("Displaying graph...")
plt.show()

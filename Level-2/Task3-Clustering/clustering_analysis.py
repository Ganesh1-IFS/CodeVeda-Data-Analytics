
# Iris Dataset - K-Means Clustering Analysis

# 1. Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# 2. Load Dataset
file_path = r"C:\Users\gkurm\Downloads\1) iris.csv"

df = pd.read_csv(file_path)

print("Dataset Loaded Successfully!")
print("\nDataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Records:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())


# 3. Feature Selection
# Select numerical flower measurements
# Exclude ID and species labels

X = df.select_dtypes(include="number")

X = X.loc[:, ~X.columns.str.strip().str.lower().isin(
    ["id", "unnamed: 0", "species", "target", "class"]
)]

print("\nSelected Features:")
print(X.columns.tolist())


# 4. Handle Missing Values
X = X.fillna(X.median())


# 5. Standardize Dataset
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nStandardized Data:")
print(X_scaled[:5])


# 6. Elbow Method
wcss = []

for i in range(1, 11):

    kmeans = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)

    wcss.append(kmeans.inertia_)


# 7. Plot Elbow Method
plt.figure(figsize=(8, 5))

plt.plot(
    range(1, 11),
    wcss,
    marker="o",
    color="blue"
)

plt.title("Elbow Method - Iris Dataset")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.xticks(range(1, 11))
plt.grid(True)

plt.tight_layout()
plt.savefig("elbow_method.png")
plt.show()


# 8. Apply K-Means Clustering
# Start with 3 clusters based on the elbow plot

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(X_scaled)

print("\nClustered Dataset:")
print(df.head())


# 9. Number of Records in Each Cluster
print("\nNumber of Records in Each Cluster:")
print(df["Cluster"].value_counts().sort_index())


# 10. Silhouette Score
score = silhouette_score(X_scaled, df["Cluster"])

print("\nSilhouette Score:", round(score, 4))


# 11. Visualize Clusters
# Use two flower measurements for the 2D plot

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x=X.columns[2],
    y=X.columns[3],
    hue="Cluster",
    palette="Set1",
    s=80
)

plt.title("Iris Flower Clustering Using K-Means")
plt.xlabel("Petal Length")
plt.ylabel("Petal Width")

plt.legend(title="Cluster")
plt.grid(True)

plt.tight_layout()
plt.savefig("cluster_visualization.png")
plt.show()


# 12. Cluster Summary
print("\nCluster Summary:")

print(
    df.groupby("Cluster")[X.columns.tolist()].mean()
)


# 13. Save Clustered Dataset
df.to_csv(
    "clustered_iris.csv",
    index=False
)

print("\nClustered dataset saved successfully!")


# 14. Final Conclusion
print("\n--- K-Means Analysis Conclusion ---")

print("1. Iris dataset loaded successfully.")
print("2. Numerical features were standardized.")
print("3. Elbow method was performed.")
print("4. K-Means clustering was applied.")
print("5. Clusters were visualized.")
print("6. Silhouette score was calculated.")

print("\nTask 3 Completed Successfully!")

#Kmeans:
##--> Lower inertia , better clusters
#Clustering types:
#Agglomerative clustering ( bottom up) & Divisive clustering ( top down)


#In agglomerative clustering , isolated points get merged together slowly slowly on the basis of their closeless. 
#Now how this closeless is decided is on the basis of something called LINKAGE .
#---> Linkage can be Single , Ward, Average , Complete

#Single(closest pair) ---> can lead to chaining effect
#Complete(farthest pair) ---> very strict & produces compact pairs
#Ward---> choose the merge that increases variance the least , default choice and balanced clusterss are formed in this
#|
#|--->used for the Euclidean data

#Principal Component Analysis (PCA)--->  concept of Dimensionality ( each column{feature} is called a dimension)--> 2 columns == 2 dimensions
# Dimensionality reduction reduces the dimensions like 100 dimensions reduced to 10 features only without losing much info.
#curse of dimensionality --> higher dimension = points become farther = algorithms run slower = more calculations =more mem.
#PCA loves variance!!
#PCA creates PC1, PC2, PC3... with PC1 holding the most info and so on...  ( basically combinatiosn of original features)

#which vector points toward the most info. --> Eigenvector and the value is Eigenvalue

import os
os.environ["OMP_NUM_THREADS"]="1"  # uses the Open MP library to reduce the number of threads to only 1 in order to prevent parallelism and warnings

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# Load Dataset
iris = load_iris(as_frame=True)
df = iris.frame

# Features only
X = df.drop("target", axis=1)

# Scale Features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow Method
inertia = []

for k in range(1, 11):
    model = KMeans(n_clusters=k, random_state=42)
    model.fit(X_scaled)
    inertia.append(model.inertia_)

plt.figure(figsize=(8,5))
plt.plot(range(1,11), inertia, marker="o")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.grid(True)
plt.show()

# Final KMeans
kmeans = KMeans(n_clusters=3, random_state=42)
labels = kmeans.fit_predict(X_scaled)

# PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Transform centroids into PCA space
centers = pca.transform(kmeans.cluster_centers_)

# Plot clusters and centroids
plt.figure(figsize=(8,6))
plt.scatter(X_pca[:,0], X_pca[:,1], c=labels, cmap="viridis", s=50)
plt.scatter(
    centers[:,0],
    centers[:,1],
    marker="X",
    s=250,
    color="red",
    label="Centroids"
)
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("K-Means Clustering after PCA")
plt.legend()
plt.grid(True)
plt.show()

# Explained variance
print("Explained Variance Ratio:")
print(pca.explained_variance_ratio_)
print("Total Explained Variance:",
      pca.explained_variance_ratio_.sum())

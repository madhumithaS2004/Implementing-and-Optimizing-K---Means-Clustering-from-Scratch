import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.spatial.distance import cdist
import warnings
warnings.filterwarnings('ignore')

class KMeansScratch:
    def __init__(self, k=3, max_iters=100, tol=1e-4, random_state=None):
        """
        Initialize K-Means clustering algorithm from scratch
        
        Parameters:
        - k: number of clusters
        - max_iters: maximum number of iterations
        - tol: tolerance for convergence
        - random_state: random seed for reproducibility
        """
        self.k = k
        self.max_iters = max_iters
        self.tol = tol
        self.random_state = random_state
        self.centroids = None
        self.labels = None
        self.inertia_ = None
        
    def _initialize_centroids(self, X):
        """Initialize centroids using random selection from data points"""
        np.random.seed(self.random_state)
        random_indices = np.random.permutation(X.shape[0])[:self.k]
        return X[random_indices]
    
    def _assign_clusters(self, X, centroids):
        """Assign each data point to the nearest centroid"""
        # Calculate distances from each point to each centroid
        distances = cdist(X, centroids, metric='euclidean')
        # Assign to cluster with minimum distance
        return np.argmin(distances, axis=1)
    
    def _update_centroids(self, X, labels):
        """Update centroids as mean of assigned points"""
        new_centroids = np.zeros((self.k, X.shape[1]))
        for i in range(self.k):
            # Get all points assigned to cluster i
            cluster_points = X[labels == i]
            if len(cluster_points) > 0:
                new_centroids[i] = cluster_points.mean(axis=0)
            else:
                # If no points assigned, reinitialize randomly
                new_centroids[i] = X[np.random.randint(0, X.shape[0])]
        return new_centroids
    
    def _calculate_inertia(self, X, labels, centroids):
        """Calculate within-cluster sum of squares (inertia)"""
        inertia = 0
        for i in range(self.k):
            cluster_points = X[labels == i]
            if len(cluster_points) > 0:
                inertia += np.sum((cluster_points - centroids[i])**2)
        return inertia
    
    def fit(self, X):
        """
        Fit K-Means clustering to the data
        
        Parameters:
        - X: input data array of shape (n_samples, n_features)
        """
        # Initialize centroids
        self.centroids = self._initialize_centroids(X)
        
        for iteration in range(self.max_iters):
            # Assign points to clusters
            old_labels = self.labels if self.labels is not None else np.zeros(X.shape[0])
            self.labels = self._assign_clusters(X, self.centroids)
            
            # Check for convergence (if labels don't change)
            if np.all(old_labels == self.labels) and iteration > 0:
                print(f"Converged after {iteration} iterations")
                break
            
            # Update centroids
            old_centroids = self.centroids.copy()
            self.centroids = self._update_centroids(X, self.labels)
            
            # Check centroid movement
            centroid_shift = np.sqrt(np.sum((self.centroids - old_centroids)**2, axis=1)).mean()
            if centroid_shift < self.tol:
                print(f"Converged after {iteration} iterations (centroid shift: {centroid_shift:.6f})")
                break
        
        # Calculate final inertia
        self.inertia_ = self._calculate_inertia(X, self.labels, self.centroids)
        
        return self
    
    def predict(self, X):
        """Predict cluster labels for new data"""
        return self._assign_clusters(X, self.centroids)

# Generate synthetic dataset
def generate_dataset(n_samples=300, centers=4, random_state=42):
    """Generate synthetic dataset for clustering"""
    X, y_true = make_blobs(n_samples=n_samples, centers=centers, 
                          cluster_std=0.60, random_state=random_state,
                          n_features=2)
    return X, y_true

# Elbow Method implementation
def elbow_method(X, k_range=range(1, 11)):
    """Find optimal k using elbow method"""
    inertias = []
    
    for k in k_range:
        kmeans = KMeansScratch(k=k, random_state=42)
        kmeans.fit(X)
        inertias.append(kmeans.inertia_)
    
    return k_range, inertias

# Silhouette Analysis
def silhouette_analysis(X, k_range=range(2, 11)):
    """Find optimal k using silhouette scores"""
    silhouette_scores = []
    
    for k in k_range:
        kmeans = KMeansScratch(k=k, random_state=42)
        kmeans.fit(X)
        labels = kmeans.labels
        score = silhouette_score(X, labels)
        silhouette_scores.append(score)
    
    return k_range, silhouette_scores

# Visualization functions
def plot_original_data(X, y_true):
    """Plot original dataset with true labels"""
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.scatter(X[:, 0], X[:, 1], c=y_true, cmap='viridis', s=50, alpha=0.7)
    plt.title('Original Data with True Labels')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.colorbar()

def plot_clustering_results(X, scratch_labels, sklearn_labels, scratch_centroids, sklearn_centroids):
    """Compare clustering results from scratch and sklearn implementations"""
    plt.figure(figsize=(15, 5))
    
    # Scratch implementation
    plt.subplot(1, 3, 1)
    plt.scatter(X[:, 0], X[:, 1], c=scratch_labels, cmap='viridis', s=50, alpha=0.7)
    plt.scatter(scratch_centroids[:, 0], scratch_centroids[:, 1], 
                c='red', marker='X', s=200, label='Centroids')
    plt.title('Scratch Implementation')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.legend()
    
    # Sklearn implementation
    plt.subplot(1, 3, 2)
    plt.scatter(X[:, 0], X[:, 1], c=sklearn_labels, cmap='viridis', s=50, alpha=0.7)
    plt.scatter(sklearn_centroids[:, 0], sklearn_centroids[:, 1], 
                c='red', marker='X', s=200, label='Centroids')
    plt.title('Sklearn Implementation')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.legend()
    
    # Comparison
    plt.subplot(1, 3, 3)
    match_count = np.sum(scratch_labels == sklearn_labels)
    accuracy = match_count / len(scratch_labels)
    
    colors = ['green' if scratch_labels[i] == sklearn_labels[i] else 'red' 
              for i in range(len(scratch_labels))]
    
    plt.scatter(X[:, 0], X[:, 1], c=colors, s=50, alpha=0.7)
    plt.title(f'Comparison (Accuracy: {accuracy:.3f})')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.legend(handles=[
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='green', markersize=10, label='Matching'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=10, label='Different')
    ])
    
    plt.tight_layout()
    plt.show()

def plot_elbow_and_silhouette(k_range_elbow, inertias, k_range_silhouette, silhouette_scores):
    """Plot elbow method and silhouette analysis results"""
    plt.figure(figsize=(15, 5))
    
    # Elbow method plot
    plt.subplot(1, 2, 1)
    plt.plot(k_range_elbow, inertias, 'bo-')
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Within-Cluster Sum of Squares (Inertia)')
    plt.title('Elbow Method for Optimal k')
    plt.grid(True, alpha=0.3)
    
    # Silhouette score plot
    plt.subplot(1, 2, 2)
    plt.plot(k_range_silhouette, silhouette_scores, 'ro-')
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Silhouette Score')
    plt.title('Silhouette Analysis for Optimal k')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

# Main execution
def main():
    print("=== K-Means Clustering from Scratch ===\n")
    
    # Step 1: Generate synthetic dataset
    print("1. Generating synthetic dataset...")
    X, y_true = generate_dataset(n_samples=300, centers=4, random_state=42)
    print(f"   Dataset shape: {X.shape}")
    print(f"   True number of clusters: {len(np.unique(y_true))}")
    
    # Step 2: Determine optimal k using elbow method and silhouette analysis
    print("\n2. Determining optimal number of clusters...")
    
    # Elbow method
    k_range_elbow, inertias = elbow_method(X)
    optimal_k_elbow = k_range_elbow[np.argmin(np.diff(inertias) / np.diff(k_range_elbow))]
    
    # Silhouette analysis
    k_range_sil, silhouette_scores = silhouette_analysis(X)
    optimal_k_sil = k_range_sil[np.argmax(silhouette_scores)]
    
    print(f"   Optimal k (Elbow method): {optimal_k_elbow}")
    print(f"   Optimal k (Silhouette): {optimal_k_sil}")
    
    # Use the optimal k from silhouette (usually more reliable)
    optimal_k = optimal_k_sil
    
    # Step 3: Implement K-Means from scratch
    print(f"\n3. Running scratch K-Means with k={optimal_k}...")
    kmeans_scratch = KMeansScratch(k=optimal_k, random_state=42, max_iters=100)
    kmeans_scratch.fit(X)
    
    print(f"   Scratch implementation inertia: {kmeans_scratch.inertia_:.4f}")
    print(f"   Final centroids shape: {kmeans_scratch.centroids.shape}")
    
    # Step 4: Compare with sklearn implementation
    print(f"\n4. Running sklearn K-Means with k={optimal_k}...")
    kmeans_sklearn = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    sklearn_labels = kmeans_sklearn.fit_predict(X)
    
    print(f"   Sklearn implementation inertia: {kmeans_sklearn.inertia_:.4f}")
    
    # Step 5: Visualizations
    print("\n5. Generating visualizations...")
    
    # Plot original data
    plot_original_data(X, y_true)
    
    # Plot elbow and silhouette analysis
    plot_elbow_and_silhouette(k_range_elbow, inertias, k_range_sil, silhouette_scores)
    
    # Plot clustering comparison
    plot_clustering_results(X, kmeans_scratch.labels, sklearn_labels, 
                           kmeans_scratch.centroids, kmeans_sklearn.cluster_centers_)
    
    # Step 6: Detailed analysis
    print("\n6. Detailed Analysis:")
    print(f"   Scratch vs Sklearn label matching: {np.sum(kmeans_scratch.labels == sklearn_labels)}/{len(X)}")
    print(f"   Agreement percentage: {np.mean(kmeans_scratch.labels == sklearn_labels) * 100:.2f}%")
    
    # Compare centroids
    centroid_distances = cdist(kmeans_scratch.centroids, kmeans_sklearn.cluster_centers_)
    print(f"   Average centroid distance between implementations: {np.mean(centroid_distances):.6f}")
    
    # Convergence analysis
    scratch_silhouette = silhouette_score(X, kmeans_scratch.labels)
    sklearn_silhouette = silhouette_score(X, sklearn_labels)
    print(f"   Scratch silhouette score: {scratch_silhouette:.4f}")
    print(f"   Sklearn silhouette score: {sklearn_silhouette:.4f}")

if __name__ == "__main__":
    main()


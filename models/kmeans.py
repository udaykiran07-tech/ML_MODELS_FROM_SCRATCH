"""
K-Means Clustering implementation from scratch using only NumPy.
"""

import numpy as np
import matplotlib.pyplot as plt


class KMeans:
    """
    K-Means Clustering Algorithm

    Parameters:
    -----------
    k : int, default=3
        Number of clusters
    max_iters : int, default=100
        Maximum number of iterations
    tol : float, default=1e-4
        Tolerance for convergence
    init : str, default='random'
        Initialization method ('random', 'k-means++')
    random_state : int, default=None
        Random seed for reproducibility
    """

    def __init__(self, k=3, max_iters=100, tol=1e-4, init='random', random_state=None):
        self.k = k
        self.max_iters = max_iters
        self.tol = tol
        self.init = init
        self.random_state = random_state

        # Results
        self.centroids = None
        self.labels = None
        self.inertia_ = None
        self.n_iter_ = None

    def fit(self, X):
        """
        Fit K-Means clustering to data

        Parameters:
        -----------
        X : array-like, shape = [n_samples, n_features]
            Training data
        """
        if self.random_state is not None:
            np.random.seed(self.random_state)

        n_samples, n_features = X.shape

        # Initialize centroids
        if self.init == 'random':
            self.centroids = self._init_centroids_random(X, n_features)
        elif self.init == 'k-means++':
            self.centroids = self._init_centroids_kmeans_plus_plus(X)
        else:
            raise ValueError(f"Unknown initialization method: {self.init}")

        # Track centroid history for convergence checking
        prev_centroids = np.zeros_like(self.centroids)

        for i in range(self.max_iters):
            # Assign points to nearest centroid
            self.labels = self._assign_clusters(X)

            # Update centroids
            prev_centroids = np.copy(self.centroids)
            self.centroids = self._update_centroids(X, self.labels)

            # Check for convergence
            if self._is_converged(prev_centroids, self.centroids):
                self.n_iter_ = i + 1
                break
        else:
            self.n_iter_ = self.max_iters

        # Calculate inertia (within-cluster sum of squares)
        self.inertia_ = self._calculate_inertia(X, self.labels, self.centroids)

        return self

    def predict(self, X):
        """
        Predict cluster labels for new data

        Parameters:
        -----------
        X : array-like, shape = [n_samples, n_features]
            Data to predict

        Returns:
        --------
        labels : array-like, shape = [n_samples]
            Cluster labels
        """
        if self.centroids is None:
            raise ValueError("Model has not been fitted yet.")

        return self._assign_clusters(X)

    def fit_predict(self, X):
        """
        Fit the model and predict cluster labels

        Parameters:
        -----------
        X : array-like, shape = [n_samples, n_features]
            Training data

        Returns:
        --------
        labels : array-like, shape = [n_samples]
            Cluster labels
        """
        return self.fit(X).labels

    def _init_centroids_random(self, X, n_features):
        """Initialize centroids randomly"""
        min_vals = np.min(X, axis=0)
        max_vals = np.max(X, axis=0)
        centroids = np.random.uniform(min_vals, max_vals, (self.k, n_features))
        return centroids

    def _init_centroids_kmeans_plus_plus(self, X):
        """Initialize centroids using K-Means++ method"""
        n_samples, n_features = X.shape
        centroids = np.zeros((self.k, n_features))

        # Choose first centroid randomly
        centroids[0] = X[np.random.randint(0, n_samples)]

        # Choose remaining centroids
        for i in range(1, self.k):
            # Calculate distances to nearest centroid for each point
            distances = np.array([min([np.linalg.norm(x - c) ** 2 for c in centroids[:i]]) 
                                 for x in X])

            # Choose next centroid with probability proportional to squared distance
            probabilities = distances / distances.sum()
            cumulative_probs = probabilities.cumsum()
            r = np.random.rand()

            for j, p in enumerate(cumulative_probs):
                if r < p:
                    centroids[i] = X[j]
                    break

        return centroids

    def _assign_clusters(self, X):
        """Assign each point to the nearest centroid"""
        distances = np.sqrt(((X - self.centroids[:, np.newaxis])**2).sum(axis=2))
        return np.argmin(distances, axis=0)

    def _update_centroids(self, X, labels):
        """Update centroid positions"""
        centroids = np.zeros((self.k, X.shape[1]))
        for i in range(self.k):
            if np.sum(labels == i) > 0:
                centroids[i] = X[labels == i].mean(axis=0)
            else:
                # If no points assigned to centroid, keep it unchanged
                centroids[i] = self.centroids[i]
        return centroids

    def _is_converged(self, prev_centroids, centroids):
        """Check if centroids have converged"""
        distances = np.sqrt(np.sum((prev_centroids - centroids)**2, axis=1))
        return np.all(distances <= self.tol)

    def _calculate_inertia(self, X, labels, centroids):
        """Calculate within-cluster sum of squares"""
        inertia = 0
        for i in range(self.k):
            cluster_points = X[labels == i]
            if len(cluster_points) > 0:
                inertia += np.sum((cluster_points - centroids[i])**2)
        return inertia

    def plot_clusters(self, X, title="K-Means Clustering Results"):
        """
        Plot clustering results (works only for 2D data)

        Parameters:
        -----------
        X : array-like, shape = [n_samples, 2]
            2D data to plot
        title : str, default="K-Means Clustering Results"
            Plot title
        """
        if X.shape[1] != 2:
            raise ValueError("Plotting only works for 2D data")

        if self.labels is None:
            raise ValueError("Model has not been fitted yet.")

        plt.figure(figsize=(10, 8))

        # Plot data points
        colors = plt.cm.tab10(np.linspace(0, 1, self.k))
        for i in range(self.k):
            cluster_points = X[self.labels == i]
            plt.scatter(cluster_points[:, 0], cluster_points[:, 1], 
                       c=[colors[i]], label=f'Cluster {i}', alpha=0.7)

        # Plot centroids
        plt.scatter(self.centroids[:, 0], self.centroids[:, 1], 
                   c='black', marker='x', s=200, linewidths=3, label='Centroids')

        plt.title(title)
        plt.xlabel('Feature 1')
        plt.ylabel('Feature 2')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()


class KMeansElbow:
    """
    Helper class to find optimal number of clusters using the Elbow method
    """

    def __init__(self, max_k=10, **kmeans_kwargs):
        self.max_k = max_k
        self.kmeans_kwargs = kmeans_kwargs
        self.inertias = []
        self.k_values = []

    def fit(self, X):
        """
        Fit K-Means for different values of k

        Parameters:
        -----------
        X : array-like, shape = [n_samples, n_features]
            Training data
        """
        self.inertias = []
        self.k_values = list(range(1, self.max_k + 1))

        for k in self.k_values:
            kmeans = KMeans(k=k, **self.kmeans_kwargs)
            kmeans.fit(X)
            self.inertias.append(kmeans.inertia_)

        return self

    def plot_elbow(self, title="Elbow Method for Optimal k"):
        """Plot the elbow curve"""
        if not self.inertias:
            raise ValueError("Must fit the model first")

        plt.figure(figsize=(10, 6))
        plt.plot(self.k_values, self.inertias, 'bo-')
        plt.xlabel('Number of Clusters (k)')
        plt.ylabel('Within-Cluster Sum of Squares (Inertia)')
        plt.title(title)
        plt.grid(True, alpha=0.3)
        plt.show()

    def suggest_k(self):
        """Suggest optimal k using a simple elbow detection method"""
        if len(self.inertias) < 3:
            return None

        # Calculate the rate of change
        differences = np.diff(self.inertias)
        differences2 = np.diff(differences)

        # Find the point with maximum curvature (elbow)
        # This is a simple approximation
        elbow_idx = np.argmax(differences2) + 2  # +2 because of double diff
        return self.k_values[elbow_idx] if elbow_idx < len(self.k_values) else None


if __name__ == "__main__":
    # Example usage
    from sklearn.datasets import make_blobs
    import matplotlib.pyplot as plt

    # Generate sample data
    X, y_true = make_blobs(n_samples=300, centers=4, cluster_std=0.60, 
                          random_state=42, n_features=2)

    print("K-Means Clustering Example:")

    # Basic K-Means
    kmeans = KMeans(k=4, init='k-means++', random_state=42)
    labels = kmeans.fit_predict(X)

    print(f"Converged in {kmeans.n_iter_} iterations")
    print(f"Final inertia: {kmeans.inertia_:.2f}")

    # Plot results
    kmeans.plot_clusters(X, "K-Means Clustering (k=4)")

    # Elbow method example
    print("\nFinding optimal k using Elbow method:")
    elbow = KMeansElbow(max_k=10, random_state=42)
    elbow.fit(X)

    suggested_k = elbow.suggest_k()
    print(f"Suggested k: {suggested_k}")

    # Plot elbow curve
    elbow.plot_elbow()

    # Compare different initialization methods
    print("\nComparing initialization methods:")
    for init_method in ['random', 'k-means++']:
        kmeans_init = KMeans(k=4, init=init_method, random_state=42)
        kmeans_init.fit(X)
        print(f"{init_method}: {kmeans_init.n_iter_} iterations, inertia: {kmeans_init.inertia_:.2f}")

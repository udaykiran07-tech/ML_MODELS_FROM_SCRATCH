"""
K-Nearest Neighbors implementation from scratch using only NumPy.
Supports both classification and regression.
"""

import numpy as np
from collections import Counter


class KNN:
    """
    K-Nearest Neighbors for Classification and Regression

    Parameters:
    -----------
    k : int, default=5
        Number of neighbors to consider
    distance_metric : str, default='euclidean'
        Distance metric to use ('euclidean', 'manhattan', 'cosine')
    task : str, default='classification'
        Task type ('classification' or 'regression')
    """

    def __init__(self, k=5, distance_metric='euclidean', task='classification'):
        self.k = k
        self.distance_metric = distance_metric
        self.task = task

    def fit(self, X, y):
        """
        Store the training data

        Parameters:
        -----------
        X : array-like, shape = [n_samples, n_features]
            Training data
        y : array-like, shape = [n_samples]
            Target values
        """
        self.X_train = X
        self.y_train = y

    def predict(self, X):
        """
        Make predictions on test data

        Parameters:
        -----------
        X : array-like, shape = [n_samples, n_features]
            Test data

        Returns:
        --------
        predictions : array-like, shape = [n_samples]
            Predicted values
        """
        predictions = [self._predict_single(x) for x in X]
        return np.array(predictions)

    def _predict_single(self, x):
        """Make prediction for a single sample"""
        # Calculate distances to all training samples
        distances = [self._calculate_distance(x, x_train) for x_train in self.X_train]

        # Get k nearest neighbors
        k_indices = np.argsort(distances)[:self.k]
        k_nearest_labels = [self.y_train[i] for i in k_indices]

        # Make prediction based on task type
        if self.task == 'classification':
            # Return most common class
            most_common = Counter(k_nearest_labels).most_common(1)
            return most_common[0][0]
        else:
            # Return mean for regression
            return np.mean(k_nearest_labels)

    def _calculate_distance(self, x1, x2):
        """Calculate distance between two points"""
        if self.distance_metric == 'euclidean':
            return self._euclidean_distance(x1, x2)
        elif self.distance_metric == 'manhattan':
            return self._manhattan_distance(x1, x2)
        elif self.distance_metric == 'cosine':
            return self._cosine_distance(x1, x2)
        else:
            raise ValueError(f"Unknown distance metric: {self.distance_metric}")

    def _euclidean_distance(self, x1, x2):
        """Calculate Euclidean distance"""
        return np.sqrt(np.sum((x1 - x2) ** 2))

    def _manhattan_distance(self, x1, x2):
        """Calculate Manhattan distance"""
        return np.sum(np.abs(x1 - x2))

    def _cosine_distance(self, x1, x2):
        """Calculate Cosine distance"""
        dot_product = np.dot(x1, x2)
        norm_x1 = np.linalg.norm(x1)
        norm_x2 = np.linalg.norm(x2)

        if norm_x1 == 0 or norm_x2 == 0:
            return 1.0  # Maximum distance

        cosine_sim = dot_product / (norm_x1 * norm_x2)
        return 1 - cosine_sim

    def predict_proba(self, X):
        """
        Predict class probabilities for classification

        Parameters:
        -----------
        X : array-like, shape = [n_samples, n_features]
            Test data

        Returns:
        --------
        probabilities : array-like, shape = [n_samples, n_classes]
            Predicted probabilities
        """
        if self.task != 'classification':
            raise ValueError("predict_proba only available for classification tasks")

        probabilities = []
        classes = np.unique(self.y_train)

        for x in X:
            # Calculate distances to all training samples
            distances = [self._calculate_distance(x, x_train) for x_train in self.X_train]

            # Get k nearest neighbors
            k_indices = np.argsort(distances)[:self.k]
            k_nearest_labels = [self.y_train[i] for i in k_indices]

            # Calculate class probabilities
            class_counts = Counter(k_nearest_labels)
            probs = [class_counts.get(cls, 0) / self.k for cls in classes]
            probabilities.append(probs)

        return np.array(probabilities)

    def score(self, X, y):
        """
        Calculate accuracy for classification or R² for regression

        Parameters:
        -----------
        X : array-like, shape = [n_samples, n_features]
            Test data
        y : array-like, shape = [n_samples]
            True values

        Returns:
        --------
        score : float
            Accuracy score for classification or R² for regression
        """
        predictions = self.predict(X)

        if self.task == 'classification':
            return np.mean(predictions == y)
        else:
            # R² score for regression
            ss_res = np.sum((y - predictions) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            return 1 - (ss_res / ss_tot)


class KNNOptimized:
    """
    Optimized K-Nearest Neighbors using vectorized operations
    """

    def __init__(self, k=5, distance_metric='euclidean', task='classification'):
        self.k = k
        self.distance_metric = distance_metric
        self.task = task

    def fit(self, X, y):
        """Store the training data"""
        self.X_train = X
        self.y_train = y

    def predict(self, X):
        """Make predictions using vectorized operations"""
        if self.distance_metric == 'euclidean':
            distances = self._euclidean_distance_vectorized(X, self.X_train)
        elif self.distance_metric == 'manhattan':
            distances = self._manhattan_distance_vectorized(X, self.X_train)
        else:
            # Fall back to loop-based approach for other metrics
            return np.array([self._predict_single(x) for x in X])

        # Get k nearest neighbors for all test samples
        k_indices = np.argsort(distances, axis=1)[:, :self.k]

        if self.task == 'classification':
            # Get labels for k nearest neighbors
            k_nearest_labels = self.y_train[k_indices]

            # Find most common label for each test sample
            predictions = []
            for labels in k_nearest_labels:
                most_common = Counter(labels).most_common(1)[0][0]
                predictions.append(most_common)

            return np.array(predictions)
        else:
            # Regression: return mean of k nearest neighbors
            k_nearest_values = self.y_train[k_indices]
            return np.mean(k_nearest_values, axis=1)

    def _euclidean_distance_vectorized(self, X_test, X_train):
        """Vectorized Euclidean distance calculation"""
        # Using broadcasting to compute all pairwise distances
        distances = np.sqrt(np.sum((X_test[:, np.newaxis] - X_train) ** 2, axis=2))
        return distances

    def _manhattan_distance_vectorized(self, X_test, X_train):
        """Vectorized Manhattan distance calculation"""
        distances = np.sum(np.abs(X_test[:, np.newaxis] - X_train), axis=2)
        return distances

    def _predict_single(self, x):
        """Fallback method for single sample prediction"""
        distances = [self._calculate_distance(x, x_train) for x_train in self.X_train]
        k_indices = np.argsort(distances)[:self.k]
        k_nearest_labels = [self.y_train[i] for i in k_indices]

        if self.task == 'classification':
            most_common = Counter(k_nearest_labels).most_common(1)
            return most_common[0][0]
        else:
            return np.mean(k_nearest_labels)

    def _calculate_distance(self, x1, x2):
        """Calculate distance between two points"""
        if self.distance_metric == 'euclidean':
            return np.sqrt(np.sum((x1 - x2) ** 2))
        elif self.distance_metric == 'manhattan':
            return np.sum(np.abs(x1 - x2))
        elif self.distance_metric == 'cosine':
            dot_product = np.dot(x1, x2)
            norm_x1 = np.linalg.norm(x1)
            norm_x2 = np.linalg.norm(x2)
            if norm_x1 == 0 or norm_x2 == 0:
                return 1.0
            cosine_sim = dot_product / (norm_x1 * norm_x2)
            return 1 - cosine_sim


if __name__ == "__main__":
    # Example usage
    from sklearn.datasets import make_classification, make_regression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, mean_squared_error
    import time

    # Classification example
    print("Classification Example:")
    X, y = make_classification(n_samples=1000, n_features=4, n_redundant=0, 
                              n_informative=4, n_clusters_per_class=1, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Test regular KNN
    knn = KNN(k=5, task='classification')
    knn.fit(X_train, y_train)

    start_time = time.time()
    predictions = knn.predict(X_test)
    reg_time = time.time() - start_time

    accuracy = accuracy_score(y_test, predictions)
    print(f"Regular KNN Accuracy: {accuracy:.4f} (Time: {reg_time:.4f}s)")

    # Test optimized KNN
    knn_opt = KNNOptimized(k=5, task='classification')
    knn_opt.fit(X_train, y_train)

    start_time = time.time()
    predictions_opt = knn_opt.predict(X_test)
    opt_time = time.time() - start_time

    accuracy_opt = accuracy_score(y_test, predictions_opt)
    print(f"Optimized KNN Accuracy: {accuracy_opt:.4f} (Time: {opt_time:.4f}s)")

    # Regression example
    print("\nRegression Example:")
    X, y = make_regression(n_samples=1000, n_features=4, noise=0.1, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Test KNN regression
    knn_reg = KNN(k=5, task='regression')
    knn_reg.fit(X_train, y_train)

    predictions_reg = knn_reg.predict(X_test)
    mse = mean_squared_error(y_test, predictions_reg)
    r2_score = knn_reg.score(X_test, y_test)

    print(f"KNN Regression MSE: {mse:.4f}")
    print(f"KNN Regression R²: {r2_score:.4f}")

    # Test different distance metrics
    print("\nTesting Different Distance Metrics:")
    for metric in ['euclidean', 'manhattan', 'cosine']:
        knn_metric = KNN(k=5, distance_metric=metric, task='classification')
        knn_metric.fit(X_train, y_train)
        predictions_metric = knn_metric.predict(X_test)
        accuracy_metric = accuracy_score(y_test, predictions_metric)
        print(f"{metric.capitalize()} distance accuracy: {accuracy_metric:.4f}")

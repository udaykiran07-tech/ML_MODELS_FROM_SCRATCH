"""
Logistic Regression implementation from scratch using only NumPy.
Supports binary and multiclass classification.
"""

import numpy as np


class LogisticRegression:
    """
    Logistic Regression using Gradient Descent

    Parameters:
    -----------
    learning_rate : float, default=0.001
        The learning rate for gradient descent
    n_iters : int, default=1000
        Number of iterations for gradient descent
    fit_intercept : bool, default=True
        Whether to fit an intercept term
    """

    def __init__(self, learning_rate=0.001, n_iters=1000, fit_intercept=True):
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.fit_intercept = fit_intercept
        self.weights = None
        self.bias = None
        self.costs = []

    def _add_intercept(self, X):
        """Add bias column to the feature matrix"""
        intercept = np.ones((X.shape[0], 1))
        return np.concatenate((intercept, X), axis=1)

    def _sigmoid(self, z):
        """Sigmoid activation function"""
        # Clip z to prevent overflow
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def _softmax(self, z):
        """Softmax activation function for multiclass"""
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def _one_hot_encode(self, y):
        """Convert labels to one-hot encoding"""
        n_classes = len(np.unique(y))
        n_samples = len(y)
        one_hot = np.zeros((n_samples, n_classes))
        one_hot[np.arange(n_samples), y] = 1
        return one_hot

    def fit(self, X, y):
        """
        Fit the logistic regression model

        Parameters:
        -----------
        X : array-like, shape = [n_samples, n_features]
            Training data
        y : array-like, shape = [n_samples]
            Target values
        """
        n_samples, n_features = X.shape

        # Check if binary or multiclass
        self.classes_ = np.unique(y)
        self.n_classes = len(self.classes_)

        if self.n_classes == 2:
            # Binary classification
            self.weights = np.zeros(n_features)
            self.bias = 0

            # Convert labels to 0 and 1 if needed
            y_binary = np.where(y == self.classes_[0], 0, 1)

            # Gradient descent
            for i in range(self.n_iters):
                # Forward pass
                linear_pred = np.dot(X, self.weights) + self.bias
                y_pred = self._sigmoid(linear_pred)

                # Calculate cost (Cross-entropy)
                cost = -np.mean(y_binary * np.log(y_pred + 1e-15) + 
                               (1 - y_binary) * np.log(1 - y_pred + 1e-15))
                self.costs.append(cost)

                # Calculate gradients
                dw = (1 / n_samples) * np.dot(X.T, (y_pred - y_binary))
                db = (1 / n_samples) * np.sum(y_pred - y_binary)

                # Update parameters
                self.weights -= self.learning_rate * dw
                self.bias -= self.learning_rate * db

        else:
            # Multiclass classification
            self.weights = np.zeros((n_features, self.n_classes))
            self.bias = np.zeros(self.n_classes)

            # One-hot encode labels
            y_one_hot = self._one_hot_encode(y)

            # Gradient descent
            for i in range(self.n_iters):
                # Forward pass
                linear_pred = np.dot(X, self.weights) + self.bias
                y_pred = self._softmax(linear_pred)

                # Calculate cost (Cross-entropy)
                cost = -np.mean(np.sum(y_one_hot * np.log(y_pred + 1e-15), axis=1))
                self.costs.append(cost)

                # Calculate gradients
                dw = (1 / n_samples) * np.dot(X.T, (y_pred - y_one_hot))
                db = (1 / n_samples) * np.sum(y_pred - y_one_hot, axis=0)

                # Update parameters
                self.weights -= self.learning_rate * dw
                self.bias -= self.learning_rate * db

    def predict_proba(self, X):
        """
        Predict class probabilities

        Parameters:
        -----------
        X : array-like, shape = [n_samples, n_features]
            Test data

        Returns:
        --------
        probabilities : array-like, shape = [n_samples, n_classes]
            Predicted probabilities
        """
        if self.n_classes == 2:
            linear_pred = np.dot(X, self.weights) + self.bias
            prob_class_1 = self._sigmoid(linear_pred)
            prob_class_0 = 1 - prob_class_1
            return np.column_stack([prob_class_0, prob_class_1])
        else:
            linear_pred = np.dot(X, self.weights) + self.bias
            return self._softmax(linear_pred)

    def predict(self, X):
        """
        Make predictions using the trained model

        Parameters:
        -----------
        X : array-like, shape = [n_samples, n_features]
            Test data

        Returns:
        --------
        predictions : array-like, shape = [n_samples]
            Predicted class labels
        """
        probabilities = self.predict_proba(X)
        predictions = np.argmax(probabilities, axis=1)
        return self.classes_[predictions]

    def score(self, X, y):
        """
        Calculate accuracy score

        Parameters:
        -----------
        X : array-like, shape = [n_samples, n_features]
            Test data
        y : array-like, shape = [n_samples]
            True labels

        Returns:
        --------
        accuracy : float
            Accuracy score
        """
        predictions = self.predict(X)
        return np.mean(predictions == y)


if __name__ == "__main__":
    # Example usage
    from sklearn.datasets import make_classification, make_blobs
    from sklearn.model_selection import train_test_split
    import matplotlib.pyplot as plt

    # Binary classification example
    print("Binary Classification Example:")
    X, y = make_classification(n_samples=1000, n_features=2, n_redundant=0, 
                              n_informative=2, n_clusters_per_class=1, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Create and train model
    model = LogisticRegression(learning_rate=0.1, n_iters=1000)
    model.fit(X_train, y_train)

    # Make predictions
    accuracy = model.score(X_test, y_test)
    print(f"Binary Classification Accuracy: {accuracy:.4f}")

    # Multiclass classification example
    print("\nMulticlass Classification Example:")
    X, y = make_blobs(n_samples=1000, centers=3, n_features=2, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Create and train model
    model_multi = LogisticRegression(learning_rate=0.1, n_iters=1000)
    model_multi.fit(X_train, y_train)

    # Make predictions
    accuracy_multi = model_multi.score(X_test, y_test)
    print(f"Multiclass Classification Accuracy: {accuracy_multi:.4f}")

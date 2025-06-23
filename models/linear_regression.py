"""
Linear Regression implementation from scratch using only NumPy.
Based on gradient descent optimization.
"""

import numpy as np


class LinearRegression:
    """
    Linear Regression using Gradient Descent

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

    def fit(self, X, y):
        """
        Fit the linear regression model

        Parameters:
        -----------
        X : array-like, shape = [n_samples, n_features]
            Training data
        y : array-like, shape = [n_samples]
            Target values
        """
        # Initialize parameters
        n_samples, n_features = X.shape

        if self.fit_intercept:
            self.weights = np.zeros(n_features)
            self.bias = 0
        else:
            X = self._add_intercept(X)
            self.weights = np.zeros(n_features + 1)
            self.bias = None

        # Gradient descent
        for i in range(self.n_iters):
            # Forward pass
            if self.fit_intercept:
                y_pred = np.dot(X, self.weights) + self.bias
            else:
                y_pred = np.dot(X, self.weights)

            # Calculate cost (Mean Squared Error)
            cost = np.mean((y_pred - y) ** 2)
            self.costs.append(cost)

            # Calculate gradients
            if self.fit_intercept:
                dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))
                db = (1 / n_samples) * np.sum(y_pred - y)

                # Update parameters
                self.weights -= self.learning_rate * dw
                self.bias -= self.learning_rate * db
            else:
                dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))
                self.weights -= self.learning_rate * dw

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
            Predicted values
        """
        if self.fit_intercept:
            return np.dot(X, self.weights) + self.bias
        else:
            X = self._add_intercept(X)
            return np.dot(X, self.weights)

    def score(self, X, y):
        """
        Calculate R² score

        Parameters:
        -----------
        X : array-like, shape = [n_samples, n_features]
            Test data
        y : array-like, shape = [n_samples]
            True values

        Returns:
        --------
        score : float
            R² score
        """
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - (ss_res / ss_tot)


if __name__ == "__main__":
    # Example usage
    from sklearn.datasets import make_regression
    from sklearn.model_selection import train_test_split
    import matplotlib.pyplot as plt

    # Generate sample data
    X, y = make_regression(n_samples=100, n_features=1, noise=20, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Create and train model
    model = LinearRegression(learning_rate=0.01, n_iters=1000)
    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_test)

    # Calculate R² score
    r2_score = model.score(X_test, y_test)
    print(f"R² Score: {r2_score:.4f}")

    # Plot results
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.scatter(X_test, y_test, color='blue', alpha=0.6, label='Actual')
    plt.scatter(X_test, y_pred, color='red', alpha=0.6, label='Predicted')
    plt.xlabel('Feature')
    plt.ylabel('Target')
    plt.title('Linear Regression Results')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(model.costs)
    plt.xlabel('Iterations')
    plt.ylabel('Cost (MSE)')
    plt.title('Training Cost Over Time')

    plt.tight_layout()
    plt.show()

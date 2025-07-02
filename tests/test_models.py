"""
Unit tests for machine learning models implemented from scratch.
"""

import numpy as np
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.linear_regression import LinearRegression
from models.logistic_regression import LogisticRegression
from models.decision_tree import DecisionTree
from models.knn import KNN
from models.kmeans import KMeans


class TestLinearRegression:
    """Test cases for Linear Regression"""

    def test_linear_regression_basic(self):
        """Test basic linear regression functionality"""
        print("Testing Linear Regression...")

        # Generate simple linear data
        np.random.seed(42)
        X = np.random.randn(100, 1)
        y = 2 * X.flatten() + 1 + np.random.randn(100) * 0.1

        # Train model
        model = LinearRegression(learning_rate=0.01, n_iters=1000)
        model.fit(X, y)

        # Test predictions
        predictions = model.predict(X)

        # Check that predictions have correct shape
        assert predictions.shape == (100,), f"Expected shape (100,), got {predictions.shape}"

        # Check that R² score is reasonable
        r2_score = model.score(X, y)
        assert r2_score > 0.8, f"R² score too low: {r2_score}"

        print(f"✓ Linear Regression test passed (R² = {r2_score:.3f})")
        return True

    def test_linear_regression_multivariate(self):
        """Test multivariate linear regression"""
        print("Testing Multivariate Linear Regression...")

        # Generate multivariate data
        np.random.seed(42)
        X = np.random.randn(100, 3)
        y = X[:, 0] + 2 * X[:, 1] - X[:, 2] + np.random.randn(100) * 0.1

        # Train model
        model = LinearRegression(learning_rate=0.01, n_iters=1000)
        model.fit(X, y)

        # Test predictions
        r2_score = model.score(X, y)
        assert r2_score > 0.8, f"Multivariate R² score too low: {r2_score}"

        print(f"✓ Multivariate Linear Regression test passed (R² = {r2_score:.3f})")
        return True


class TestLogisticRegression:
    """Test cases for Logistic Regression"""

    def test_binary_classification(self):
        """Test binary classification"""
        print("Testing Binary Logistic Regression...")

        # Generate binary classification data
        np.random.seed(42)
        X = np.random.randn(200, 2)
        y = ((X[:, 0] + X[:, 1]) > 0).astype(int)

        # Train model
        model = LogisticRegression(learning_rate=0.1, n_iters=1000)
        model.fit(X, y)

        # Test predictions
        predictions = model.predict(X)
        accuracy = model.score(X, y)

        assert accuracy > 0.8, f"Binary classification accuracy too low: {accuracy}"

        print(f"✓ Binary Logistic Regression test passed (Accuracy = {accuracy:.3f})")
        return True

    def test_multiclass_classification(self):
        """Test multiclass classification"""
        print("Testing Multiclass Logistic Regression...")

        # Generate multiclass data
        np.random.seed(42)
        X = np.random.randn(300, 2)
        y = np.zeros(300)
        y[(X[:, 0] > 0) & (X[:, 1] > 0)] = 0
        y[(X[:, 0] <= 0) & (X[:, 1] > 0)] = 1
        y[(X[:, 0] <= 0) & (X[:, 1] <= 0)] = 2
        y = y.astype(int)

        # Train model
        model = LogisticRegression(learning_rate=0.1, n_iters=1000)
        model.fit(X, y)

        # Test predictions
        accuracy = model.score(X, y)

        assert accuracy > 0.7, f"Multiclass classification accuracy too low: {accuracy}"

        print(f"✓ Multiclass Logistic Regression test passed (Accuracy = {accuracy:.3f})")
        return True


class TestDecisionTree:
    """Test cases for Decision Tree"""

    def test_classification_tree(self):
        """Test decision tree for classification"""
        print("Testing Decision Tree Classification...")

        # Generate classification data
        np.random.seed(42)
        X = np.random.randn(200, 4)
        y = ((X[:, 0] + X[:, 1] > X[:, 2] + X[:, 3])).astype(int)

        # Train model
        model = DecisionTree(max_depth=10, min_samples_split=5, criterion='gini')
        model.fit(X, y)

        # Test predictions
        predictions = model.predict(X)
        accuracy = np.mean(predictions == y)

        assert accuracy > 0.7, f"Decision tree accuracy too low: {accuracy}"

        print(f"✓ Decision Tree Classification test passed (Accuracy = {accuracy:.3f})")
        return True

    def test_regression_tree(self):
        """Test decision tree for regression"""
        print("Testing Decision Tree Regression...")

        # Generate regression data
        np.random.seed(42)
        X = np.random.randn(200, 3)
        y = X[:, 0] + X[:, 1]**2 + np.random.randn(200) * 0.1

        # Train model
        model = DecisionTree(max_depth=10, min_samples_split=5, criterion='mse')
        model.fit(X, y)

        # Test predictions
        predictions = model.predict(X)
        mse = np.mean((predictions - y) ** 2)

        assert mse < 1.0, f"Decision tree MSE too high: {mse}"

        print(f"✓ Decision Tree Regression test passed (MSE = {mse:.3f})")
        return True


class TestKNN:
    """Test cases for K-Nearest Neighbors"""

    def test_knn_classification(self):
        """Test KNN for classification"""
        print("Testing KNN Classification...")

        # Generate classification data
        np.random.seed(42)
        X = np.random.randn(100, 2)
        y = ((X[:, 0]**2 + X[:, 1]**2) > 1).astype(int)

        # Train model
        model = KNN(k=5, task='classification')
        model.fit(X, y)

        # Test predictions
        accuracy = model.score(X, y)

        assert accuracy > 0.6, f"KNN classification accuracy too low: {accuracy}"

        print(f"✓ KNN Classification test passed (Accuracy = {accuracy:.3f})")
        return True

    def test_knn_regression(self):
        """Test KNN for regression"""
        print("Testing KNN Regression...")

        # Generate regression data
        np.random.seed(42)
        X = np.random.randn(100, 2)
        y = X[:, 0] + X[:, 1] + np.random.randn(100) * 0.1

        # Train model
        model = KNN(k=5, task='regression')
        model.fit(X, y)

        # Test predictions
        r2_score = model.score(X, y)

        assert r2_score > 0.5, f"KNN regression R² too low: {r2_score}"

        print(f"✓ KNN Regression test passed (R² = {r2_score:.3f})")
        return True


class TestKMeans:
    """Test cases for K-Means Clustering"""

    def test_kmeans_clustering(self):
        """Test K-Means clustering"""
        print("Testing K-Means Clustering...")

        # Generate clustered data
        np.random.seed(42)
        cluster1 = np.random.randn(50, 2) + [2, 2]
        cluster2 = np.random.randn(50, 2) + [-2, -2]
        cluster3 = np.random.randn(50, 2) + [2, -2]
        X = np.vstack([cluster1, cluster2, cluster3])

        # Train model
        model = KMeans(k=3, max_iters=100, random_state=42)
        labels = model.fit_predict(X)

        # Test clustering quality (inertia should be reasonable)
        assert model.inertia_ < 300, f"K-Means inertia too high: {model.inertia_}"
        assert len(np.unique(labels)) == 3, f"Expected 3 clusters, got {len(np.unique(labels))}"

        print(f"✓ K-Means Clustering test passed (Inertia = {model.inertia_:.2f})")
        return True

    def test_kmeans_plus_plus(self):
        """Test K-Means++ initialization"""
        print("Testing K-Means++ Initialization...")

        # Generate clustered data
        np.random.seed(42)
        cluster1 = np.random.randn(30, 2) + [3, 3]
        cluster2 = np.random.randn(30, 2) + [-3, -3]
        X = np.vstack([cluster1, cluster2])

        # Train models with different initializations
        model_random = KMeans(k=2, init='random', random_state=42)
        model_plus_plus = KMeans(k=2, init='k-means++', random_state=42)

        model_random.fit(X)
        model_plus_plus.fit(X)

        # K-means++ should generally perform better or equal
        assert model_plus_plus.inertia_ <= model_random.inertia_ * 1.1  # Allow small margin

        print(f"✓ K-Means++ Initialization test passed")
        return True


def run_all_tests():
    """Run all model tests"""
    print("Running ML Models Test Suite")
    print("=" * 50)

    test_classes = [
        TestLinearRegression(),
        TestLogisticRegression(), 
        TestDecisionTree(),
        TestKNN(),
        TestKMeans()
    ]

    total_tests = 0
    passed_tests = 0

    for test_class in test_classes:
        print(f"\n{test_class.__class__.__name__}:")

        # Get all test methods
        test_methods = [method for method in dir(test_class) 
                       if method.startswith('test_')]

        for test_method in test_methods:
            total_tests += 1
            try:
                method = getattr(test_class, test_method)
                if method():
                    passed_tests += 1
            except Exception as e:
                print(f"✗ {test_method} failed: {str(e)}")

    print(f"\n{'='*50}")
    print(f"Test Results: {passed_tests}/{total_tests} tests passed")

    if passed_tests == total_tests:
        print("🎉 All tests passed!")
    else:
        print(f"❌ {total_tests - passed_tests} tests failed")

    return passed_tests == total_tests


if __name__ == "__main__":
    run_all_tests()

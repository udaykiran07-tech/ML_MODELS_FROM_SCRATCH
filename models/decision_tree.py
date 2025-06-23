"""
Decision Tree implementation from scratch using only NumPy.
Supports both classification and regression.
"""

import numpy as np
from collections import Counter


class Node:
    """A node in the decision tree"""

    def __init__(self, feature=None, threshold=None, left=None, right=None, *, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    def is_leaf_node(self):
        return self.value is not None


class DecisionTree:
    """
    Decision Tree for Classification and Regression

    Parameters:
    -----------
    min_samples_split : int, default=2
        Minimum number of samples required to split an internal node
    max_depth : int, default=100
        Maximum depth of the tree
    n_features : int, default=None
        Number of features to consider when looking for the best split
    criterion : str, default='gini'
        Function to measure the quality of a split ('gini', 'entropy', 'mse')
    """

    def __init__(self, min_samples_split=2, max_depth=100, n_features=None, criterion='gini'):
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.n_features = n_features
        self.criterion = criterion
        self.root = None

    def fit(self, X, y):
        """
        Build a decision tree from the training set

        Parameters:
        -----------
        X : array-like, shape = [n_samples, n_features]
            Training data
        y : array-like, shape = [n_samples]
            Target values
        """
        self.n_features = X.shape[1] if not self.n_features else min(X.shape[1], self.n_features)
        self.root = self._grow_tree(X, y)

    def _grow_tree(self, X, y, depth=0):
        """Recursively grow the tree"""
        n_samples, n_feats = X.shape
        n_labels = len(np.unique(y))

        # Check stopping criteria
        if (depth >= self.max_depth or n_labels == 1 or n_samples < self.min_samples_split):
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value)

        feat_idxs = np.random.choice(n_feats, self.n_features, replace=False)

        # Find the best split
        best_feature, best_thresh = self._best_split(X, y, feat_idxs)

        # Create child splits
        left_idxs, right_idxs = self._split(X[:, best_feature], best_thresh)
        left = self._grow_tree(X[left_idxs, :], y[left_idxs], depth + 1)
        right = self._grow_tree(X[right_idxs, :], y[right_idxs], depth + 1)

        return Node(best_feature, best_thresh, left, right)

    def _best_split(self, X, y, feat_idxs):
        """Find the best feature and threshold to split on"""
        best_gain = -1
        split_idx, split_threshold = None, None

        for feat_idx in feat_idxs:
            X_column = X[:, feat_idx]
            thresholds = np.unique(X_column)

            for thr in thresholds:
                # Calculate information gain
                gain = self._information_gain(y, X_column, thr)

                if gain > best_gain:
                    best_gain = gain
                    split_idx = feat_idx
                    split_threshold = thr

        return split_idx, split_threshold

    def _information_gain(self, y, X_column, threshold):
        """Calculate information gain from a split"""
        # Parent impurity
        parent_impurity = self._impurity(y)

        # Create children
        left_idxs, right_idxs = self._split(X_column, threshold)

        if len(left_idxs) == 0 or len(right_idxs) == 0:
            return 0

        # Calculate weighted average impurity of children
        n = len(y)
        n_l, n_r = len(left_idxs), len(right_idxs)
        e_l, e_r = self._impurity(y[left_idxs]), self._impurity(y[right_idxs])
        child_impurity = (n_l / n) * e_l + (n_r / n) * e_r

        # Calculate information gain
        information_gain = parent_impurity - child_impurity
        return information_gain

    def _split(self, X_column, split_thresh):
        """Split dataset based on feature and threshold"""
        left_idxs = np.argwhere(X_column <= split_thresh).flatten()
        right_idxs = np.argwhere(X_column > split_thresh).flatten()
        return left_idxs, right_idxs

    def _impurity(self, y):
        """Calculate impurity measure"""
        if self.criterion == 'gini':
            return self._gini(y)
        elif self.criterion == 'entropy':
            return self._entropy(y)
        elif self.criterion == 'mse':
            return self._mse(y)
        else:
            raise ValueError(f"Unknown criterion: {self.criterion}")

    def _gini(self, y):
        """Calculate Gini impurity"""
        m = len(y)
        if m == 0:
            return 0

        class_counts = np.bincount(y)
        probabilities = class_counts / m
        gini = 1 - np.sum(probabilities ** 2)
        return gini

    def _entropy(self, y):
        """Calculate entropy"""
        class_counts = np.bincount(y)
        probabilities = class_counts / len(y)
        entropy = -np.sum([p * np.log2(p) for p in probabilities if p > 0])
        return entropy

    def _mse(self, y):
        """Calculate mean squared error for regression"""
        if len(y) == 0:
            return 0
        mean_y = np.mean(y)
        mse = np.mean((y - mean_y) ** 2)
        return mse

    def _most_common_label(self, y):
        """Get the most common label for classification or mean for regression"""
        if self.criterion == 'mse':
            return np.mean(y)
        else:
            counter = Counter(y)
            value = counter.most_common(1)[0][0]
            return value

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
        return np.array([self._traverse_tree(x, self.root) for x in X])

    def _traverse_tree(self, x, node):
        """Traverse the tree to make a prediction for a single sample"""
        if node.is_leaf_node():
            return node.value

        if x[node.feature] <= node.threshold:
            return self._traverse_tree(x, node.left)
        return self._traverse_tree(x, node.right)

    def print_tree(self, node=None, depth=0):
        """Print the tree structure"""
        if node is None:
            node = self.root

        if node.is_leaf_node():
            print(f"{'  ' * depth}Predict: {node.value}")
        else:
            print(f"{'  ' * depth}Feature {node.feature} <= {node.threshold}")
            print(f"{'  ' * depth}├─ True:")
            self.print_tree(node.left, depth + 1)
            print(f"{'  ' * depth}└─ False:")
            self.print_tree(node.right, depth + 1)


if __name__ == "__main__":
    # Example usage
    from sklearn.datasets import make_classification, make_regression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, mean_squared_error

    # Classification example
    print("Classification Example:")
    X, y = make_classification(n_samples=1000, n_features=4, n_redundant=0, 
                              n_informative=4, n_clusters_per_class=1, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Create and train classifier
    clf = DecisionTree(max_depth=10, criterion='gini')
    clf.fit(X_train, y_train)

    # Make predictions
    predictions = clf.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Classification Accuracy: {accuracy:.4f}")

    # Regression example
    print("\nRegression Example:")
    X, y = make_regression(n_samples=1000, n_features=4, noise=0.1, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Create and train regressor
    reg = DecisionTree(max_depth=10, criterion='mse')
    reg.fit(X_train, y_train)

    # Make predictions
    predictions = reg.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    print(f"Regression MSE: {mse:.4f}")

    # Print a small tree structure
    print("\nSample Tree Structure:")
    small_tree = DecisionTree(max_depth=3, criterion='gini')
    small_tree.fit(X_train[:100], y_train[:100])
    small_tree.print_tree()

"""
Plotting utilities for machine learning models and results.
"""

import numpy as np
import matplotlib.pyplot as plt
from .metrics import confusion_matrix, roc_curve, auc_score


def plot_confusion_matrix(y_true, y_pred, labels=None, target_names=None, 
                         title='Confusion Matrix', cmap=plt.cm.Blues, 
                         normalize=False, figsize=(8, 6)):
    """
    Plot confusion matrix

    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
    labels : array-like, default=None
        Labels to include
    target_names : array-like, default=None
        Display names for labels
    title : str, default='Confusion Matrix'
        Plot title
    cmap : colormap, default=plt.cm.Blues
        Colormap for the plot
    normalize : bool, default=False
        Whether to normalize the confusion matrix
    figsize : tuple, default=(8, 6)
        Figure size
    """
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        cm = np.nan_to_num(cm)  # Replace NaN with 0

    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))

    if target_names is None:
        target_names = [str(label) for label in labels]

    plt.figure(figsize=figsize)
    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar()

    tick_marks = np.arange(len(target_names))
    plt.xticks(tick_marks, target_names, rotation=45)
    plt.yticks(tick_marks, target_names)

    # Add text annotations
    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], fmt),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.show()


def plot_roc_curve(y_true, y_scores, pos_label=1, title='ROC Curve', figsize=(8, 6)):
    """
    Plot ROC curve

    Parameters:
    -----------
    y_true : array-like
        True binary labels
    y_scores : array-like
        Prediction scores
    pos_label : int or str, default=1
        Label of positive class
    title : str, default='ROC Curve'
        Plot title
    figsize : tuple, default=(8, 6)
        Figure size
    """
    fpr, tpr, _ = roc_curve(y_true, y_scores, pos_label=pos_label)
    auc = auc_score(fpr, tpr)

    plt.figure(figsize=figsize)
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
             label='Random classifier')

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.show()


def plot_precision_recall_curve(y_true, y_scores, pos_label=1, 
                               title='Precision-Recall Curve', figsize=(8, 6)):
    """
    Plot Precision-Recall curve

    Parameters:
    -----------
    y_true : array-like
        True binary labels
    y_scores : array-like
        Prediction scores
    pos_label : int or str, default=1
        Label of positive class
    title : str, default='Precision-Recall Curve'
        Plot title
    figsize : tuple, default=(8, 6)
        Figure size
    """
    # Calculate precision and recall for different thresholds
    thresholds = np.unique(y_scores)
    thresholds = np.sort(thresholds)[::-1]  # Sort in descending order

    precisions = []
    recalls = []

    for threshold in thresholds:
        y_pred = (y_scores >= threshold).astype(int)

        tp = np.sum((y_true == pos_label) & (y_pred == pos_label))
        fp = np.sum((y_true != pos_label) & (y_pred == pos_label))
        fn = np.sum((y_true == pos_label) & (y_pred != pos_label))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0

        precisions.append(precision)
        recalls.append(recall)

    plt.figure(figsize=figsize)
    plt.plot(recalls, precisions, color='blue', lw=2)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(title)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.grid(True, alpha=0.3)
    plt.show()


def plot_learning_curve(train_scores, val_scores=None, title='Learning Curve', 
                       xlabel='Epoch', ylabel='Score', figsize=(10, 6)):
    """
    Plot learning curve

    Parameters:
    -----------
    train_scores : array-like
        Training scores
    val_scores : array-like, default=None
        Validation scores
    title : str, default='Learning Curve'
        Plot title
    xlabel : str, default='Epoch'
        X-axis label
    ylabel : str, default='Score'
        Y-axis label
    figsize : tuple, default=(10, 6)
        Figure size
    """
    plt.figure(figsize=figsize)

    epochs = range(1, len(train_scores) + 1)

    plt.plot(epochs, train_scores, 'b-', label='Training Score', linewidth=2)

    if val_scores is not None:
        plt.plot(epochs, val_scores, 'r-', label='Validation Score', linewidth=2)

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


def plot_feature_importance(feature_names, importances, title='Feature Importance', 
                          figsize=(10, 6), max_features=20):
    """
    Plot feature importance

    Parameters:
    -----------
    feature_names : array-like
        Names of features
    importances : array-like
        Feature importance scores
    title : str, default='Feature Importance'
        Plot title
    figsize : tuple, default=(10, 6)
        Figure size
    max_features : int, default=20
        Maximum number of features to display
    """
    # Sort by importance
    indices = np.argsort(importances)[::-1][:max_features]
    sorted_features = [feature_names[i] for i in indices]
    sorted_importances = importances[indices]

    plt.figure(figsize=figsize)
    plt.bar(range(len(sorted_importances)), sorted_importances)
    plt.xticks(range(len(sorted_features)), sorted_features, rotation=45, ha='right')
    plt.xlabel('Features')
    plt.ylabel('Importance')
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_decision_boundary(X, y, model, title='Decision Boundary', 
                          figsize=(10, 8), resolution=100):
    """
    Plot decision boundary for 2D data

    Parameters:
    -----------
    X : array-like, shape = [n_samples, 2]
        2D feature data
    y : array-like
        Labels
    model : object
        Trained model with predict method
    title : str, default='Decision Boundary'
        Plot title
    figsize : tuple, default=(10, 8)
        Figure size
    resolution : int, default=100
        Resolution of the decision boundary mesh
    """
    if X.shape[1] != 2:
        raise ValueError("Decision boundary plotting only works for 2D data")

    # Create a mesh
    h = 0.01  # Step size in the mesh
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))

    # Make predictions on the mesh
    mesh_points = np.c_[xx.ravel(), yy.ravel()]
    Z = model.predict(mesh_points)
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=figsize)

    # Plot the decision boundary
    plt.contourf(xx, yy, Z, alpha=0.4, cmap=plt.cm.RdBu)

    # Plot the data points
    unique_labels = np.unique(y)
    colors = plt.cm.Set1(np.linspace(0, 1, len(unique_labels)))

    for i, label in enumerate(unique_labels):
        mask = y == label
        plt.scatter(X[mask, 0], X[mask, 1], c=[colors[i]], 
                   label=f'Class {label}', alpha=0.8, edgecolors='black')

    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title(title)
    plt.legend()
    plt.show()


def plot_regression_results(y_true, y_pred, title='Regression Results', figsize=(12, 4)):
    """
    Plot regression results

    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values
    title : str, default='Regression Results'
        Plot title
    figsize : tuple, default=(12, 4)
        Figure size
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)

    # Scatter plot: True vs Predicted
    axes[0].scatter(y_true, y_pred, alpha=0.6)
    axes[0].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
    axes[0].set_xlabel('True Values')
    axes[0].set_ylabel('Predicted Values')
    axes[0].set_title('True vs Predicted')

    # Residuals plot
    residuals = y_true - y_pred
    axes[1].scatter(y_pred, residuals, alpha=0.6)
    axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
    axes[1].set_xlabel('Predicted Values')
    axes[1].set_ylabel('Residuals')
    axes[1].set_title('Residuals Plot')

    # Histogram of residuals
    axes[2].hist(residuals, bins=20, alpha=0.7, edgecolor='black')
    axes[2].set_xlabel('Residuals')
    axes[2].set_ylabel('Frequency')
    axes[2].set_title('Residuals Distribution')

    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


def plot_clustering_results(X, labels, centroids=None, title='Clustering Results', figsize=(10, 8)):
    """
    Plot clustering results for 2D data

    Parameters:
    -----------
    X : array-like, shape = [n_samples, 2]
        2D feature data
    labels : array-like
        Cluster labels
    centroids : array-like, default=None
        Cluster centroids
    title : str, default='Clustering Results'
        Plot title
    figsize : tuple, default=(10, 8)
        Figure size
    """
    if X.shape[1] != 2:
        raise ValueError("Clustering plotting only works for 2D data")

    plt.figure(figsize=figsize)

    # Plot data points
    unique_labels = np.unique(labels)
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))

    for i, label in enumerate(unique_labels):
        mask = labels == label
        plt.scatter(X[mask, 0], X[mask, 1], c=[colors[i]], 
                   label=f'Cluster {label}', alpha=0.7, s=50)

    # Plot centroids if provided
    if centroids is not None:
        plt.scatter(centroids[:, 0], centroids[:, 1], 
                   c='red', marker='x', s=200, linewidths=3, label='Centroids')

    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


def plot_model_comparison(models_results, metric_name='Accuracy', title='Model Comparison', 
                         figsize=(10, 6)):
    """
    Plot comparison of multiple models

    Parameters:
    -----------
    models_results : dict
        Dictionary with model names as keys and scores as values
    metric_name : str, default='Accuracy'
        Name of the metric being compared
    title : str, default='Model Comparison'
        Plot title
    figsize : tuple, default=(10, 6)
        Figure size
    """
    model_names = list(models_results.keys())
    scores = list(models_results.values())

    plt.figure(figsize=figsize)
    bars = plt.bar(model_names, scores, alpha=0.7, color='skyblue', edgecolor='navy')

    # Add value labels on bars
    for bar, score in zip(bars, scores):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{score:.3f}', ha='center', va='bottom')

    plt.xlabel('Models')
    plt.ylabel(metric_name)
    plt.title(title)
    plt.xticks(rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Test plotting functions with synthetic data
    print("Testing plotting utilities...")

    # Generate test data
    np.random.seed(42)

    # Binary classification data
    n_samples = 200
    X_class = np.random.randn(n_samples, 2)
    y_class = ((X_class[:, 0] + X_class[:, 1]) > 0).astype(int)
    y_scores = X_class[:, 0] + X_class[:, 1] + np.random.randn(n_samples) * 0.1

    # Regression data
    X_reg = np.linspace(0, 10, 100).reshape(-1, 1)
    y_true_reg = 2 * X_reg.flatten() + 1 + np.random.randn(100) * 0.5
    y_pred_reg = y_true_reg + np.random.randn(100) * 0.3

    # Clustering data
    from sklearn.datasets import make_blobs
    X_cluster, y_cluster = make_blobs(n_samples=150, centers=3, n_features=2, 
                                     random_state=42, cluster_std=1.0)

    print("\n1. Plotting confusion matrix...")
    y_pred_class = (y_scores > np.median(y_scores)).astype(int)
    plot_confusion_matrix(y_class, y_pred_class, target_names=['Class 0', 'Class 1'])

    print("\n2. Plotting ROC curve...")
    plot_roc_curve(y_class, y_scores)

    print("\n3. Plotting learning curve...")
    epochs = range(1, 51)
    train_acc = 0.5 + 0.4 * (1 - np.exp(-np.array(epochs) / 10)) + np.random.randn(50) * 0.02
    val_acc = train_acc - 0.05 + np.random.randn(50) * 0.03
    plot_learning_curve(train_acc, val_acc, ylabel='Accuracy')

    print("\n4. Plotting regression results...")
    plot_regression_results(y_true_reg, y_pred_reg)

    print("\n5. Plotting clustering results...")
    centroids = np.array([[2, 2], [-2, -2], [2, -2]])
    plot_clustering_results(X_cluster, y_cluster, centroids)

    print("\n6. Plotting model comparison...")
    model_results = {
        'Linear Regression': 0.85,
        'Decision Tree': 0.78,
        'Random Forest': 0.92,
        'Neural Network': 0.89
    }
    plot_model_comparison(model_results)

    print("\nAll plotting functions tested successfully!")

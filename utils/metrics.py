"""
Evaluation metrics for machine learning models implemented from scratch.
"""

import numpy as np


def accuracy_score(y_true, y_pred):
    """
    Calculate accuracy score

    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels

    Returns:
    --------
    accuracy : float
        Accuracy score
    """
    return np.mean(y_true == y_pred)


def precision_score(y_true, y_pred, average='binary', labels=None):
    """
    Calculate precision score

    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
    average : str, default='binary'
        Averaging strategy ('binary', 'micro', 'macro', 'weighted')
    labels : array-like, default=None
        Labels to include in calculation

    Returns:
    --------
    precision : float or array
        Precision score(s)
    """
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))

    if average == 'binary':
        if len(labels) != 2:
            raise ValueError("Binary average requires exactly 2 labels")
        label = labels[1]  # Positive class
        tp = np.sum((y_true == label) & (y_pred == label))
        fp = np.sum((y_true != label) & (y_pred == label))
        return tp / (tp + fp) if (tp + fp) > 0 else 0.0

    precisions = []
    for label in labels:
        tp = np.sum((y_true == label) & (y_pred == label))
        fp = np.sum((y_true != label) & (y_pred == label))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        precisions.append(precision)

    precisions = np.array(precisions)

    if average == 'micro':
        tp_sum = np.sum([np.sum((y_true == label) & (y_pred == label)) for label in labels])
        fp_sum = np.sum([np.sum((y_true != label) & (y_pred == label)) for label in labels])
        return tp_sum / (tp_sum + fp_sum) if (tp_sum + fp_sum) > 0 else 0.0
    elif average == 'macro':
        return np.mean(precisions)
    elif average == 'weighted':
        weights = [np.sum(y_true == label) for label in labels]
        return np.average(precisions, weights=weights)
    else:
        return precisions


def recall_score(y_true, y_pred, average='binary', labels=None):
    """
    Calculate recall score

    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
    average : str, default='binary'
        Averaging strategy ('binary', 'micro', 'macro', 'weighted')
    labels : array-like, default=None
        Labels to include in calculation

    Returns:
    --------
    recall : float or array
        Recall score(s)
    """
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))

    if average == 'binary':
        if len(labels) != 2:
            raise ValueError("Binary average requires exactly 2 labels")
        label = labels[1]  # Positive class
        tp = np.sum((y_true == label) & (y_pred == label))
        fn = np.sum((y_true == label) & (y_pred != label))
        return tp / (tp + fn) if (tp + fn) > 0 else 0.0

    recalls = []
    for label in labels:
        tp = np.sum((y_true == label) & (y_pred == label))
        fn = np.sum((y_true == label) & (y_pred != label))
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        recalls.append(recall)

    recalls = np.array(recalls)

    if average == 'micro':
        tp_sum = np.sum([np.sum((y_true == label) & (y_pred == label)) for label in labels])
        fn_sum = np.sum([np.sum((y_true == label) & (y_pred != label)) for label in labels])
        return tp_sum / (tp_sum + fn_sum) if (tp_sum + fn_sum) > 0 else 0.0
    elif average == 'macro':
        return np.mean(recalls)
    elif average == 'weighted':
        weights = [np.sum(y_true == label) for label in labels]
        return np.average(recalls, weights=weights)
    else:
        return recalls


def f1_score(y_true, y_pred, average='binary', labels=None):
    """
    Calculate F1 score

    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
    average : str, default='binary'
        Averaging strategy ('binary', 'micro', 'macro', 'weighted')
    labels : array-like, default=None
        Labels to include in calculation

    Returns:
    --------
    f1 : float or array
        F1 score(s)
    """
    precision = precision_score(y_true, y_pred, average=average, labels=labels)
    recall = recall_score(y_true, y_pred, average=average, labels=labels)

    if isinstance(precision, np.ndarray):
        f1 = np.zeros_like(precision)
        mask = (precision + recall) > 0
        f1[mask] = 2 * precision[mask] * recall[mask] / (precision[mask] + recall[mask])
        return f1
    else:
        return 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0


def confusion_matrix(y_true, y_pred, labels=None):
    """
    Calculate confusion matrix

    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
    labels : array-like, default=None
        Labels to include in matrix

    Returns:
    --------
    cm : array, shape = [n_classes, n_classes]
        Confusion matrix
    """
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))

    n_labels = len(labels)
    label_to_idx = {label: idx for idx, label in enumerate(labels)}

    cm = np.zeros((n_labels, n_labels), dtype=int)

    for true_label, pred_label in zip(y_true, y_pred):
        true_idx = label_to_idx[true_label]
        pred_idx = label_to_idx[pred_label]
        cm[true_idx, pred_idx] += 1

    return cm


def classification_report(y_true, y_pred, labels=None, target_names=None):
    """
    Generate a classification report

    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
    labels : array-like, default=None
        Labels to include in report
    target_names : array-like, default=None
        Display names for labels

    Returns:
    --------
    report : str
        Formatted classification report
    """
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))

    if target_names is None:
        target_names = [str(label) for label in labels]

    # Calculate metrics for each class
    precisions = precision_score(y_true, y_pred, average=None, labels=labels)
    recalls = recall_score(y_true, y_pred, average=None, labels=labels)
    f1s = f1_score(y_true, y_pred, average=None, labels=labels)
    supports = [np.sum(y_true == label) for label in labels]

    # Calculate averages
    macro_precision = np.mean(precisions)
    macro_recall = np.mean(recalls)
    macro_f1 = np.mean(f1s)

    weighted_precision = precision_score(y_true, y_pred, average='weighted', labels=labels)
    weighted_recall = recall_score(y_true, y_pred, average='weighted', labels=labels)
    weighted_f1 = f1_score(y_true, y_pred, average='weighted', labels=labels)

    accuracy = accuracy_score(y_true, y_pred)
    total_support = len(y_true)

    # Format report
    report = f"{'':>15} {'precision':>10} {'recall':>10} {'f1-score':>10} {'support':>10}\n"
    report += "\n"

    for i, (name, precision, recall, f1, support) in enumerate(
        zip(target_names, precisions, recalls, f1s, supports)):
        report += f"{name:>15} {precision:>10.2f} {recall:>10.2f} {f1:>10.2f} {support:>10}\n"

    report += "\n"
    report += f"{'accuracy':>15} {accuracy:>10.2f} {accuracy:>10.2f} {accuracy:>10.2f} {total_support:>10}\n"
    report += f"{'macro avg':>15} {macro_precision:>10.2f} {macro_recall:>10.2f} {macro_f1:>10.2f} {total_support:>10}\n"
    report += f"{'weighted avg':>15} {weighted_precision:>10.2f} {weighted_recall:>10.2f} {weighted_f1:>10.2f} {total_support:>10}\n"

    return report


def mean_squared_error(y_true, y_pred):
    """
    Calculate mean squared error

    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values

    Returns:
    --------
    mse : float
        Mean squared error
    """
    return np.mean((y_true - y_pred) ** 2)


def mean_absolute_error(y_true, y_pred):
    """
    Calculate mean absolute error

    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values

    Returns:
    --------
    mae : float
        Mean absolute error
    """
    return np.mean(np.abs(y_true - y_pred))


def r2_score(y_true, y_pred):
    """
    Calculate R² (coefficient of determination)

    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values

    Returns:
    --------
    r2 : float
        R² score
    """
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0


def roc_curve(y_true, y_scores, pos_label=1):
    """
    Calculate ROC curve points

    Parameters:
    -----------
    y_true : array-like
        True binary labels
    y_scores : array-like
        Prediction scores
    pos_label : int or str, default=1
        Label of positive class

    Returns:
    --------
    fpr : array
        False positive rates
    tpr : array
        True positive rates
    thresholds : array
        Thresholds used
    """
    # Sort by scores in descending order
    desc_score_indices = np.argsort(y_scores, kind="mergesort")[::-1]
    y_scores = y_scores[desc_score_indices]
    y_true = y_true[desc_score_indices]

    # Get unique thresholds
    distinct_value_indices = np.where(np.diff(y_scores))[0]
    threshold_idxs = np.r_[distinct_value_indices, y_true.size - 1]

    thresholds = y_scores[threshold_idxs]

    # Calculate TPR and FPR
    tps = np.cumsum(y_true == pos_label)[threshold_idxs]
    fps = np.cumsum(y_true != pos_label)[threshold_idxs]

    # Add initial point
    tps = np.r_[0, tps]
    fps = np.r_[0, fps]
    thresholds = np.r_[thresholds[0] + 1, thresholds]

    # Calculate rates
    fpr = fps / fps[-1] if fps[-1] != 0 else np.zeros_like(fps)
    tpr = tps / tps[-1] if tps[-1] != 0 else np.zeros_like(tps)

    return fpr, tpr, thresholds


def auc_score(fpr, tpr):
    """
    Calculate Area Under Curve using trapezoidal rule

    Parameters:
    -----------
    fpr : array-like
        False positive rates
    tpr : array-like
        True positive rates

    Returns:
    --------
    auc : float
        Area under the curve
    """
    return np.trapz(tpr, fpr)


def cross_validation_score(model, X, y, cv=5, scoring='accuracy'):
    """
    Perform cross-validation

    Parameters:
    -----------
    model : object
        Model with fit and predict methods
    X : array-like
        Features
    y : array-like
        Labels
    cv : int, default=5
        Number of folds
    scoring : str, default='accuracy'
        Scoring metric

    Returns:
    --------
    scores : array
        Cross-validation scores
    """
    n_samples = len(X)
    fold_size = n_samples // cv
    scores = []

    # Shuffle indices
    indices = np.random.permutation(n_samples)

    for i in range(cv):
        # Create train/test split for this fold
        start_idx = i * fold_size
        end_idx = (i + 1) * fold_size if i < cv - 1 else n_samples

        test_indices = indices[start_idx:end_idx]
        train_indices = np.concatenate([indices[:start_idx], indices[end_idx:]])

        X_train, X_test = X[train_indices], X[test_indices]
        y_train, y_test = y[train_indices], y[test_indices]

        # Train and evaluate
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        if scoring == 'accuracy':
            score = accuracy_score(y_test, y_pred)
        elif scoring == 'f1':
            score = f1_score(y_test, y_pred)
        elif scoring == 'precision':
            score = precision_score(y_test, y_pred)
        elif scoring == 'recall':
            score = recall_score(y_test, y_pred)
        elif scoring == 'mse':
            score = -mean_squared_error(y_test, y_pred)  # Negative for consistency
        elif scoring == 'r2':
            score = r2_score(y_test, y_pred)
        else:
            raise ValueError(f"Unknown scoring metric: {scoring}")

        scores.append(score)

    return np.array(scores)


if __name__ == "__main__":
    # Test the metrics
    print("Testing ML Metrics:")

    # Classification metrics test
    print("\n1. Classification Metrics:")
    y_true = np.array([1, 1, 0, 1, 0, 0, 1, 0])
    y_pred = np.array([1, 0, 0, 1, 0, 1, 1, 0])

    print(f"Accuracy: {accuracy_score(y_true, y_pred):.3f}")
    print(f"Precision: {precision_score(y_true, y_pred):.3f}")
    print(f"Recall: {recall_score(y_true, y_pred):.3f}")
    print(f"F1 Score: {f1_score(y_true, y_pred):.3f}")

    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_true, y_pred)
    print(cm)

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=['Class 0', 'Class 1']))

    # Regression metrics test
    print("\n2. Regression Metrics:")
    y_true_reg = np.array([3.0, -0.5, 2.0, 7.0])
    y_pred_reg = np.array([2.5, 0.0, 2.0, 8.0])

    print(f"MSE: {mean_squared_error(y_true_reg, y_pred_reg):.3f}")
    print(f"MAE: {mean_absolute_error(y_true_reg, y_pred_reg):.3f}")
    print(f"R² Score: {r2_score(y_true_reg, y_pred_reg):.3f}")

    # ROC curve test
    print("\n3. ROC Curve:")
    y_true_roc = np.array([1, 1, 0, 1, 0, 0, 1, 0])
    y_scores = np.array([0.9, 0.8, 0.3, 0.7, 0.2, 0.4, 0.85, 0.1])

    fpr, tpr, thresholds = roc_curve(y_true_roc, y_scores)
    auc = auc_score(fpr, tpr)

    print(f"AUC Score: {auc:.3f}")
    print(f"FPR shape: {fpr.shape}, TPR shape: {tpr.shape}")

    print("\nAll metrics tested successfully!")

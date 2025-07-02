"""
Unit tests for utility functions.
"""

import numpy as np
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, mean_squared_error, mean_absolute_error, 
    r2_score, roc_curve, auc_score
)


class TestMetrics:
    """Test cases for evaluation metrics"""

    def test_accuracy_score(self):
        """Test accuracy score calculation"""
        print("Testing accuracy score...")

        y_true = np.array([1, 1, 0, 1, 0, 0, 1, 0])
        y_pred = np.array([1, 0, 0, 1, 0, 1, 1, 0])

        accuracy = accuracy_score(y_true, y_pred)
        expected_accuracy = 6/8  # 6 correct out of 8

        assert abs(accuracy - expected_accuracy) < 1e-6, \
            f"Expected {expected_accuracy}, got {accuracy}"

        print(f"✓ Accuracy score test passed (Accuracy = {accuracy:.3f})")
        return True

    def test_precision_recall_f1(self):
        """Test precision, recall, and F1 score"""
        print("Testing precision, recall, and F1 score...")

        y_true = np.array([1, 1, 0, 1, 0, 0, 1, 0])
        y_pred = np.array([1, 0, 0, 1, 0, 1, 1, 0])

        # Calculate metrics
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)

        # Manual calculation for verification
        tp = 3  # True positives
        fp = 1  # False positives  
        fn = 1  # False negatives

        expected_precision = tp / (tp + fp)  # 3/4 = 0.75
        expected_recall = tp / (tp + fn)     # 3/4 = 0.75
        expected_f1 = 2 * expected_precision * expected_recall / (expected_precision + expected_recall)

        assert abs(precision - expected_precision) < 1e-6, \
            f"Precision: expected {expected_precision}, got {precision}"
        assert abs(recall - expected_recall) < 1e-6, \
            f"Recall: expected {expected_recall}, got {recall}"
        assert abs(f1 - expected_f1) < 1e-6, \
            f"F1: expected {expected_f1}, got {f1}"

        print(f"✓ Precision/Recall/F1 test passed (P={precision:.3f}, R={recall:.3f}, F1={f1:.3f})")
        return True

    def test_confusion_matrix(self):
        """Test confusion matrix calculation"""
        print("Testing confusion matrix...")

        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 1, 1, 1, 2, 0])

        cm = confusion_matrix(y_true, y_pred)

        # Expected confusion matrix:
        # [[1, 1, 0],   # True class 0: 1 correct, 1 misclassified as 1
        #  [0, 2, 0],   # True class 1: 2 correct
        #  [1, 0, 1]]   # True class 2: 1 correct, 1 misclassified as 0
        expected_cm = np.array([[1, 1, 0], [0, 2, 0], [1, 0, 1]])

        assert np.array_equal(cm, expected_cm), \
            f"Expected:\n{expected_cm}\nGot:\n{cm}"

        print("✓ Confusion matrix test passed")
        return True

    def test_regression_metrics(self):
        """Test regression metrics"""
        print("Testing regression metrics...")

        y_true = np.array([3.0, -0.5, 2.0, 7.0])
        y_pred = np.array([2.5, 0.0, 2.0, 8.0])

        # Test MSE
        mse = mean_squared_error(y_true, y_pred)
        expected_mse = np.mean([(3-2.5)**2, (-0.5-0)**2, (2-2)**2, (7-8)**2])
        assert abs(mse - expected_mse) < 1e-6, f"MSE: expected {expected_mse}, got {mse}"

        # Test MAE
        mae = mean_absolute_error(y_true, y_pred)
        expected_mae = np.mean([0.5, 0.5, 0, 1])
        assert abs(mae - expected_mae) < 1e-6, f"MAE: expected {expected_mae}, got {mae}"

        # Test R²
        r2 = r2_score(y_true, y_pred)
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        expected_r2 = 1 - (ss_res / ss_tot)
        assert abs(r2 - expected_r2) < 1e-6, f"R²: expected {expected_r2}, got {r2}"

        print(f"✓ Regression metrics test passed (MSE={mse:.3f}, MAE={mae:.3f}, R²={r2:.3f})")
        return True

    def test_roc_curve(self):
        """Test ROC curve calculation"""
        print("Testing ROC curve...")

        y_true = np.array([1, 1, 0, 1, 0, 0, 1, 0])
        y_scores = np.array([0.9, 0.8, 0.3, 0.7, 0.2, 0.4, 0.85, 0.1])

        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        auc = auc_score(fpr, tpr)

        # Basic checks
        assert len(fpr) == len(tpr) == len(thresholds), "FPR, TPR, and thresholds must have same length"
        assert fpr[0] == 0.0, "FPR should start at 0"
        assert tpr[0] == 0.0, "TPR should start at 0"
        assert fpr[-1] == 1.0, "FPR should end at 1"
        assert tpr[-1] == 1.0, "TPR should end at 1"
        assert 0 <= auc <= 1, f"AUC should be between 0 and 1, got {auc}"

        print(f"✓ ROC curve test passed (AUC = {auc:.3f})")
        return True

    def test_multiclass_metrics(self):
        """Test multiclass classification metrics"""
        print("Testing multiclass metrics...")

        y_true = np.array([0, 0, 1, 1, 2, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 1, 1, 2, 0, 0, 1, 2])

        # Test macro averaging
        precision_macro = precision_score(y_true, y_pred, average='macro')
        recall_macro = recall_score(y_true, y_pred, average='macro')
        f1_macro = f1_score(y_true, y_pred, average='macro')

        # Test weighted averaging
        precision_weighted = precision_score(y_true, y_pred, average='weighted')
        recall_weighted = recall_score(y_true, y_pred, average='weighted')
        f1_weighted = f1_score(y_true, y_pred, average='weighted')

        # Basic sanity checks
        assert 0 <= precision_macro <= 1, f"Macro precision should be [0,1], got {precision_macro}"
        assert 0 <= recall_macro <= 1, f"Macro recall should be [0,1], got {recall_macro}"
        assert 0 <= f1_macro <= 1, f"Macro F1 should be [0,1], got {f1_macro}"

        assert 0 <= precision_weighted <= 1, f"Weighted precision should be [0,1], got {precision_weighted}"
        assert 0 <= recall_weighted <= 1, f"Weighted recall should be [0,1], got {recall_weighted}"
        assert 0 <= f1_weighted <= 1, f"Weighted F1 should be [0,1], got {f1_weighted}"

        print(f"✓ Multiclass metrics test passed")
        return True


class TestEdgeCases:
    """Test edge cases and error handling"""

    def test_perfect_predictions(self):
        """Test metrics with perfect predictions"""
        print("Testing perfect predictions...")

        y_true = np.array([1, 0, 1, 0, 1])
        y_pred = np.array([1, 0, 1, 0, 1])

        assert accuracy_score(y_true, y_pred) == 1.0
        assert precision_score(y_true, y_pred) == 1.0
        assert recall_score(y_true, y_pred) == 1.0
        assert f1_score(y_true, y_pred) == 1.0

        print("✓ Perfect predictions test passed")
        return True

    def test_worst_predictions(self):
        """Test metrics with worst possible predictions"""
        print("Testing worst predictions...")

        y_true = np.array([1, 1, 1, 1, 1])
        y_pred = np.array([0, 0, 0, 0, 0])

        assert accuracy_score(y_true, y_pred) == 0.0
        assert precision_score(y_true, y_pred) == 0.0
        assert recall_score(y_true, y_pred) == 0.0
        assert f1_score(y_true, y_pred) == 0.0

        print("✓ Worst predictions test passed")
        return True

    def test_constant_predictions(self):
        """Test metrics with constant true values"""
        print("Testing constant predictions...")

        # All true values are the same
        y_true = np.array([1, 1, 1, 1, 1])
        y_pred = np.array([1, 1, 0, 1, 0])

        # Should handle this gracefully
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)

        assert 0 <= accuracy <= 1
        assert 0 <= precision <= 1
        assert 0 <= recall <= 1

        print("✓ Constant predictions test passed")
        return True

    def test_empty_arrays(self):
        """Test behavior with edge case arrays"""
        print("Testing edge cases...")

        # Test single element arrays
        y_true_single = np.array([1])
        y_pred_single = np.array([1])

        assert accuracy_score(y_true_single, y_pred_single) == 1.0

        # Test regression with zero variance
        y_true_reg = np.array([5.0, 5.0, 5.0])
        y_pred_reg = np.array([5.0, 5.0, 5.0])

        assert mean_squared_error(y_true_reg, y_pred_reg) == 0.0
        assert mean_absolute_error(y_true_reg, y_pred_reg) == 0.0

        print("✓ Edge cases test passed")
        return True


def run_all_tests():
    """Run all utility tests"""
    print("Running Utilities Test Suite")
    print("=" * 50)

    test_classes = [
        TestMetrics(),
        TestEdgeCases()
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
        print("🎉 All utility tests passed!")
    else:
        print(f"❌ {total_tests - passed_tests} tests failed")

    return passed_tests == total_tests


if __name__ == "__main__":
    run_all_tests()

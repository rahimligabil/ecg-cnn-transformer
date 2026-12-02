import numpy as np
import pytest
from src.metrics import calculate_metrics, choose_thresholds


def test_perfect_multilabel_metrics():
    y = np.tile([[1, 0, 1, 0, 1], [0, 1, 0, 1, 0]], (5, 1))
    p = y * 0.8 + 0.1
    result = calculate_metrics(y, p)
    for key in ['macro_auroc', 'micro_auroc', 'macro_f1', 'micro_f1', 'macro_auprc', 'macro_specificity']:
        assert result[key] == 1
    assert result['per_class']['MI']['confusion_matrix'] == [[5, 0], [0, 5]]


def test_undefined_metrics_are_explicit_null():
    result = calculate_metrics(np.zeros((3, 5)), np.zeros((3, 5)))
    assert result['macro_auroc'] is None
    assert result['macro_auprc'] is None
    assert result['per_class']['MI']['recall'] is None
    assert choose_thresholds(np.zeros((3, 5)), np.zeros((3, 5))) == [0.5] * 5


def test_validation_threshold_f1_selection():
    y = np.tile([[0], [1], [1], [0]], (1, 5))
    p = np.tile([[0.05], [0.20], [0.40], [0.1]], (1, 5))
    thresholds = choose_thresholds(y, p)
    np.testing.assert_allclose(thresholds, [0.2] * 5)
    assert calculate_metrics(y, p, thresholds)['macro_f1'] == 1
    assert calculate_metrics(y, p)['macro_f1'] == 0


def test_invalid_metrics():
    with pytest.raises(ValueError):
        calculate_metrics(np.zeros((3, 5)), np.full((3, 5), np.nan))

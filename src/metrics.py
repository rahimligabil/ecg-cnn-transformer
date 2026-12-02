"""Multi-label metrics with explicit undefined-class handling."""
import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, roc_auc_score)
from src.dataset import CLASSES


def validate_arrays(y, probabilities):
    y, probabilities = np.asarray(y), np.asarray(probabilities)
    if y.ndim != 2 or y.shape[1] != 5 or y.shape != probabilities.shape or len(y) == 0:
        raise ValueError('Expected nonempty matching [records,5] arrays')
    if not np.isin(y, [0, 1]).all() or not np.isfinite(probabilities).all():
        raise ValueError('Invalid targets or probabilities')
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError('Probabilities must be within [0,1]')
    return y, probabilities


def choose_thresholds(y, probabilities, *, split='validation'):
    if split != 'validation':
        raise ValueError('Classification thresholds must be selected on validation data only')
    y, probabilities = validate_arrays(y, probabilities)
    thresholds = []
    for index in range(5):
        if len(np.unique(y[:, index])) < 2:
            thresholds.append(0.5)
            continue
        precision, recall, candidates = precision_recall_curve(y[:, index], probabilities[:, index])
        f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
        thresholds.append(float(candidates[np.argmax(f1)]))
    return thresholds


def mean_defined(values):
    valid = [v for v in values if v is not None]
    return float(np.mean(valid)) if valid else None


def calculate_metrics(y, probabilities, thresholds=0.5):
    y, probabilities = validate_arrays(y, probabilities)
    thresholds = np.asarray(thresholds)
    if thresholds.shape not in [(), (5,)] or not np.isfinite(thresholds).all() or ((thresholds < 0) | (thresholds > 1)).any():
        raise ValueError('Expected one threshold or five probabilities')
    prediction = probabilities >= thresholds
    per_class = {}
    for index, name in enumerate(CLASSES):
        actual, prob, predicted = y[:, index], probabilities[:, index], prediction[:, index]
        tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel().tolist()
        both = len(np.unique(actual)) == 2
        divide = lambda a, b: float(a / b) if b else None
        per_class[name] = {'auroc': float(roc_auc_score(actual, prob)) if both else None,
                           'auprc': float(average_precision_score(actual, prob)) if actual.sum() else None,
                           'f1': divide(2 * tp, 2 * tp + fp + fn),
                           'precision': divide(tp, tp + fp), 'recall': divide(tp, tp + fn),
                           'sensitivity': divide(tp, tp + fn), 'specificity': divide(tn, tn + fp),
                           'support': int(actual.sum()), 'confusion_matrix': [[tn, fp], [fn, tp]]}
    result = {'records': len(y), 'per_class': per_class,
              'undefined_policy': 'null for undefined rates; macro averages use defined classes'}
    for key in ['auroc', 'auprc', 'f1', 'precision', 'recall', 'sensitivity', 'specificity']:
        result[f'macro_{key}'] = mean_defined([c[key] for c in per_class.values()])
    result['micro_auroc'] = float(roc_auc_score(y.ravel(), probabilities.ravel())) if len(np.unique(y)) == 2 else None
    result['micro_f1'] = float(f1_score(y, prediction, average='micro', zero_division=0)) if (y.sum() + prediction.sum()) else None
    return result

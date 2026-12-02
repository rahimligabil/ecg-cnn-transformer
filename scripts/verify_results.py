"""Independent AUROC, average precision and confusion-count verification."""
import numpy as np
from scipy.stats import rankdata
from src.dataset import CLASSES


def independent_metrics(y, p, thresholds=0.5):
    """No sklearn or project metric helpers: rank-sum AUC, grouped-score AP."""
    y, p = np.asarray(y, dtype=int), np.asarray(p)
    pred = p >= np.asarray(thresholds)
    divide = lambda a, b: float(a / b) if b else None
    def auc(a, scores):
        positives, negatives = a.sum(), len(a) - a.sum()
        if not positives or not negatives:
            return None
        ranks = rankdata(scores, method='average')
        return float((ranks[a == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))
    def ap(a, scores):
        if not a.sum():
            return None
        order = np.argsort(-scores, kind='stable')
        labels, scores = a[order], scores[order]
        ends = np.r_[np.flatnonzero(np.diff(scores) != 0), len(scores) - 1]
        tp = np.cumsum(labels)[ends]
        return float(np.sum(np.diff(np.r_[0, tp]) / a.sum() * tp / (ends + 1)))
    classes = {}
    for c, name in enumerate(CLASSES):
        a, b = y[:, c].astype(bool), pred[:, c]
        tp, fp, fn, tn = [int(mask.sum()) for mask in [a & b, ~a & b, a & ~b, ~a & ~b]]
        classes[name] = {'auroc': auc(y[:, c], p[:, c]), 'auprc': ap(y[:, c], p[:, c]),
                         'f1': divide(2 * tp, 2 * tp + fp + fn), 'precision': divide(tp, tp + fp),
                         'recall': divide(tp, tp + fn), 'sensitivity': divide(tp, tp + fn),
                         'specificity': divide(tn, tn + fp), 'support': int(a.sum()),
                         'confusion_matrix': [[tn, fp], [fn, tp]]}
    result = {'records': len(y), 'per_class': classes}
    for metric in ['auroc', 'auprc', 'f1', 'precision', 'recall', 'sensitivity', 'specificity']:
        values = [row[metric] for row in classes.values() if row[metric] is not None]
        result['macro_' + metric] = float(np.mean(values)) if values else None
    result['micro_auroc'] = auc(y.ravel(), p.ravel())
    result['micro_f1'] = divide(2 * int((y.astype(bool) & pred).sum()), int(y.sum() + pred.sum()))
    return result


def assert_metrics_match(actual, expected):
    differences = []
    def compare(left, right):
        for key, value in left.items():
            other = right[key]
            if isinstance(value, dict):
                compare(value, other)
            elif value is None:
                assert other is None
            else:
                np.testing.assert_allclose(value, other, rtol=0, atol=1e-12)
                differences.append(float(np.max(np.abs(np.asarray(value) - np.asarray(other)))))
    compare(actual, expected)
    return max(differences, default=0.)

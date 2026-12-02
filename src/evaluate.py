"""Select thresholds on validation, then evaluate the frozen model on fold 10."""
import argparse
import hashlib
from datetime import datetime, timezone
import json
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR', str(Path('.tmp/matplotlib').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_curve, roc_curve
from src.dataset import CLASSES, ECGDataset
from src.inference import load_model
from src.metrics import calculate_metrics, choose_thresholds
from src.train import loader, predict
from src.utils import save_json, seed_all


def evaluation_figures(y, probabilities, metrics, output, history):
    figures = output / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for index, name in enumerate(CLASSES):
        if len(np.unique(y[:, index])) == 2:
            fpr, tpr, _ = roc_curve(y[:, index], probabilities[:, index])
            axes[0].plot(fpr, tpr, label=f'{name}: {metrics["per_class"][name]["auroc"]:.3f}')
        if y[:, index].sum():
            precision, recall, _ = precision_recall_curve(y[:, index], probabilities[:, index])
            axes[1].plot(recall, precision, label=name)
    axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.3)
    for ax, x, title in zip(axes, ['False positive rate', 'Recall'], ['Held-out ROC', 'Held-out precision–recall']):
        ax.set(xlabel=x, ylabel='True positive rate' if ax is axes[0] else 'Precision', title=title)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / 'roc_pr.png', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 5, figsize=(15, 3))
    for ax, name in zip(axes, CLASSES):
        matrix = np.asarray(metrics['per_class'][name]['confusion_matrix'])
        ax.imshow(matrix, cmap='Blues')
        ax.grid(False)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(matrix[i, j]), ha='center', va='center',
                         color='white' if matrix[i, j] > matrix.max() * 0.5 else 'black')
        ax.set(title=name, xlabel='Predicted', ylabel='Actual', xticks=[0, 1], yticks=[0, 1])
    fig.suptitle('Validation-selected thresholds; test set')
    fig.tight_layout()
    fig.savefig(figures / 'confusion_matrices.png', dpi=160)
    plt.close(fig)
    history = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history.epoch, history.train_loss, label='Train')
    axes[0].plot(history.epoch, history.validation_loss, label='Validation')
    axes[0].set(xlabel='Epoch', ylabel='Weighted BCE', title='Training history')
    axes[0].legend()
    axes[1].plot(history.epoch, history.validation_macro_auroc)
    axes[1].set(xlabel='Epoch', ylabel='Macro-AUROC', title='Validation model selection')
    fig.tight_layout()
    fig.savefig(figures / 'training_curves.png', dpi=160)
    plt.close(fig)
    frame = pd.DataFrame(metrics['per_class']).T[['auroc', 'auprc', 'f1']]
    ax = frame.plot.bar(figsize=(8, 4), ylim=(0, 1), rot=0, title='Test performance by diagnostic superclass')
    ax.figure.tight_layout()
    ax.figure.savefig(figures / 'per_class_performance.png', dpi=160)
    plt.close(ax.figure)


def evaluate(checkpoint):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, saved = load_model(checkpoint, device)
    config = saved['config']
    role = config.get('experiment', {}).get('role')
    if role == 'refinement':
        raise ValueError('Refinement candidates may only be evaluated on validation')
    if role == 'final':
        from scripts.refine_experiments import verify_evaluation_lock
        verify_evaluation_lock(config)
    seed_all(config['seed'])
    output = Path(config['output_dir'])
    summary = json.loads((output / 'training_summary.json').read_text())
    if summary['status'] not in ['finished', 'early_stopped']:
        raise ValueError('Finish validation-based training before evaluating the test set')
    val_data = ECGDataset(config['cache_dir'], 'validation')
    current_preprocessing = json.loads((Path(config['cache_dir']) / 'preprocessing.json').read_text())
    if saved['preprocessing'] != current_preprocessing:
        raise ValueError('Checkpoint and evaluation cache preprocessing differ')
    y_val, p_val, _ = predict(model, loader(val_data, saved['batch_size']), device)
    thresholds = choose_thresholds(y_val, p_val)
    digest = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    threshold_artifact = {'thresholds': thresholds, 'classes': CLASSES, 'selection_split': 'validation_fold_9',
                           'objective': 'per-class maximum F1; lowest probability breaks ties',
                           'checkpoint_epoch': saved['epoch'], 'checkpoint_sha256': digest,
                           'preprocessing_fingerprint': saved['preprocessing']['fingerprint']}
    if role == 'final':
        locked = json.loads((output / 'thresholds.json').read_text())
        if locked != threshold_artifact:
            raise ValueError('Recomputed validation thresholds differ from locked thresholds; abort before test access')
    else:
        save_json(output / 'thresholds.json', threshold_artifact)
    # No test loader is created until the checkpoint and thresholds are frozen.
    test_data = ECGDataset(config['cache_dir'], 'test')
    y_test, p_test, _ = predict(model, loader(test_data, saved['batch_size']), device)
    results = {'checkpoint_epoch': saved['epoch'], 'checkpoint_sha256': digest,
               'evaluated_utc': datetime.now(timezone.utc).isoformat(),
               'study_scope': 'follow-up on previously observed fold 10' if role == 'final' else 'original/manual evaluation',
               'label_order': CLASSES, 'thresholds': thresholds,
               'validation_default': calculate_metrics(y_val, p_val),
               'validation_selected': calculate_metrics(y_val, p_val, thresholds),
               'test_default': calculate_metrics(y_test, p_test),
               'test_selected': calculate_metrics(y_test, p_test, thresholds)}
    save_json(output / 'metrics.json', results)
    private = output / 'predictions'
    private.mkdir(exist_ok=True)
    np.savez_compressed(private / 'test.npz', targets=y_test, probabilities=p_test,
                         ecg_ids=test_data.metadata.iloc[test_data.indices].ecg_id.to_numpy())
    np.savez_compressed(private / 'validation.npz', targets=y_val, probabilities=p_val)
    pd.DataFrame(results['test_selected']['per_class']).T.to_csv(output / 'per_class_metrics.csv')
    error_summary = {}
    predicted = p_test >= np.asarray(thresholds)
    for index, name in enumerate(CLASSES):
        errors = {}
        for label, mask in {
            'false_positive': (predicted[:, index] == 1) & (y_test[:, index] == 0),
            'false_negative': (predicted[:, index] == 0) & (y_test[:, index] == 1),
            'true_positive': (predicted[:, index] == 1) & (y_test[:, index] == 1)}.items():
            errors[label] = {'count': int(mask.sum()),
                             'mean_probability': float(p_test[mask, index].mean()) if mask.any() else None}
        error_summary[name] = errors
    save_json(output / 'error_analysis.json', error_summary)
    evaluation_figures(y_test, p_test, results['test_selected'], output,
                       pd.read_csv(output / 'training_history.csv').to_dict('records'))
    # Representative model errors: anonymous within-split indices, no patient metadata.
    x_axis = np.arange(1000) / 100
    fig, axes = plt.subplots(3, 1, figsize=(11, 7))
    masks = [('Correct label vector', np.all(predicted == y_test, axis=1)),
             ('At least one false positive', np.any(predicted & (y_test == 0), axis=1)),
             ('At least one false negative', np.any(~predicted & (y_test == 1), axis=1))]
    for ax, (label, mask) in zip(axes, masks):
        candidates = np.flatnonzero(mask)
        if not len(candidates):
            ax.set_title(f'{label}: no examples')
            continue
        sample = int(candidates[0])
        signal, _ = test_data[sample]
        ax.plot(x_axis, signal[1].numpy(), linewidth=0.7)
        true_names = ','.join(np.asarray(CLASSES)[y_test[sample].astype(bool)])
        pred_names = ','.join(np.asarray(CLASSES)[predicted[sample]])
        ax.set(title=f'{label} | actual: {true_names} | predicted: {pred_names}', ylabel='Normalized II', xlabel='Time (s)')
    fig.tight_layout()
    fig.savefig(output / 'figures' / 'prediction_examples.png', dpi=160)
    plt.close(fig)
    print(json.dumps({key: results[key]['macro_auroc'] for key in ['validation_default', 'test_default']}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='checkpoints/best.pt')
    evaluate(parser.parse_args().checkpoint)

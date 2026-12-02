"""Follow-up experiment aggregation, descriptive subgroup analysis and plots."""
import argparse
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
from scripts.verify_results import independent_metrics, assert_metrics_match
from scripts.refine_experiments import SEEDS, sha256, verify_evaluation_lock
from src.augmentation import augment_batch
from src.dataset import CLASSES, ECGDataset
from src.metrics import calculate_metrics, mean_defined
from src.utils import read_config, load_checkpoint, save_json
from src.inference import load_model
from src.train import loader, predict


def aggregate_metrics(rows):
    if len(rows) != 3 or {row['seed'] for row in rows} != {42, 123, 2026}:
        raise ValueError('Aggregate exactly the three predeclared independent seeds')
    metrics = ['macro_auroc', 'micro_auroc', 'macro_auprc', 'macro_f1', 'micro_f1',
               'macro_precision', 'macro_recall', 'macro_specificity']
    output = {}
    for name in metrics:
        values = np.asarray([row[name] for row in rows], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError('Undefined aggregate metric')
        output[name] = {'mean': float(values.mean()), 'sample_std': float(values.std(ddof=1)),
                         'n_seeds': len(values)}
    return output


def subgroup_metrics(y, p, thresholds, mask):
    supports = y[mask].sum(0).astype(int)
    n = int(mask.sum())
    result = {'records': n, 'positive_support': dict(zip(CLASSES, supports.tolist())),
               'min_positive_and_negative_support': 20, 'per_class': {}, 'eligible_classes': []}
    if not n:
        result.update(macro_auroc=None, macro_auprc=None, macro_f1=None)
        return result
    metrics = calculate_metrics(y[mask], p[mask], thresholds)
    for name, row in metrics['per_class'].items():
        eligible = row['support'] >= 20 and n - row['support'] >= 20
        row['eligible'] = eligible
        if eligible:
            result['eligible_classes'].append(name)
        else:
            for key in ['auroc', 'auprc', 'f1', 'precision', 'recall', 'sensitivity', 'specificity']:
                row[key] = None
        result['per_class'][name] = row
    for key in ['auroc', 'auprc', 'f1']:
        result['macro_' + key] = mean_defined([row[key] for row in result['per_class'].values()])
    return result


def analyze(experiment_root='experiments'):
    output = Path(experiment_root)
    figures = output / 'figures'
    figures.mkdir(exist_ok=True)
    baseline = json.loads(Path('results/metrics.json').read_text())
    selected_rows, default_rows, class_rows, performance_rows, subgroup_rows, independent = [], [], [], [], [], {}
    histories = {}
    for seed in SEEDS:
        config = read_config(output / f'final/seed{seed}/config.yaml')
        verify_evaluation_lock(config)
        path = Path(config['output_dir'])
        saved = json.loads((path / 'metrics.json').read_text())
        summary = json.loads((path / 'training_summary.json').read_text())
        compute = json.loads((path / 'computational_performance.json').read_text())
        history = pd.read_csv(path / 'training_history.csv')
        histories[seed] = history
        assert history.records_seen.eq(17084).all() and history.unique_records_seen.eq(17084).all()
        assert history.batches.eq(134).all()
        assert (history.optimizer_updates + history.amp_skipped_updates).eq(134).all()
        assert summary['optimizer_updates'] == int(history.optimizer_updates.sum())
        last = load_checkpoint(Path(config['checkpoint_dir']) / 'last.pt')
        assert {int(s['step']) for s in last['optimizer']['state'].values()} == {summary['optimizer_updates']}
        assert summary['best_epoch'] == int(history.loc[history.validation_macro_auroc.idxmax(), 'epoch'])
        independent[str(seed)] = {}
        for split in ['validation', 'test']:
            predictions = np.load(path / f'predictions/{split}.npz')
            for name, threshold in [('default', .5), ('selected', saved['thresholds'])]:
                value = independent_metrics(predictions['targets'], predictions['probabilities'], threshold)
                independent[str(seed)][split + '_' + name] = assert_metrics_match(value, saved[split + '_' + name])
        val = np.load(path / 'predictions/validation.npz')
        # Independent brute force confirmation of validation F1 threshold choice.
        for c in range(5):
            scores = []
            for threshold in np.unique(val['probabilities'][:, c]):
                pred = val['probabilities'][:, c] >= threshold
                truth = val['targets'][:, c].astype(bool)
                tp, fp, fn = int((truth & pred).sum()), int((~truth & pred).sum()), int((truth & ~pred).sum())
                scores.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.)
            best = float(np.unique(val['probabilities'][:, c])[np.argmax(scores)])
            assert abs(best - saved['thresholds'][c]) < 1e-6
        selected_rows.append({'seed': seed, **{k: saved['test_selected'][k] for k in ['macro_auroc', 'micro_auroc', 'macro_auprc', 'macro_f1', 'micro_f1', 'macro_precision', 'macro_recall', 'macro_specificity']}})
        default_rows.append({'seed': seed, **{k: saved['test_default'][k] for k in selected_rows[-1] if k != 'seed'}})
        performance_rows.append({'seed': seed, **{k: summary[k] for k in ['completed_epochs', 'best_epoch', 'training_seconds', 'optimizer_updates', 'peak_gpu_allocated_bytes', 'peak_gpu_reserved_bytes']},
                                 'amp_skipped_updates': int(history.amp_skipped_updates.sum()),
                                 'checkpoint_bytes': compute['checkpoint_bytes'],
                                 'single_latency_ms': compute['inference'][0]['median_latency_ms'],
                                 'batch_latency_ms': compute['inference'][1]['median_latency_ms'],
                                 'throughput_records_s': compute['inference'][1]['records_per_second_at_median'],
                                 'end_to_end_latency_ms': compute['end_to_end']['median_latency_ms']})
        for c, name in enumerate(CLASSES):
            for threshold_kind in ['default', 'selected']:
                row = saved['test_' + threshold_kind]['per_class'][name]
                tn, fp = row['confusion_matrix'][0]
                fn, tp = row['confusion_matrix'][1]
                class_rows.append({'seed': seed, 'class': name, 'threshold_kind': threshold_kind,
                    'threshold': saved['thresholds'][c] if threshold_kind == 'selected' else .5,
                    **{key: row[key] for key in ['auroc', 'auprc', 'f1', 'precision', 'sensitivity', 'specificity', 'support']},
                    'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp})
        test = np.load(path / 'predictions/test.npz')
        dataset = ECGDataset(config['cache_dir'], 'test')
        metadata = dataset.metadata.iloc[dataset.indices].reset_index(drop=True)
        np.testing.assert_array_equal(test['ecg_ids'], metadata.ecg_id)
        np.testing.assert_array_equal(test['targets'], dataset.y[dataset.indices])
        groups = {'sex_male_0': metadata.sex.eq(0), 'sex_female_1': metadata.sex.eq(1),
                  'sex_missing_other': ~metadata.sex.isin([0, 1]),
                  'age_under40': metadata.age.lt(40), 'age40_59': metadata.age.between(40, 59),
                  'age60_79': metadata.age.between(60, 79), 'age80_89': metadata.age.between(80, 89),
                  'age_over89_deidentified': metadata.age.gt(89), 'age_missing': metadata.age.isna()}
        subgroup = {name: subgroup_metrics(test['targets'], test['probabilities'], saved['thresholds'], mask.to_numpy())
                     for name, mask in groups.items()}
        save_json(path / 'subgroup_metrics.json', subgroup)
        for name, group in subgroup.items():
            subgroup_rows.append({'seed': seed, 'group': name, 'records': group['records'],
                'eligible_classes': ','.join(group['eligible_classes']),
                **{k: group[k] for k in ['macro_auroc', 'macro_auprc', 'macro_f1']},
                **{'positive_' + c: value for c, value in group['positive_support'].items()}})
    selected, default = aggregate_metrics(selected_rows), aggregate_metrics(default_rows)
    save_json(output / 'final/aggregate_metrics.json', {'selected': selected, 'default': default,
        'interpretation': 'Sample SD over three independently trained seeds, ddof=1; not patient confidence intervals',
        'baseline_selected': baseline['test_selected'], 'runs_selected': selected_rows, 'runs_default': default_rows})
    save_json(output / 'final/independent_metric_verification.json', {'status': 'passed', 'maximum_absolute_differences': independent,
              'thresholds_independently_bruteforced_on_validation': True, 'coverage_and_adamw_counters_verified': True})
    pd.DataFrame(selected_rows).to_csv(output / 'final/seed_metrics_selected.csv', index=False)
    pd.DataFrame(default_rows).to_csv(output / 'final/seed_metrics_default.csv', index=False)
    pd.DataFrame(performance_rows).to_csv(output / 'final/computational_comparison.csv', index=False)
    classes = pd.DataFrame(class_rows)
    classes.to_csv(output / 'final/class_error_analysis.csv', index=False)
    classes.groupby(['class', 'threshold_kind'])[['auroc', 'auprc', 'f1', 'precision', 'sensitivity', 'specificity']].agg(['mean', 'std']).to_csv(output / 'final/class_aggregate.csv')
    pd.DataFrame(subgroup_rows).to_csv(output / 'final/subgroup_comparison.csv', index=False)
    plt.style.use('seaborn-v0_8-whitegrid')
    original_history = pd.read_csv('results/training_history.csv')
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, name, history in zip(axes.ravel(), ['Original', *[f'Final seed {s}' for s in SEEDS]], [original_history, *histories.values()]):
        ax.plot(history.epoch, history.train_loss, label='Training objective')
        ax.plot(history.epoch, history.validation_loss, label='Validation BCE')
        if 'train_eval_loss' in history:
            ax.plot(history.epoch, history.train_eval_loss, label='Clean training BCE', linestyle='--')
        ax.set(title=name, xlabel='Epoch', ylabel='BCE (weighting per run config)')
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figures / 'overfitting_comparison.png', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].plot(original_history.epoch, original_history.validation_macro_auroc, 'k--', label='Original')
    for seed, history in histories.items():
        axes[0].plot(history.epoch, history.validation_macro_auroc, label=str(seed))
        axes[1].plot(history.epoch, history.train_eval_macro_auroc - history.validation_macro_auroc, label=str(seed))
        axes[2].plot(history.epoch, history.learning_rate_used, label=str(seed))
    for ax, title, ylabel in zip(axes, ['Validation trajectories', 'Clean train minus validation', 'Learning rate used'], ['Macro-AUROC', 'Macro-AUROC gap', 'Learning rate']):
        ax.set(title=title, xlabel='Epoch', ylabel=ylabel)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / 'seed_stability.png', dpi=160)
    plt.close(fig)
    table = pd.read_csv(output / 'refinement_comparison.csv')
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(table.id, table.validation_macro_auroc, color='#286b89')
    ax.axvline(baseline['validation_default']['macro_auroc'], color='black', linestyle='--', label='Original validation')
    ax.set(xlim=(min(table.validation_macro_auroc.min(), .9) - .005, 1.), xlabel='Validation macro-AUROC', title='Predeclared validation-only configurations')
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / 'refinement_comparison.png', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, key, title in zip(axes, ['macro_auroc', 'macro_auprc', 'macro_f1'], ['Test macro-AUROC', 'Test macro-AUPRC', 'Test macro-F1']):
        values = [baseline['test_selected'][key], *[row[key] for row in selected_rows]]
        ax.bar(['Original', '42', '123', '2026'], values, color=['#777777', '#286b89', '#3b9686', '#bb8a4c'])
        ax.set(title=title, ylim=(0, 1))
        ax.axhline(selected[key]['mean'], color='black', linestyle='--', label='Final mean')
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figures / 'original_vs_refined.png', dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    subset = classes.loc[classes.threshold_kind.eq('selected')]
    grouped = subset.groupby('class').f1.agg(['mean', 'std']).reindex(CLASSES)
    ax.bar(CLASSES, grouped['mean'], yerr=grouped['std'], capsize=4)
    ax.set(title='Final test F1: mean ± sample SD across seeds', ylabel='F1', ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(figures / 'class_seed_performance.png', dpi=160)
    plt.close(fig)
    print(json.dumps(selected, indent=2))


def augmentation_figure():
    dataset = ECGDataset('data/cache', 'train')
    x, _ = dataset[0]
    prep = json.loads(Path('data/cache/preprocessing.json').read_text())
    config = read_config('experiments/refinement/c04_augmentation/config.yaml')['augmentation']
    config['probability'] = 1.  # visualize all mild transforms; actual training probability is 0.5 each
    augmented = augment_batch(x.unsqueeze(0), prep, config, generator=torch.Generator().manual_seed(42))[0]
    mean = np.asarray(prep['normalization']['mean'])[:, None]
    std = np.asarray(prep['normalization']['std'])[:, None]
    raw, changed = x.numpy() * std + mean, augmented.numpy() * std + mean
    fig, axes = plt.subplots(3, 1, figsize=(12, 8))
    for ax, lead, name in zip(axes, [0, 1, 7], ['I', 'II', 'V2']):
        ax.plot(np.arange(1000) / 100, raw[lead], label='Filtered original', linewidth=.8)
        ax.plot(np.arange(1000) / 100, changed[lead], label='Augmented', linewidth=.8, alpha=.8)
        ax.set(title=name, xlabel='Time (s)', ylabel='mV')
        ax.legend(fontsize=8)
    fig.suptitle('Real training ECG; conservative scale, shared time shift and electrode noise')
    fig.tight_layout()
    Path('experiments/figures').mkdir(exist_ok=True)
    fig.savefig('experiments/figures/augmentation_examples.png', dpi=160)
    plt.close(fig)


def baseline_clean_evaluation():
    """Retrospective clean-train/validation gaps at the two retained checkpoints."""
    result = {'scope': 'Retrospective evaluation at original best/last checkpoints; not original per-epoch logs'}
    for label in ['best', 'last']:
        model, saved = load_model(f'experiments/baseline/checkpoints/{label}.pt', 'cuda')
        training = ECGDataset(saved['config']['cache_dir'], 'train')
        positive = training.y[training.indices].sum(0)
        weights = torch.as_tensor((len(training) - positive) / positive, device='cuda')
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=weights)
        checkpoint_metrics = {'epoch': saved['epoch']}
        for split in ['train', 'validation']:
            dataset = training if split == 'train' else ECGDataset(saved['config']['cache_dir'], split)
            y, p, loss = predict(model, loader(dataset, saved['batch_size']), torch.device('cuda'), criterion)
            checkpoint_metrics[split] = {'bce': loss, 'macro_auroc': calculate_metrics(y, p)['macro_auroc']}
        result[label] = checkpoint_metrics
    save_json('experiments/baseline/clean_checkpoint_evaluation.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--augmentation-only', action='store_true')
    parser.add_argument('--baseline-clean-only', action='store_true')
    parser.add_argument('--experiment-root', default='experiments')
    args = parser.parse_args()
    if args.augmentation_only:
        augmentation_figure()
    elif args.baseline_clean_only:
        baseline_clean_evaluation()
    else:
        analyze(args.experiment_root)

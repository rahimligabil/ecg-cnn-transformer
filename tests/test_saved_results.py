"""Verify recorded scientific evidence and reproduction setup without training."""
import json
from pathlib import Path
import shutil
import numpy as np
from scripts.analyze_refinement import aggregate_metrics
import scripts.refine_experiments as workflow
from src.utils import read_config, fingerprint


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def test_saved_three_seed_statistics_and_confusion_rates():
    saved = read('experiments/final/aggregate_metrics.json')
    baseline = read('results/metrics.json')
    assert saved['baseline_selected'] == baseline['test_selected']
    for policy in ['selected', 'default']:
        rows = []
        for seed in workflow.SEEDS:
            result = read(f'experiments/final/seed{seed}/results/metrics.json')['test_' + policy]
            rows.append({'seed': seed, **{key: result[key] for key in saved[policy]}})
            for record in result['per_class'].values():
                (tn, fp), (fn, tp) = record['confusion_matrix']
                np.testing.assert_allclose(record['f1'], 2 * tp / (2 * tp + fp + fn), atol=1e-12)
                np.testing.assert_allclose(record['precision'], tp / (tp + fp), atol=1e-12)
                np.testing.assert_allclose(record['sensitivity'], tp / (tp + fn), atol=1e-12)
                np.testing.assert_allclose(record['specificity'], tn / (tn + fp), atol=1e-12)
        recalculated = aggregate_metrics(rows)
        for metric in saved[policy]:
            for statistic in ['mean', 'sample_std']:
                np.testing.assert_allclose(recalculated[metric][statistic], saved[policy][metric][statistic], atol=1e-12)


def test_frozen_sources_configs_and_thresholds_remain_verifiable():
    frozen = read('experiments/frozen_selection.json')
    lock = read('experiments/final/evaluation_lock.json')
    assert workflow.sha256('experiments/frozen_selection.json') == lock['frozen_selection_sha256']
    assert workflow.sha256('experiments/refinement_comparison.csv') == frozen['comparison_sha256']
    assert workflow.sha256('experiments/frozen.yaml') == frozen['frozen_config_sha256']
    for group in ['core_source_sha256', 'evaluation_source_sha256']:
        for path, digest in frozen[group].items():
            assert workflow.sha256(path) == digest
    for seed in workflow.SEEDS:
        config = read_config(f'experiments/final/seed{seed}/config.yaml')
        assert fingerprint(workflow.specification(config)) == frozen['specification_sha256']
        assert workflow.sha256(Path(config['output_dir']) / 'thresholds.json') == lock['runs'][str(seed)]['thresholds_sha256']


def test_reproduction_plan_and_freeze_use_retained_inputs(monkeypatch, tmp_path):
    experiment = tmp_path / 'experiment'
    monkeypatch.setattr(workflow, 'ROOT', experiment)
    monkeypatch.setattr(workflow, 'CHECKPOINT_ROOT', tmp_path / 'checkpoints')
    # A setup regression must never launch optimization or model evaluation.
    def forbidden(*args, **kwargs):
        raise AssertionError('Training/evaluation must not run during setup verification')
    monkeypatch.setattr(workflow, 'train', forbidden)
    monkeypatch.setattr(workflow, 'predict', forbidden)
    workflow.plan()
    plan = read(experiment / 'selection_plan.json')
    assert len(plan['configurations']) == 8
    for entry in plan['configurations']:
        config = read_config(entry['config'])
        assert config['training']['max_epochs'] == 100
        assert config['training']['patience'] == 20
        assert fingerprint(workflow.specification(config)) == entry['specification_sha256']
    shutil.copy2('experiments/refinement_comparison.csv', experiment / 'refinement_comparison.csv')
    workflow.freeze()
    assert read(experiment / 'frozen_selection.json')['selected_candidate'] == 'c04_augmentation'
    for seed in workflow.SEEDS:
        config = read_config(experiment / f'final/seed{seed}/config.yaml')
        assert config['seed'] == seed
        assert config['experiment']['role'] == 'final'

import copy
import numpy as np
import pytest
import torch
from src.augmentation import augment_batch, electrode_noise
from src.dataset import ECGDataset
from src.metrics import calculate_metrics, choose_thresholds
from src.utils import read_config, save_checkpoint, load_checkpoint
from scripts.refine_experiments import run_config, specification, verify_evaluation_lock
from scripts.analyze_refinement import aggregate_metrics, subgroup_metrics
from scripts.verify_results import independent_metrics, assert_metrics_match

SETTINGS = {'normalization': {'mean': [0.] * 12, 'std': [1.] * 12}}
AUGMENT = {'enabled': True, 'probability': 1., 'scale_range': [.95, 1.05],
           'max_shift_samples': 5, 'electrode_noise_std_mv': .005}


@pytest.mark.parametrize('batch', [1, 3])
def test_augmentation_shapes_finite_repeatable(batch):
    x = torch.randn(batch, 12, 1000)
    before = x.clone()
    first = augment_batch(x, SETTINGS, AUGMENT, generator=torch.Generator().manual_seed(42))
    second = augment_batch(x, SETTINGS, AUGMENT, generator=torch.Generator().manual_seed(42))
    assert first.shape == x.shape and torch.isfinite(first).all()
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    torch.testing.assert_close(x, before, rtol=0, atol=0)
    assert not torch.equal(first, x)


def test_evaluation_augmentation_identity_and_rng_unchanged():
    x = torch.randn(2, 12, 1000)
    generator = torch.Generator().manual_seed(42)
    state = generator.get_state().clone()
    for split in ['validation', 'test']:
        assert augment_batch(x, SETTINGS, AUGMENT, training=split == 'train', generator=generator) is x
    assert torch.equal(state, generator.get_state())


def test_temporal_transformation_shared_across_leads():
    x = torch.arange(1000).float().view(1, 1, -1).expand(4, 12, -1)
    config = {**AUGMENT, 'scale_range': [1., 1.], 'electrode_noise_std_mv': 0.}
    output = augment_batch(x, SETTINGS, config, generator=torch.Generator().manual_seed(12))
    for lead in range(12):
        torch.testing.assert_close(output[:, lead], output[:, 0])
    assert not torch.equal(output, x)
    assert output.min() >= x.min() and output.max() <= x.max()


def test_electrode_noise_obeys_limb_lead_relations():
    noise = electrode_noise(torch.randn(5, 9, 1000))
    torch.testing.assert_close(noise[:, 0] + noise[:, 2], noise[:, 1])
    torch.testing.assert_close(noise[:, 3] + noise[:, 4] + noise[:, 5], torch.zeros(5, 1000), atol=5e-7, rtol=0)


def test_global_scaling_preserves_cross_lead_amplitudes_in_mv():
    settings = {'normalization': {'mean': list(np.linspace(-.1, .1, 12)), 'std': list(np.linspace(.1, 1., 12))}}
    x = torch.ones(2, 12, 1000)
    config = {**AUGMENT, 'scale_range': [1.05, 1.05], 'max_shift_samples': 0, 'electrode_noise_std_mv': 0}
    output = augment_batch(x, settings, config)
    mean = torch.tensor(settings['normalization']['mean']).float().view(1, 12, 1)
    std = torch.tensor(settings['normalization']['std']).float().view(1, 12, 1)
    torch.testing.assert_close(output * std + mean, (x * std + mean) * 1.05)


@pytest.mark.parametrize('key,value', [('probability', 2), ('electrode_noise_std_mv', -.1), ('max_shift_samples', 1000)])
def test_invalid_augmentation(key, value):
    with pytest.raises(ValueError):
        augment_batch(torch.zeros(2, 12, 1000), SETTINGS, {**AUGMENT, key: value})


def test_configuration_and_checkpoint_isolation(tmp_path):
    base = read_config('experiments/baseline/configs/default.yaml')
    snapshot = copy.deepcopy(base)
    a, b = run_config(base, 'seed42', 'final', 42), run_config(base, 'seed123', 'final', 123)
    assert a['output_dir'] != b['output_dir'] and a['checkpoint_dir'] != b['checkpoint_dir']
    assert specification(a) == specification(b)
    a['training']['learning_rate'] = 9
    assert base == snapshot and specification(a) != specification(b)
    for i in [42, 123]:
        save_checkpoint(tmp_path / f'seed{i}/best.pt', {'seed': i})
    assert load_checkpoint(tmp_path / 'seed42/best.pt')['seed'] == 42
    assert load_checkpoint(tmp_path / 'seed123/best.pt')['seed'] == 123


def test_three_seed_sample_standard_deviation():
    names = ['macro_auroc', 'micro_auroc', 'macro_auprc', 'macro_f1', 'micro_f1',
             'macro_precision', 'macro_recall', 'macro_specificity']
    rows = [{'seed': seed, **{name: value for name in names}} for seed, value in zip([42, 123, 2026], [.7, .8, .9])]
    aggregate = aggregate_metrics(rows)
    assert aggregate['macro_auroc']['mean'] == pytest.approx(.8)
    assert aggregate['macro_auroc']['sample_std'] == pytest.approx(.1)
    with pytest.raises(ValueError):
        aggregate_metrics(rows[:2])


def test_validation_only_threshold_guard_and_independent_metrics_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, (200, 5))
    p = rng.integers(0, 10, (200, 5)) / 10
    with pytest.raises(ValueError, match='validation'):
        choose_thresholds(y, p, split='test')
    thresholds = choose_thresholds(y, p, split='validation')
    assert_metrics_match(independent_metrics(y, p, thresholds), calculate_metrics(y, p, thresholds))


def test_refinement_candidate_cannot_enter_test_evaluation(monkeypatch):
    import src.evaluate as evaluation
    monkeypatch.setattr(evaluation, 'load_model', lambda *args: (object(), {'config': {'experiment': {'role': 'refinement'}}}))
    with pytest.raises(ValueError, match='only be evaluated on validation'):
        evaluation.evaluate('unused.pt')


def test_subgroups_suppress_insufficient_support_and_handle_empty():
    y = np.tile([[1, 0, 1, 0, 1], [0, 1, 0, 1, 0]], (5, 1))
    p = y * .8 + .1
    small = subgroup_metrics(y, p, [.5] * 5, np.ones(10, dtype=bool))
    assert small['records'] == 10 and small['macro_auroc'] is None
    assert not small['eligible_classes']
    empty = subgroup_metrics(y, p, [.5] * 5, np.zeros(10, dtype=bool))
    assert empty['records'] == 0 and empty['macro_auroc'] is None
    assert sum(empty['positive_support'].values()) == 0


@pytest.mark.integration
def test_clean_dataset_access_and_epoch_coverage_indices():
    training = ECGDataset('data/cache', 'train', return_index=True)
    validation = ECGDataset('data/cache', 'validation')
    test = ECGDataset('data/cache', 'test')
    assert len(training[0]) == 3
    assert len(validation[0]) == len(test[0]) == 2
    before = validation[0][0].clone()
    augment_batch(training[0][0].unsqueeze(0), SETTINGS, AUGMENT)
    assert torch.equal(validation[0][0], before)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_training_recovers_from_amp_overflow_and_counts_skips(monkeypatch, tmp_path):
    import src.train as training
    original_scaler = torch.amp.GradScaler
    monkeypatch.setattr(torch.amp, 'GradScaler', lambda *args, **kwargs: original_scaler('cuda', init_scale=1e20))
    def small_dataset(cache, split):
        dataset = ECGDataset(cache, split)
        dataset.indices = dataset.indices[:256 if split == 'train' else 128]
        return dataset
    monkeypatch.setattr(training, 'ECGDataset', small_dataset)
    monkeypatch.setattr(training, 'select_batch', lambda config, device: (32, []))
    config = read_config('experiments/baseline/configs/default.yaml')
    config['output_dir'] = str(tmp_path / 'results')
    config['checkpoint_dir'] = str(tmp_path / 'checkpoints')
    config['training']['max_epochs'] = 1
    training.train(config)
    import json
    summary = json.loads((tmp_path / 'results/training_summary.json').read_text())
    assert summary['attempted_updates'] == 8
    assert summary['optimizer_updates'] == 0
    saved = load_checkpoint(tmp_path / 'checkpoints/last.pt')
    assert saved['history'][0]['amp_skipped_updates'] == 8
    assert saved['scaler']['scale'] < 1e20
    assert saved['history'][0]['unique_records_seen'] == 256


@pytest.mark.integration
@pytest.mark.parametrize('seed', [42, 123, 2026])
def test_final_seed_public_record_inference_consistency(seed):
    from pathlib import Path
    from src.inference import infer, load_model
    config_path = Path(f'experiments/final/seed{seed}/config.yaml')
    if not config_path.exists():
        pytest.skip('Freeze and train final seeds first')
    config = read_config(config_path)
    checkpoint = Path(config['checkpoint_dir']) / 'best.pt'
    thresholds = Path(config['output_dir']) / 'thresholds.json'
    if not checkpoint.exists() or not thresholds.exists():
        pytest.skip('Final artifacts not ready')
    verify_evaluation_lock(config)
    device = torch.device('cuda')
    model, _ = load_model(checkpoint, device)
    dataset = ECGDataset(config['cache_dir'], 'train')
    record = Path(config['data_dir']) / dataset.metadata.iloc[dataset.indices[0]].filename_lr
    result = infer(record, checkpoint, thresholds, str(device))
    x, _ = dataset[0]
    with torch.inference_mode(), torch.autocast('cuda'):
        expected = model(x.unsqueeze(0).to(device)).float().sigmoid()[0].cpu().numpy()
    np.testing.assert_allclose([row['probability'] for row in result['classes'].values()], expected, atol=1e-6, rtol=0)

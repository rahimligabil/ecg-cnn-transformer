"""Bounded validation-only selection, frozen three-seed follow-up evaluation."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
import yaml
from src.dataset import ECGDataset
from src.inference import load_model
from src.metrics import calculate_metrics, choose_thresholds
from src.train import loader, predict, train
from src.utils import fingerprint, load_checkpoint, read_config, save_json

ROOT = Path('experiments')
CHECKPOINT_ROOT = Path('checkpoints')
SEEDS = [42, 123, 2026]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def specification(config):
    return {key: copy.deepcopy(config.get(key, {})) for key in ['model', 'training', 'preprocessing', 'augmentation']}


def run_config(base, identifier, role, seed=42):
    config = copy.deepcopy(base)
    group = 'refinement' if role == 'refinement' else 'final'
    config.update(seed=seed, output_dir=(ROOT / group / identifier / 'results').as_posix(),
                  checkpoint_dir=(CHECKPOINT_ROOT / group / identifier).as_posix())
    config['experiment'] = {'id': identifier, 'role': role, 'root': ROOT.as_posix()}
    return config


def write_config(path, config):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')


def plan():
    if (ROOT / 'selection_plan.json').exists():
        raise FileExistsError('Selection plan already declared; use the existing immutable plan')
    base = read_config('experiments/baseline/configs/default.yaml')
    base['training'].update(max_epochs=100, patience=20, batch_candidates=[128], scheduler_patience=3)
    base['augmentation'] = {'enabled': False, 'probability': .5, 'scale_range': [.95, 1.05],
                            'max_shift_samples': 5, 'electrode_noise_std_mv': .005}
    choices = [
        ('c00_extended', {}, 'Original settings, extended budget'),
        ('c01_dropout', {'dropout': .2}, 'Only dropout increased'),
        ('c02_decay', {'weight_decay': .001}, 'Only weight decay increased'),
        ('c03_lr', {'learning_rate': .0003}, 'Only initial learning rate reduced'),
        ('c04_augmentation', {'augmentation': True}, 'Only conservative signal augmentation enabled'),
        ('c05_combined_aug', {'dropout': .2, 'weight_decay': .001, 'learning_rate': .0003, 'augmentation': True}, 'Combined regularization, LR and augmentation'),
        ('c06_unweighted', {'positive_weights': False}, 'Only positive BCE weighting removed'),
        ('c07_combined_clean', {'dropout': .2, 'weight_decay': .001, 'learning_rate': .0003}, 'Matched combined configuration without augmentation')]
    declared = []
    for identifier, overrides, rationale in choices:
        config = run_config(base, identifier, 'refinement')
        for key, value in overrides.items():
            if key == 'dropout':
                config['model']['dropout'] = value
            elif key == 'augmentation':
                config['augmentation']['enabled'] = value
            else:
                config['training'][key] = value
        path = ROOT / 'refinement' / identifier / 'config.yaml'
        write_config(path, config)
        declared.append({'id': identifier, 'config': path.as_posix(), 'rationale': rationale,
                          'specification_sha256': fingerprint(specification(config))})
    save_json(ROOT / 'selection_plan.json', {
        'declared_utc': datetime.now(timezone.utc).isoformat(), 'selection_seed': 42,
        'criterion': 'highest validation macro-AUROC; exact ties: macro-AUPRC then identifier ascending',
        'test_access': 'No refinement candidate test predictions; follow-up test partition was observed previously',
        'budget': '8 fixed configurations; 100 epochs/patience 20; no adaptive additional search',
        'final_seeds': SEEDS, 'subgroup_rule': 'AUROC/AP only with >=20 positives AND >=20 negatives; age <40,40-59,60-79,80+,>89 deidentified',
        'representative_seed': 42, 'configurations': declared})


def validate_checkpoint(checkpoint):
    model, saved = load_model(checkpoint, 'cuda')
    config = saved['config']
    dataset = ECGDataset(config['cache_dir'], 'validation')
    y, p, _ = predict(model, loader(dataset, saved['batch_size']), torch.device('cuda'))
    thresholds = choose_thresholds(y, p, split='validation')
    result = {'checkpoint_epoch': saved['epoch'], 'checkpoint_sha256': sha256(checkpoint),
               'default': calculate_metrics(y, p), 'selected': calculate_metrics(y, p, thresholds),
               'thresholds': thresholds, 'selection_split': 'validation_fold_9'}
    out = Path(config['output_dir'])
    save_json(out / 'validation_metrics.json', result)
    save_json(out / 'thresholds.json', {'thresholds': thresholds, 'classes': ['NORM', 'MI', 'STTC', 'CD', 'HYP'],
        'selection_split': 'validation_fold_9', 'objective': 'per-class maximum F1; lowest probability breaks ties',
        'checkpoint_epoch': saved['epoch'], 'checkpoint_sha256': sha256(checkpoint),
        'preprocessing_fingerprint': saved['preprocessing']['fingerprint']})
    private = out / 'predictions'
    private.mkdir(exist_ok=True)
    np.savez_compressed(private / 'validation.npz', targets=y, probabilities=p)
    del model
    torch.cuda.empty_cache()
    return result


def execute(config, config_path):
    output, checkpoint_dir = Path(config['output_dir']), Path(config['checkpoint_dir'])
    if config['experiment']['role'] == 'refinement':
        declared = json.loads((ROOT / 'selection_plan.json').read_text())['configurations']
        entry = next(row for row in declared if row['id'] == config['experiment']['id'])
        assert fingerprint(specification(config)) == entry['specification_sha256']
    else:
        frozen = json.loads((ROOT / 'frozen_selection.json').read_text())
        assert fingerprint(specification(config)) == frozen['specification_sha256']
        assert config['seed'] in SEEDS
    summary_path = output / 'training_summary.json'
    if summary_path.exists() and json.loads(summary_path.read_text())['status'] in ['early_stopped', 'finished']:
        return validate_checkpoint(checkpoint_dir / 'best.pt')
    invocation_start = time.perf_counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    def event(status, **details):
        with (output.parent / 'attempts.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'utc': datetime.now(timezone.utc).isoformat(), 'status': status, **details}) + '\n')
    event('running', config_sha256=sha256(config_path))
    save_json(output.parent / 'attempt.json', {'status': 'running', 'started_utc': datetime.now(timezone.utc).isoformat(),
                                              'config_sha256': sha256(config_path)})
    try:
        last = checkpoint_dir / 'last.pt'
        train(config, resume=str(last) if last.exists() else None)
        metrics = validate_checkpoint(checkpoint_dir / 'best.pt')
        save_json(output.parent / 'attempt.json', {'status': 'completed', 'invocation_wall_seconds': time.perf_counter() - invocation_start,
                  'config_sha256': sha256(config_path), 'finished_utc': datetime.now(timezone.utc).isoformat()})
        event('completed', invocation_wall_seconds=time.perf_counter() - invocation_start)
        return metrics
    except Exception as error:
        event('failed', exception_type=type(error).__name__, message=str(error))
        save_json(output.parent / 'attempt.json', {'status': 'failed', 'exception_type': type(error).__name__,
                  'message': str(error), 'invocation_wall_seconds': time.perf_counter() - invocation_start})
        raise


def candidates():
    declared = json.loads((ROOT / 'selection_plan.json').read_text())
    rows = []
    for entry in declared['configurations']:
        config = read_config(entry['config'])
        result = execute(config, entry['config'])
        summary = json.loads((Path(config['output_dir']) / 'training_summary.json').read_text())
        rows.append({'id': entry['id'], 'learning_rate': config['training']['learning_rate'],
            'weight_decay': config['training']['weight_decay'], 'dropout': config['model']['dropout'],
            'augmentation': config['augmentation']['enabled'], 'positive_weights': config['training']['positive_weights'],
            'scheduler': 'ReduceLROnPlateau', 'batch_size': summary['batch_size'],
            'completed_epochs': summary['completed_epochs'], 'best_epoch': summary['best_epoch'],
            'validation_macro_auroc': result['default']['macro_auroc'],
            'validation_macro_auprc': result['default']['macro_auprc'],
            'validation_macro_f1_default': result['default']['macro_f1'],
            'validation_macro_f1_selected': result['selected']['macro_f1'],
            'training_seconds': summary['training_seconds'], 'peak_gpu_allocated_bytes': summary['peak_gpu_allocated_bytes']})
        pd.DataFrame(rows).to_csv(ROOT / 'refinement_comparison.csv', index=False)
        print('Completed validation-only candidate:', json.dumps(rows[-1]), flush=True)


def freeze():
    if (ROOT / 'frozen_selection.json').exists():
        raise FileExistsError('Final configuration already frozen')
    table = pd.read_csv(ROOT / 'refinement_comparison.csv')
    assert len(table) == 8
    winner = table.sort_values(['validation_macro_auroc', 'validation_macro_auprc', 'id'], ascending=[False, False, True]).iloc[0]
    config = read_config(ROOT / 'refinement' / winner.id / 'config.yaml')
    frozen = copy.deepcopy(config)
    frozen['output_dir'], frozen['checkpoint_dir'] = (ROOT / 'manual/results').as_posix(), (CHECKPOINT_ROOT / 'manual').as_posix()
    frozen['experiment'] = {'id': 'manual', 'role': 'manual', 'root': ROOT.as_posix()}
    frozen_path = ROOT / 'frozen.yaml'
    write_config(frozen_path, frozen)
    if ROOT == Path('experiments'):
        write_config('configs/frozen.yaml', frozen)
    record = {'frozen_utc': datetime.now(timezone.utc).isoformat(), 'selected_candidate': winner.id,
               'validation_macro_auroc': float(winner.validation_macro_auroc),
               'criterion': 'Predeclared highest validation macro-AUROC; no test outcomes used',
               'specification_sha256': fingerprint(specification(config)),
               'comparison_sha256': sha256(ROOT / 'refinement_comparison.csv'),
               'frozen_config_sha256': sha256(frozen_path),
               'test_protocol': 'Follow-up evaluation on previously observed official fold 10; not a fresh confirmatory study',
               'representative_seed': 42, 'seeds': SEEDS,
               'evaluation_source_sha256': {p: sha256(p) for p in ['src/evaluate.py', 'src/inference.py', 'scripts/refine_experiments.py']},
               'core_source_sha256': {p: sha256(p) for p in ['src/train.py', 'src/model.py', 'src/augmentation.py',
                   'src/preprocessing.py', 'src/dataset.py', 'src/metrics.py', 'src/utils.py']}}
    save_json(ROOT / 'frozen_selection.json', record)
    for seed in SEEDS:
        final = run_config(config, f'seed{seed}', 'final', seed)
        write_config(ROOT / 'final' / f'seed{seed}' / 'config.yaml', final)
    print(json.dumps(record, indent=2), flush=True)


def final_train():
    frozen = json.loads((ROOT / 'frozen_selection.json').read_text())
    assert all(sha256(p) == digest for p, digest in frozen['core_source_sha256'].items())
    for seed in SEEDS:
        path = ROOT / 'final' / f'seed{seed}' / 'config.yaml'
        execute(read_config(path), path)
    lock = {'locked_utc': datetime.now(timezone.utc).isoformat(),
             'frozen_selection_sha256': sha256(ROOT / 'frozen_selection.json'), 'runs': {}}
    for seed in SEEDS:
        config = read_config(ROOT / 'final' / f'seed{seed}' / 'config.yaml')
        lock['runs'][str(seed)] = {'best_checkpoint_sha256': sha256(Path(config['checkpoint_dir']) / 'best.pt'),
                                 'thresholds_sha256': sha256(Path(config['output_dir']) / 'thresholds.json')}
    path = ROOT / 'final/evaluation_lock.json'
    if path.exists():
        raise FileExistsError('Evaluation already locked; do not overwrite the procedure')
    save_json(path, lock)


def verify_evaluation_lock(config):
    namespace = Path(config.get('experiment', {}).get('root', 'experiments'))
    frozen = json.loads((namespace / 'frozen_selection.json').read_text())
    lock = json.loads((namespace / 'final/evaluation_lock.json').read_text())
    assert lock['frozen_selection_sha256'] == sha256(namespace / 'frozen_selection.json')
    assert all(sha256(p) == digest for p, digest in frozen['evaluation_source_sha256'].items())
    assert fingerprint(specification(config)) == frozen['specification_sha256']
    assert lock['runs'][str(config['seed'])]['best_checkpoint_sha256'] == sha256(Path(config['checkpoint_dir']) / 'best.pt')
    assert lock['runs'][str(config['seed'])]['thresholds_sha256'] == sha256(Path(config['output_dir']) / 'thresholds.json')


def final_evaluate():
    from src.evaluate import evaluate
    for seed in SEEDS:
        config = read_config(ROOT / 'final' / f'seed{seed}' / 'config.yaml')
        verify_evaluation_lock(config)
        if (Path(config['output_dir']) / 'metrics.json').exists():
            raise FileExistsError('Final test metrics already exist; inspect saved artifacts instead of overwriting')
        evaluate(Path(config['checkpoint_dir']) / 'best.pt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['plan', 'candidates', 'freeze', 'final-train', 'evaluate'])
    parser.add_argument('--experiment-root', default='experiments')
    parser.add_argument('--checkpoint-root', default='checkpoints')
    args = parser.parse_args()
    ROOT, CHECKPOINT_ROOT = Path(args.experiment_root), Path(args.checkpoint_root)
    phase = args.phase
    {'plan': plan, 'candidates': candidates, 'freeze': freeze, 'final-train': final_train, 'evaluate': final_evaluate}[phase]()

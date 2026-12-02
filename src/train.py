"""GPU-only training with validation selection and resumable epoch checkpoints."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
import numpy as np
import pandas as pd
import psutil
import torch
from torch import nn
from torch.utils.data import DataLoader
from src.dataset import ECGDataset
from src.augmentation import augment_batch
from src.metrics import calculate_metrics
from src.model import ECGCNNTransformer
from src.utils import load_checkpoint, read_config, save_checkpoint, save_json, seed_all


def loader(dataset, batch_size, shuffle=False, num_workers=0, generator=None):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=True, generator=generator, persistent_workers=num_workers > 0)


@torch.inference_mode()
def predict(model, batches, device, criterion=None):
    model.eval()
    targets, probabilities, loss_sum = [], [], 0.0
    for x, y in batches:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
            logits = model(x)
            loss = criterion(logits, y) if criterion is not None else None
        if loss is not None:
            loss_sum += loss.item() * len(x)
        targets.append(y.cpu().numpy())
        probabilities.append(logits.float().sigmoid().cpu().numpy())
    return np.concatenate(targets), np.concatenate(probabilities), loss_sum / len(batches.dataset)


def select_batch(config, device):
    measurements = []
    selected = None
    for size in config['training']['batch_candidates']:
        model = ECGCNNTransformer(**config['model']).to(device).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        scaler = torch.amp.GradScaler('cuda')
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            x = torch.randn(size, 12, 1000, device=device)
            y = torch.zeros(size, 5, device=device)
            for _ in range(2):  # include optimizer state allocation and steady forward/backward
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda'):
                    loss = nn.functional.binary_cross_entropy_with_logits(model(x), y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated()
            allowed = torch.cuda.get_device_properties(device).total_memory * config['training']['memory_fraction']
            measurements.append({'batch_size': size, 'peak_allocated_bytes': peak, 'within_budget': peak < allowed})
            if peak < allowed:
                selected = size
            del x, y, loss
        except torch.cuda.OutOfMemoryError:
            measurements.append({'batch_size': size, 'out_of_memory': True})
        finally:
            del model, optimizer, scaler
            torch.cuda.empty_cache()
    if selected is None:
        raise RuntimeError('No candidate batch fits memory budget; lower batch_candidates')
    return selected, measurements


def sanity_check(config, dataset, device):
    """Overfit a fixed real training minibatch, then check exact weight restoration."""
    seed_all(config['seed'])
    model = ECGCNNTransformer(**config['model']).to(device)
    indices = np.random.default_rng(config['seed']).choice(len(dataset), size=32, replace=False)
    x = torch.stack([dataset[int(i)][0] for i in indices]).to(device)
    y = torch.stack([dataset[int(i)][1] for i in indices]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    criterion = nn.BCEWithLogitsLoss()
    model.train()
    start_loss = None
    for step in range(180):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        if start_loss is None:
            start_loss = loss.item()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    model.eval()
    with torch.no_grad():
        expected = model(x)
        final_loss = criterion(expected, y).item()
    if final_loss >= start_loss * 0.5:
        raise RuntimeError(f'Failed minibatch overfit: {start_loss} -> {final_loss}')
    path = Path(config['checkpoint_dir']) / 'sanity.pt'
    save_checkpoint(path, {'model': model.state_dict()})
    restored = ECGCNNTransformer(**config['model']).to(device).eval()
    restored.load_state_dict(load_checkpoint(path, device)['model'])
    with torch.no_grad():
        torch.testing.assert_close(expected, restored(x), rtol=0, atol=0)
    return {'real_training_records': len(x), 'steps': 180, 'initial_bce': start_loss,
            'final_eval_bce': final_loss, 'checkpoint_roundtrip_exact': True}


def train(config, resume=None, smoke=False):
    seed_all(config['seed'])
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; diagnose GPU/driver/PyTorch rather than full CPU training')
    device = torch.device('cuda')
    # Verify actual CUDA execution before accessing data.
    assert (torch.ones(4, device=device) @ torch.ones(4, device=device)).item() == 4
    output = Path(config['output_dir'])
    checkpoint_dir = Path(config['checkpoint_dir'])
    if checkpoint_dir.resolve() == Path('checkpoints').resolve():
        raise ValueError('Original baseline checkpoint directory is protected; use an isolated experiment')
    if not resume and any((checkpoint_dir / name).exists() for name in ['last.pt', 'best.pt', 'smoke_last.pt']):
        raise FileExistsError('Run already contains checkpoints; resume explicitly or use new run directories')
    output.mkdir(parents=True, exist_ok=True)
    train_data = ECGDataset(config['cache_dir'], 'train')
    val_data = ECGDataset(config['cache_dir'], 'validation')
    preprocess = json.loads((Path(config['cache_dir']) / 'preprocessing.json').read_text())
    if preprocess['filter'] != config['preprocessing']:
        raise ValueError('Configured preprocessing differs from cache')
    previous = load_checkpoint(resume, device) if resume else None
    if previous:
        if previous['config'] != config or previous['preprocessing'] != preprocess:
            raise ValueError('Resume configuration or dataset differs')
        if previous['stale'] >= config['training']['patience'] or previous['epoch'] >= config['training']['max_epochs']:
            raise ValueError('Run already finished; preserve it and start another isolated run')
        batch_size, probes = previous['batch_size'], previous['batch_probes']
    else:
        batch_size, probes = select_batch(config, device)
    save_json(output / 'gpu_memory_probe.json', {'selected_batch_size': batch_size, 'measurements': probes})
    print(f'CUDA {torch.cuda.get_device_name()}; measured batch size {batch_size}', flush=True)
    if smoke:
        result = sanity_check(config, train_data, device)
        save_json(output / 'sanity_check.json', result)
        print(result, flush=True)
        # Short integration epoch uses real records but cannot be selected as final model.
        train_data.indices = train_data.indices[:256]
        val_data.indices = val_data.indices[:128]
    clean_training = ECGDataset(config['cache_dir'], 'train')
    clean_training.indices = train_data.indices.copy()
    train_data.return_index = True
    generator = torch.Generator().manual_seed(config['seed'])
    batches = loader(train_data, batch_size, True, config['training']['num_workers'], generator)
    validation = loader(val_data, batch_size, num_workers=config['training']['num_workers'])
    clean_batches = loader(clean_training, batch_size)
    positives = np.asarray(train_data.y[train_data.indices]).sum(0)
    if (positives == 0).any():
        raise ValueError('Training class has no positives')
    weights = torch.tensor((len(train_data) - positives) / positives, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=weights if config['training']['positive_weights'] else None)
    # Reset after batch probing and sanity checks: final initialization is seed-controlled.
    seed_all(config['seed'])
    model = ECGCNNTransformer(**config['model']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['training']['learning_rate'],
                                  weight_decay=config['training']['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max',
        patience=config['training'].get('scheduler_patience', 3), factor=0.5)
    scaler = torch.amp.GradScaler('cuda')
    history, best, stale, start_epoch, cumulative_seconds = [], -1.0, 0, 1, 0.0
    successful_updates, attempted_updates = 0, 0
    if previous:
        model.load_state_dict(previous['model'])
        optimizer.load_state_dict(previous['optimizer'])
        scheduler.load_state_dict(previous['scheduler'])
        scaler.load_state_dict(previous['scaler'])
        history, best, stale = previous['history'], previous['best_score'], previous['stale']
        start_epoch, cumulative_seconds = previous['epoch'] + 1, previous['elapsed_seconds']
        successful_updates = previous.get('optimizer_updates', 0)
        attempted_updates = previous.get('attempted_updates', 0)
        generator.set_state(previous['generator_state'].cpu())
        torch.set_rng_state(previous['torch_rng'].cpu())
        torch.cuda.set_rng_state(previous['cuda_rng'].cpu())
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for epoch in range(start_epoch, (1 if smoke else config['training']['max_epochs']) + 1):
        epoch_start = time.perf_counter()
        model.train()
        loss_sum, epoch_updates, epoch_skips, seen_indices = 0.0, 0, 0, []
        lr_used = optimizer.param_groups[0]['lr']
        for x, y, record_indices in batches:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            seen_indices.extend(record_indices.tolist())
            x = augment_batch(x, preprocess, config.get('augmentation', {}), training=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda'):
                loss = criterion(model(x), y)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = nn.utils.clip_grad_norm_(model.parameters(), config['training']['gradient_clip'])
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            attempted_updates += 1
            skipped = scaler.get_scale() < previous_scale
            if skipped:
                epoch_skips += 1
            else:
                if not torch.isfinite(norm):
                    raise RuntimeError('Non-finite gradient norm without a GradScaler overflow skip')
                successful_updates += 1
                epoch_updates += 1
            loss_sum += loss.item() * len(x)
        seen = np.sort(np.asarray(seen_indices, dtype=np.int64))
        if not np.array_equal(seen, np.sort(train_data.indices)):
            raise RuntimeError('Training epoch did not visit every intended record exactly once')
        actual_updates = {int(state['step'].item()) for state in optimizer.state.values()}
        if (actual_updates and actual_updates != {successful_updates}) or (not actual_updates and successful_updates != 0):
            raise RuntimeError('Recorded optimizer updates differ from actual AdamW state')
        y_train, p_train, train_eval_loss = predict(model, clean_batches, device, criterion)
        train_eval_score = calculate_metrics(y_train, p_train)['macro_auroc']
        y_val, probabilities, val_loss = predict(model, validation, device, criterion)
        val_metrics = calculate_metrics(y_val, probabilities)
        val_score = val_metrics['macro_auroc']
        if val_score is None:
            raise RuntimeError('Undefined validation selection metric')
        scheduler.step(val_score)
        improved = val_score > best
        best, stale = (val_score, 0) if improved else (best, stale + 1)
        torch.cuda.synchronize()
        elapsed = cumulative_seconds + time.perf_counter() - start
        row = {'epoch': epoch, 'train_loss': loss_sum / len(train_data), 'validation_loss': val_loss,
               'validation_macro_auroc': val_score, 'learning_rate': optimizer.param_groups[0]['lr'],
               'learning_rate_used': lr_used, 'validation_macro_auprc': val_metrics['macro_auprc'],
               'train_eval_loss': train_eval_loss, 'train_eval_macro_auroc': train_eval_score,
               'records_seen': len(seen), 'unique_records_seen': len(np.unique(seen)),
               'record_indices_sha256': hashlib.sha256(seen.tobytes()).hexdigest(),
               'batches': len(batches), 'optimizer_updates': epoch_updates,
               'amp_skipped_updates': epoch_skips, 'gradient_scale': scaler.get_scale(),
               'epoch_seconds': time.perf_counter() - epoch_start}
        history.append(row)
        payload = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                   'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(),
                   'config': config, 'preprocessing': preprocess, 'epoch': epoch, 'best_score': best,
                   'stale': stale, 'history': history, 'elapsed_seconds': elapsed,
                   'batch_size': batch_size, 'batch_probes': probes,
                   'optimizer_updates': successful_updates, 'attempted_updates': attempted_updates,
                   'generator_state': generator.get_state(), 'torch_rng': torch.get_rng_state(),
                   'cuda_rng': torch.cuda.get_rng_state(), 'smoke_only': smoke}
        prefix = 'smoke_' if smoke else ''
        save_checkpoint(checkpoint_dir / f'{prefix}last.pt', payload)
        if improved:
            save_checkpoint(checkpoint_dir / f'{prefix}best.pt', payload)
        pd.DataFrame(history).to_csv(output / f'{prefix}training_history.csv', index=False)
        save_json(output / f'{prefix}training_summary.json', {
            'completed_epochs': epoch, 'best_epoch': max(history, key=lambda r: r['validation_macro_auroc'])['epoch'],
            'best_validation_macro_auroc': best, 'training_seconds': elapsed, 'batch_size': batch_size,
            'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated(),
            'peak_gpu_reserved_bytes': torch.cuda.max_memory_reserved(),
            'total_parameters': sum(p.numel() for p in model.parameters()),
            'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
            'positive_weights': weights.cpu().tolist() if config['training']['positive_weights'] else None,
            'optimizer_updates': successful_updates, 'attempted_updates': attempted_updates,
            'training_records_per_epoch': len(train_data), 'batches_per_epoch': len(batches),
            'full_epoch_coverage_verified': True, 'gpu': torch.cuda.get_device_name(),
            'torch_version': str(torch.__version__), 'cuda_runtime': torch.version.cuda,
            'python': platform.python_version(), 'ram_bytes': psutil.virtual_memory().total,
            'smoke_only': smoke, 'selection': 'maximum validation macro-AUROC',
            'status': 'early_stopped' if stale >= config['training']['patience'] else
                      ('finished' if epoch == (1 if smoke else config['training']['max_epochs']) else 'running')})
        print(json.dumps(row), flush=True)
        if stale >= config['training']['patience']:
            break
    # Include final checkpoint and history I/O, synchronized GPU work and validation.
    torch.cuda.synchronize()
    summary_path = output / ('smoke_training_summary.json' if smoke else 'training_summary.json')
    summary = json.loads(summary_path.read_text())
    summary['training_seconds'] = cumulative_seconds + time.perf_counter() - start
    summary['timing_scope'] = 'Epoch loop with clean-train and validation evaluation, all checkpoints/history I/O; excludes setup/probe and final summary write'
    save_json(summary_path, summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/default.yaml')
    parser.add_argument('--resume')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    train(read_config(args.config), args.resume, args.smoke)

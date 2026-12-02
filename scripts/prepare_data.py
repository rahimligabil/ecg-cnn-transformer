"""Validate all official 100 Hz waveforms, map labels, filter and cache."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
from src.dataset import CLASSES, diagnostic_mapping, make_target, split_indices
from src.preprocessing import filter_signal, fit_normalization, normalize, read_waveform
from src.utils import fingerprint, read_config, save_json


def prepare(config):
    root, cache = Path(config['data_dir']), Path(config['cache_dir'])
    cache.mkdir(parents=True, exist_ok=True)
    manifest = root / 'download_manifest.json'
    if not manifest.exists():
        raise RuntimeError('Run download_data with integrity verification first')
    signature = fingerprint({'preprocessing': config['preprocessing'], 'classes': CLASSES,
                             'metadata_sha256': hashlib.sha256((root / 'ptbxl_database.csv').read_bytes()).hexdigest(),
                             'mapping_sha256': hashlib.sha256((root / 'scp_statements.csv').read_bytes()).hexdigest(),
                             'pipeline_version': 1})
    if (cache / 'preprocessing.json').exists():
        saved = json.loads((cache / 'preprocessing.json').read_text())
        if saved['fingerprint'] == signature and all((cache / n).exists() for n in ['signals.npy', 'targets.npy', 'metadata.csv']):
            print('Verified configuration matches existing prepared cache', flush=True)
            return
        raise ValueError('Existing cache configuration differs; use a new cache_dir')
    raw = pd.read_csv(root / 'ptbxl_database.csv')
    mapping = diagnostic_mapping(pd.read_csv(root / 'scp_statements.csv', index_col=0))
    # Allocate on disk to keep preparation RAM small.
    filtered = np.lib.format.open_memmap(cache / 'filtered.tmp.npy', mode='w+', dtype='float32',
                                          shape=(len(raw), 12, 1000))
    excluded, reasons, kept, targets, seen_ids, seen_signals = [], Counter(), [], [], set(), {}
    for _, row in tqdm(raw.iterrows(), total=len(raw), desc='Validating/filtering', mininterval=3):
        try:
            if pd.isna(row.patient_id) or row.strat_fold not in range(1, 11) or pd.isna(row.filename_lr):
                raise ValueError('invalid_metadata')
            if row.ecg_id in seen_ids:
                raise ValueError('duplicate_ecg_id')
            target = make_target(row.scp_codes, mapping)
            if not target.any():
                raise ValueError('no_diagnostic_superclass')
            waveform = read_waveform(root / row.filename_lr)
            digest = hashlib.sha256(waveform.tobytes()).hexdigest()
            if digest in seen_signals:
                # Abort on cross-patient duplicates rather than concealing split contamination.
                if seen_signals[digest] != row.patient_id:
                    raise RuntimeError('Identical waveform across patient identifiers: audit source data')
                raise ValueError('duplicate_waveform_same_patient')
            filtered[len(kept)] = filter_signal(waveform, **config['preprocessing'])
            seen_ids.add(row.ecg_id)
            seen_signals[digest] = row.patient_id
            kept.append(row)
            targets.append(target)
        except (ValueError, OSError) as error:
            reason = str(error)
            reasons[reason] += 1
            excluded.append({'ecg_id': int(row.ecg_id), 'reason': reason})
    if not kept:
        raise ValueError(f'No records retained; exclusion reasons: {dict(reasons)}')
    metadata = pd.DataFrame(kept).reset_index(drop=True)
    splits = split_indices(metadata)
    stats = fit_normalization(filtered, splits['train'], metadata.strat_fold.to_numpy())
    signals = np.lib.format.open_memmap(cache / 'signals.npy', mode='w+', dtype='float32',
                                        shape=(len(kept), 12, 1000))
    for start in tqdm(range(0, len(kept), 128), desc='Normalizing'):
        signals[start:start + 128] = normalize(filtered[start:min(start + 128, len(kept))], stats)
    signals.flush()
    del signals, filtered
    (cache / 'filtered.tmp.npy').unlink()
    targets = np.stack(targets)
    np.save(cache / 'targets.npy', targets)
    metadata.to_csv(cache / 'metadata.csv', index=False)
    pd.DataFrame(excluded, columns=['ecg_id', 'reason']).to_csv(cache / 'excluded.csv', index=False)
    report = {'source_records': len(raw), 'source_patients': int(raw.patient_id.nunique()),
              'retained_records': len(metadata), 'retained_patients': int(metadata.patient_id.nunique()),
              'excluded_records': len(excluded), 'exclusion_reasons': dict(reasons),
              'patients_without_retained_records': int(len(set(raw.patient_id) - set(metadata.patient_id))),
              'classes': CLASSES, 'class_counts': dict(zip(CLASSES, targets.sum(0).astype(int).tolist())),
              'patient_overlap': 0, 'splits': {}}
    for name, idx in splits.items():
        report['splits'][name] = {'records': len(idx), 'patients': int(metadata.iloc[idx].patient_id.nunique()),
                                  'class_counts': dict(zip(CLASSES, targets[idx].sum(0).astype(int).tolist()))}
    save_json(cache / 'preprocessing.json', {'filter': config['preprocessing'], 'normalization': stats,
                                            'fingerprint': signature, 'classes': CLASSES})
    save_json(Path(config['output_dir']) / 'dataset_statistics.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/default.yaml')
    prepare(read_config(parser.parse_args().config))

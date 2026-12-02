"""Offline filtering and train-fitted per-lead normalization (physical mV)."""
import numpy as np
from scipy.signal import butter, sosfiltfilt

LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']


def filter_signal(x, fs=100, low_hz=0.05, high_hz=40.0, order=2, enabled=True):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] != 12 or not np.isfinite(x).all():
        raise ValueError('Expected a finite [12,time] ECG')
    if not 0 < low_hz < high_hz < fs / 2:
        raise ValueError('Cutoffs must satisfy 0 < low < high < Nyquist')
    if order < 1:
        raise ValueError('Filter order must be positive')
    if enabled:
        sos = butter(order, [low_hz, high_hz], btype='bandpass', fs=fs, output='sos')
        x = sosfiltfilt(sos, x, axis=-1)
    if not np.isfinite(x).all():
        raise ValueError('Non-finite filter output')
    return x.astype(np.float32)


def fit_normalization(signals, indices, folds, chunk_size=128):
    indices = np.asarray(indices, dtype=int)
    if not len(indices) or not np.isin(np.asarray(folds)[indices], np.arange(1, 9)).all():
        raise ValueError('Normalization can only fit nonempty official training folds 1-8')
    total = np.zeros(12, dtype=np.float64)
    squares = total.copy()
    count = 0
    for start in range(0, len(indices), chunk_size):
        values = np.asarray(signals[indices[start:start + chunk_size]], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError('Non-finite training signal')
        total += values.sum(axis=(0, 2))
        squares += np.square(values).sum(axis=(0, 2))
        count += values.shape[0] * values.shape[2]
    mean = total / count
    std = np.sqrt(np.maximum(squares / count - mean ** 2, 1e-12))
    return {'mean': mean.tolist(), 'std': std.tolist(), 'fit_records': len(indices),
            'fit_folds': list(range(1, 9)), 'sample_count_per_lead': count}


def normalize(x, statistics):
    mean = np.asarray(statistics['mean'], dtype=np.float32)[:, None]
    std = np.asarray(statistics['std'], dtype=np.float32)[:, None]
    if mean.shape != (12, 1) or std.shape != (12, 1) or not (std > 0).all():
        raise ValueError('Invalid normalization statistics')
    result = (np.asarray(x, dtype=np.float32) - mean) / std
    if not np.isfinite(result).all():
        raise ValueError('Non-finite normalization output')
    return result


def read_waveform(path):
    import wfdb
    record = wfdb.rdrecord(str(path))
    if record.fs != 100 or record.p_signal.shape != (1000, 12):
        raise ValueError(f'Expected 10 seconds at 100 Hz: {path}')
    names = [name.upper() for name in record.sig_name]
    canonical = [lead.upper() for lead in LEADS]
    if set(names) != set(canonical) or len(set(names)) != 12 or any(u != 'mV' for u in record.units):
        raise ValueError(f'Unexpected leads or units: {path}')
    x = record.p_signal[:, [names.index(lead) for lead in canonical]].T
    if not np.isfinite(x).all():
        raise ValueError(f'Non-finite waveform: {path}')
    return x.astype(np.float32)

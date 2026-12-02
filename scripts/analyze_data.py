"""Reproducible metadata EDA and real ECG signal-processing figures."""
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
from scipy.signal import welch
from src.dataset import CLASSES, split_indices
from src.preprocessing import LEADS, filter_signal, normalize, read_waveform
from src.utils import read_config, save_json


def analyze(config):
    cache, output = Path(config['cache_dir']), Path(config['output_dir'])
    figures = output / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(cache / 'metadata.csv')
    source = pd.read_csv(Path(config['data_dir']) / 'ptbxl_database.csv')
    targets = np.load(cache / 'targets.npy')
    preprocess = json.loads((cache / 'preprocessing.json').read_text())
    splits = split_indices(metadata)
    counts = targets.sum(0)
    pd.DataFrame({'class': CLASSES, 'records': counts.astype(int),
                  'percent_of_retained_records': counts / len(targets) * 100}).to_csv(output / 'class_distribution.csv', index=False)
    cooccurrence = targets.T @ targets
    pd.DataFrame(cooccurrence.astype(int), index=CLASSES, columns=CLASSES).to_csv(output / 'label_cooccurrence.csv')
    missing = pd.DataFrame({'source_missing': source.isna().sum(), 'retained_missing': metadata.isna().sum()})
    missing.to_csv(output / 'missing_metadata.csv')
    # Official sex coding: 0=male, 1=female. Ages above 89 are deidentified.
    demographic = {'sex_coding': {'0': 'male', '1': 'female'},
                   'recorded_sex_counts': {str(k): int(v) for k, v in metadata.sex.value_counts(dropna=False).items()},
                   'age_missing': int(metadata.age.isna().sum()),
                   'age_deidentified_over_89_count': int((metadata.age > 89).sum()),
                   'age_median_at_most_89': float(metadata.loc[metadata.age <= 89, 'age'].median()),
                   'age_note': 'Values above 89 are grouped as >89; large shifted ages are not literal ages.',
                   'duration_seconds': 10, 'sampling_hz': 100, 'leads': LEADS,
                   'labels_per_record': {str(int(k)): int(v) for k, v in pd.Series(targets.sum(1)).value_counts().sort_index().items()}}
    save_json(output / 'eda_summary.json', demographic)
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes[0, 0].bar(CLASSES, counts, color='#256b91')
    axes[0, 0].set(title='Diagnostic labels (co-occurrence allowed)', ylabel='Records')
    im = axes[0, 1].imshow(cooccurrence, cmap='Blues')
    axes[0, 1].grid(False)
    axes[0, 1].set(xticks=range(5), yticks=range(5), xticklabels=CLASSES, yticklabels=CLASSES,
                   title='Label co-occurrence')
    for i in range(5):
        for j in range(5):
            axes[0, 1].text(j, i, str(int(cooccurrence[i, j])), ha='center', va='center', fontsize=7,
                             color='white' if cooccurrence[i, j] > cooccurrence.max() * 0.45 else 'black')
    axes[0, 2].hist(targets.sum(1), bins=np.arange(0.5, 6), rwidth=0.8)
    axes[0, 2].set(title='Labels per recording', xlabel='Label count', ylabel='Records', xticks=range(1, 6))
    # A 90 proxy bin represents all >89 observations; it is explicitly labeled.
    age = metadata.age.clip(upper=90)
    axes[1, 0].hist(age.dropna(), bins=np.arange(0, 101, 10), color='#378a80')
    axes[1, 0].set(title='Age (90 bin denotes all >89)', xlabel='Age / top-coded group', ylabel='Records')
    sexes = metadata.sex.map({0: 'Male', 1: 'Female'}).fillna('Missing/other').value_counts()
    axes[1, 1].bar(sexes.index, sexes.values)
    axes[1, 1].set(title='Recorded sex', ylabel='Records')
    positions = np.arange(5)
    for offset, (name, indices) in enumerate(splits.items()):
        axes[1, 2].bar(positions + (offset - 1) * 0.25, targets[indices].mean(0) * 100, 0.25, label=name)
    axes[1, 2].set(title='Split label prevalence', ylabel='Percent of records', xticks=positions, xticklabels=CLASSES)
    axes[1, 2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / 'dataset_overview.png', dpi=160)
    plt.close(fig)
    # Examples and DSP exploration use training records only.
    train = splits['train']
    examples = [int(next(i for i in train if targets[i, label] == 1)) for label in range(5)]
    time = np.arange(1000) / 100
    fig, axes = plt.subplots(5, 1, figsize=(12, 10))
    for ax, index, name in zip(axes, examples, CLASSES):
        raw = read_waveform(Path(config['data_dir']) / metadata.iloc[index].filename_lr)
        ax.plot(time, raw[1], linewidth=0.7)
        names = ', '.join(np.asarray(CLASSES)[targets[index].astype(bool)])
        ax.set(title=f'{name} example | all labels: {names}', ylabel='Lead II (mV)', xlabel='Time (s)')
    fig.tight_layout()
    fig.savefig(figures / 'diagnostic_examples.png', dpi=160)
    plt.close(fig)
    raw = read_waveform(Path(config['data_dir']) / metadata.iloc[examples[1]].filename_lr)
    filtered = filter_signal(raw, **config['preprocessing'])
    normalized = normalize(filtered, preprocess['normalization'])
    fig, axes = plt.subplots(6, 2, figsize=(13, 12), sharex=True)
    for ax, lead, waveform in zip(axes.ravel(), LEADS, raw):
        ax.plot(time, waveform, linewidth=0.7)
        ax.set(title=lead, ylabel='mV', xlabel='Time (s)')
    fig.suptitle('Real 12-lead training ECG (canonical lead order)')
    fig.tight_layout()
    fig.savefig(figures / 'twelve_lead_ecg.png', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(3, 2, figsize=(13, 10))
    for ax, signal, title in zip(axes[:, 0], [raw, filtered, normalized],
                               ['Raw lead II', 'Butterworth 0.05–40 Hz; zero-phase', 'Training-normalized lead II']):
        ax.plot(time, signal[1], linewidth=0.7)
        ax.set(title=title, xlabel='Time (s)', ylabel='Normalized units' if signal is normalized else 'mV')
    frequency = np.fft.rfftfreq(1000, 1 / 100)
    for signal, label in [(raw, 'Raw'), (filtered, 'Filtered')]:
        axes[0, 1].plot(frequency, abs(np.fft.rfft(signal[1])) / 1000, label=label, linewidth=0.7)
        f, power = welch(signal[1], fs=100, nperseg=256)
        axes[1, 1].semilogy(f, np.maximum(power, 1e-12), label=label)
    axes[0, 1].set(title='FFT amplitude spectrum', xlabel='Frequency (Hz)', ylabel='Amplitude (mV)')
    axes[1, 1].set(title='Welch power spectral density', xlabel='Frequency (Hz)', ylabel='mV²/Hz')
    for ax in axes[:2, 1]:
        ax.legend()
    axes[2, 1].plot(time, raw[1] - filtered[1], linewidth=0.7)
    axes[2, 1].set(title='Removed component (drift + noise + edge effects)', xlabel='Time (s)', ylabel='mV')
    fig.tight_layout()
    fig.savefig(figures / 'signal_processing.png', dpi=160)
    plt.close(fig)
    print('Saved real-data EDA tables and figures', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/default.yaml')
    analyze(read_config(parser.parse_args().config))

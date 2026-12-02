import ast
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

CLASSES = ['NORM', 'MI', 'STTC', 'CD', 'HYP']


def diagnostic_mapping(statements):
    rows = statements.loc[pd.to_numeric(statements['diagnostic'], errors='coerce') == 1]
    return {code: row.diagnostic_class for code, row in rows.iterrows()
            if row.diagnostic_class in CLASSES}


def make_target(scp_codes, mapping):
    codes = ast.literal_eval(scp_codes) if isinstance(scp_codes, str) else scp_codes
    if not isinstance(codes, dict) or not all(isinstance(k, str) for k in codes):
        raise ValueError('scp_codes must be a dictionary of statement codes')
    # Official example uses statement presence: likelihood=0 means unknown, not absent.
    present = {mapping[code] for code in codes if code in mapping}
    return np.asarray([label in present for label in CLASSES], dtype=np.float32)


def split_indices(metadata):
    if metadata.patient_id.isna().any() or not metadata.strat_fold.isin(range(1, 11)).all():
        raise ValueError('Missing patient ID or invalid official fold')
    masks = {'train': metadata.strat_fold.between(1, 8),
             'validation': metadata.strat_fold == 9, 'test': metadata.strat_fold == 10}
    indices = {name: np.flatnonzero(mask.to_numpy()) for name, mask in masks.items()}
    patients = {name: set(metadata.iloc[idx].patient_id) for name, idx in indices.items()}
    for left, right in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
        if patients[left] & patients[right]:
            raise ValueError(f'Patient leakage between {left} and {right}')
    if any(len(idx) == 0 for idx in indices.values()):
        raise ValueError('Every official split must contain records')
    return indices


class ECGDataset(Dataset):
    def __init__(self, cache_dir, split, return_index=False):
        root = Path(cache_dir)
        self.metadata = pd.read_csv(root / 'metadata.csv')
        self.indices = split_indices(self.metadata)[split]
        self.return_index = return_index
        self.x = np.load(root / 'signals.npy', mmap_mode='r')
        self.y = np.load(root / 'targets.npy', mmap_mode='r')
        if self.x.shape != (len(self.metadata), 12, 1000) or self.y.shape != (len(self.metadata), 5):
            raise ValueError('Corrupt cache dimensions')

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        actual = self.indices[index]
        sample = torch.from_numpy(self.x[actual].copy()), torch.from_numpy(self.y[actual].copy())
        return (*sample, int(actual)) if self.return_index else sample

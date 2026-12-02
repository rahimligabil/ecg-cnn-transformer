import numpy as np
import pandas as pd
import pytest
from src.dataset import CLASSES, diagnostic_mapping, make_target, split_indices
from src.preprocessing import filter_signal, fit_normalization, normalize


def test_official_mapping_multilabel_and_unknown_likelihood():
    statements = pd.DataFrame({'diagnostic': [1, 1, 0, 1], 'diagnostic_class': ['MI', 'CD', 'MI', 'invalid']},
                              index=['IMI', 'CRBBB', 'RHYTHM', 'OTHER'])
    mapping = diagnostic_mapping(statements)
    assert mapping == {'IMI': 'MI', 'CRBBB': 'CD'}
    np.testing.assert_array_equal(make_target("{'IMI': 100, 'CRBBB': 0, 'RHYTHM': 100}", mapping), [0, 1, 0, 1, 0])
    assert not make_target({'UNRELATED': 100}, mapping).any()
    with pytest.raises(ValueError):
        make_target('[]', mapping)


def test_patient_splits_and_leakage():
    frame = pd.DataFrame({'patient_id': [1, 1, 2, 3], 'strat_fold': [1, 8, 9, 10]})
    result = split_indices(frame)
    np.testing.assert_array_equal(result['train'], [0, 1])
    frame.loc[2, 'patient_id'] = 1
    with pytest.raises(ValueError, match='leakage'):
        split_indices(frame)
    frame.loc[2, 'patient_id'] = np.nan
    with pytest.raises(ValueError, match='Missing'):
        split_indices(frame)


def test_filter_frequency_behavior_and_finite_shape():
    # Synthetic unit-test tones validate DSP; real ECGs are used for training.
    time = np.arange(1000) / 100
    x = np.tile(np.sin(2 * np.pi * 10 * time) + np.sin(2 * np.pi * 45 * time), (12, 1))
    y = filter_signal(x)
    assert y.shape == x.shape and y.dtype == np.float32 and np.isfinite(y).all()
    raw, filtered = abs(np.fft.rfft(x[0])), abs(np.fft.rfft(y[0]))
    assert filtered[450] / raw[450] < 0.15
    assert filtered[100] / raw[100] > 0.85
    with pytest.raises(ValueError, match='Nyquist'):
        filter_signal(x, high_hz=50)
    x[0, 0] = np.nan
    with pytest.raises(ValueError, match='finite'):
        filter_signal(x)


def test_training_only_statistics_and_normalization():
    rng = np.random.default_rng(0)
    signals = rng.normal(2, 3, (6, 12, 1000)).astype(np.float32)
    signals[4:] = 1e5  # validation and test must not alter fit
    stats = fit_normalization(signals, [0, 1, 2, 3], [1, 2, 7, 8, 9, 10])
    normalized = normalize(signals[:4], stats)
    np.testing.assert_allclose(normalized.mean(axis=(0, 2)), 0, atol=1e-6)
    np.testing.assert_allclose(normalized.std(axis=(0, 2)), 1, atol=1e-6)
    assert max(stats['mean']) < 3
    with pytest.raises(ValueError, match='training folds'):
        fit_normalization(signals, [0, 4], [1, 2, 7, 8, 9, 10])


def test_constant_lead_normalization_is_finite():
    signals = np.ones((2, 12, 1000), dtype=np.float32)
    stats = fit_normalization(signals, [0, 1], [1, 2])
    assert np.isfinite(normalize(signals, stats)).all()


def test_wfdb_lead_aliases_and_reordering(monkeypatch):
    import wfdb
    from types import SimpleNamespace
    from src.preprocessing import LEADS, read_waveform
    names = [lead.upper() for lead in LEADS][::-1]
    values = np.tile(np.arange(12)[::-1], (1000, 1))
    record = SimpleNamespace(fs=100, p_signal=values, sig_name=names, units=['mV'] * 12)
    monkeypatch.setattr(wfdb, 'rdrecord', lambda path: record)
    result = read_waveform('mock')
    np.testing.assert_array_equal(result[:, 0], np.arange(12))

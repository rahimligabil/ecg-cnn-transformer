import json
from pathlib import Path
import numpy as np
import pytest
import torch
from src.dataset import ECGDataset, split_indices
from src.model import ECGCNNTransformer
from src.preprocessing import filter_signal, normalize, read_waveform
from src.utils import load_checkpoint, save_checkpoint


@pytest.mark.integration
def test_real_dataset_and_checkpoint_integration(tmp_path):
    cache = Path('data/cache')
    if not (cache / 'preprocessing.json').exists():
        pytest.skip('Prepare real PTB-XL first')
    training = ECGDataset(cache, 'train')
    validation = ECGDataset(cache, 'validation')
    test = ECGDataset(cache, 'test')
    assert len(training) > 10000 and len(validation) > 1000 and len(test) > 1000
    splits = split_indices(training.metadata)
    assert sum(map(len, splits.values())) == len(training.metadata)
    x, y = training[0]
    assert x.shape == (12, 1000) and y.shape == (5,)
    assert torch.isfinite(x).all() and set(y.tolist()) <= {0, 1}
    settings = json.loads((cache / 'preprocessing.json').read_text())
    waveform = read_waveform(Path('data/ptb-xl') / training.metadata.iloc[training.indices[0]].filename_lr)
    expected = normalize(filter_signal(waveform, **settings['filter']), settings['normalization'])
    np.testing.assert_allclose(x.numpy(), expected, atol=1e-6)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = ECGCNNTransformer().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    inputs = torch.stack([training[i][0] for i in range(4)]).to(device)
    targets = torch.stack([training[i][1] for i in range(4)]).to(device)
    loss = torch.nn.BCEWithLogitsLoss()(model(inputs), targets)
    loss.backward()
    optimizer.step()
    model.eval()
    with torch.no_grad():
        expected = model(inputs)
    path = tmp_path / 'integration.pt'
    save_checkpoint(path, {'model': model.state_dict(), 'optimizer': optimizer.state_dict()})
    restored = ECGCNNTransformer().to(device).eval()
    checkpoint = load_checkpoint(path, device)
    restored.load_state_dict(checkpoint['model'])
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.1)
    restored_optimizer.load_state_dict(checkpoint['optimizer'])
    assert restored_optimizer.param_groups[0]['lr'] == optimizer.param_groups[0]['lr']
    assert len(restored_optimizer.state) == len(optimizer.state)
    with torch.no_grad():
        torch.testing.assert_close(expected, restored(inputs), rtol=0, atol=0)


@pytest.mark.integration
def test_trained_inference_reproduces_cached_processing():
    checkpoint = Path('checkpoints/best.pt')
    if not checkpoint.exists() or not Path('results/thresholds.json').exists():
        pytest.skip('Train and evaluate the final model first')
    from src.inference import infer, load_model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, saved = load_model(checkpoint, device)
    dataset = ECGDataset(saved['config']['cache_dir'], 'train')
    path = Path(saved['config']['data_dir']) / dataset.metadata.iloc[dataset.indices[0]].filename_lr
    actual = infer(path, str(checkpoint), device=str(device))
    x, _ = dataset[0]
    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
        expected = model(x.unsqueeze(0).to(device)).float().sigmoid()[0].cpu().numpy()
    np.testing.assert_allclose([c['probability'] for c in actual['classes'].values()], expected, rtol=0, atol=1e-6)

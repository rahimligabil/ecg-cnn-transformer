"""Inference for a local WFDB record, using checkpoint preprocessing."""
import argparse
import hashlib
from pathlib import Path
import json
import torch
from src.dataset import CLASSES
from src.model import ECGCNNTransformer
from src.preprocessing import filter_signal, normalize, read_waveform
from src.utils import load_checkpoint, save_json


def load_model(checkpoint, device):
    saved = load_checkpoint(checkpoint, device)
    if saved.get('smoke_only'):
        raise ValueError('Smoke checkpoints cannot be used as final trained models')
    model = ECGCNNTransformer(**saved['config']['model']).to(device).eval()
    model.load_state_dict(saved['model'])
    return model, saved


@torch.inference_mode()
def infer(record, checkpoint='checkpoints/best.pt', threshold_path='results/thresholds.json', device=None):
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    model, saved = load_model(checkpoint, device)
    thresholds_file = json.loads(Path(threshold_path).read_text())
    if (thresholds_file['checkpoint_epoch'] != saved['epoch']
            or thresholds_file['preprocessing_fingerprint'] != saved['preprocessing']['fingerprint']
            or thresholds_file['checkpoint_sha256'] != hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
            or thresholds_file['classes'] != CLASSES):
        raise ValueError('Threshold artifact does not match checkpoint')
    x = normalize(filter_signal(read_waveform(record), **saved['preprocessing']['filter']),
                  saved['preprocessing']['normalization'])
    with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
        probabilities = model(torch.from_numpy(x).unsqueeze(0).to(device)).float().sigmoid()[0].cpu().tolist()
    thresholds = thresholds_file['thresholds']
    return {'notice': 'Research prototype; not a clinically validated diagnostic system.',
            'classes': {name: {'probability': float(prob), 'threshold': threshold, 'positive': prob >= threshold}
                        for name, prob, threshold in zip(CLASSES, probabilities, thresholds)}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('record', help='WFDB record path without .hea or .dat suffix')
    parser.add_argument('--checkpoint', default='checkpoints/best.pt')
    parser.add_argument('--thresholds', default='results/thresholds.json')
    parser.add_argument('--output')
    parser.add_argument('--device')
    args = parser.parse_args()
    result = infer(args.record, args.checkpoint, args.thresholds, args.device)
    if args.output:
        save_json(args.output, result)
    print(json.dumps(result, indent=2))

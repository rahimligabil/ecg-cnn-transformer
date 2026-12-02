"""Measured GPU latency and analytic multiply-accumulate counts."""
import argparse
import json
import time
import numpy as np
import pandas as pd
from pathlib import Path
import torch
from src.inference import load_model
from src.utils import save_json, seed_all
from src.preprocessing import read_waveform, filter_signal, normalize


def architecture_cost(config, input_length=1000):
    """MACs per record; excludes elementwise ops, softmax, norms and biases."""
    c, length, kernel, cnn = config['in_channels'], input_length, config['kernel_size'], []
    for out, stride in zip(config['channels'], config['strides']):
        length = (length + stride - 1) // stride
        main = length * (c * out * kernel + out * out * kernel)
        shortcut = length * c * out if c != out or stride != 1 else 0
        cnn.append({'output_channels': out, 'output_steps': length, 'macs': main + shortcut})
        c = out
    d, f = config['d_model'], config['dim_feedforward']
    projection = length * c * d if c != d else 0
    per_layer = {'qkv_and_output_projection_macs': 4 * length * d * d,
                 'attention_qk_av_macs': 2 * length * length * d,
                 'feedforward_macs': 2 * length * d * f}
    pool = 2 * length * d
    head = d * config['num_classes']
    total = sum(stage['macs'] for stage in cnn) + projection + sum(per_layer.values()) * config['num_layers'] + pool + head
    return {'input': [12, input_length], 'cnn_stages': cnn, 'projection_macs': projection,
            'transformer_per_layer': per_layer, 'transformer_layers': config['num_layers'],
            'attention_pool_macs': pool, 'head_macs': head, 'total_macs_per_record': total,
            'approximate_flops_per_record': 2 * total,
            'exclusions': 'Elementwise activations, normalization, softmax, dropout, bias, preprocessing; MAC=2 FLOPs',
            'attention_score_elements_per_layer_per_record': config['nhead'] * length * length}


@torch.inference_mode()
def benchmark(checkpoint, output_dir=None):
    if not torch.cuda.is_available():
        raise RuntimeError('GPU measurements require CUDA')
    seed_all(42)
    device = torch.device('cuda')
    model, saved = load_model(checkpoint, device)
    runs = []
    for batch_size in [1, saved['batch_size']]:
        x = torch.randn(batch_size, 12, 1000, device=device)
        with torch.autocast('cuda'):
            for _ in range(30):
                model(x)
            torch.cuda.synchronize()
            times = []
            for _ in range(100):
                torch.cuda.synchronize()
                start = time.perf_counter()
                model(x)
                torch.cuda.synchronize()
                times.append((time.perf_counter() - start) * 1000)
        ordered = sorted(times)
        median = float(np.median(times))
        runs.append({'batch_size': batch_size, 'median_latency_ms': median,
                     'p95_latency_ms': float(np.percentile(times, 95)), 'mean_latency_ms': sum(times) / len(times),
                     'records_per_second_at_median': batch_size * 1000 / median})
    summary_path = Path(saved['config']['output_dir']) / 'training_summary.json'
    summary = json.loads(summary_path.read_text())
    # Warm-file end-to-end path: WFDB read, CPU DSP, transfer and GPU forward.
    metadata = pd.read_csv(Path(saved['config']['cache_dir']) / 'metadata.csv')
    row = metadata.loc[metadata.strat_fold.between(1, 8)].iloc[0]
    record = Path(saved['config']['data_dir']) / row.filename_lr
    def whole_inference():
        prep = saved['preprocessing']
        x = normalize(filter_signal(read_waveform(record), **prep['filter']), prep['normalization'])
        x = torch.from_numpy(x).unsqueeze(0).to(device)
        with torch.autocast('cuda'):
            return model(x).float().sigmoid().cpu()
    for _ in range(10):
        whole_inference()
    end_to_end = []
    for _ in range(100):
        torch.cuda.synchronize()
        start = time.perf_counter()
        whole_inference()
        torch.cuda.synchronize()
        end_to_end.append((time.perf_counter() - start) * 1000)
    result = {**summary, 'checkpoint_bytes': Path(checkpoint).stat().st_size,
              'weight_tensor_bytes': sum(p.numel() * p.element_size() for p in model.state_dict().values()),
              'inference': runs, 'precision': 'CUDA autocast float16', 'warmup_iterations': 30,
              'timed_iterations': 100, 'timing': 'host wall clock with CUDA synchronization each iteration',
              'preprocessing_included': False, 'input_device_transfer_included': False,
              'end_to_end': {'batch_size': 1, 'median_latency_ms': float(np.median(end_to_end)),
                 'p95_latency_ms': float(np.percentile(end_to_end, 95)), 'warmup_iterations': 10,
                 'timed_iterations': 100, 'scope': 'Warm-file WFDB read, CPU filtering/normalization, host-to-GPU transfer, model, sigmoid and CPU probabilities; model/checkpoint load excluded'},
              'architecture_cost': architecture_cost(saved['config']['model'])}
    save_json(Path(output_dir or saved['config']['output_dir']) / 'computational_performance.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='checkpoints/best.pt')
    parser.add_argument('--output-dir')
    args = parser.parse_args()
    benchmark(args.checkpoint, args.output_dir)

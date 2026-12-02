# 12-Lead ECG Classification with CNN–Transformer

A lightweight PyTorch model for multi-label PTB-XL classification, with residual 1D convolutions, temporal self-attention and learned attention pooling. The pipeline includes signal processing, patient-disjoint training, controlled experiments, evaluation and inference.

This independent implementation extends research initiated during a previous AI internship; the code and reported experiments were subsequently developed independently.

## Dataset

[PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) provides 10-second, 12-lead ECGs. This project uses the official **100 Hz** signals (`[12,1000]`) and five diagnostic superclasses: **NORM, MI, STTC, CD, HYP**. Labels can co-occur and follow the official diagnostic SCP mapping.

Of 21,799 recordings from 18,869 patients, **21,388 recordings / 18,617 patients** were retained. The 411 exclusions had no target diagnostic superclass. Waveform files passed official SHA256 checks; retained data had no exact duplicate waveforms or cross-split patient overlap.

| Split | Official folds | ECGs | Patients |
|---|---|---:|---:|
| Training | 1–8 | 17,084 | 14,823 |
| Validation | 9 | 2,146 | 1,917 |
| Test | 10 | 2,158 | 1,877 |

[Dataset statistics](results/dataset_statistics.json) and [analysis notebook](notebooks/01_dataset_analysis.ipynb) provide class support, co-occurrence and demographics.

## Signal processing

WFDB signals are checked for lead order, physical mV, dimensions and finite values. Offline Butterworth filtering uses **0.05–40 Hz**, order 2, stable second-order sections and forward/backward zero-phase application. Per-lead mean/std are fitted exclusively on training folds. No mains notch is applied at 100 Hz.

Training-only augmentation uses a shared amplitude factor **0.95–1.05**, shared shifts of **±5 samples** with replicated boundaries, and electrode-derived Gaussian noise (**0.005 mV electrode SD**). Each transform has probability 0.5. Augmentation operates in physical units after filtering and before reapplying fixed normalization; validation/test preprocessing is deterministic. Noise preserves limb-lead relationships. These conservative ranges remain assumptions about label preservation.

## Architecture

```mermaid
flowchart LR
    A["12 × 1000 ECG"] --> B["Residual CNN: 32 × 500"]
    B --> C["Residual CNN: 64 × 250"]
    C --> D["Residual CNN: 128 × 125"]
    D --> E["Sinusoidal position encoding"]
    E --> F["3 Transformer encoders: width 128, 4 heads, FFN 256"]
    F --> G["LayerNorm + learned attention pooling"]
    G --> H["5 independent logits"]
```

Each CNN stage uses two kernel-7 convolutions, BatchNorm, GELU, dropout and a projection shortcut when dimensions change. Pre-LayerNorm Transformer layers have residual attention/feedforward paths. Temporal attention pooling learns aggregation weights; a linear head produces multi-label logits. Sigmoid converts logits to probabilities.

**635,334 trainable parameters · 100.10M forward MACs / 200.19M approximate FLOPs per ECG.** No pretrained weights or additional architectures. [Technical documentation](docs/technical_explanation.md) explains equations, shapes, receptive fields and component costs.

## Experiments and results

Eight configurations were compared using validation data and selection seed 42. Mild augmentation won; stronger combined regularization did not. The final configuration kept dropout 0.1, AdamW LR 0.001, weight decay 0.0001, training-derived positive BCE weights, batch 128, FP16 training, gradient clipping and ReduceLROnPlateau. Training allowed 100 epochs with patience 20, selecting checkpoints by validation macro-AUROC.

The frozen configuration was trained afresh with seeds **42, 123 and 2026**. Per-class F1 thresholds used validation only; fixed-0.5 results are also retained. This is a **follow-up evaluation on the previously observed test partition**, not a new confirmatory study.

| Experiment | macro_auroc | macro_f1 | macro_auprc |
|---|---|---|---|
| Original seed 42 | 0.9192 | 0.7297 | 0.8006 |
| Seed 42 | 0.9232 | 0.7372 | 0.8114 |
| Seed 123 | 0.9244 | 0.7397 | 0.8096 |
| Seed 2026 | 0.9244 | 0.7348 | 0.8182 |
| Final mean ± sample SD | 0.9240 ± 0.0007 | 0.7372 ± 0.0025 | 0.8131 ± 0.0046 |

SD is sample standard deviation across three training seeds, **not a patient-level confidence interval**. HYP remained hardest: mean F1 **0.5988**, mean average precision **0.6610**. The selected-checkpoint train–validation AUROC gap increased from **0.0316 to 0.0389**: improved observed test ranking did not demonstrate reduced overfitting by this measure.

![Original versus refined performance](experiments/figures/original_vs_refined.png)

[Eight-configuration summary](experiments/refinement_comparison.csv) · [Three-seed metrics](experiments/final/aggregate_metrics.json) · [Experimental protocol and reproduction](docs/experimental_report.md) · [Class and subgroup errors](docs/error_analysis.md)

## Computational performance

Measured on an **RTX 4060 Laptop GPU, 8 GB**, Windows, PyTorch 2.7.1+cu128. Peak allocated memory was **414.74 MiB** per final run.

| Seed | Epochs | Best | Train (s) | Model (ms) | End-to-end (ms) |
|---|---|---|---|---|---|
| 42 | 34 | 14 | 168.4291 | 2.9338 | 5.5904 |
| 123 | 34 | 14 | 159.0191 | 2.9489 | 6.4285 |
| 2026 | 31 | 11 | 141.3534 | 2.8749 | 7.1575 |

Model timing: FP16, 30 warmups and 100 synchronized calls, device-resident input. End-to-end timing: 10 warmups / 100 calls including warm-file WFDB reading, CPU preprocessing, transfer and GPU inference; model loading excluded. Training times include clean-training/validation evaluation and checkpoint writes, so comparison with the original 62.09-second run is not a controlled speed comparison. [Full computational measurements](experiments/final/computational_comparison.csv).

## Installation and execution

Python **3.12** was tested; training requires a compatible NVIDIA driver and CUDA-enabled PyTorch.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m scripts.download_data
python -m scripts.prepare_data
python -m src.train --config configs/default.yaml
python -m src.evaluate --checkpoint checkpoints/manual/best.pt
python -m scripts.benchmark --checkpoint checkpoints/manual/best.pt
python -m src.inference data/ptb-xl/records100/00000/00001_lr --checkpoint checkpoints/manual/best.pt --thresholds experiments/manual/results/thresholds.json
python -m pytest -q
```

The downloader supports resume/retries and checksum verification; it downloads the official ZIP and extracts only 100 Hz files. Allow several GB for dependencies, data and cache. [requirements-lock.txt](requirements-lock.txt) records the tested Windows dependency set. Checkpoints and data are generated locally. Use a new output/checkpoint directory for each run; completed runs are protected against overwriting. Full eight-configuration/three-seed replay commands are in the [experimental protocol](docs/experimental_report.md#reproduction).

## Scientific limitations

One historical dataset and a previously observed test partition limit generalization claims. Eight configurations were selected with one seed; three final seeds do not quantify patient sampling uncertainty or establish improved stability over a multi-seed baseline. No external validation, patient-bootstrap intervals, calibration, prospective clinical utility or architecture ablation was performed. Demographic rates are descriptive, record-weighted and suppressed for insufficient support; they do not establish fairness. Reduced bandwidth, filtering edges, uncertain labels and augmentation assumptions remain limitations. CUDA attention can be nondeterministic despite seeded runs. Attention weights are not validated clinical explanations. **Research prototype; not a clinically validated diagnostic system.**

## References and attribution

- Wagner et al., [PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/), DOI [10.13026/kfzx-aw45](https://doi.org/10.13026/kfzx-aw45), and [Scientific Data 7, 154 (2020)](https://doi.org/10.1038/s41597-020-0495-6).
- Strodthoff et al., [Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL](https://arxiv.org/abs/2004.13701), IEEE JBHI (2021); [reference implementation](https://github.com/helme/ecg_ptbxl_benchmarking).
- He et al., [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385), CVPR (2016); Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), NeurIPS (2017).
- Raghu et al., [Data Augmentation for Electrocardiograms](https://proceedings.mlr.press/v174/raghu22a.html), CHIL (2022).
- Kligfield et al., [ECG standardization, Part I](https://doi.org/10.1016/j.jacc.2007.01.024), JACC (2007).

Original code: [MIT](LICENSE). PTB-XL and derived waveform figures: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), attributed to Wagner et al. and PhysioNet. Figures show the stated filtering, normalization or augmentation. The benchmark repository was consulted for protocol; its code was not copied.

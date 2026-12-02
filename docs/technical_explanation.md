# Technical explanation

## Clinical signal and task

An ECG records voltage differences associated with cardiac electrical activity at the body surface. Twelve leads provide different spatial views, rather than twelve independent hearts: limb leads I, II, III, aVR, aVL and aVF, plus precordial leads V1–V6. Limb leads have algebraic dependencies. P waves broadly reflect atrial depolarization, QRS complexes ventricular depolarization, and T waves ventricular repolarization; this project does not delineate or clinically interpret these components.

The official PTB-XL 100 Hz recordings contain 10 seconds × 100 samples/second = 1000 samples per lead. A model input is `[B,12,1000]`, in a canonical lead order explicitly checked against WFDB headers. Header capitalization is normalized, and physical units must be mV. Targets are multi-hot vectors in the fixed order **NORM, MI, STTC, CD, HYP**: normal ECG, myocardial infarction, ST/T change, conduction disturbance, hypertrophy. Multiple diagnostic superclasses may coexist. These are dataset annotation categories, not a complete clinical diagnosis.

Only diagnostic SCP statements are mapped through the official `diagnostic_class` column. A statement likelihood of zero means unknown likelihood; statement presence is retained, following the official example. Rhythm/form-only records without any of the five diagnostic labels are excluded, not assigned made-up superclass labels. Missing sex/age does not prevent waveform training because neither is a model input. Exclusions and split counts are measured by preparation.

## Offline digital signal processing

Sampling at 100 Hz gives a Nyquist frequency of 50 Hz. Spectral content above it cannot be reconstructed. A 50 Hz notch sits at Nyquist and a 60 Hz notch exceeds it; neither is used. Reduced sampling may discard high-frequency QRS information important for diagnostic measurements. The original 500 Hz signal would be more appropriate for some morphology measurements, but is outside this experiment's input protocol.

Baseline wander is slow variation from sources such as motion and respiration. Higher-frequency noise can arise from muscle activity and acquisition artifacts. The configurable second-order Butterworth band-pass uses 0.05–40 Hz. The low high-pass cutoff is conservative about slow morphology; it cannot fully remove baseline wander in every 10-second recording. A Butterworth low-pass prototype has squared magnitude

\[
|H(j\omega)|^2=\frac{1}{1+(\omega/\omega_c)^{2n}}.
\]

SciPy transforms the prototype to a digital band-pass and returns second-order sections. `sosfiltfilt` applies the filter forwards and backwards, giving zero phase and magnitude response \(|H|^2\); the effective order doubles. `butter(N=2, btype='bandpass')` already creates a fourth-order band-pass transfer function before that second pass. Cutoff frequencies are single-pass design cutoffs, not final forward-backward −3 dB points. Filtering costs O(12 T S), where S is the small number of sections, on CPU during cache preparation. The default padding is finite and edge artifacts remain, especially for a cutoff whose period exceeds the record duration. No claim is made that this filter is optimal or preserves every diagnostic feature. AHA guidance motivates preserving low-frequency diagnostic content; 40 Hz is a practical reduced-bandwidth choice for this research protocol, not a clinical acquisition standard.

The discrete Fourier transform is \(X[k]=\sum_{t=0}^{T-1}x[t]e^{-j2\pi kt/T}\). FFT computes it in O(T log T). Its magnitude describes frequency content without time localization. Welch PSD averages windowed periodograms to estimate power per Hz, trading frequency resolution for reduced variance. Figures show raw/filtered spectra and raw, filtered and normalized real ECGs. These are descriptive analyses; no automatic P/QRS/T annotation is inferred.

Per-lead population statistics are computed exclusively over filtered training samples from folds 1–8:

\[
\mu_c=\frac{1}{N_{tr}T}\sum_{i,t}x_{ict},\quad
\sigma_c=\sqrt{\frac{1}{N_{tr}T}\sum_{i,t}x_{ict}^2-\mu_c^2},\quad
z_{ict}=\frac{x_{ict}-\mu_c}{\max(\sigma_c,10^{-6})}.
\]

Accumulation uses float64. One fixed affine transformation per lead preserves differences in amplitude between records for a given lead. It rescales cross-lead amplitudes differently, unlike a shared scalar; the saved scales make this explicit and reversible. It avoids forcing every individual ECG to unit variance. Filtering and normalization reject non-finite values. Normalization costs O(12T) and uses 24 saved scalars.

## The single model

```mermaid
flowchart LR
    A["ECG B × 12 × 1000"] --> B["Residual CNN 32 × 500"]
    B --> C["Residual CNN 64 × 250"]
    C --> D["Residual CNN 128 × 125"]
    D --> E["Transpose B × 125 × 128"]
    E --> F["Sinusoidal position + dropout"]
    F --> G["3 Transformer encoders: 4 heads, FFN 256"]
    G --> H["Final LayerNorm"]
    H --> I["Learned temporal attention pooling: B × 128"]
    I --> J["Dropout + Linear: B × 5 logits"]
```

The model is trained from random initialization; no pretrained weights or additional model architectures are present. Width, odd kernel size, strides, embedding, head count, feedforward width and dropout are configurable in YAML. Exactly three CNN stages and five logits are enforced. Default width is already 128 at the CNN output, so a feature projection is an identity. A learned linear projection is created only when the configured last CNN width differs from the embedding width, avoiding a redundant default layer.

### Residual 1D encoder

A convolution computes \(u_{o,t}=\sum_{c=1}^{C_{in}}\sum_{r=0}^{k-1}W_{ocr}x_{c,st+r-p}\). A learned kernel detects local multi-lead waveform patterns. Each stage applies kernel-7 stride-2 Conv1d → BatchNorm → GELU → dropout → kernel-7 stride-1 Conv1d → BatchNorm, then adds a projection shortcut and applies GELU:

\[
y=\operatorname{GELU}(F(x)+P(x)).
\]

The 1×1 stride-2 projection aligns both channel count and time length; BatchNorm on that branch aligns scale. An identity shortcut is used when both dimensions are unchanged in a configurable stage. Residual addition supplies a shorter gradient path; it does not establish a performance gain without an ablation. Conv bias is disabled because BatchNorm supplies offsets. During training BatchNorm uses minibatch statistics and maintains running mean/variance; inference uses the training-derived running statistics. GELU \(x\Phi(x)\) is a smooth nonlinear activation. Dropout randomly zeros activations with probability 0.1 at training time and rescales survivors; it is disabled at evaluation.

With padding 3, \(T_{out}=\lfloor(T+2p-k)/s\rfloor+1=\lceil T/2\rceil\). Strided convolution learns downsampling but has no explicit anti-aliasing guarantee. Successive main-path receptive fields are 19, 55 and 127 original samples, or 0.19, 0.55 and 1.27 seconds. The recurrence is \(r'=r+(k-1)j,\ j'=js\), starting with r=j=1 and accounting for both convolutions in each stage. Adjacent final tokens are spaced 8 input samples (80 ms), with overlapping receptive fields. These tokens represent local waveform summaries, not isolated clinical events.

| Component | Output per batch | Default MACs per record |
|---|---|---:|
| Residual stage 1, 12→32 | B × 32 × 500 | 5,120,000 |
| Residual stage 2, 32→64 | B × 64 × 250 | 11,264,000 |
| Residual stage 3, 64→128 | B × 128 × 125 | 22,528,000 |
| Transpose / identity feature projection | B × 125 × 128 | 0 |

For two convolutions plus a projection, stage cost is approximately \(T'(kC_{in}C_{out}+kC_{out}^2+C_{in}C_{out})\) MACs. BatchNorm/activation/dropout/residual elementwise operations are additional O(BTC). CNN computation is linear in time length. Training activations consume more memory than weights.

### Positional encoding

Self-attention alone does not encode chronological position. Fixed sinusoidal features are added to each token:

\[
PE_{t,2i}=\sin(t/10000^{2i/d}),\quad PE_{t,2i+1}=\cos(t/10000^{2i/d}).
\]

These identify positions within the downsampled sequence rather than literal seconds; one token step corresponds to 80 ms by default. The tensor stays `[B,125,128]`. There are no trainable positional parameters. Addition and embedding dropout cost O(BLd), where L=125, d=128. A persistent buffer supports the configured maximum token length; shorter input lengths work within that limit. Training and inference still explicitly require the dataset protocol of 1000 samples.

### Three Transformer encoder layers

Each layer uses four heads with head dimension 128/4=32. For a single head,

\[
Q=XW_Q,\ K=XW_K,\ V=XW_V,\quad
A=\operatorname{softmax}(QK^T/\sqrt{32}),\quad O=AV.
\]

Q, K and V have shape `[B,4,125,32]` after splitting the embedding. Conceptual scores have shape `[B,4,125,125]`. Heads are concatenated to `[B,125,128]` and output-projected. Attention links distant local summaries throughout the ten-second recording. Attention weights, including pooling weights, are not validated explanations of diagnostic causality.

PyTorch's encoder includes both required residual connections, dropout and **pre-LayerNorm**:

\[
U=X+D(\operatorname{MHA}(\operatorname{LN}(X))),\quad
Y=U+D(W_2D(\operatorname{GELU}(W_1\operatorname{LN}(U)+b_1))+b_2).
\]

The feedforward path is token-wise 128→256→128: `[B,125,128] → [B,125,256] → [B,125,128]`. LayerNorm normalizes features of each token, \(\gamma(x-\mu)/\sqrt{\sigma^2+\epsilon}+\beta\), independent of other records; cost is O(BLd). A final LayerNorm follows the three encoders. Each layer has its own parameters; copied PyTorch encoder layers are independently reinitialized for weight matrices.

Per encoder layer, QKV/output projections cost \(4Ld^2=8,192,000\) MACs, QK and AV cost \(2L^2d=4,000,000\), and feedforward linear maps cost \(2Ldf=8,192,000\). The total is **20,384,000 MACs per layer**, or **61,152,000 for three**. Softmax, norms, GELU and dropout add elementwise work. Attention is O(BL²d) in arithmetic and conceptually O(BhL²) in score storage; optimized PyTorch kernels may avoid explicitly storing the full score tensor. Reducing L from 1000 to 125 reduces score count by 64× (4,000,000 to 62,500 per record per layer) and linear projection work by 8×. This is a theoretical comparison of sequence lengths within this architecture, not a trained alternative model.

### Learnable attention pooling and classification

For token \(h_t\), a small linear scorer learns \(e_t=w^Th_t+b\). Temporal weights and the pooled embedding are

\[
\alpha_t=\frac{e^{e_t}}{\sum_s e^{e_s}},\quad g=\sum_t\alpha_th_t.
\]

Softmax is across **time**, producing `[B,125]`; g has shape `[B,128]`. This learns where to aggregate information instead of forcing uniform weights. The scorer uses 129 trainable parameters (its common bias cancels in softmax and adds no effective capacity). Scoring plus weighted sum costs approximately 2Ld=32,000 MACs and O(BL) weight storage. The pooling is shared across classes and supplies no per-class temporal localization guarantee.

The classification head is dropout → Linear(128,5): `[B,128] → [B,5]`. It has 645 parameters and costs 640 MACs. No softmax constrains classes to sum to one. Sigmoid \(p_c=1/(1+e^{-z_c})\) is applied only for reporting probabilities. Class-weighted training optimizes

\[
\mathcal L=-\frac{1}{5B}\sum_{i,c}[w_cy_{ic}\log\sigma(z_{ic})+(1-y_{ic})\log(1-\sigma(z_{ic}))].
\]

`BCEWithLogitsLoss` combines sigmoid and cross-entropy stably. Positive weights \(w_c=(N_{tr}-n_c)/n_c\) use only training counts. They can improve positive-class gradient balance but can affect probability calibration, so outputs are not claimed to be calibrated clinical risks.

### Total computational footprint

Default total and trainable parameters are both **635,334**, about 2.54 MB in FP32 parameter storage. The analytic forward estimate is **100,096,640 MACs per record**, approximately **200,193,280 FLOPs** with one MAC counted as two FLOPs. It excludes biases, normalization, nonlinearities, softmax, dropout, preprocessing, optimizer and backward work. Buffer and checkpoint storage exceed parameter storage; resumable checkpoints also include optimizer state and positional/running-statistic buffers. Arithmetic estimates are not latency measurements. `scripts/benchmark.py` reports both analytic cost and synchronized real GPU timings separately.

Batch size is selected using two actual mixed-precision training steps with AdamW for each candidate, including optimizer-state allocations. The largest tested batch within 65% of total VRAM is selected, with OOM handling. Autocast uses FP16 for suitable CUDA operations; loss scaling helps prevent gradient underflow. Gradient clipping follows unscaling. Peak allocated/reserved memory is measured during full training. Values do not include every other process's GPU allocations. The laptop's power and thermal conditions can affect throughput.

## Scientific evaluation and reproducibility

All retained patient identifiers are asserted disjoint across official training folds 1–8, validation fold 9 and test fold 10. Multiple ECGs from a patient may exist inside one split. Exact duplicate waveforms are checked; cross-patient duplicates abort preparation for audit. Learning normalization on all records, choosing thresholds using test outcomes, or letting one patient's signals span partitions would leak information and bias evaluation.

AdamW uses weight decay separately from adaptive gradient updates. A validation macro-AUROC plateau halves the learning rate after three non-improving scheduler epochs. Early stopping uses twenty non-improving epochs; a 100-epoch cap bounds work. The best model maximizes validation macro-AUROC. The separate real-minibatch overfit check and short training integration run do not produce the final model. Smoke checkpoints are explicitly rejected by final inference/evaluation. Full training starts from fresh seeded initialization. Epoch-boundary checkpoints store model, optimizer, scheduler, scaler, batch shuffle generator, PyTorch CPU/CUDA RNG state, history and preprocessing. Deterministic settings improve repeatability but some GPU algorithms may warn about nondeterminism; exact cross-hardware equality is not promised.

Only after training finishes are thresholds fitted to maximize per-class F1 on validation data; ties select the lowest candidate probability. The frozen model and thresholds then run on test fold 10. Default 0.5 and selected-threshold metrics are both saved. AUROC measures ranking of positives above negatives across thresholds; macro averages classes equally, micro pools decisions. Average precision is the non-interpolated area summary used here as AUPRC. Precision=TP/(TP+FP), recall or sensitivity=TP/(TP+FN), specificity=TN/(TN+FP), and F1=2TP/(2TP+FP+FN). F1 depends on threshold and prevalence; AUROC can conceal low positive precision in imbalanced data. Undefined rates are JSON null, and macro metrics average defined classes with supports available for inspection.

Inference benchmarks use warmup, CUDA synchronization and 100 timed forward calls for single-record and selected-batch inputs. Timings exclude CPU preprocessing and host-device copies. Full training duration includes validation and prior-epoch checkpoint overhead, but excludes download/preparation/sanity checks; final summary serialization is outside the last reported interval. Results are saved as JSON/CSV and figures, never inferred from architecture size.

## Source map and limitations

`scripts/download_data.py` resumes the official ZIP download, extracts 100 Hz waveforms and verifies SHA256 checksums. The full archive downloads unused 500 Hz bytes to avoid tens of thousands of small requests. `scripts/prepare_data.py` validates records, maps labels, checks leakage, fits statistics and writes memory-mapped caches. `scripts/analyze_data.py` creates EDA and DSP figures from real training signals. `src/dataset.py`, `src/preprocessing.py` and `src/model.py` define the core input/processing/model path. `src/train.py` handles training and resume; `src/metrics.py` computes metrics; `src/evaluate.py` freezes thresholds and evaluates; `src/inference.py` reproduces checkpoint preprocessing; `scripts/benchmark.py` measures compute. `src/utils.py` centralizes configuration, seeds and atomic checkpoint writes. Notebooks invoke the same implementations to avoid divergent logic.

The original single-seed experiment is followed by a frozen three-seed refinement study on the same already observed test partition. It does not prove external generalization, prospective clinical utility, calibration, fairness, or superiority to published architectures. Training-setting ablations were performed, but no architecture ablation establishes that attention pooling, three encoders or residual CNN stages improve performance over a simpler model. Filtering edges, reduced bandwidth, label uncertainty, class imbalance and validation-threshold overfitting remain limitations. Patient-level confidence intervals and external validation are future work. All new implementation and experiments occurred after the internship research described in the README.

## References

- [PTB-XL v1.0.3 dataset and official mapping/fold documentation](https://physionet.org/content/ptb-xl/1.0.3/), Wagner et al. (2022), DOI 10.13026/kfzx-aw45. CC BY 4.0.
- [PTB-XL original dataset publication](https://doi.org/10.1038/s41597-020-0495-6), Wagner et al., Scientific Data 7, 154 (2020). Direct publisher access initially failed; indexed publisher text and the [metadata table in the paper](https://www.nature.com/articles/s41597-020-0495-6.pdf#page=6) subsequently verified demographic coding. Counts in the 2020 paper precede duplicate removals; this experiment uses v1.0.3 counts measured locally.
- [Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL](https://arxiv.org/abs/2004.13701), Strodthoff et al.; published IEEE JBHI 25(5), 1519–1528 (2021). [Accompanying repository](https://github.com/helme/ecg_ptbxl_benchmarking), GPL-3.0; consulted for protocol, no implementation copied.
- [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385), He et al. (2015 preprint; CVPR 2016). Residual-learning foundation, adapted here to 1D signals.
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762), Vaswani et al., NeurIPS (2017).
- [AHA/ACCF/HRS ECG standardization statement, Part I](https://www.jacc.org/doi/full/10.1016/j.jacc.2007.01.024), Kligfield et al., JACC 49(10), 1109–1127 (2007), DOI 10.1016/j.jacc.2007.01.024; also published in Circulation 115, 1306–1324. Direct publisher access failed, but indexed primary text verified the 0.05 Hz guidance and warned that 40 Hz filtering is below the bandwidth required for diagnostic acquisition.
- [SciPy sosfiltfilt documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html) and [PyTorch installation documentation](https://pytorch.org/get-started/locally/).
- [Requested Kaggle wrangling notebook](https://www.kaggle.com/code/khyeh0719/ptb-xl-dataset-wrangling): page returned no readable content; not used as scientific evidence.


## Follow-up refinement and precise training semantics

Predeclared primary criterion: maximum validation macro-AUROC, with exact ties broken by validation macro-AUPRC then identifier. **c04_augmentation** won at validation macro-AUROC **0.9293**. The frozen settings are LR=0.001, AdamW weight decay=0.0001, dropout=0.1, positive BCE weighting=True, augmentation=True, batch size 128, ReduceLROnPlateau factor 0.5/patience 3, clipping norm 1.0, max epochs 100 and early-stop patience 20. No warmup/cosine schedule or new loss function was introduced. The complete procedure and representative seed 42 were frozen before final test evaluation. Seeds 42, 123 and 2026 were then freshly trained; the seed-42 selection run was not reused as final training.

The optional training-only transformations operate after cached filtering: undo fixed per-lead normalization to mV, apply one global amplitude factor per ECG (uniform 0.95–1.05), shift all leads together by an integer uniformly in −5…5 samples (±50 ms) with replicated boundaries, add electrode-derived Gaussian noise, then reapply the same fixed normalization. Each transform has an independent 0.5 application probability per record. Noise samples nine electrode perturbations (RA, LA, LL and six chest electrodes) at σ=0.005 mV, then maps them to leads, preserving the limb-lead algebra. The primary I/II/III noise standard deviation is √2×0.005≈0.0071 mV; augmented leads have correlated noise rather than arbitrary independent channel distortion. No reversal, lead flipping, aggressive cropping or baseline-wander augmentation is used. Shifts replace at most 0.5% of the recording boundary. These mild ranges are investigator-selected hypotheses, not clinically certified label-preserving bounds. Noise is added after filtering to model residual measurement noise, so it can reintroduce small components above 40 Hz. Amplitude-sensitive labels and boundary effects remain limitations. Raghu et al. (CHIL 2022) support evaluating augmentation by task rather than assuming a universal gain; numerical ranges here were predeclared locally, not copied as proven optimal values.

Augmentation alone changed validation macro-AUROC by +0.0035 against the extended control. Within the matched combined setting, augmentation changed it by +0.0021. The selected configuration has augmentation **enabled**. These single-selection-seed comparisons are not general causal estimates.

For a cached normalized signal z, augmentation first reconstructs physical x=zσ+μ. One shared amplitude factor a gives x′=ax; temporal shift uses x′[c,t]=x[c,clip(t−δ,0,T−1)] for every lead c with the same δ. Independent transform masks have probability 0.5 per record. Electrode potentials ε_RA, ε_LA, ε_LL, ε_V1…V6 are independent zero-mean Gaussians at 0.005 mV. Lead perturbations include n_I=ε_LA−ε_RA, n_II=ε_LL−ε_RA, n_III=ε_LL−ε_LA, n_aVR=ε_RA−(ε_LA+ε_LL)/2 and chest n_Vj=ε_Vj−(ε_RA+ε_LA+ε_LL)/3. Therefore n_I+n_III=n_II and the augmented limb relationships are preserved up to floating-point noise/initial quantization. Fixed training μ/σ are then reapplied; they are never refitted after augmentation. Labels are passed through unchanged. The vectorized transform costs O(BCT) with no trainable parameters. Evaluation bypasses it without drawing random numbers.

Dropout samples a Bernoulli mask and rescales survivors by 1/(1−p) during training; evaluation uses the full network. Increasing it regularizes CNN activations, embedding tokens, Transformer branches and classification inputs through the same configured p. Weight decay in AdamW applies decoupled shrinkage θ←(1−ηλ)θ before/alongside its adaptive gradient update; unlike L2 coupled into Adam gradients, it does not enter the adaptive moment estimates as a loss gradient. A smaller learning rate limits update size; stronger regularization or a longer budget need not improve validation.

The original train-derived positive weights remain available and were contrasted with ordinary BCE in c06. The final positive_weights flag is **True**; when false the implementation sets pos_weight=None, equivalent to weights 1. Reported probabilities remain uncalibrated model scores. The BCE equations above describe the weighted option; ordinary BCE is the special case w_c=1.

`src/augmentation.py` is invoked only inside the optimization loop after CPU→GPU transfer. `src/dataset.py` can additionally return cache indices for coverage checks; it never performs random augmentation. `src/train.py` evaluates all clean training and validation signals each epoch, asserts every training index appears exactly once, compares recorded updates with actual AdamW state, and saves atomic checkpoints to isolated directories. Training histories record train_eval_loss/AUROC, validation loss/AUROC/AP, LR used and next LR, record hash/count and optimizer updates. Finished-run resume and accidental existing-run overwrite are refused. Resume restores optimizer/scheduler/scaler and PyTorch CPU/CUDA/shuffle RNG state; augmentation uses the restored CUDA RNG. The original archive is never a training destination.

`scripts/refine_experiments.py` writes a bounded immutable plan, runs validation-only candidates, freezes configuration and source hashes, freshly trains the three seeds and locks checkpoints/thresholds before follow-up testing. `scripts/verify_results.py` supplies independent rank-sum AUROC, grouped-score AP and confusion-count calculations for result verification. `scripts/analyze_refinement.py` verifies all final saved metrics/thresholds, aggregates ddof=1 sample SD, suppresses unsupported subgroup rates and draws comparison figures. `scripts/benchmark.py` additionally measures warm-file end-to-end inference. These scripts extend the experiment workflow, not the model architecture.

For three seed metrics m₁,m₂,m₃, mean=Σmᵢ/3 and sample SD=√(Σ(mᵢ−mean)²/(3−1)). The denominator is 2, not 3. This quantifies variation across these training seeds on the same records and does not quantify patient sampling uncertainty. AUROC is independently checked by the positive-rank-sum identity with average ranks for ties. AP is independently calculated at grouped unique score thresholds as ΣΔRecall×Precision. F1 and all confusion rates are checked directly from TP/FP/FN/TN. No test label participates in threshold optimization.

Recorded sex follows official metadata: 0=male, 1=female; missing/other is separate. Age groups are <40, 40–59, 60–79, 80–89 and >89 deidentified; large encoded ages are not literal ages. For each class, rates are suppressed unless the subgroup has at least 20 positives and 20 negatives. Confusion counts/support remain available. Macro averages use eligible classes only; groups with different eligible classes are not directly comparable. Results are record-weighted, so repeat ECGs from one patient are correlated. This descriptive analysis has no patient-bootstrap intervals, adjustment for confounding or fairness conclusion, and did not influence model selection.

The original best epoch was 8 and its validation BCE rose from 0.5325 at that checkpoint to 0.7891 at epoch 18. The extended control still selected epoch 8, showing that a larger budget alone did not improve the saved selection result. Refined runs log clean training evaluation separately from the stochastic training objective, making train–validation gaps more interpretable. Residual positive gaps and late validation-loss increases indicate that regularization does not eliminate overfitting. Loss values from weighted and unweighted BCE configurations are not directly comparable. The original run did not log clean-training evaluation per epoch; the preserved best/last checkpoints were reevaluated retrospectively, without altering original artifacts. Seed variability is measured for the final configuration only; there is no three-seed original-configuration control, so improved stability relative to that configuration cannot be established. Retrospective evaluation of the preserved original best checkpoint gives clean train–validation AUROC gap 0.0316. The final mean gap at selected checkpoints is 0.0389 (+0.0074 versus that original checkpoint). The final selected epochs are 14, 14, 11, versus original epoch 8; mean selected validation macro-AUROC is 0.9287, versus 0.9258 originally. These quantify whether useful learning extended and gaps narrowed for the observed runs, without a matched three-seed original control. The selected-checkpoint gap did not narrow, so this measure does not demonstrate reduced overfitting, despite the improved observed validation/test ranking and later selected epochs.

| Experiment | macro_auroc | micro_auroc | macro_auprc | macro_f1 | micro_f1 |
|---|---|---|---|---|---|
| Original seed 42 | 0.9192 | 0.9249 | 0.8006 | 0.7297 | 0.7623 |
| Final seed 42 | 0.9232 | 0.9308 | 0.8114 | 0.7372 | 0.7732 |
| Final seed 123 | 0.9244 | 0.9311 | 0.8096 | 0.7397 | 0.7708 |
| Final seed 2026 | 0.9244 | 0.9351 | 0.8182 | 0.7348 | 0.7698 |
| Final mean | 0.9240 | 0.9323 | 0.8131 | 0.7372 | 0.7712 |
| Final sample SD | 0.0007 | 0.0024 | 0.0046 | 0.0025 | 0.0017 |

The refinement improved observed mean test ranking performance: macro-AUROC changed by +0.0048; macro-F1 changed by +0.0075, and macro-AUPRC by +0.0125 relative to the original single-seed result. These are descriptive differences on the same previously observed test partition, not evidence from an untouched confirmatory study or a statistical significance test.

Additional primary references: [Raghu et al., CHIL 2022](https://proceedings.mlr.press/v174/raghu22a.html), [Oh et al., CHIL 2022](https://proceedings.mlr.press/v174/oh22a.html), and [scikit-learn AP definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html). Exact augmentation ranges are locally predeclared experimental choices. The initial theoretical architecture explanation remains applicable; verified follow-up results and limitations above supersede its original single-seed experiment context.

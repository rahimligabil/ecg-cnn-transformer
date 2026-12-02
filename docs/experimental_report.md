# Experimental protocol

## Data and selection

All experiments use PTB-XL v1.0.3, 100 Hz, complete 10-second recordings, the five official diagnostic superclasses and patient-disjoint folds 1–8/9/10. Normalization and positive BCE weights use training data only. Likelihood zero in an SCP annotation means unknown confidence, not absence. Duplicate and patient-overlap checks are enforced during preparation.

The original configuration used seed 42, max 60 epochs and patience 10; it selected epoch 8 of 18. The refinement plan fixed eight configurations and selection seed 42, max 100 epochs and patience 20. Primary selection was maximum validation macro-AUROC, with exact ties resolved by macro-AUPRC then identifier. Batch size stayed 128; scheduler stayed ReduceLROnPlateau. Candidate test predictions were prohibited.

| id | learning_rate | weight_decay | dropout | augmentation | positive_weights | completed_epochs | best_epoch | validation_macro_auroc |
|---|---|---|---|---|---|---|---|---|
| c00_extended | 0.0010 | 0.0001 | 0.1000 | False | True | 28 | 8 | 0.9258 |
| c01_dropout | 0.0010 | 0.0001 | 0.2000 | False | True | 32 | 12 | 0.9252 |
| c02_decay | 0.0010 | 0.0010 | 0.1000 | False | True | 28 | 8 | 0.9258 |
| c03_lr | 0.0003 | 0.0001 | 0.1000 | False | True | 28 | 8 | 0.9211 |
| c04_augmentation | 0.0010 | 0.0001 | 0.1000 | True | True | 34 | 14 | 0.9293 |
| c05_combined_aug | 0.0003 | 0.0010 | 0.2000 | True | True | 42 | 22 | 0.9232 |
| c06_unweighted | 0.0010 | 0.0001 | 0.1000 | False | False | 28 | 8 | 0.9250 |
| c07_combined_clean | 0.0003 | 0.0010 | 0.2000 | False | True | 34 | 14 | 0.9211 |

Augmentation alone improved selection-seed validation AUROC by 0.0035. Dropout alone and lower LR were worse; decay alone was nearly neutral. Combined augmentation scored 0.9232 versus 0.9211 without augmentation, but both were below augmentation alone. These are single-seed comparisons, not general causal estimates. Final LR, decay and dropout therefore remained 0.001 / 0.0001 / 0.1 with augmentation enabled. Weighted BCE was retained; default-threshold precision/recall trade-offs are documented in [error analysis](error_analysis.md).

The [original configuration](../experiments/baseline/configs/default.yaml), [selection plan](../experiments/selection_plan.json), [frozen specification](../experiments/frozen_selection.json) and [evaluation lock](../experiments/final/evaluation_lock.json) retain the original protocol and hashes. The lock is required to verify checkpoints and validation thresholds. Historical source digests are unchanged; the training, model and evaluation implementation bytes still match them. Reporting/analysis helpers are outside that frozen implementation.

## Three-seed follow-up

Seeds 42, 123 and 2026 started from fresh initialization using the same frozen configuration. Epochs/best epochs were 34/14, 34/14 and 31/11. Every epoch visited all 17,084 distinct training records in 134 batches. Each final run had one AMP overflow skip; successful update counts were 4,555, 4,555 and 4,153. GradScaler skipped unsafe updates and backed off rather than modifying labels or data. The dropout-only refinement had an earlier overflow interruption and resumed from a checkpoint; its summary timing excludes discarded partial-epoch/restart work. No failed or lower-performing configuration was omitted from the comparison.

Validation selected checkpoints by macro-AUROC and per-class thresholds by F1. All three checkpoint/threshold pairs were locked before the follow-up test evaluations. No model or threshold changes used the new test outcomes. Seed 42 was the predeclared representative for example plots. The original test partition had already been observed; this is not an untouched confirmatory study.

| Experiment | macro_auroc | macro_f1 | macro_auprc |
|---|---|---|---|
| Original seed 42 | 0.9192 | 0.7297 | 0.8006 |
| Seed 42 | 0.9232 | 0.7372 | 0.8114 |
| Seed 123 | 0.9244 | 0.7397 | 0.8096 |
| Seed 2026 | 0.9244 | 0.7348 | 0.8182 |
| Final mean ± sample SD | 0.9240 ± 0.0007 | 0.7372 ± 0.0025 | 0.8131 ± 0.0046 |

Sample SD uses ddof=1 across seeds, not patients. AUPRC denotes non-interpolated average precision. Undefined rates are null; macro averages use defined classes. [Per-class outcomes](../experiments/final/class_error_analysis.csv), [fixed-0.5 seed results](../experiments/final/seed_metrics_default.csv) and [validation-threshold seed results](../experiments/final/seed_metrics_selected.csv) preserve all runs.

## Overfitting, errors and measurement limits

The original best/last clean training–validation gaps were reevaluated from saved checkpoints; [the measurements](../experiments/baseline/clean_checkpoint_evaluation.json) are retrospective, not original per-epoch logs. The best original gap was 0.0316 versus final mean 0.0389. Useful validation learning extended to epochs 14/14/11, but the selected-checkpoint gap did not narrow. Late validation loss still rose. The final configuration has three-seed variability measurements; there is no three-seed original control, so improved stability cannot be established.

![Loss comparison](../experiments/figures/overfitting_comparison.png)
![Validation trajectories, gaps and learning rates](../experiments/figures/seed_stability.png)

The original 62.0943-second timer is supported by 61.5689 seconds of epoch logs and 2,412 AdamW/BatchNorm updates (18 × 134), with a 60-record final minibatch. Original per-record coverage logs and an independent stopwatch were unavailable; its timer omitted final checkpoint serialization. New histories explicitly record coverage and successful/skipped updates. New training timing includes additional clean-training evaluation, validation and checkpoint I/O, so duration differences do not establish a speedup.

GPU latency uses CUDA synchronization and warmups. Model-only timing excludes preprocessing/transfer; end-to-end warm-file timing includes both and excludes model loading. GPU allocation measures the PyTorch process, not other device users. Laptop power/thermal/background conditions are uncontrolled. Seeds/RNG checkpoints improve repeatability but CUDA memory-efficient attention backward can be nondeterministic; resumed selection runs also warned about cuBLAS initialization, addressed before final runs.

Full class errors and descriptive sex/age subgroups are in [error_analysis.md](error_analysis.md). Subgroup rates require at least 20 positives and 20 negatives per class; eligible-class sets and repeated-patient correlation limit group comparisons. No fairness conclusion or subgroup-driven tuning was made. This study has no external cohort, patient-level confidence intervals, calibration/clinical utility study or architecture ablation. Low sampling bandwidth, offline filter edges, uncertain/co-occurring labels and mildly transformed signals can affect morphology. Attention is not a clinical explanation.

## Reproduction

After dataset download/preparation, use an unused experiment/checkpoint namespace:

```powershell
python -m scripts.refine_experiments plan --experiment-root experiments/reproduction --checkpoint-root checkpoints/reproduction
python -m scripts.refine_experiments candidates --experiment-root experiments/reproduction --checkpoint-root checkpoints/reproduction
python -m scripts.refine_experiments freeze --experiment-root experiments/reproduction --checkpoint-root checkpoints/reproduction
python -m scripts.refine_experiments final-train --experiment-root experiments/reproduction --checkpoint-root checkpoints/reproduction
python -m scripts.refine_experiments evaluate --experiment-root experiments/reproduction --checkpoint-root checkpoints/reproduction
python -m scripts.benchmark --checkpoint checkpoints/reproduction/final/seed42/best.pt
python -m scripts.benchmark --checkpoint checkpoints/reproduction/final/seed123/best.pt
python -m scripts.benchmark --checkpoint checkpoints/reproduction/final/seed2026/best.pt
python -m scripts.analyze_refinement --experiment-root experiments/reproduction
```

The analysis command verifies prediction-derived metrics using independent rank-sum AUROC, grouped-score AP and confusion formulas, checks validation thresholds by brute force and aggregates sample SD. Downloaded data, trained checkpoints and patient-level predictions are generated outputs. A fresh replay produces the detailed run outputs it needs; the recorded summaries remain immutable. To resume an interrupted run, pass its config and `last.pt` to `src.train --resume`; completed runs are rejected. All commands run from the repository root. For single-run training/evaluation/inference, see the [README](../README.md#installation-and-execution).

Original baseline metrics/history live in `results/`; final per-seed records and aggregate tables live in `experiments/final/`. Data and saved-checkpoint integration tests need the corresponding generated files and CUDA; core tests and saved-result consistency tests run without retraining.

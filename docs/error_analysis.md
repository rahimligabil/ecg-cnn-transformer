# Class-level errors and descriptive subgroups

## Class metrics

| Class | auroc | auprc | f1 | precision | sensitivity | specificity |
|---|---|---|---|---|---|---|
| NORM | 0.9452 ± 0.0004 | 0.9257 ± 0.0027 | 0.8586 ± 0.0017 | 0.8086 ± 0.0223 | 0.9162 ± 0.0283 | 0.8243 ± 0.0297 |
| MI | 0.9203 ± 0.0015 | 0.8173 ± 0.0043 | 0.7191 ± 0.0071 | 0.7361 ± 0.0220 | 0.7036 ± 0.0227 | 0.9133 ± 0.0119 |
| STTC | 0.9319 ± 0.0016 | 0.8169 ± 0.0076 | 0.7655 ± 0.0065 | 0.7259 ± 0.0282 | 0.8119 ± 0.0399 | 0.9016 ± 0.0179 |
| CD | 0.9188 ± 0.0012 | 0.8443 ± 0.0024 | 0.7441 ± 0.0093 | 0.8172 ± 0.0122 | 0.6835 ± 0.0218 | 0.9543 ± 0.0049 |
| HYP | 0.9038 ± 0.0014 | 0.6610 ± 0.0171 | 0.5988 ± 0.0017 | 0.5895 ± 0.0445 | 0.6132 ± 0.0466 | 0.9399 ± 0.0159 |

## HYP and threshold trade-offs

HYP has 2,119 training, 268 validation and 262 test positives. Baseline HYP F1 was 0.5896 with 159 FP/86 FN. The following table reports all final runs, including unfavorable trade-offs. Positive weighting can shift probability calibration and default-threshold false positives; the unweighted candidate was tested using validation only. Threshold-selected precision/recall changes are not automatically improvements in clinical utility. HYP co-occurs with other labels in the measured co-occurrence table; lower support and heterogeneous annotations are hypotheses for difficulty, not established clinical mechanisms. Labels were never manually changed. In the matched validation-only weighting comparison at threshold 0.5, weighted BCE produced 1176 total false-positive class decisions (macro precision 0.6444, recall 0.8456), versus 556 with ordinary BCE (precision 0.7744, recall 0.6876). Validation macro-AUROC changed from 0.9258 to 0.9250. This illustrates the observed operating-point trade-off for this selection seed; it does not establish calibrated risks or a universal benefit of either weighting policy.

| seed | threshold | precision | sensitivity | f1 | fp | fn | tp | support |
|---|---|---|---|---|---|---|---|---|
| 42 | 0.8803 | 0.6303 | 0.5725 | 0.6000 | 88 | 112 | 150 | 262 |
| 123 | 0.7654 | 0.5421 | 0.6641 | 0.5969 | 147 | 88 | 174 | 262 |
| 2026 | 0.6530 | 0.5962 | 0.6031 | 0.5996 | 107 | 104 | 158 | 262 |

All per-class TP/FP/FN/TN, both threshold policies and each seed are in [class_error_analysis.csv](../experiments/final/class_error_analysis.csv). Training/validation/test supports are unchanged. [Measured co-occurrence](../results/label_cooccurrence.csv) provides label context without assigning clinical causes to model errors.

## Demographic subgroups

Recorded sex follows official metadata: 0=male, 1=female; missing/other is separate. Age groups are <40, 40–59, 60–79, 80–89 and >89 deidentified; large encoded ages are not literal ages. For each class, rates are suppressed unless the subgroup has at least 20 positives and 20 negatives. Confusion counts/support remain available. Macro averages use eligible classes only; groups with different eligible classes are not directly comparable. Results are record-weighted, so repeat ECGs from one patient are correlated. This descriptive analysis has no patient-bootstrap intervals, adjustment for confounding or fairness conclusion, and did not influence model selection.

Representative seed 42 was predeclared, not chosen by test performance:

| group | records | eligible_classes | macro_auroc | macro_auprc | macro_f1 | positive_NORM | positive_MI | positive_STTC | positive_CD | positive_HYP |
|---|---|---|---|---|---|---|---|---|---|---|
| sex_male_0 | 1110 | NORM,MI,STTC,CD,HYP | 0.9318 | 0.8241 | 0.7489 | 516 | 297 | 229 | 266 | 135 |
| sex_female_1 | 1048 | NORM,MI,STTC,CD,HYP | 0.9138 | 0.7980 | 0.7233 | 447 | 253 | 292 | 230 | 127 |
| sex_missing_other | 0 | undefined | undefined | undefined | undefined | 0 | 0 | 0 | 0 | 0 |
| age_under40 | 284 | NORM,STTC,CD | 0.8945 | 0.7890 | 0.7637 | 236 | 7 | 20 | 37 | 10 |
| age40_59 | 639 | NORM,MI,STTC,CD,HYP | 0.9198 | 0.7580 | 0.6834 | 388 | 113 | 98 | 104 | 43 |
| age60_79 | 914 | NORM,MI,STTC,CD,HYP | 0.9158 | 0.8207 | 0.7388 | 318 | 279 | 260 | 220 | 149 |
| age80_89 | 289 | NORM,MI,STTC,CD,HYP | 0.8825 | 0.7380 | 0.6801 | 21 | 136 | 124 | 119 | 55 |
| age_over89_deidentified | 32 | undefined | undefined | undefined | undefined | 0 | 15 | 19 | 16 | 5 |
| age_missing | 0 | undefined | undefined | undefined | undefined | 0 | 0 | 0 | 0 | 0 |

Every seed's rates and positive supports are retained in [subgroup_comparison.csv](../experiments/final/subgroup_comparison.csv); individual subgroup JSON files additionally include confusion counts and nulls for suppressed rates. No subgroup result changed any model, threshold or configuration.

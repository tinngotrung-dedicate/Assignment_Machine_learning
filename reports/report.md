# Input Representations and Sequence Models on UCI HAR

## Abstract

This study compares three MLP input representations on the official subject-disjoint UCI HAR split. Across 20 GPU training seeds, macro-F1 was `0.9445 ± 0.0053` for the 561 released features (R2), `0.9084 ± 0.0054` for flattened inertial windows (R1), and `0.9192 ± 0.0061` for PCA-64 (R3). The paired subject-bootstrap 95% interval for `R2 − R3` was `[0.0131, 0.0377]`, while `R1 − R2` included zero. A separate 20-seed CPU run reproduced the same ordering of means. To assess whether sequence models improve on R1, we evaluated 20-seed 1D-CNN (`0.9332 ± 0.0097`) and BiLSTM (`0.8996 ± 0.0150`) models on the raw `128×9` windows, finding that 1D convolutions significantly outperform both flattened R1 (`[0.0118, 0.0415]`) and BiLSTM (CNN1D minus BiLSTM: `[0.0152, 0.0584]`), and computed paired subject-bootstrap intervals for classical baselines (`RBF SVM − R2 = [-0.0026, 0.0253]`).

## Related Work and Scope

UCI HAR provides precomputed 561-dimensional handcrafted features alongside filtered inertial windows. Earlier work compared handcrafted and learned representations under domain shifts, including unseen subjects, devices, and datasets, finding that performance depends on the domain and evaluation setup [1]. Bashar et al. evaluated feature selection with a dense neural network on UCI HAR [2]. A 2026 preprint studies raw and signature-based representations, model choice, and depth under subject-disjoint validation [3]. These works make representation and depth comparisons useful as a controlled course reproduction rather than a new method claim. This report's contribution is a leakage-aware comparison with shared splits, fold-local preprocessing, repeated training seeds, and subject-level uncertainty. Corruption robustness is evaluated for raw-signal models (`R1`, `CNN1D`, `BiLSTM`), while R2 corruption remains out of scope pending feature parity.

## Research Questions

On the official UCI HAR split, how does input representation affect macro-F1 under a shared MLP architecture? Which activities account for the largest recall gap between R1 and R2, and how much of that gap is recovered by temporal sequence models (`CNN1D`, `BiLSTM`) on raw inertial windows? Macro-F1 across the nine held-out test subjects is the primary metric, with per-class recall used to characterize error patterns.

## Dataset and Protocol

UCI HAR v1 comprises 7,352 training windows (21 subjects) and 2,947 test windows (9 subjects) across six activities, sampled at 50 Hz in 128-sample windows (2.56 s, 50% overlap) [4]. The official test partition is held out strictly until model selection and hyperparameters are locked.

## Models and Preprocessing

R1 flattens each `128×9` inertial window into 1,152 inputs. R2 uses the 561 released UCI features. R3 applies PCA-64 to R2. The MLP has hidden widths `256–128–64`, ReLU activations, dropout `0.2`, AdamW, batch size `128`, and early stopping up to 100 epochs with patience `15`. Learning rate and weight decay are selected from prespecified grids (`{1e-3, 3e-4}` × `{1e-4, 1e-3}`) using 5-fold `GroupKFold` over the 21 training subjects. Scaling and PCA are fit strictly within each training fold, and the median best epoch across folds is used to refit on all 21 training subjects. Primary GPU and CPU replications use seeds `42–61`, while the initial auxiliary analyses use seeds `42–51`.

## Results

### Primary Comparison on RTX 5070 Ti (20 Seeds)

| Representation | Macro-F1 (mean ± SD) | Accuracy (mean ± SD) | 95% Subject-Bootstrap CI (Macro-F1) |
|---|---:|---:|---:|
| R1 · Flattened inertial windows | 0.9084 ± 0.0054 | 0.9086 ± 0.0052 | [0.8332, 0.9644] |
| R2 · 561 UCI features | **0.9445 ± 0.0053** | **0.9447 ± 0.0053** | [0.9129, 0.9699] |
| R3 · PCA-64 | 0.9192 ± 0.0061 | 0.9202 ± 0.0059 | [0.8901, 0.9449] |

SD captures training-seed variance. The 95% CIs use 5,000 paired subject-bootstrap resamples across the 9 test subjects (`seed=2026`). The paired difference interval `R2 − R3` was `[0.0131, 0.0377]`, whereas `R1 − R2` (`[-0.0843, 0.0035]`) and `R1 − R3` (`[-0.0699, 0.0380]`) both included zero. All 60 evaluations were verified against official test labels and subject IDs ([GPU summary](clean20_gpu_cs3Tml/reports/results/clean_summary.json) · [Verification log](clean20_gpu_cs3Tml/verification.log)).

### Activity-Level Error Analysis

Per-class recall is averaged over the 10 seeds (`42–51`) of the initial run; differences are computed prior to rounding.

| Activity | Test Windows | R1 Recall | R2 Recall | R2 − R1 (pp) |
|---|---:|---:|---:|---:|
| WALKING | 496 | 91.9% | 97.6% | +5.7 |
| WALKING_UPSTAIRS | 471 | 93.9% | 94.9% | +1.0 |
| WALKING_DOWNSTAIRS | 420 | 96.6% | 92.5% | −4.1 |
| SITTING | 491 | 79.0% | 88.0% | +9.1 |
| STANDING | 532 | 84.8% | 96.0% | +11.1 |
| LAYING | 537 | 99.5% | 97.4% | −2.1 |

The largest gains for R2 occur on static postures (`STANDING` and `SITTING`). Confusion of `STANDING → SITTING` drops from 14.5% under R1 to 3.9% under R2, and `SITTING → STANDING` drops from 16.6% to 11.6%. R1 retains higher recall on `WALKING_DOWNSTAIRS` and `LAYING`.

### Low-Data, Depth, Classical Baselines, and Latency

Auxiliary branches use the initial 10 seeds (`42–51`). Low-data runs reuse each seed's full-data hyperparameters and epoch count, sampling training windows stratified by activity × subject.

| Representation | 20% | 50% | 100% |
|---|---:|---:|---:|
| R1 | 0.847 ± 0.017 | 0.891 ± 0.008 | 0.907 ± 0.007 |
| R2 | 0.928 ± 0.005 | 0.940 ± 0.006 | 0.942 ± 0.008 |

Depth experiments evaluate hidden widths `[256]`, `[256, 128]`, `[256, 128, 64]`, and `[256, 128, 64, 32, 16]` with clean-selected learning rate and weight decay fixed (10-seed mean ± SD macro-F1):

| Layers | R1 | R2 |
|---:|---:|---:|
| 1 | 0.914 ± 0.004 | 0.946 ± 0.002 |
| 2 | 0.911 ± 0.005 | 0.939 ± 0.009 |
| 3 | 0.909 ± 0.006 | 0.943 ± 0.008 |
| 5 | 0.910 ± 0.008 | 0.943 ± 0.011 |

Classical baseline macro-F1 on R2 (10 seeds; LR/SVM deterministic under this setup): Logistic Regression `0.949 ± 0.000`, RBF SVM `0.954 ± 0.000`, Random Forest `0.925 ± 0.002`, with hyperparameters selected via 5-fold `GroupKFold`. Model-only RTX 5070 Ti median batch-1 inference latency across 10 seeded models was `48.9 µs` for R1 (336,710 parameters), `48.9 µs` for R2 (185,414), and `49.0 µs` for R3 (58,182), including Python dispatch and CUDA synchronization while excluding scaling/PCA and feature extraction.

![Low-data learning curve](figures/low_data.png)

![MLP depth comparison](figures/depth.png)

Auxiliary per-seed artifacts and summary: `reports/results/aux_seed_*.json`, `reports/results/aux_summary.json`.

### 20-Seed CPU Replication

Retraining R1, R2, and R3 across seeds `42–61` on CPU under the identical split, architecture, and CV protocol reproduced the same ranking:

| Representation | Macro-F1 (mean ± SD) | Accuracy (mean ± SD) |
|---|---:|---:|
| R1 | 0.9101 ± 0.0056 | 0.9104 ± 0.0056 |
| R2 | 0.9401 ± 0.0084 | 0.9404 ± 0.0081 |
| R3 | 0.9184 ± 0.0053 | 0.9193 ± 0.0051 |

Paired 95% subject-bootstrap intervals were `R1 − R2 = [-0.0772, 0.0099]`, `R1 − R3 = [-0.0661, 0.0398]`, and `R2 − R3 = [0.0091, 0.0344]`. See [CPU audit](clean20_cpu_wCyt7I/audit.md). Training took 18m 28s on GPU (4 concurrent workers, intermittently shared GPU) and 17m 18s on CPU (5 concurrent workers), excluding bootstrap resampling.

### Extensions: 1D-CNN, BiLSTM (20 GPU Seeds), Baseline Bootstrap, and Corruption Robustness

To test whether R1's deficit stems from missing signal information or from flattening temporal structure, we trained two sequence architectures on the raw `128×9` windows across the same 20 GPU seeds (`42–61`) with fold-local per-channel standardization: `CNN1D` (three `Conv1d + BatchNorm1d` blocks + `AdaptiveAvgPool1d`, 94,726 parameters) and `BiLSTM` (two-layer bidirectional LSTM, `hidden=64`, temporal mean pooling, 138,502 parameters). `src.eval_extensions` computes 5,000-resample paired subject-bootstrap 95% CIs (`seed=2026`) across all seven models.

| Model / Representation | Macro-F1 (mean ± SD) | Accuracy (mean ± SD) | 95% Subject-Bootstrap CI (Macro-F1) |
|---|---:|---:|---:|
| BiLSTM · Raw 128×9 (20 seeds) | 0.8996 ± 0.0150 | 0.8998 ± 0.0126 | [0.8177, 0.9604] |
| R1 · Flattened MLP (20 seeds) | 0.9084 ± 0.0054 | 0.9086 ± 0.0052 | [0.8332, 0.9644] |
| CNN1D · Raw 128×9 (20 seeds) | 0.9332 ± 0.0097 | 0.9324 ± 0.0097 | [0.8737, 0.9771] |
| R2 · 561 UCI features MLP (20 seeds) | 0.9445 ± 0.0053 | 0.9447 ± 0.0053 | [0.9129, 0.9699] |
| Logistic Regression · 561 UCI features | 0.9490 | 0.9488 | [0.9095, 0.9769] |
| RBF SVM · 561 UCI features | 0.9540 | 0.9549 | [0.9301, 0.9746] |

Paired 95% subject-bootstrap intervals for macro-F1 differences:
- `CNN1D − R1`: **`[0.0118, 0.0415]`** and `BiLSTM − CNN1D`: **`[-0.0584, -0.0152]`** (local 1D convolutions significantly outperform both flattened R1 and BiLSTM on the same raw windows).
- `BiLSTM − R1`: `[-0.0182, -0.0003]`, `BiLSTM − R2`: `[-0.0994, -0.0021]`.
- `CNN1D − R2`: `[-0.0460, 0.0186]`, `CNN1D − R3`: `[-0.0307, 0.0529]` (both include zero).
- `SVM_RBF − R2`: `[-0.0026, 0.0253]`, `LR − R2`: `[-0.0045, 0.0116]`, `SVM_RBF − CNN1D`: `[-0.0178, 0.0681]` (all include zero over the 9 test subjects).

Across 20 seeds, `CNN1D` surpasses `R1`, `BiLSTM`, and `R2` on dynamic activities (`WALKING` 99.0%, `WALKING_UPSTAIRS` 96.4%, `WALKING_DOWNSTAIRS` 99.5%), while trailing `R2` on static postures (`SITTING` 79.3% vs. 87.4%; `STANDING` 87.2% vs. 95.9%) in this evaluation. Median batch-1 RTX 5070 Ti inference latency was `874.2 µs` (`p95 = 1,413.4 µs`) for `CNN1D` and `2,293.2 µs` (`p95 = 3,616.6 µs`) for `BiLSTM`.

Evaluating sensor-corruption robustness over 10 seeds (`42–51`) with matched corruption realizations across `R1`, `CNN1D`, and `BiLSTM` reveals a clear robustness–accuracy trade-off:

| Corruption Condition | R1 (MLP) | CNN1D | BiLSTM |
|---|---:|---:|---:|
| Clean (`50 Hz`) | 0.9079 | **0.9382** | 0.9032 |
| Gaussian noise (`σ = 0.25`) | 0.9067 | **0.9289** | 0.9028 |
| Gaussian noise (`σ = 0.5`) | **0.9050** | 0.7635 | 0.9018 |
| Gaussian noise (`σ = 1.0`) | **0.8877** | 0.5809 | 0.8550 |
| Channel dropout (1 channel) | 0.8681 | **0.8920** | 0.8335 |
| Channel dropout (3 channels) | 0.7262 | **0.7426** | 0.7001 |
| Downsampling (`12.5 Hz`) | 0.9091 | **0.9297** | 0.9007 |

`CNN1D` maintains its lead under mild noise (`σ ≤ 0.25`), channel dropout, and downsampling (`25 Hz`, `12.5 Hz`), but degrades sharply under strong Gaussian noise (`σ ≥ 0.5`), whereas `R1` and `BiLSTM` are substantially more resilient to high-amplitude noise. Full outputs are stored in `reports/results/extensions_summary.json` and `reports/results/corruption_summary.json`.

![Model comparison with 95% subject-bootstrap CI](figures/model_comparison_ci.png)

![Per-activity recall comparison across 20 GPU seeds](figures/activity_recall_comparison.png)

![Corruption robustness of R1, BiLSTM, and CNN1D](figures/corruption_robustness.png)

## Limitations

The official test split contains only nine subjects; additional training seeds quantify optimization variance rather than subject-level generalization. The reconstructed 561-feature extractor does not pass parity against UCI's released feature matrix (maximum absolute error `1.981` vs. tolerance `0.0001`), so R2 uses the official features and R2 corruption robustness is not evaluated. Inference latency measurements cover the neural network forward pass only, excluding preprocessing and feature extraction.

Flattening preserves the samples and their order. The CNN comparison also changes weight sharing, parameter count, and standardization, so it cannot isolate the effect of temporal convolutions. The paired 95% intervals apply to individual comparisons without adjustment for multiple comparisons. The low-data runs subsample overlapping windows from the same training subjects and reuse full-data tuning, which limits conclusions about learning from fewer subjects or a smaller labeling budget.

## Conclusion

Among the three MLP representations on the 20-seed GPU run, R2 achieves the highest mean macro-F1 (`0.9445`), followed by R3 (`0.9192`) and R1 (`0.9084`), and the CPU replication reproduces the same ordering. Paired subject-bootstrap intervals support R2 over R3 on this split, whereas `R1 − R2` remains inconclusive at the subject level. Activity-level analysis shows R2 improves recall most on `STANDING` and `SITTING`. In the sequence-model extensions, `CNN1D` on raw windows reaches `0.9332 ± 0.0097` and significantly outperforms both `R1` (`[0.0118, 0.0415]`) and `BiLSTM` (`0.8996 ± 0.0150`), closing about 69% of the observed mean R2–R1 gap, though `CNN1D` is less robust than `R1` under strong Gaussian noise (`σ ≥ 0.5`). `RBF SVM` achieves `0.9540`, but its paired interval against MLP R2 (`[-0.0026, 0.0253]`) still includes zero across the nine test subjects.

## Future Work

- Reconstruct or verify the exact original 561-feature extraction pipeline so parity passes at `1e-4`.
- Once parity passes, evaluate R2 alongside raw-signal models under matched pre-extraction sensor corruptions.
- Measure end-to-end pipeline latency including signal preprocessing and feature extraction.
- Evaluate corruptions on unwindowed raw sensor streams rather than pre-filtered UCI HAR v1 windows.

## Reproducibility

See [README.md](../README.md) for environment and dataset setup. Run `src.run_clean` with seeds `42–61` from a dedicated output directory with `PYTHONPATH` set to the repo root; [the GPU run directory](clean20_gpu_cs3Tml/) archives per-seed predictions, fold logs, package versions, and data/source hashes. Reproduce the activity recall table via `python -m src.analyze_errors`, and reproduce the extensions via `python -m src.run_cnn1d`, `python -m src.run_bilstm`, `python -m src.eval_extensions`, `python -m src.run_corruption`, and `python -m src.plot_extensions`.

## References

1. N. Bento et al., “Comparing Handcrafted Features and Deep Neural Representations for Domain Generalization in Human Activity Recognition,” *Sensors*, 22(19), 7324, 2022. [doi:10.3390/s22197324](https://doi.org/10.3390/s22197324).
2. S. K. Bashar, A. Al Fahim, and K. H. Chon, “Smartphone Based Human Activity Recognition with Feature Selection and Dense Neural Network,” *EMBC*, 2020, pp. 5888–5891. [doi:10.1109/EMBC44109.2020.9176239](https://doi.org/10.1109/EMBC44109.2020.9176239).
3. K. Jarrar, J. Cresson, and C. Paroissin, “Signature-Based Feature Learning for Human Activity Recognition: A Reproducible Machine Learning Study of Representation, Depth, and Model Choice,” arXiv:2610.06553, 2026. [arXiv](https://arxiv.org/abs/2610.06553).
4. D. Anguita et al., “A Public Domain Dataset for Human Activity Recognition Using Smartphones,” *ESANN*, 2013. [UCI HAR dataset](https://archive.ics.uci.edu/dataset/240/human%2Bactivity%2Brecognition%2Busing%2Bsmartphones).

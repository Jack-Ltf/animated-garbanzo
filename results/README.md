# Results for Figure 4 and Tables 2 and 3

## Scope of the experiment

All ten configurations used seed 42 and the same MK12 windows. Dates were grouped across the three stations before sampling. The test partition measures agreement with automatic pseudo-labels. It does not establish performance on manually labeled data or unseen stations.

| Split | UTC dates | Negative | Positive | Total |
| --- | ---: | ---: | ---: | ---: |
| Training | 294 | 24,756 | 24,756 | 49,512 |
| Validation | 36 | 29,111 | 5,254 | 34,365 |
| Internal test | 36 | 24,463 | 2,832 | 27,295 |

See the [date split](gpu_seed42/date_split.csv), [sampling counts](gpu_seed42/sample_counts.json), [pseudo-label rule](gpu_seed42/pseudo_label_rule.json), [normalization](gpu_seed42/normalization.json) and [array fingerprint](gpu_seed42/sample_fingerprint.json). The ablation [configuration](ablation_seed42/config.json) records the same fingerprint. The training protocol uses Adam, an initial learning rate of 0.001, weight decay of 0.01, cosine annealing, 512 windows per batch and 120 epochs. The earliest maximum of unsmoothed validation CSI determines each selected checkpoint.

## Trace the paper values

[Figure 4](Figure4.csv) uses the [WTC-MobResNet test record](gpu_seed42/WTC-MobResNet/test.json) at epoch 96. The counts were 2,780 true positives, 230 false positives, 52 false negatives and 24,233 true negatives.

| Score | Formula | WTC-MobResNet |
| --- | --- | ---: |
| POD | TP / (TP + FN) | 0.9816 |
| FAR | FP / (TP + FP) | 0.0764 |
| CSI | TP / (TP + FP + FN) | 0.9079 |

The KL24 values (POD 0.9906, FAR 0.1696, CSI 0.8240) are from [Kim and Lee, Remote Sensing 16, 3965 (2024)](https://doi.org/10.3390/rs16213965). They provide context from a separate evaluation. This experiment did not evaluate KL24 on these test windows.

[Table 2](Table2.csv) uses the three full-model rows in [Ablation_summary.csv](Ablation_summary.csv). [Table 3](Table3.csv) uses the rows named `wtc-no-refinement`, `wtc-no-shortcut` and `wtc-standard-conv`. The complete summary also includes one ResNet ablation and three ShuffleNet ablations. Scores are rounded to four decimal places. Parameter counts in millions and latency in milliseconds are rounded to three.

Both tables use the timing session recorded under [ablation_seed42](ablation_seed42/). The full models were timed again alongside the variants. The [original baseline report](gpu_seed42/Table2_raw.csv) retains the earlier timings. Each [matched control](ablation_seed42/controls/) stores both the original and repeated times. The control history is a copy of the original model history.

Latency is mean forward-pass time per batch of 512 GPU-resident windows in FP32 on an NVIDIA GeForce RTX 5070 Ti Laptop GPU. Timing used 20 warm-up passes followed by 200 measured passes with TF32 disabled. It excludes preprocessing and host-to-device transfer. Timings depend on hardware and system load.

## Verify the records

Run `python results/verify_results.py` from the repository root with Python 3.9 or later. The script checks the split totals and recorded array fingerprints, matches each console entry to its epoch, recomputes the scores from confusion counts, verifies the selected epochs, and compares the rounded tables and WTC-MobResNet figure values with the full-precision records. This is an arithmetic and consistency check. It does not run inference, repeat the timing measurements, or independently validate the published KL24 scores.

The [full-model log](gpu_seed42/training.log) covers 360 epochs. The 840 ablation epochs span three files in chronological order.

1. [Initial training](ablation_seed42/training.log) covers all 120 epochs of the no-refinement variant and the first 83 epochs of the no-shortcut variant.
2. [ShuffleNet first segment](ablation_seed42/training_shuffle_first.log) covers epochs 1–14 of the no-shuffle variant.
3. [Resumed training](ablation_seed42/training_shuffle_extended.log) continues the interrupted runs and completes the remaining variants.

Each model directory contains a machine-readable `history.csv` and `test.json`. Local paths in configuration, environment and console files were replaced with portable paths. Reported metrics, timings and epoch records were preserved. The source in [mrr2-training](../mrr2-training/) corresponds to revision `283ee23a7279ef4d3e5d4ed1f1b01c053ed5364a`. The released scripts use an explicit data path and English documentation. The core training and evaluation procedures match the archived run.

To repeat training, use the [source instructions](../mrr2-training/README.md) with the original MK12 files in a fresh run directory. The archived logs and summary files support review without installing PyTorch. Repeating training on a different system can produce numerical and timing differences.

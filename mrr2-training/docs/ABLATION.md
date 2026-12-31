# Component ablations

Each variant starts from a freshly initialized full model using the same seed,
then applies its structural change. Shared layers retain their matched initial
values. All variants use the data split and training configuration saved by the
completed full-model run. Metric deltas subtract the corresponding full-model
score from the variant score.

| Variant ID | Component change | Trainable parameters |
| --- | --- | ---: |
| `wtc-no-refinement` | Remove the four fully connected residual refinement blocks | 105,185 |
| `wtc-no-shortcut` | Remove the additive shortcuts from the four residual refinement blocks | 239,329 |
| `wtc-standard-conv` | Replace the eight depthwise 3-by-3 convolutions with standard convolutions | 502,273 |
| `resnet-no-shortcut` | Remove all four residual shortcuts, including the two shortcut projections | 870,593 |
| `shufflenet-no-shuffle` | Disable channel shuffle in all six units | 183,169 |
| `shufflenet-dense-pointwise` | Replace the three grouped 1-by-1 entry convolutions with dense ones | 204,673 |
| `shufflenet-no-shortcut` | Remove all six residual shortcuts, including the three shortcut projections | 139,265 |

## Run order and outputs

Run from the repository root. To train and evaluate the three ShuffleNet variants
first, pass them to `--first`. The remaining variants still run afterward.

```bash
python ablate.py --source-run "runs/gpu_seed42" --run-dir "runs/ablation_seed42" --first shufflenet-no-shuffle shufflenet-dense-pointwise shufflenet-no-shortcut
```

The run contains per-variant checkpoints and metrics, the matched full-model
controls, `Ablation_summary.csv`, `Ablation_table.pdf`, `Ablation_validation_CSI.pdf`,
and a focused `ShuffleNet_ablation` table in CSV, PDF, and PNG. `Table3_WTC.tex`
contains the WTC-MobResNet ablation results and uses `booktabs` and `graphicx`.

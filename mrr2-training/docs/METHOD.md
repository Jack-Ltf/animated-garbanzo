# Model and data notes

## Models

All classifiers take inputs shaped `[batch, 8, 11, 5]` and return one raw logit
per window. WTC-MobResNet follows Fig. 1 and sections 2.3-2.5 of
*Interference Line Detection in Micro Rain Radar 2*. ResNet and ShuffleNet use
the baseline configurations from the comparison implementation.

| Model | Configuration | Trainable parameters |
| --- | --- | ---: |
| WTC-MobResNet | Eight depthwise separable convolution blocks with max pooling after block four, adaptive pooling to 4 by 2, a 512-to-128 projection, and four fully connected residual blocks | 239,329 |
| ResNet | Four convolutional residual blocks, with projection shortcuts in the first two | 881,217 |
| ShuffleNet | Three stages with two units each and channel shuffle with two groups | 183,169 |

## Input features

| Channel | Definition |
| --- | --- |
| Ze | Reflectivity in dBZ |
| Vr | `-W` in m/s, with upward motion positive |
| PL | Left spectral peak boundary on the original spectral axis |
| PW | Right boundary minus left boundary, with negative widths marked missing |
| PS | Mean of the absolute left and right slopes |
| PSs | Centered 11-step time mean of PS |
| CS | `clip(1 - mean(abs(Vr_neighbor - Vr_center)) / (abs(Vr_center) + 1e-6), 0, 1)` over available gates within two gates of the center, including the center |
| CSs | Centered 11-step time mean of CS |

The pipeline groups observations by UTC date across stations. Within each month,
it allocates about 10% of dates each to validation and internal testing. Duplicate
observations at a station are resolved by relative file path and then original row
order. Smoothing and windows stay inside continuous 60-second segments within a
single file and day. The pipeline excludes observations with finite heights off
the 150 m grid.

The pseudo-label score is the weighted mean of five sigmoid membership functions
using Ze, PL, PW, PS, and CSs. The coefficients are defined in `data_pipeline.py`
and exported to `pseudo_label_rule.json`. Centers with a score of at least 0.5
at zero-based gate 21 or above are positive. Centers with a score below 0.5 are
negative. The sampler drops unusable centers and windows with more than 40%
missing values, draws up to 512 windows per class per source file, and balances
only the training set through undersampling. Imputation and normalization are
fitted on the training set and applied across all splits.

## Evaluation and artifacts

The code trains with `BCEWithLogitsLoss` and classifies a window as positive when
its sigmoid probability exceeds 0.5. The reported CSI, POD, FAR, and accuracy
measure agreement with the pipeline's pseudo-labels. Undefined metrics are
recorded as `null` in JSON and `NA` in CSV.

Each run records the configuration, environment, file manifest, date assignment,
sample indexes, normalization parameters, and a fingerprint of the prepared
arrays. Model folders contain `history.csv`, `best.pth`, `last.pth`, and
`test.json`. Full-model reports are exported as `Figure3*` and `Table2*`.

The reference CUDA training uses FP32 tensors, channels-last layout, and TF32
for cuDNN convolutions. Inference timing uses FP32 with TF32 disabled, 20 warmup
passes, and the mean of 200 timed passes on batches of 512 windows.

# WTC-MobResNet (MRR-2 Version) User Guide

## Project Structure

```
mrr2_wtc/
├── dataset.py    # Data loading, sliding-window extraction, augmentation, balancing
├── model.py      # WTC-MobResNet model definition
├── train.py      # Training loop, evaluation metrics, visualization
├── main.py       # Main script + inference interface
└── README.md     # This file
```

---

## Dependencies

```bash
pip install torch torchvision numpy scipy netCDF4 matplotlib scikit-learn
```

---

## Data Preparation

### Input File Format
- **Radar data**: NetCDF4 files processed with the MK12 algorithm
- **Label files**: `.npy` format, shape = `(time, height)`
  - `1`  = Interference line (positive sample)
  - `0`  = Precipitation (negative sample)
  - `-1` = Unlabeled (skipped)

### Required Variables (8 Channels)

| Channel | Variable | Source |
|------|------|------|
| 1 | Ze   | MK12 output |
| 2 | Vr   | MK12 output |
| 3 | SW   | MK12 output |
| 4 | PL   | MK12 left peak boundary |
| 5 | PW   | MK12 peak width |
| 6 | PS   | Computed peak slope |
| 7 | CSs  | Spatial continuity (smoothed over time) |
| 8 | CS   | Spatial continuity |

If the files do not contain PL/PW/PS/CS/CSs, use the
`compute_peak_features()` function in `dataset.py` to compute them from the raw Doppler spectra.

### Suggested Labeling Method
Follow the method in Kim & Lee (2024):
1. Manually label interference-line regions on time-height plots.
2. Use points with AGG >= 0.5 and range gate >= 22 (approximately >= 3.5 km) as positive sample candidates.
3. Alternatively, use the fuzzy-logic algorithm's AGG output directly as pseudo-labels.

---

## Running the Code

### 1. Edit the Configuration in `main.py`

```python
CONFIG = {
    'data_files': [
        './data/ICN_mrr2_20210823_mk12.nc',
        './data/SWN_mrr2_20210821_mk12.nc',
    ],
    'label_files': [
        './data/ICN_mrr2_20210823_labels.npy',
        './data/SWN_mrr2_20210821_labels.npy',
    ],
    # Independent test site (the SEL site in Paper 2)
    'test_files':       ['./data/SEL_mrr2_20220809_mk12.nc'],
    'test_label_files': ['./data/SEL_mrr2_20220809_labels.npy'],
    ...
}
```

### 2. Run Training

```bash
python main.py
```

### 3. Run Inference on New Data

```python
from main import inference

result, prob_map = inference(
    model_path='./checkpoints/best_model.pt',
    nc_path='./data/new_site_mrr2.nc'
)
# result: (T, H) binary detection map (1=interference line)
# prob_map: (T, H) probability map
```

---

## Hyperparameters

| Parameter | Default | Description |
|------|--------|------|
| `win_t` | 11 | Time window (the PSs/CSs smoothing window) |
| `win_h` | 5 | Height window (the CS computation window) |
| `mobile_blocks` | 8 | Number of MobileNet blocks |
| `resnet_blocks` | 4 | Number of ResNet blocks |
| `weight_decay` | 0.01 | L2 regularization coefficient (lambda=0.01 in the original paper) |
| `n_epochs` | 230 | Maximum training epochs (as set in the original paper) |
| `batch_size` | 256 | Batch size |

---

## Baseline Comparison (Kim & Lee 2024)

| Metric | Kim & Lee 2024 | This Model (Target) |
|------|----------------|----------------|
| POD  | 0.9906 | ≥ 0.9906 |
| FAR  | **0.1696** | **< 0.1696** (primary improvement target) |
| CSI  | 0.8240 | > 0.8240 |

**Reducing FAR** is the primary improvement goal:
The fuzzy-logic method has a relatively high false alarm ratio of approximately 17%.
In principle, deep learning can substantially reduce it by jointly learning features across multiple channels.

---

## References

```bibtex
@article{gao2025wtcmobresnet,
  title={WTC-MobResNet: A Deep Learning Approach for Detecting Wind Turbine Clutter in Weather Radar Data},
  author={Gao, Yao and Zeng, Qiangyu and Liu, Yin and Zhang, Fugui and Wang, Hao and Ren, Zhicheng},
  journal={Remote Sensing},
  volume={17}, pages={2763}, year={2025}
}

@article{kim2024fuzzy,
  title={A Fuzzy-Logic-Based Approach for Eliminating Interference Lines in Micro Rain Radar (MRR-2)},
  author={Kim, Kwonil and Lee, GyuWon},
  journal={Remote Sensing},
  volume={16}, pages={3965}, year={2024}
}
```

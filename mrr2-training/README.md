# MRR-2 Interference Line Detection

Train WTC-MobResNet, ResNet, and ShuffleNet on MK12 observations and run seven
component ablations. All models use the same UTC-date split, window sampling,
pseudo-labels, and training-set normalization.

## Installation

The reference environment uses Python 3.9 and PyTorch 2.8.0 with CUDA 12.8.
Install the pinned dependencies in a virtual environment with
`python -m pip install -r requirements.txt`. The full reproduction and matched
ablation commands below use an NVIDIA GPU with a CUDA-compatible driver.

Run the smoke tests with synthetic NetCDF data. No observation files are needed.

```bash
python main.py --smoke-test --device cpu
python main.py --smoke-test --device cuda
```

## Input data

Point `--data-root` at your IMProToo-processed MK12 NetCDF dataset. The input files
are supplied separately. Each NetCDF file must be nested under exactly one
station directory named `ICN`, `SWN`, or `SEL`, such as
`data/MK12/ICN/2021/observation.nc`. The pipeline uses observations from June
through September of 2021, 2022, and 2023.

The files must contain the `time` and `range` coordinates, `height`, and the six
fields `Ze`, `W`, `peakVelLeftBorder`, `peakVelRightBorder`, `leftSlope`, and
`rightSlope`. The data check validates the producer, coordinates, units, and
station metadata and writes a file manifest. See [Model and data notes](docs/METHOD.md)
for feature definitions and the sampling rules.

## Reproduce the full models

Run these commands from the repository root. Replace `data/MK12` with your
dataset path.

```bash
python main.py --check-data --data-root "data/MK12" --run-dir "runs/data_check"
python main.py --train-all --data-root "data/MK12" --run-dir "runs/gpu_seed42"
```

The defaults are seed 42, 120 epochs per model, batch size 512, Adam with a
learning rate of 0.001 and weight decay of 0.01, and cosine annealing. Each
model's best checkpoint is selected by the highest validation CSI, with ties
going to the earliest epoch. The script evaluates the best checkpoints on the
shared internal test set and exports the training curves and comparison table.

Resume with the same data path, device, and training options. Reports can be
regenerated from a completed run.

```bash
python main.py --train-all --resume --data-root "data/MK12" --run-dir "runs/gpu_seed42"
python main.py --report-only --run-dir "runs/gpu_seed42"
python report.py --history "runs/gpu_seed42/WTC-MobResNet/history.csv" --figure "runs/gpu_seed42/Figure3"
```

## Run the ablations

Use a completed CUDA baseline and the same GPU and software environment. Keep its
`prepared/` arrays and model checkpoints available. The ablation script verifies
that the cached arrays match the baseline fingerprint before training.

```bash
python ablate.py --source-run "runs/gpu_seed42" --run-dir "runs/ablation_seed42"
python ablate.py --report-only --run-dir "runs/ablation_seed42"
```

Rerun the first command to resume an interrupted ablation. The
[ablation notes](docs/ABLATION.md) list the seven variants and the option to
schedule the ShuffleNet variants first.

## Repository layout

| Path | Purpose |
| --- | --- |
| `main.py` | Data checks, smoke tests, full-model training, and report entry point |
| `ablate.py` | Variant construction and matched ablation training |
| `data_pipeline.py` | NetCDF validation, preprocessing, and dataset creation |
| `models.py`, `training.py` | Model definitions, training, checkpointing, and evaluation |
| `report.py`, `ablation_report.py` | Export metrics, figures, and LaTeX tables |
| `tests/` | Architecture, preprocessing, and synthetic end-to-end tests |

Keep datasets in `data/` and generated runs in `runs/` to keep them out of Git.
The code combines the reproduction and ablation archives in one repository.
The shared model and training modules come from the ablation archive so both
entry points use the same implementation.

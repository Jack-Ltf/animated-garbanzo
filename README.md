# MRR-2 interference line detection

This repository pairs the [training code](mrr2-training/README.md) with the [recorded results](results/README.md) for Figure 4 and Tables 2 and 3. The experiment uses 27,295 internal test windows from ICN, SWN and SEL. Scores quantify agreement with automatic pseudo-labels.

| Paper item | Data | What to check |
| --- | --- | --- |
| Figure 4 | [POD, FAR and CSI](results/Figure4.csv) | WTC-MobResNet and the published KL24 reference from a separate evaluation |
| Table 2 | [Full models](results/Table2.csv) | WTC-MobResNet, ResNet and ShuffleNet |
| Table 3 | [WTC-MobResNet ablations](results/Table3.csv) | Residual refinement, shortcuts and standard convolution |

[Full-precision results](results/Ablation_summary.csv) include all ten configurations, confusion counts and batch inference times. [Run notes](results/README.md) explain checkpoint selection, dataset splits and the timing protocol.

To check the stored metrics and all 1,200 training epochs, run the following command from the repository root using Python 3.9 or later. It requires only the Python standard library.

```bash
python results/verify_results.py
```

For fresh training, follow the [training instructions](mrr2-training/README.md) in the `mrr2-training` directory. Supply the MK12 observations separately. This archive contains the source code and evaluation records. Raw radar data, prepared arrays and model weights are excluded.

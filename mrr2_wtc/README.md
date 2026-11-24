# WTC-MobResNet (MRR-2 版) 使用说明

## 项目结构

```
mrr2_wtc/
├── dataset.py    # 数据加载、滑窗切片、增强、平衡
├── model.py      # WTC-MobResNet 模型定义
├── train.py      # 训练循环、评估指标、可视化
├── main.py       # 主运行脚本 + 推理接口
└── README.md     # 本文件
```

---

## 环境依赖

```bash
pip install torch torchvision numpy scipy netCDF4 matplotlib scikit-learn
```

---

## 数据准备

### 输入文件格式
- **雷达数据**：经 MK12 算法处理后的 NetCDF4 文件
- **标注文件**：`.npy` 格式，shape = `(time, height)`
  - `1`  = 干扰线（正样本）
  - `0`  = 降水（负样本）
  - `-1` = 未标注（跳过）

### 变量要求（8通道）

| 通道 | 变量 | 来源 |
|------|------|------|
| 1 | Ze   | MK12 输出 |
| 2 | Vr   | MK12 输出 |
| 3 | SW   | MK12 输出 |
| 4 | PL   | MK12 峰值左边界 |
| 5 | PW   | MK12 峰值宽度 |
| 6 | PS   | 计算峰值斜率 |
| 7 | CSs  | 空间连续性（时间平滑） |
| 8 | CS   | 空间连续性 |

若文件中不包含 PL/PW/PS/CS/CSs，可调用 `dataset.py` 中的
`compute_peak_features()` 函数从原始多普勒频谱计算。

### 标注方法建议
参照 Kim & Lee (2024) 论文的方法：
1. 在时间-高度图上人工标注干扰线区域
2. AGG≥0.5 且高度库 ≥22（约≥3.5km）的点作为正样本候选
3. 也可直接沿用模糊逻辑算法的 AGG 输出作为伪标签

---

## 运行步骤

### 1. 修改 `main.py` 中的配置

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
    # 独立测试站点（对应论文2的 SEL 站）
    'test_files':       ['./data/SEL_mrr2_20220809_mk12.nc'],
    'test_label_files': ['./data/SEL_mrr2_20220809_labels.npy'],
    ...
}
```

### 2. 运行训练

```bash
python main.py
```

### 3. 对新数据推理

```python
from main import inference

result, prob_map = inference(
    model_path='./checkpoints/best_model.pt',
    nc_path='./data/new_site_mrr2.nc'
)
# result: (T, H) 二值检测图（1=干扰线）
# prob_map: (T, H) 概率图
```

---

## 超参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `win_t` | 11 | 时间窗口（对应PSs/CSs平滑窗口） |
| `win_h` | 5 | 高度窗口（对应CS计算窗口） |
| `mobile_blocks` | 8 | MobileNet块数 |
| `resnet_blocks` | 4 | ResNet块数 |
| `weight_decay` | 0.01 | L2正则系数（原论文λ=0.01） |
| `n_epochs` | 230 | 最大训练轮数（原论文设置） |
| `batch_size` | 256 | 批大小 |

---

## 对比基线（Kim & Lee 2024）

| 指标 | Kim & Lee 2024 | 本模型（目标） |
|------|----------------|----------------|
| POD  | 0.9906 | ≥ 0.9906 |
| FAR  | **0.1696** | **< 0.1696**（主要改进目标） |
| CSI  | 0.8240 | > 0.8240 |

**FAR 控制**是主要改进点：
模糊逻辑方法约17%的误报率偏高，深度学习通过多通道联合特征学习理论上能显著降低。

---

## 引用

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

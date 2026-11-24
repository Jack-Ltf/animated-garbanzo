"""
dataset.py  ——  MRR-2 干扰线检测数据集模块
适配变量名：Ze, W, spectralWidth, peakVelLeftBorder,
           peakVelRightBorder, leftSlope, rightSlope
数据维度：(time=1440, range=31)，单文件 = 一天
"""

import os, glob
import numpy as np
import netCDF4 as nc
from scipy.ndimage import uniform_filter1d
from torch.utils.data import Dataset, DataLoader, random_split
import torch


# ─────────────────────────────────────────────
# 1. 读取单个 NC 文件，计算全部8通道
# ─────────────────────────────────────────────

def load_and_compute_channels(filepath):
    """
    读取 MK12 处理后的 MRR-2 NC 文件，返回8通道数组。

    变量对应关系（基于 Kim & Lee 2024）：
      Ch0  Ze    ← Ze
      Ch1  Vr    ← W（下落速度）
      Ch2  SW    ← spectralWidth
      Ch3  PL    ← peakVelLeftBorder
      Ch4  PW    ← peakVelRightBorder - peakVelLeftBorder
      Ch5  PS    ← (|leftSlope| + |rightSlope|) / 2
      Ch6  PSs   ← PS 沿时间轴平滑（窗口=11）
      Ch7  CS    ← W 垂直连续性（窗口=5高度库）
      Ch8  CSs   ← CS 沿时间轴平滑（窗口=11）

    返回:
        channels (dict): 每个 key 对应 shape=(T, H) 的 float32 数组
        T=1440, H=31
    """
    ds = nc.Dataset(filepath, 'r')

    def read(name):
        v = ds.variables[name][:]
        if hasattr(v, 'mask'):
            arr = v.filled(np.nan) 
        else:
            arr = v.data.copy()
        return arr.astype(np.float32)

    Ze  = read('Ze')
    W   = read('W')
    SW  = read('spectralWidth')
    PL  = read('peakVelLeftBorder')
    PR  = read('peakVelRightBorder')
    LS  = read('leftSlope')
    RS  = read('rightSlope')
    ds.close()

    # 计算衍生通道
    PW  = PR - PL                                        # 峰值宽度
    PS  = (np.abs(LS) + np.abs(RS)) / 2.0               # 峰值斜率

    # 时间平滑（axis=0, 窗口=11），NaN位置先替换为0再平滑
    PSs = uniform_filter1d(np.nan_to_num(PS), size=11, axis=0).astype(np.float32)

    # 垂直连续性 CS：统计±2个高度库内 W 有效格点数，归一化到[0,1]
    CS  = _spatial_continuity(W, window=5)
    CSs = uniform_filter1d(np.nan_to_num(CS), size=11, axis=0).astype(np.float32)

    return {
        'Ze': Ze, 'Vr': W, 'SW': SW,
        'PL': PL, 'PW': PW, 'PS': PS,
        'PSs': PSs, 'CS': CS, 'CSs': CSs,
    }


def _spatial_continuity(vr_field, window=5):
    """计算多普勒速度垂直空间连续性，归一化到[0,1]"""
    T, H = vr_field.shape
    CS = np.zeros((T, H), dtype=np.float32)
    half = window // 2
    for h in range(H):
        h0 = max(0, h - half)
        h1 = min(H, h + half + 1)
        valid = np.sum(~np.isnan(vr_field[:, h0:h1]), axis=1)
        CS[:, h] = valid / window
    return CS


# ─────────────────────────────────────────────
# 2. 伪标签生成（基于 Kim & Lee 2024 模糊逻辑标准）
# ─────────────────────────────────────────────

def generate_pseudo_labels(channels, 
                            min_gate=21,
                            agg_thresh=0.5):
    """
    用简化模糊逻辑规则生成伪标签，替代人工标注。
    规则来自 Kim & Lee (2024) Table 1 & Table 3。

    干扰线特征：
      - 高度库 >= min_gate（约 >= 3.15km，对应 range index 21+）
      - PL  >= 4 m/s
      - PW  <= 2 m/s
      - PS  >= 10
      - CSs <= 0.6（垂直浅薄）
      - Ze  在 -5 ~ 20 dBZ

    参数:
        channels   (dict): load_and_compute_channels 的输出
        min_gate   (int):  干扰线出现的最低高度库（默认21，约对应 3.15km）
        agg_thresh (float): 判定为干扰线的综合分数阈值

    返回:
        labels (ndarray): shape=(T, H)，1=干扰线，0=降水，-1=未标注
    """
    T, H = channels['Ze'].shape
    labels = np.full((T, H), -1, dtype=np.int8)

    Ze   = channels['Ze']
    PL   = channels['PL']
    PW   = channels['PW']
    PS   = channels['PS']
    CSs  = channels['CSs']

    # ── 模糊隶属函数（sigmoid形式）──
    def sigmoid(x, a, b):
        return 1.0 / (1.0 + np.exp(a * (x - b)))

    # 参数来自论文 Table 2
    mf_Ze  = sigmoid(Ze,   0.145,  8.732)   # Ze 低值更像干扰线
    mf_PL  = sigmoid(PL,  -1.444,  4.646)   # PL 高值更像干扰线
    mf_PW  = sigmoid(PW,   1.042,  2.148)   # PW 低值更像干扰线（narrow）
    mf_PS  = sigmoid(PS,  -0.277, 10.648)   # PS 高值更像干扰线（steep）
    mf_CS  = sigmoid(CSs,  9.073,  0.648)   # CS 低值更像干扰线（shallow）

    # 加权聚合（权重来自论文 Table 3）
    w = {'Ze': 0.518, 'PL': 0.835, 'PW': 0.679, 'PS': 0.699, 'CS': 0.731}
    w_sum = sum(w.values())

    AGG = (w['Ze'] * mf_Ze +
           w['PL'] * mf_PL +
           w['PW'] * mf_PW +
           w['PS'] * mf_PS +
           w['CS'] * mf_CS) / w_sum

    # ── 打标签 ──
    for h in range(H):
        for t in range(T):
            if np.isnan(Ze[t, h]):
                continue  # NaN 跳过
            if h >= min_gate and AGG[t, h] >= agg_thresh:
                labels[t, h] = 1   # 干扰线（正样本）
            elif AGG[t, h] < agg_thresh:
                labels[t, h] = 0   # 降水/无回波（负样本）

    return labels


# ─────────────────────────────────────────────
# 3. 滑窗切片
# ─────────────────────────────────────────────

CHANNEL_KEYS = ['Ze', 'Vr', 'SW', 'PL', 'PW', 'PS', 'PSs', 'CS']  # 取前8个

def sliding_window_samples(channels, labels_2d,
                            win_t=11, win_h=5,
                            stride_t=1, stride_h=1,
                            nan_thresh=0.4):
    """滑窗切片，生成 (N, 8, 11, 5) 样本"""
    T, H = channels['Ze'].shape
    samples, sample_labels = [], []

    for t in range(0, T - win_t + 1, stride_t):
        for h in range(0, H - win_h + 1, stride_h):
            ct = t + win_t // 2
            ch = h + win_h // 2
            label = labels_2d[ct, ch]
            if label == -1:
                continue

            block = np.zeros((8, win_t, win_h), dtype=np.float32)
            nan_count = 0
            for ci, key in enumerate(CHANNEL_KEYS):
                patch = channels[key][t:t+win_t, h:h+win_h]
                nan_count += np.sum(np.isnan(patch))
                block[ci] = patch

            if nan_count / (8 * win_t * win_h) > nan_thresh:
                continue

            # NaN 填充
            for ci in range(8):
                ch_data = block[ci]
                if label == 1:
                    ch_data[np.isnan(ch_data)] = -33.0
                else:
                    m = np.nanmean(ch_data)
                    ch_data[np.isnan(ch_data)] = m if not np.isnan(m) else 0.0
                block[ci] = ch_data

            samples.append(block)
            sample_labels.append(int(label))

    if len(samples) == 0:
        return np.zeros((0, 8, win_t, win_h), np.float32), np.zeros(0, np.float32)
    return np.array(samples, np.float32), np.array(sample_labels, np.float32)


# ─────────────────────────────────────────────
# 4. 批量处理文件夹
# ─────────────────────────────────────────────

def build_dataset_from_folder(folder_path, win_t=11, win_h=5,
                               nan_thresh=0.4, min_gate=21,
                               max_files=None):
    """
    扫描文件夹中所有 .nc 文件，自动生成伪标签并构建数据集。

    参数:
        folder_path (str): NC 文件所在文件夹，如 'D:/LTF/MK12/ICN/2023'
        max_files   (int): 限制处理文件数量（调试用），None=全部

    返回:
        all_samples (ndarray): shape=(N, 8, win_t, win_h)
        all_labels  (ndarray): shape=(N,)
    """
    nc_files = sorted(glob.glob(os.path.join(folder_path, '*.nc')))
    if not nc_files:
        raise FileNotFoundError(f"文件夹中未找到 .nc 文件：{folder_path}")
    if max_files:
        nc_files = nc_files[:max_files]

    print(f"  找到 {len(nc_files)} 个 NC 文件，开始处理...")

    all_samples, all_labels = [], []
    for i, fp in enumerate(nc_files):
        fname = os.path.basename(fp)
        try:
            channels = load_and_compute_channels(fp)
            labels   = generate_pseudo_labels(channels, min_gate=min_gate)
            samples, slabels = sliding_window_samples(
                channels, labels, win_t=win_t, win_h=win_h,
                nan_thresh=nan_thresh
            )
            n_pos = (slabels == 1).sum()
            n_neg = (slabels == 0).sum()
            print(f"  [{i+1:3d}/{len(nc_files)}] {fname} "
                  f"→ 正:{n_pos:5d}  负:{n_neg:5d}")
            if len(samples) > 0:
                all_samples.append(samples)
                all_labels.append(slabels)
        except Exception as e:
            print(f"  [{i+1:3d}/{len(nc_files)}] {fname} 读取失败: {e}")
            continue

    if not all_samples:
        raise RuntimeError("所有文件均读取失败，请检查数据！")

    X = np.concatenate(all_samples, axis=0)
    y = np.concatenate(all_labels,  axis=0)
    return X, y


# ─────────────────────────────────────────────
# 5. 数据增强 & 样本平衡
# ─────────────────────────────────────────────

def augment_samples(samples, labels):
    """时间轴翻转（不翻转高度轴，保留物理意义）"""
    flipped = samples[:, :, ::-1, :].copy()
    return (np.concatenate([samples, flipped], axis=0),
            np.concatenate([labels,  labels],  axis=0))


def undersample(samples, labels, random_seed=42):
    """随机欠采样多数类，使正负样本平衡"""
    rng = np.random.default_rng(random_seed)
    pos = np.where(labels == 1)[0]
    neg = np.where(labels == 0)[0]
    n   = min(len(pos), len(neg))
    if n == 0:
        raise RuntimeError("正样本或负样本数量为0，请检查伪标签生成参数！")
    idx = np.concatenate([rng.choice(pos, n, replace=False),
                          rng.choice(neg, n, replace=False)])
    rng.shuffle(idx)
    return samples[idx], labels[idx]


def channel_normalize(samples, means=None, stds=None):
    """每通道 Z-score 标准化"""
    C = samples.shape[1]
    if means is None:
        means = np.array([np.nanmean(samples[:, c]) for c in range(C)], np.float32)
        stds  = np.array([np.nanstd(samples[:, c]) + 1e-6 for c in range(C)], np.float32)
    for c in range(C):
        samples[:, c] = (samples[:, c] - means[c]) / stds[c]
    return samples, means, stds


# ─────────────────────────────────────────────
# 6. PyTorch Dataset & DataLoader
# ─────────────────────────────────────────────

class MRR2Dataset(Dataset):
    def __init__(self, samples, labels):
        self.X = torch.tensor(samples, dtype=torch.float32)
        self.y = torch.tensor(labels,  dtype=torch.float32)
    def __len__(self):  return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]


def get_dataloaders(samples, labels, batch_size=256,
                    train_ratio=0.8, val_ratio=0.1,
                    random_seed=42):
    ds = MRR2Dataset(samples, labels)
    N  = len(ds)
    nt = int(N * train_ratio)
    nv = int(N * val_ratio)
    nte = N - nt - nv
    g = torch.Generator().manual_seed(random_seed)
    tr, va, te = torch.utils.data.random_split(ds, [nt, nv, nte], generator=g)
    kw = dict(num_workers=0, pin_memory=False)
    print(f"  DataLoader → 训练:{nt}  验证:{nv}  测试:{nte}")
    return (DataLoader(tr,  batch_size=batch_size, shuffle=True,  **kw),
            DataLoader(va,  batch_size=batch_size, shuffle=False, **kw),
            DataLoader(te,  batch_size=batch_size, shuffle=False, **kw))

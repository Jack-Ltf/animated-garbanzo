"""
MRR-2 干扰线检测模型对比实验
=====================================
论文一（MRR-2版 WTC-MobResNet） vs 论文二中的 ResNet / ShuffleNet

数据集：论文一 MRR-2 .nc 文件
输入特征：8通道（Ze, Vr, PL, PW, PS, PSs, CS, CSs），滑动窗口 11(时间) × 5(高度)
任务：二分类（干扰线 vs 降水）
评估指标：POD, FAR, CSI, ACC, PRE, F1
"""

import os
import glob
import numpy as np
import netCDF4 as nc
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 0. 超参数配置
# ============================================================
CFG = dict(
    # ---------- 数据路径 ----------
    # 三个站点各自 2023 年数据目录，程序会合并读取
    data_dirs       = [
        r"D:\LTF\MK12\ICN\2023",
        r"D:\LTF\MK12\SWN\2023",
        r"D:\LTF\MK12\SEL\2023",
    ],

    # ---------- 特征变量映射（论文一表1 → .nc 实际变量名）----------
    # Ze  : Ze                    反射率
    # Vr  : W                     多普勒速度
    # PL  : peakVelLeftBorder     谱峰左边界
    # PW  : spectralWidth         谱峰宽度
    # PS  : (leftSlope+rightSlope)/2   谱峰斜率（运行时自动计算）
    # PSs : 时间11步滑动平均 PS        （运行时自动计算）
    # CS  : 垂直5层速度相似性          （运行时自动计算）
    # CSs : 时间11步滑动平均 CS        （运行时自动计算）
    # ---- 直接从 .nc 读取的 6 个原始变量 ----
    raw_vars        = ["Ze", "W", "peakVelLeftBorder", "spectralWidth",
                       "leftSlope", "rightSlope"],

    # ---------- 标签推导规则 ----------
    # quality bit15 (32768) 置位 → 干扰线(1)，否则降水/正常(0)
    interference_bit = 32768,

    # ---------- 滑动窗口 ----------
    time_window     = 11,   # 时间步长
    height_window   = 5,    # 高度层数

    # ---------- 采样（论文二方式：1:1精确平衡）----------
    neg_multiplier  = 1,      # 与论文二一致：正负样本1:1

    # ---------- 训练（论文二方式）----------
    batch_size      = 512,
    epochs          = 230,    # 与论文二一致：230 epochs
    lr              = 1e-3,   # 默认学习率
    lr_per_model    = {
        "WTC-MobResNet": 1e-3,
        "ResNet":        1e-3,
        "ShuffleNet":    1e-3,
    },
    weight_decay    = 0.01,
    grad_clip       = 1.0,
    warmup_epochs   = 10,
    # 论文二方式：样本级随机划分 8:1:1
    split_by_station = False,
    train_ratio     = 0.8,
    val_ratio       = 0.1,
    seed            = 42,
    num_workers     = 0,
    device          = "cuda" if torch.cuda.is_available() else "cpu",

    # ---------- 分类阈值 ----------
    threshold       = 0.5,

    # ---------- 结果保存 ----------
    save_dir        = "./results",
)

os.makedirs(CFG["save_dir"], exist_ok=True)
torch.manual_seed(CFG["seed"])
np.random.seed(CFG["seed"])

print(f"[INFO] 使用设备: {CFG['device']}")


# ============================================================
# 1. 数据读取与预处理
# ============================================================

def _smooth_time(arr: np.ndarray, half_win: int = 5) -> np.ndarray:
    """沿时间轴（axis=0）做 (2*half_win+1) 步均值平滑，边界用 edge 填充"""
    T, H = arr.shape
    out = np.empty_like(arr)
    for t in range(T):
        t0 = max(0, t - half_win)
        t1 = min(T, t + half_win + 1)
        out[t] = np.nanmean(arr[t0:t1], axis=0)
    return out


def _compute_cs(W: np.ndarray, half_h: int = 2) -> np.ndarray:
    """
    垂直速度空间连续性 CS：以当前高度为中心，上下 half_h 层窗口内
    计算相邻高度层速度差的归一化相似度。
    CS = 1 - mean(|W[h] - W[h±k]|) / (|W[h]| + eps)
    值越小表示垂直结构越不连续（干扰线特征）。
    """
    T, H = W.shape
    CS = np.zeros((T, H), dtype=np.float32)
    eps = 1e-6
    for h in range(H):
        h0 = max(0, h - half_h)
        h1 = min(H, h + half_h + 1)
        neighbors = W[:, h0:h1]                          # (T, window)
        diff = np.abs(neighbors - W[:, h:h+1])           # (T, window)
        CS[:, h] = 1.0 - np.nanmean(diff, axis=1) / (np.abs(W[:, h]) + eps)
    CS = np.clip(CS, 0.0, 1.0)
    return CS


def load_nc_files(data_dirs, raw_vars: list, interference_bit: int = 32768):
    """
    遍历 data_dirs 读取所有 .nc 文件，按论文一表1计算8通道特征和标签。

    特征通道（8个）
    ---------------
    0  Ze               反射率
    1  W (Vr)           多普勒速度
    2  peakVelLeftBorder (PL)  谱峰左边界
    3  spectralWidth (PW)      谱峰宽度
    4  PS  = (leftSlope + rightSlope) / 2
    5  PSs = 时间11步滑动均值(PS)
    6  CS  = 垂直5层速度相似性
    7  CSs = 时间11步滑动均值(CS)

    标签
    ----
    quality & interference_bit != 0  → 1（干扰线）
    否则                              → 0（降水/正常）

    返回
    ----
    features : ndarray (T_total, H, 8)
    labels   : ndarray (T_total, H)
    """
    if isinstance(data_dirs, str):
        data_dirs = [data_dirs]

    nc_files = []
    for d in data_dirs:
        found = sorted(glob.glob(os.path.join(d, "**", "*.nc"), recursive=True))
        nc_files.extend(found)
    nc_files = sorted(set(nc_files))

    if len(nc_files) == 0:
        dirs_str = "\n  ".join(data_dirs)
        raise FileNotFoundError(
            f"在以下目录下均未找到任何 .nc 文件，请检查 CFG['data_dirs']：\n  {dirs_str}"

        )
    print(f"[INFO] 共找到 {len(nc_files)} 个 .nc 文件（三站点 2023 年合并）")
    for d in data_dirs:
        cnt = sum(1 for f in nc_files if os.path.abspath(f).startswith(os.path.abspath(d)))
        print(f"       {d}  →  {cnt} 个文件")

    all_features, all_labels, all_stations = [], [], []
    required = raw_vars + ["quality"]

    for fpath in nc_files:
        try:
            ds = nc.Dataset(fpath, "r")

            # ---- 检查必须变量 ----
            missing = [v for v in required if v not in ds.variables]
            if missing:
                raise KeyError(f"缺少变量 {missing}")

            # ---- 读取原始变量 (T, H) ----
            def _read(v):
                arr = np.array(ds.variables[v][:], dtype=np.float32)
                if arr.ndim == 3:
                    arr = arr[0]
                return arr

            Ze   = _read("Ze")
            W    = _read("W")
            PL   = _read("peakVelLeftBorder")
            PW   = _read("spectralWidth")
            LS   = _read("leftSlope")
            RS   = _read("rightSlope")
            qual = np.array(ds.variables["quality"][:], dtype=np.int32)
            if qual.ndim == 3:
                qual = qual[0]
            ds.close()

            # ---- 计算衍生特征 ----
            PS  = (LS + RS) / 2.0                        # 谱峰斜率均值
            PSs = _smooth_time(PS,  half_win=5)          # 时间11步平滑
            CS  = _compute_cs(W,    half_h=2)            # 垂直5层相似性
            CSs = _smooth_time(CS,  half_win=5)          # 时间11步平滑

            # ---- 堆叠8通道 ----
            feats = np.stack([Ze, W, PL, PW, PS, PSs, CS, CSs], axis=-1)  # (T,H,8)
            feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

            # ---- 生成标签 ----
            # quality & interference_bit != 0  → 干扰线(1)
            # 同时 quality == -9999（填充值）的像元也排除（置为 0，sliding window 会忽略）
            lbl = ((qual & interference_bit) != 0).astype(np.int64)   # (T, H)

            # 记录站点索引（data_dirs 中的顺序）
            station_idx = next(
                (i for i, d in enumerate(data_dirs)
                 if os.path.abspath(fpath).startswith(os.path.abspath(d))),
                0
            )
            T_file = feats.shape[0]
            all_features.append(feats)
            all_labels.append(lbl)
            all_stations.append(np.full(T_file, station_idx, dtype=np.int32))

        except Exception as e:
            print(f"[WARN] 跳过文件 {fpath}：{e}")

    if len(all_features) == 0:
        raise RuntimeError("所有 .nc 文件均读取失败，请检查路径与变量名配置。")

    features  = np.concatenate(all_features,  axis=0)   # (T_total, H, 8)
    labels    = np.concatenate(all_labels,    axis=0)   # (T_total, H)
    stations  = np.concatenate(all_stations, axis=0)   # (T_total,)  站点索引
    n_pos = int(labels.sum())
    n_total = labels.size
    print(f"[INFO] 原始数据: features={features.shape}, labels={labels.shape}")
    print(f"[INFO] 干扰线像元={n_pos:,}  ({100*n_pos/n_total:.2f}%)  "
          f"正常像元={n_total-n_pos:,}  ({100*(n_total-n_pos)/n_total:.2f}%)")
    return features, labels, stations


def normalize_features(features: np.ndarray):
    """逐通道 z-score 归一化（基于全局统计量）"""
    C = features.shape[-1]
    for c in range(C):
        mu  = features[..., c].mean()
        sig = features[..., c].std() + 1e-6
        features[..., c] = (features[..., c] - mu) / sig
    return features


def sample_balanced_windows(features: np.ndarray, labels: np.ndarray,
                             tw: int, hw: int, seed: int = 42,
                             neg_multiplier: int = 10):
    """
    内存友好版：先定位所有正/负样本坐标，欠采样平衡后，
    再只为选中的坐标提取滑动窗口，避免 OOM。

    参数
    ----
    features       : (T, H, C)
    labels         : (T, H)   0=降水, 1=干扰线
    tw / hw        : 时间/高度窗口大小
    neg_multiplier : 负样本倍数（默认1:1）

    返回
    ----
    X : (N, C, tw, hw)  float32
    y : (N,)            float32
    """
    T, H, C = features.shape
    half_t   = tw // 2
    half_h   = hw // 2

    # ---- 找出所有正负样本坐标（排除边界不足的位置）----
    t_coords, h_coords = np.where(labels == 1)
    mask_t = (t_coords >= half_t) & (t_coords < T - half_t)
    mask_h = (h_coords >= half_h) & (h_coords < H - half_h)
    valid  = mask_t & mask_h
    pos_t, pos_h = t_coords[valid], h_coords[valid]

    t_coords_n, h_coords_n = np.where(labels == 0)
    mask_t = (t_coords_n >= half_t) & (t_coords_n < T - half_t)
    mask_h = (h_coords_n >= half_h) & (h_coords_n < H - half_h)
    valid  = mask_t & mask_h
    neg_t, neg_h = t_coords_n[valid], h_coords_n[valid]

    n_pos = len(pos_t)
    n_neg_want = n_pos * neg_multiplier
    if n_pos == 0:
        raise ValueError("正样本数为 0，请检查标签推导逻辑。")
    if len(neg_t) == 0:
        raise ValueError("负样本数为 0，请检查标签推导逻辑。")

    rng   = np.random.default_rng(seed)
    n_neg = min(n_neg_want, len(neg_t))
    sel   = rng.choice(len(neg_t), n_neg, replace=False)
    neg_t, neg_h = neg_t[sel], neg_h[sel]

    all_t = np.concatenate([pos_t, neg_t])
    all_h = np.concatenate([pos_h, neg_h])
    all_y = np.concatenate([np.ones(n_pos, dtype=np.float32),
                             np.zeros(n_neg, dtype=np.float32)])

    # 随机打乱
    perm  = rng.permutation(len(all_t))
    all_t, all_h, all_y = all_t[perm], all_h[perm], all_y[perm]

    print(f"[INFO] 平衡采样: 正={n_pos:,}  负={n_neg:,}  共={len(all_y):,}")
    est_gb = len(all_y) * C * tw * hw * 4 / 1024**3
    print(f"[INFO] 预计内存占用: {est_gb:.2f} GB")

    # ---- 提取窗口 + 数据增强 ----
    # 输入形状 (C, tw, hw)：tw=11, hw=5 非正方形
    # 旋转90/270后形状变为(C,5,11)无法与(C,11,5)拼接，只用旋转180+翻转
    aug_list = [
        lambda x: x,                            # 原始
        lambda x: np.rot90(x, 2, axes=(1,2)),   # 旋转180°（形状不变）
        lambda x: np.flip(x, axis=1).copy(),    # 时间轴翻转
        lambda x: np.flip(x, axis=2).copy(),    # 高度轴翻转
    ]

    N_base = len(all_t)
    # 先提取所有基础窗口
    X_base = np.empty((N_base, C, tw, hw), dtype=np.float32)
    BATCH  = 50000
    for start in range(0, N_base, BATCH):
        end = min(start + BATCH, N_base)
        for i, (t, h) in enumerate(zip(all_t[start:end], all_h[start:end])):
            patch = features[t - half_t: t + half_t + 1,
                             h - half_h: h + half_h + 1, :]
            X_base[start + i] = patch.transpose(2, 0, 1)
        if (start // BATCH) % 5 == 0:
            print(f"  窗口提取进度: {end}/{N_base} ({100*end/N_base:.0f}%)")

    # 对正样本做增强（索引前 n_pos 个）
    pos_X   = X_base[:n_pos]
    neg_X   = X_base[n_pos:]
    pos_y   = all_y[:n_pos]
    neg_y   = all_y[n_pos:]

    aug_X_list = [pos_X]
    for fn in aug_list[1:]:          # 跳过原始，已经包含
        aug_X_list.append(
            np.array([fn(x) for x in pos_X], dtype=np.float32)
        )
    pos_X_aug = np.concatenate(aug_X_list, axis=0)
    pos_y_aug = np.tile(pos_y, len(aug_list))

    # 重新平衡：从负样本中多取以匹配增强后的正样本数
    n_pos_aug = len(pos_y_aug)
    if len(neg_y) < n_pos_aug:
        # 如果负样本不够，允许重复采样
        rep_idx = rng.choice(len(neg_y), n_pos_aug, replace=True)
    else:
        rep_idx = rng.choice(len(neg_y), n_pos_aug, replace=False)
    neg_X_bal = neg_X[rep_idx]
    neg_y_bal = neg_y[rep_idx]

    X = np.concatenate([pos_X_aug, neg_X_bal], axis=0).astype(np.float32)
    y_out = np.concatenate([pos_y_aug, neg_y_bal]).astype(np.float32)

    # 打乱
    perm2 = rng.permutation(len(y_out))
    X, y_out = X[perm2], y_out[perm2]
    print(f"[INFO] 数据增强后样本数: {len(y_out):,} "
          f"(正={int(y_out.sum()):,} 负={int((y_out==0).sum()):,})")

    return X, y_out


# ============================================================
# 2. Dataset
# ============================================================

class MRR2Dataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ============================================================
# 3. 模型定义
# ============================================================

# ---- 3.1 WTC-MobResNet（论文一 MRR-2 改造版）----

class MobileNetBlock(nn.Module):
    """深度可分离卷积块"""
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.dw = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
        )
        self.pw = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.pw(self.dw(x))


class ResNetBlock(nn.Module):
    """残差块（一维向量，使用 Linear）"""
    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.block(x) + x)


class WTCMobResNet(nn.Module):
    """
    MRR-2 改造版 WTC-MobResNet
    输入: (B, 8, 11, 5)
    """
    def __init__(self, in_channels=8, n_mobilenet_blocks=8, resnet_dim=128):
        super().__init__()
        # 初始卷积（适配小尺寸，不做 pooling）
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        # MobileNet Blocks（仅 1 次 MaxPool，避免特征图过小）
        mobile_layers = []
        ch = 32
        for i in range(n_mobilenet_blocks):
            out_ch = min(ch * 2, 64)
            mobile_layers.append(MobileNetBlock(ch, out_ch))
            ch = out_ch
            if i == 3:  # 仅在第 4 块后做一次下采样
                mobile_layers.append(nn.MaxPool2d(kernel_size=2, stride=1, padding=0))
        self.mobile = nn.Sequential(*mobile_layers)

        # 自适应池化 → 固定输出 (ch, 4, 2)
        self.pool = nn.AdaptiveAvgPool2d((4, 2))
        flat_dim  = ch * 4 * 2                       # 64*8 = 512

        # 全连接压缩
        self.fc1 = nn.Sequential(
            nn.Linear(flat_dim, resnet_dim),
            nn.ReLU(inplace=True),
        )
        # ResNet 增强
        self.resnet = nn.Sequential(*[ResNetBlock(resnet_dim) for _ in range(4)])
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(resnet_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.mobile(x)
        x = self.pool(x)
        x = x.flatten(1)
        x = self.fc1(x)
        x = self.resnet(x)
        return self.classifier(x).squeeze(1)


# ---- 3.2 ResNet（论文二，适配 8 通道 11×5）----

class ResNetConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1  = nn.Conv2d(in_ch,  out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1    = nn.BatchNorm2d(out_ch)
        self.conv2  = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2    = nn.BatchNorm2d(out_ch)
        self.relu   = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample:
            identity = self.downsample(x)
        return self.relu(out + identity)


class ResNetModel(nn.Module):
    """
    论文二 ResNet，适配 8 通道 11×5 输入
    """
    def __init__(self, in_channels=8):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.layer1 = ResNetConvBlock(32,  64)
        self.layer2 = ResNetConvBlock(64,  128)
        self.layer3 = ResNetConvBlock(128, 128)
        self.layer4 = ResNetConvBlock(128, 128)
        self.pool   = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x).squeeze(1)


# ---- 3.3 ShuffleNet（论文二，适配 8 通道 11×5）----

def channel_shuffle(x, groups):
    B, C, H, W = x.shape
    x = x.view(B, groups, C // groups, H, W)
    x = x.transpose(1, 2).contiguous()
    return x.view(B, C, H, W)


class ShuffleNetUnit(nn.Module):
    def __init__(self, in_ch, out_ch, groups=2):
        super().__init__()
        mid_ch = out_ch // 2
        self.groups = groups
        self.branch1 = nn.Sequential(
            # 分支1: Grouped PW + DW + PW
            nn.Conv2d(in_ch, mid_ch, 1, groups=max(1, in_ch//mid_ch), bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, 3, padding=1, groups=mid_ch, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.Conv2d(mid_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.shortcut = nn.Sequential()
        if in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.branch1(x)
        out = channel_shuffle(out, self.groups)
        return self.relu(out + self.shortcut(x))


class ShuffleNetModel(nn.Module):
    """
    论文二 ShuffleNet，适配 8 通道 11×5 输入
    """
    def __init__(self, in_channels=8):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.stage2 = nn.Sequential(ShuffleNetUnit(32,  64),  ShuffleNetUnit(64,  64))
        self.stage3 = nn.Sequential(ShuffleNetUnit(64,  128), ShuffleNetUnit(128, 128))
        self.stage4 = nn.Sequential(ShuffleNetUnit(128, 256), ShuffleNetUnit(256, 256))
        self.pool   = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x).squeeze(1)


# ============================================================
# 4. 训练 / 验证 / 测试工具函数
# ============================================================

def compute_metrics(y_true, y_pred, threshold=0.5):
    """计算 POD, FAR, CSI, ACC, PRE, F1"""
    y_bin = (y_pred >= threshold).astype(int)
    cm    = confusion_matrix(y_true, y_bin, labels=[0, 1])
    # cm[0,0]=TN, cm[0,1]=FP, cm[1,0]=FN, cm[1,1]=TP
    TN, FP, FN, TP = cm.ravel() if cm.size == 4 else (cm[0,0], 0, 0, cm[0,0])
    eps   = 1e-8
    POD   = TP / (TP + FN + eps)
    FAR   = FP / (TP + FP + eps)
    CSI   = TP / (TP + FN + FP + eps)
    ACC   = (TP + TN) / (TP + TN + FP + FN + eps)
    PRE   = TP / (TP + FP + eps)
    F1    = 2 * PRE * POD / (PRE + POD + eps)
    return dict(POD=POD, FAR=FAR, CSI=CSI, ACC=ACC, PRE=PRE, F1=F1)


def train_one_epoch(model, loader, criterion, optimizer, device, grad_clip=1.0):
    model.train()
    total_loss = 0.0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        pred = model(X)
        loss = criterion(pred, y)
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total_loss += loss.item() * len(y)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion, device, threshold=0.5):
    model.eval()
    total_loss = 0.0
    all_pred, all_true = [], []
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        pred = model(X)
        total_loss += criterion(pred, y).item() * len(y)
        all_pred.append(pred.cpu().numpy())
        all_true.append(y.cpu().numpy())
    all_pred = np.concatenate(all_pred)
    all_true = np.concatenate(all_true)
    avg_loss = total_loss / len(loader.dataset)
    metrics  = compute_metrics(all_true, all_pred, threshold)
    return avg_loss, metrics, all_pred, all_true


def cosine_lr(optimizer, epoch, epochs, lr):
    """余弦退火（手动版）"""
    new_lr = lr * 0.5 * (1 + np.cos(np.pi * epoch / epochs))
    for pg in optimizer.param_groups:
        pg['lr'] = new_lr


# ============================================================
# 5. 主训练循环
# ============================================================

def train_model(model_name, model, train_loader, val_loader, test_loader, cfg):
    device    = cfg["device"]
    epochs    = cfg["epochs"]
    # 优先使用 per-model 独立学习率，否则用全局 lr
    base_name = model_name.split("_fold")[0]   # 去掉 "_fold1" 等后缀
    lr_map    = cfg.get("lr_per_model", {})
    lr        = lr_map.get(base_name, cfg["lr"])
    threshold = cfg["threshold"]
    save_dir  = cfg["save_dir"]

    model = model.to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=cfg["weight_decay"])

    history = dict(
        train_loss=[], val_loss=[],
        train_acc=[], val_acc=[],
        val_pod=[], val_far=[], val_csi=[]
    )
    best_csi   = -1.0
    best_state = None

    print(f"\n{'='*60}")
    print(f"  训练模型: {model_name}")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  参数量: {n_params:,}")
    print(f"  学习率: {lr}")
    print(f"{'='*60}")

    warmup_epochs = cfg.get("warmup_epochs", 10)
    grad_clip     = cfg.get("grad_clip", 1.0)

    for epoch in range(1, epochs + 1):
        # 预热阶段：线性增加lr；预热后：余弦退火
        if epoch <= warmup_epochs:
            cur_lr = lr * epoch / warmup_epochs
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
        else:
            cosine_lr(optimizer, epoch - 1 - warmup_epochs,
                      epochs - warmup_epochs, lr)
        tr_loss               = train_one_epoch(model, train_loader, criterion,
                                                optimizer, device,
                                                grad_clip=grad_clip)
        val_loss, val_met, _, _= evaluate(model, val_loader, criterion, device, threshold)
        _, tr_met, _, _       = evaluate(model, train_loader, criterion, device, threshold)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(tr_met["ACC"])
        history["val_acc"].append(val_met["ACC"])
        history["val_pod"].append(val_met["POD"])
        history["val_far"].append(val_met["FAR"])
        history["val_csi"].append(val_met["CSI"])

        if val_met["CSI"] > best_csi:
            best_csi   = val_met["CSI"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs} | "
                  f"TrLoss={tr_loss:.4f} ValLoss={val_loss:.4f} | "
                  f"ValPOD={val_met['POD']:.4f} ValFAR={val_met['FAR']:.4f} ValCSI={val_met['CSI']:.4f}")

    # 恢复最佳模型，测试集评估
    model.load_state_dict(best_state)
    _, test_met, test_pred, test_true = evaluate(model, test_loader, criterion, device, threshold)

    print(f"\n  [测试集结果 - {model_name}]")
    for k, v in test_met.items():
        print(f"    {k}: {v:.4f}")

    # 保存模型权重
    torch.save(best_state, os.path.join(save_dir, f"{model_name}_best.pth"))

    return history, test_met, test_pred, test_true


# ============================================================
# 6. 可视化
# ============================================================

def plot_training_curves(histories: dict, save_dir: str):
    """
    论文二风格：2行3列，每列对应一个模型
    第1行: Training & Validation Loss
    第2行: Training & Validation Accuracy
    """
    model_names = list(histories.keys())
    n = len(model_names)
    fig, axes = plt.subplots(2, n, figsize=(6*n, 8))
    label_map = {"WTC-MobResNet": "(a)(d)",
                 "ResNet":        "(b)(e)",
                 "ShuffleNet":    "(c)(f)"}
    color_train = "steelblue"
    color_val   = "darkorange"

    for col, mname in enumerate(model_names):
        h = histories[mname]
        # 第1行：Loss
        ax = axes[0, col]
        ax.plot(h["train_loss"], color=color_train, label=f"{mname} Train Loss")
        ax.plot(h["val_loss"],   color=color_val,   label=f"{mname} Validation Loss")
        ax.set_title(f"Training and Validation Loss")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

        # 第2行：Accuracy
        ax = axes[1, col]
        ax.plot(h["train_acc"], color=color_train, label=f"{mname} Train Accuracy")
        ax.plot(h["val_acc"],   color=color_val,   label=f"{mname} Validation Accuracy")
        ax.set_title(f"Training and Validation Accuracy")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy")
        ax.set_ylim(0.75, 1.01)
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    plt.suptitle("Figure 5. Model Performance", fontsize=13, y=1.01)
    plt.tight_layout()
    path = os.path.join(save_dir, "training_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] 训练曲线已保存: {path}")


def plot_test_comparison(test_results: dict, save_dir: str):
    """绘制测试集各指标对比柱状图（带3折均值±std误差棒）"""
    model_names = list(test_results.keys())
    metrics     = ["POD", "FAR", "CSI", "ACC", "PRE", "F1"]
    x           = np.arange(len(metrics))
    width        = 0.22
    colors       = ["royalblue", "tomato", "seagreen"]

    fig, ax = plt.subplots(figsize=(13, 5))
    for i, mname in enumerate(model_names):
        means = [test_results[mname][m+"_mean"] for m in metrics]
        stds  = [test_results[mname][m+"_std"]  for m in metrics]
        bars  = ax.bar(x + i * width, means, width, label=mname,
                       color=colors[i], alpha=0.85,
                       yerr=stds, capsize=3, error_kw=dict(elinewidth=1))
        for j, (v, s) in enumerate(zip(means, stds)):
            ax.text(x[j] + i * width, v + s + 0.012,
                    f"{v:.3f}", ha='center', va='bottom', fontsize=6.5)

    ax.set_xticks(x + width)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("3-Fold Station Cross-Validation (MRR-2 Dataset)\n"
                 "Fold1:test=ICN  Fold2:test=SWN  Fold3:test=SEL")
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(save_dir, "test_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[INFO] 对比图已保存: {path}")


def save_results_csv(test_results: dict, save_dir: str, fold_results: dict = None):
    """
    将测试集指标保存为 CSV。
    test_results : {model: {metric: val}}  3折平均结果
    fold_results : {model: [ {metric:val}, ... ]}  各折明细（可选）
    """
    import csv
    metrics = ["POD", "FAR", "CSI", "ACC", "PRE", "F1"]

    # 平均结果
    path = os.path.join(save_dir, "test_metrics_avg.csv")
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Model"] + metrics + [m+"_std" for m in metrics])
        for mname, res in test_results.items():
            row = [mname] + [f"{res[m+'_mean']:.4f}" for m in metrics]                           + [f"{res[m+'_std']:.4f}"  for m in metrics]
            writer.writerow(row)
    print(f"[INFO] 平均指标 CSV 已保存: {path}")

    # 各折明细
    if fold_results:
        path2 = os.path.join(save_dir, "test_metrics_folds.csv")
        with open(path2, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Model", "Fold", "TestStation"] + metrics)
            fold_stations = ["ICN", "SWN", "SEL"]
            for mname, folds in fold_results.items():
                for fi, res in enumerate(folds):
                    writer.writerow(
                        [mname, fi+1, fold_stations[fi]]
                        + [f"{res[m]:.4f}" for m in metrics]
                    )
        print(f"[INFO] 各折明细 CSV 已保存: {path2}")


# ============================================================
# 6c. 论文级综合对比图（精度 + 效率 + 优势分析）
# ============================================================

def plot_comprehensive_comparison(test_results: dict, eff_results: dict,
                                   save_dir: str):
    """
    生成论文级综合对比图，共3个子图：
    (a) 性能指标雷达图
    (b) 参数量 vs FAR 散点气泡图（气泡大小=推理时间）
    (c) 各指标相对 WTC-MobResNet 的提升百分比热力图
    """
    model_names = list(test_results.keys())
    metrics     = ["ACC", "PRE", "POD", "F1", "CSI", "FAR"]
    colors      = {"WTC-MobResNet": "royalblue",
                   "ResNet":        "tomato",
                   "ShuffleNet":    "seagreen"}
    markers     = {"WTC-MobResNet": "o", "ResNet": "s", "ShuffleNet": "^"}

    fig = plt.figure(figsize=(18, 6))
    fig.patch.set_facecolor("white")

    # ---- (a) 雷达图 ----
    ax1 = fig.add_subplot(131, polar=True)
    N   = len(metrics)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    ax1.set_theta_offset(np.pi / 2)
    ax1.set_theta_direction(-1)
    ax1.set_xticks(angles[:-1])
    ax1.set_xticklabels(metrics, fontsize=10)
    ax1.set_ylim(0.96, 1.005)
    ax1.set_yticks([0.965, 0.975, 0.985, 0.995])
    ax1.set_yticklabels(["0.965","0.975","0.985","0.995"], fontsize=7)
    ax1.grid(color="gray", linestyle="--", linewidth=0.5, alpha=0.7)

    for mname in model_names:
        res  = test_results[mname]
        # FAR 取反（越小越好 → 雷达图上越大越好）
        vals = []
        for m in metrics:
            v = res[m+"_mean"] if m+"_mean" in res else res[m]
            vals.append(1 - v if m == "FAR" else v)
        vals += vals[:1]
        ax1.plot(angles, vals, color=colors[mname],
                 linewidth=2, linestyle="solid", label=mname,
                 marker=markers[mname], markersize=4)
        ax1.fill(angles, vals, color=colors[mname], alpha=0.08)

    ax1.set_title("(a) Performance Radar\n(FAR axis: 1-FAR)", pad=15, fontsize=11)
    ax1.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=9)

    # ---- (b) 参数量 vs CSI 气泡图（气泡大小=推理时间）----
    ax2 = fig.add_subplot(132)
    for mname in model_names:
        res = test_results[mname]
        csi = res["CSI_mean"] if "CSI_mean" in res else res["CSI"]
        par = eff_results[mname]["params_M"]
        inf = eff_results[mname]["infer_ms"]
        sc  = ax2.scatter(par, csi, s=inf*150,
                          color=colors[mname], alpha=0.85,
                          marker=markers[mname], label=mname,
                          edgecolors="black", linewidths=0.8, zorder=3)
        ax2.annotate(
            f"{mname}\n{par:.3f}M / {inf:.2f}ms",
            (par, csi),
            textcoords="offset points", xytext=(8, 6),
            fontsize=8, color=colors[mname]
        )

    ax2.set_xlabel("Parameters (M)", fontsize=10)
    ax2.set_ylabel("CSI", fontsize=10)
    ax2.set_title("(b) Params vs CSI\n(bubble size proportional to inference time)", fontsize=11)
    ax2.grid(True, alpha=0.3)
    # 标注最优区域（左上角：参数少+CSI高）
    ax2.annotate("Fewer params / Better CSI",
                 xy=(0.02, 0.97), xycoords="axes fraction",
                 fontsize=8, color="gray",
                 ha="left", va="top")

    # ---- (c) 相对提升热力图 ----
    ax3 = fig.add_subplot(133)
    base = "WTC-MobResNet"
    rivals = [m for m in model_names if m != base]
    perf_metrics = ["ACC", "PRE", "POD", "F1", "CSI", "FAR",
                    "Params(M)", "Infer(ms)"]

    # 构建矩阵：行=对比模型, 列=指标
    # 正值表示WTC-MobResNet更好（FAR、Params、Infer越小越好）
    matrix = []
    for rival in rivals:
        row = []
        res_base  = test_results[base]
        res_rival = test_results[rival]
        for m in ["ACC", "PRE", "POD", "F1", "CSI", "FAR"]:
            bv = res_base["CSI_mean"]  if m == "CSI" and "CSI_mean" in res_base else                  res_base[m+"_mean"]   if m+"_mean" in res_base else res_base[m]
            rv = res_rival["CSI_mean"] if m == "CSI" and "CSI_mean" in res_rival else                  res_rival[m+"_mean"]  if m+"_mean" in res_rival else res_rival[m]
            bv = res_base[m+"_mean"]  if m+"_mean" in res_base  else res_base.get(m, 0)
            rv = res_rival[m+"_mean"] if m+"_mean" in res_rival else res_rival.get(m, 0)
            # FAR：base更小更好，delta = rv - bv（正值=base更优）
            delta_pct = (rv - bv) / (abs(rv)+1e-9)*100 if m == "FAR"                         else (bv - rv) / (abs(rv)+1e-9)*100
            row.append(delta_pct)
        # 效率指标
        row.append((eff_results[rival]["params_M"]  - eff_results[base]["params_M"])
                   / eff_results[rival]["params_M"]  * 100)
        row.append((eff_results[rival]["infer_ms"]   - eff_results[base]["infer_ms"])
                   / eff_results[rival]["infer_ms"]  * 100)
        matrix.append(row)

    matrix_np = np.array(matrix)
    im = ax3.imshow(matrix_np, cmap="RdYlGn", aspect="auto",
                    vmin=-5, vmax=30)
    ax3.set_xticks(range(len(perf_metrics)))
    ax3.set_xticklabels(perf_metrics, rotation=35, ha="right", fontsize=9)
    ax3.set_yticks(range(len(rivals)))
    ax3.set_yticklabels([f"vs {r}" for r in rivals], fontsize=9)
    ax3.set_title("(c) WTC-MobResNet Advantage (%)\n(green = WTC-MobResNet better)", fontsize=11)

    for i in range(len(rivals)):
        for j in range(len(perf_metrics)):
            val = matrix_np[i, j]
            ax3.text(j, i, f"{val:+.1f}%",
                     ha="center", va="center", fontsize=8,
                     color="black" if abs(val) < 20 else "white",
                     fontweight="bold")

    plt.colorbar(im, ax=ax3, fraction=0.046, pad=0.04,
                 label="Relative Improvement (%)")

    plt.suptitle("WTC-MobResNet Comprehensive Comparison - Accuracy / Efficiency / Advantage",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(save_dir, "comprehensive_comparison.png")
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"[INFO] 综合对比图已保存: {path}")


# ============================================================
# 6b. 模型效率分析 & 显著性检验
# ============================================================

def compute_model_efficiency(model_map: dict, input_shape: tuple,
                              device: str, n_warmup: int = 20,
                              n_repeat: int = 200):
    """
    统计每个模型的参数量（M）和单批次推理时间（ms）。
    input_shape : (B, C, T, H)，例如 (512, 8, 11, 5)
    """
    import time
    results = {}
    dummy = torch.randn(*input_shape).to(device)
    for mname, model in model_map.items():
        model = model.to(device).eval()
        n_params = sum(p.numel() for p in model.parameters()) / 1e6  # 单位 M
        # 预热
        with torch.no_grad():
            for _ in range(n_warmup):
                _ = model(dummy)
        # 计时
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(n_repeat):
                _ = model(dummy)
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000 / n_repeat
        results[mname] = dict(params_M=n_params, infer_ms=elapsed_ms)
        model.to("cpu")
    return results


def print_efficiency(eff_results: dict, save_dir: str):
    """打印并保存效率对比表，同时绘制双轴柱状图"""
    import csv
    print("\n" + "="*55)
    print("  模型效率对比（参数量 & 推理速度）")
    print("="*55)
    print(f"  {'Model':<20} {'参数量(M)':>12} {'推理时间(ms)':>14}")
    print("  " + "-"*48)
    for mname, v in eff_results.items():
        print(f"  {mname:<20} {v['params_M']:>12.3f} {v['infer_ms']:>14.3f}")

    # CSV
    path = os.path.join(save_dir, "model_efficiency.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Model", "Params_M", "InferTime_ms"])
        for mname, v in eff_results.items():
            w.writerow([mname, f"{v['params_M']:.3f}", f"{v['infer_ms']:.3f}"])
    print(f"  [INFO] 效率表已保存: {path}")

    # 双轴柱状图
    names   = list(eff_results.keys())
    params  = [eff_results[m]["params_M"]  for m in names]
    timings = [eff_results[m]["infer_ms"]  for m in names]
    x       = np.arange(len(names))
    colors  = ["royalblue", "tomato", "seagreen"]

    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax2 = ax1.twinx()
    bars1 = ax1.bar(x - 0.2, params,  0.35, color=colors, alpha=0.8, label="Params (M)")
    bars2 = ax2.bar(x + 0.2, timings, 0.35, color=colors, alpha=0.4,
                    hatch="//", label="Infer Time (ms)")
    for bar, v in zip(bars1, params):
        ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
                 f"{v:.3f}M", ha="center", va="bottom", fontsize=8)
    for bar, v in zip(bars2, timings):
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02,
                 f"{v:.2f}ms", ha="center", va="bottom", fontsize=8)
    ax1.set_ylabel("Parameters (M)", color="black")
    ax2.set_ylabel("Inference Time (ms)", color="gray")
    ax1.set_xticks(x); ax1.set_xticklabels(names)
    ax1.set_title("Model Efficiency Comparison")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1+lines2, labels1+labels2, loc="upper right")
    plt.tight_layout()
    fig_path = os.path.join(save_dir, "model_efficiency.png")
    plt.savefig(fig_path, dpi=150); plt.close()
    print(f"  [INFO] 效率图已保存: {fig_path}")


def statistical_significance(fold_results: dict, save_dir: str):
    """
    单次实验时：直接比较各模型测试集指标大小，输出差值和相对提升。
    （配对t检验需要多折，单次只做描述性分析）
    """
    import csv

    metrics  = ["ACC", "PRE", "POD", "F1", "CSI", "FAR"]
    baseline = "WTC-MobResNet"
    rivals   = ["ResNet", "ShuffleNet"]

    print("\n" + "="*70)
    print("  模型对比分析（基准模型 = WTC-MobResNet）")
    print("  delta>0 表示 WTC-MobResNet 更优（FAR 越小越好，delta<0为优）")
    print("="*70)

    rows = []
    for rival in rivals:
        print(f"\n  WTC-MobResNet  vs  {rival}")
        print(f"  {'Metric':<8} {'Base':>8} {'Rival':>8} {'Delta':>9} {'Relative%':>11}")
        print("  " + "-"*50)
        base_res  = fold_results[baseline][0]
        rival_res = fold_results[rival][0]
        for m in metrics:
            bv = base_res[m]
            rv = rival_res[m]
            delta = bv - rv
            rel   = delta / (abs(rv) + 1e-9) * 100
            # FAR：delta<0 表示base更低更好
            better = "✓" if (m == "FAR" and delta < 0) or (m != "FAR" and delta > 0) else " "
            print(f"  {m:<8} {bv:>8.4f} {rv:>8.4f} {delta:>+9.4f} {rel:>+10.2f}%  {better}")
            rows.append([baseline, rival, m,
                         f"{bv:.4f}", f"{rv:.4f}",
                         f"{delta:+.4f}", f"{rel:+.2f}%"])

    # CSV
    path = os.path.join(save_dir, "significance_test.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Baseline","Rival","Metric",
                    "Base","Rival","Delta","Relative%"])
        w.writerows(rows)
    print(f"\n  [INFO] 对比分析结果已保存: {path}")


# ============================================================
# 7. 主函数
# ============================================================

# 3折交叉验证方案
# Fold 1: 训练=SWN+SEL(站点1,2), 验证=SWN(1), 测试=ICN(0)
# Fold 2: 训练=ICN+SEL(站点0,2), 验证=ICN(0), 测试=SWN(1)
# Fold 3: 训练=ICN+SWN(站点0,1), 验证=SWN(1), 测试=SEL(2)
# 验证集取训练站点中的一个，测试集为完全留出的站点
FOLD_CFG = [
    dict(train=[1, 2], val=2, test=0, test_name="ICN"),
    dict(train=[0, 2], val=2, test=1, test_name="SWN"),
    dict(train=[0, 1], val=1, test=2, test_name="SEL"),
]


def main():
    # ---- 7.1 加载数据（只做一次）----
    print("\n[步骤 1] 加载 .nc 数据...")
    features, labels, stations = load_nc_files(
        CFG["data_dirs"], CFG["raw_vars"], CFG["interference_bit"]
    )

    print("[步骤 2] 归一化特征...")
    features = normalize_features(features)

    loader_kwargs = dict(
        batch_size  = CFG["batch_size"],
        num_workers = CFG["num_workers"],
        pin_memory  = CFG["device"] == "cuda",
    )

    metrics_list = ["POD", "FAR", "CSI", "ACC", "PRE", "F1"]
    model_names  = ["WTC-MobResNet", "ResNet", "ShuffleNet"]

    # ============================================================
    # 论文二方式：全量样本采样后，样本级 8:1:1 随机划分
    # ============================================================
    print("[步骤 3] 全量采样 + 样本级 8:1:1 随机划分（论文二方式）...")
    X_all, y_all = sample_balanced_windows(
        features, labels,
        CFG["time_window"], CFG["height_window"],
        seed=CFG["seed"],
        neg_multiplier=CFG["neg_multiplier"],
    )
    total   = len(y_all)
    n_train = int(total * CFG["train_ratio"])
    n_val   = int(total * CFG["val_ratio"])
    n_test  = total - n_train - n_val
    print(f"[INFO] 样本划分: 训练={n_train:,}  验证={n_val:,}  测试={n_test:,}")

    ds_all = MRR2Dataset(X_all, y_all)
    train_ds, val_ds, test_ds = random_split(
        ds_all, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(CFG["seed"])
    )
    train_loader = DataLoader(train_ds, shuffle=True,  **loader_kwargs)
    val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kwargs)
    test_loader  = DataLoader(test_ds,  shuffle=False, **loader_kwargs)

    # ---- 训练三个模型（与论文二对齐：独立训练，单次评估）----
    fold_results   = {m: [] for m in model_names}   # 保持接口兼容
    last_histories = {}
    avg_results    = {}

    for mname in model_names:
        C = 8
        model_map = {
            "WTC-MobResNet": WTCMobResNet(in_channels=C),
            "ResNet":        ResNetModel(in_channels=C),
            "ShuffleNet":    ShuffleNetModel(in_channels=C),
        }
        model = model_map[mname]
        history, test_met, _, _ = train_model(
            mname, model, train_loader, val_loader, test_loader, CFG
        )
        last_histories[mname] = history
        fold_results[mname].append(test_met)
        # avg_results 直接用单次结果（mean=val, std=0）
        avg_results[mname] = {m+"_mean": test_met[m] for m in metrics_list}
        avg_results[mname].update({m+"_std": 0.0 for m in metrics_list})

    # ---- 7.4 汇总打印（论文二表5格式）----
    print("\n" + "="*65)
    print("  各模型在测试集上的性能表现（对应论文二 Table 5）")
    print("="*65)
    header = f"{'Model':<20} {'ACC':>7} {'PRE':>7} {'POD':>7} {'F1':>7} {'CSI':>7} {'FAR':>7}"
    print(header)
    print("-"*65)
    for mname in model_names:
        res = fold_results[mname][0]
        print(f"{mname:<20} {res['ACC']:>7.4f} {res['PRE']:>7.4f} "
              f"{res['POD']:>7.4f} {res['F1']:>7.4f} "
              f"{res['CSI']:>7.4f} {res['FAR']:>7.4f}")

    # ---- 7.5 可视化与保存 ----
    print("\n[步骤 6] 生成可视化图表...")
    plot_training_curves(last_histories, CFG["save_dir"])
    plot_test_comparison(avg_results,    CFG["save_dir"])
    save_results_csv(avg_results, CFG["save_dir"], fold_results=fold_results)

    # ---- 7.6 模型效率分析 ----
    print("\n[步骤 7] 模型参数量 & 推理速度...")
    C = 8
    eff_model_map = {
        "WTC-MobResNet": WTCMobResNet(in_channels=C),
        "ResNet":        ResNetModel(in_channels=C),
        "ShuffleNet":    ShuffleNetModel(in_channels=C),
    }
    eff = compute_model_efficiency(
        eff_model_map,
        input_shape=(CFG["batch_size"], C,
                     CFG["time_window"], CFG["height_window"]),
        device=CFG["device"],
    )
    print_efficiency(eff, CFG["save_dir"])

    # ---- 7.6b 综合对比图（精度+效率）----
    print("\n[步骤 7b] 生成综合对比图...")
    # 将单次结果转为 avg_results 兼容格式（带 _mean 后缀）
    avg_for_plot = {}
    for mname in model_names:
        res = fold_results[mname][0]
        avg_for_plot[mname] = {m+"_mean": res[m] for m in metrics_list}
        avg_for_plot[mname].update({m+"_std": 0.0 for m in metrics_list})
    plot_comprehensive_comparison(avg_for_plot, eff, CFG["save_dir"])

    # ---- 7.7 显著性检验 ----
    print("\n[步骤 8] 配对 t 检验（需要 scipy）...")
    try:
        statistical_significance(fold_results, CFG["save_dir"])
    except ImportError:
        print("  [WARN] 未安装 scipy，跳过显著性检验。"
              "  请运行: pip install scipy")

    print(f"\n[完成] 所有结果已保存到: {CFG['save_dir']}/")


if __name__ == "__main__":
    main()

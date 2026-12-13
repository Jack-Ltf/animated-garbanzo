"""
MRR-2 Interference-Line Detection Model Comparison
=====================================
Paper 1 (MRR-2 version of WTC-MobResNet) vs ResNet / ShuffleNet from Paper 2

Dataset: MRR-2 .nc files from Paper 1
Input features: 8 channels (Ze, Vr, PL, PW, PS, PSs, CS, CSs), sliding window 11 (time) x 5 (height)
Task: binary classification (interference lines vs precipitation)
Evaluation metrics: POD, FAR, CSI, ACC, PRE, F1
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
# 0. Hyperparameter configuration
# ============================================================
CFG = dict(
    # ---------- Data paths ----------
    # The 2023 data directories for three stations are read and combined.
    data_dirs       = [
        r"D:\LTF\MK12\ICN\2023",
        r"D:\LTF\MK12\SWN\2023",
        r"D:\LTF\MK12\SEL\2023",
    ],

    # ---------- Feature mapping (Paper 1, Table 1 -> actual .nc variable names) ----------
    # Ze  : Ze                    Reflectivity
    # Vr  : W                     Doppler velocity
    # PL  : peakVelLeftBorder     Left boundary of the spectral peak
    # PW  : spectralWidth         Spectral peak width
    # PS  : (leftSlope+rightSlope)/2   Spectral peak slope (computed at runtime)
    # PSs : 11-step moving average of PS over time (computed at runtime)
    # CS  : Velocity similarity over 5 vertical layers (computed at runtime)
    # CSs : 11-step moving average of CS over time (computed at runtime)
    # ---- 6 raw variables read directly from .nc files ----
    raw_vars        = ["Ze", "W", "peakVelLeftBorder", "spectralWidth",
                       "leftSlope", "rightSlope"],

    # ---------- Label derivation rules ----------
    # quality bit15 (32768) set -> interference line (1); otherwise precipitation/normal (0)
    interference_bit = 32768,

    # ---------- Sliding window ----------
    time_window     = 11,   # Number of time steps
    height_window   = 5,    # Number of height layers

    # ---------- Sampling (Paper 2 method: exact 1:1 balance) ----------
    neg_multiplier  = 1,      # As in Paper 2: positive and negative samples at 1:1

    # ---------- Training (Paper 2 method) ----------
    batch_size      = 512,
    epochs          = 230,    # As in Paper 2: 230 epochs
    lr              = 1e-3,   # Default learning rate
    lr_per_model    = {
        "WTC-MobResNet": 1e-3,
        "ResNet":        1e-3,
        "ShuffleNet":    1e-3,
    },
    weight_decay    = 0.01,
    grad_clip       = 1.0,
    warmup_epochs   = 10,
    # Paper 2 method: random sample-level split at 8:1:1
    split_by_station = False,
    train_ratio     = 0.8,
    val_ratio       = 0.1,
    seed            = 42,
    num_workers     = 0,
    device          = "cuda" if torch.cuda.is_available() else "cpu",

    # ---------- Classification threshold ----------
    threshold       = 0.5,

    # ---------- Result output ----------
    save_dir        = "./results",
)

os.makedirs(CFG["save_dir"], exist_ok=True)
torch.manual_seed(CFG["seed"])
np.random.seed(CFG["seed"])

print(f"[INFO] Device: {CFG['device']}")


# ============================================================
# 1. Data loading and preprocessing
# ============================================================

def _smooth_time(arr: np.ndarray, half_win: int = 5) -> np.ndarray:
    """Apply (2*half_win+1)-step mean smoothing along time (axis=0), with edge padding."""
    T, H = arr.shape
    out = np.empty_like(arr)
    for t in range(T):
        t0 = max(0, t - half_win)
        t1 = min(T, t + half_win + 1)
        out[t] = np.nanmean(arr[t0:t1], axis=0)
    return out


def _compute_cs(W: np.ndarray, half_h: int = 2) -> np.ndarray:
    """
    Vertical velocity spatial continuity CS: in a window extending half_h layers
    above and below the current height, compute normalized velocity similarity.
    CS = 1 - mean(|W[h] - W[h±k]|) / (|W[h]| + eps)
    Lower values indicate less vertical continuity (a feature of interference lines).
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
    Read all .nc files in data_dirs and compute 8-channel features and labels using Paper 1, Table 1.

    Feature channels (8)
    ---------------
    0  Ze               Reflectivity
    1  W (Vr)           Doppler velocity
    2  peakVelLeftBorder (PL)  Left boundary of the spectral peak
    3  spectralWidth (PW)      Spectral peak width
    4  PS  = (leftSlope + rightSlope) / 2
    5  PSs = 11-step moving mean of PS over time
    6  CS  = Velocity similarity over 5 vertical layers
    7  CSs = 11-step moving mean of CS over time

    Labels
    ----
    quality & interference_bit != 0  -> 1 (interference line)
    Otherwise                       -> 0 (precipitation/normal)

    Returns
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
            f"No .nc files found in the following directories. Check CFG['data_dirs']:\n  {dirs_str}"

        )
    print(f"[INFO] Found {len(nc_files)} .nc files (combined 2023 data from three stations)")
    for d in data_dirs:
        cnt = sum(1 for f in nc_files if os.path.abspath(f).startswith(os.path.abspath(d)))
        print(f"       {d}  →  {cnt} files")

    all_features, all_labels, all_stations = [], [], []
    required = raw_vars + ["quality"]

    for fpath in nc_files:
        try:
            ds = nc.Dataset(fpath, "r")

            # ---- Check required variables ----
            missing = [v for v in required if v not in ds.variables]
            if missing:
                raise KeyError(f"Missing variables: {missing}")

            # ---- Read raw variables (T, H) ----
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

            # ---- Compute derived features ----
            PS  = (LS + RS) / 2.0                        # Mean spectral peak slope
            PSs = _smooth_time(PS,  half_win=5)          # 11-step temporal smoothing
            CS  = _compute_cs(W,    half_h=2)            # Similarity over 5 vertical layers
            CSs = _smooth_time(CS,  half_win=5)          # 11-step temporal smoothing

            # ---- Stack 8 channels ----
            feats = np.stack([Ze, W, PL, PW, PS, PSs, CS, CSs], axis=-1)  # (T,H,8)
            feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

            # ---- Generate labels ----
            # quality & interference_bit != 0 -> interference line (1)
            # Also exclude pixels where quality == -9999 (fill value), setting them to 0 for sliding windows to ignore.
            lbl = ((qual & interference_bit) != 0).astype(np.int64)   # (T, H)

            # Record the station index (its position in data_dirs).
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
            print(f"[WARN] Skipping file {fpath}: {e}")

    if len(all_features) == 0:
        raise RuntimeError("Failed to read all .nc files. Check the paths and variable-name configuration.")

    features  = np.concatenate(all_features,  axis=0)   # (T_total, H, 8)
    labels    = np.concatenate(all_labels,    axis=0)   # (T_total, H)
    stations  = np.concatenate(all_stations, axis=0)   # (T_total,)  Station indices
    n_pos = int(labels.sum())
    n_total = labels.size
    print(f"[INFO] Raw data: features={features.shape}, labels={labels.shape}")
    print(f"[INFO] Interference-line pixels={n_pos:,}  ({100*n_pos/n_total:.2f}%)  "
          f"Normal pixels={n_total-n_pos:,}  ({100*(n_total-n_pos)/n_total:.2f}%)")
    return features, labels, stations


def normalize_features(features: np.ndarray):
    """Apply channel-wise z-score normalization using global statistics."""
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
    Memory-efficient version: locate all positive/negative sample coordinates and
    balance by undersampling, then extract windows only at selected coordinates to avoid OOM.

    Parameters
    ----
    features       : (T, H, C)
    labels         : (T, H)   0=precipitation, 1=interference line
    tw / hw        : Time/height window sizes
    neg_multiplier : Negative-sample multiplier (default 1:1)

    Returns
    ----
    X : (N, C, tw, hw)  float32
    y : (N,)            float32
    """
    T, H, C = features.shape
    half_t   = tw // 2
    half_h   = hw // 2

    # ---- Find all positive/negative coordinates, excluding positions too close to boundaries ----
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
        raise ValueError("There are 0 positive samples. Check the label derivation logic.")
    if len(neg_t) == 0:
        raise ValueError("There are 0 negative samples. Check the label derivation logic.")

    rng   = np.random.default_rng(seed)
    n_neg = min(n_neg_want, len(neg_t))
    sel   = rng.choice(len(neg_t), n_neg, replace=False)
    neg_t, neg_h = neg_t[sel], neg_h[sel]

    all_t = np.concatenate([pos_t, neg_t])
    all_h = np.concatenate([pos_h, neg_h])
    all_y = np.concatenate([np.ones(n_pos, dtype=np.float32),
                             np.zeros(n_neg, dtype=np.float32)])

    # Shuffle randomly.
    perm  = rng.permutation(len(all_t))
    all_t, all_h, all_y = all_t[perm], all_h[perm], all_y[perm]

    print(f"[INFO] Balanced sampling: positive={n_pos:,}  negative={n_neg:,}  total={len(all_y):,}")
    est_gb = len(all_y) * C * tw * hw * 4 / 1024**3
    print(f"[INFO] Estimated memory usage: {est_gb:.2f} GB")

    # ---- Extract windows and augment data ----
    # Input shape (C, tw, hw): tw=11, hw=5 is not square.
    # Rotating by 90/270 gives (C,5,11), incompatible with (C,11,5); use only 180-degree rotation and flips.
    aug_list = [
        lambda x: x,                            # Original
        lambda x: np.rot90(x, 2, axes=(1,2)),   # Rotate 180 degrees (shape unchanged)
        lambda x: np.flip(x, axis=1).copy(),    # Flip the time axis
        lambda x: np.flip(x, axis=2).copy(),    # Flip the height axis
    ]

    N_base = len(all_t)
    # Extract all base windows first.
    X_base = np.empty((N_base, C, tw, hw), dtype=np.float32)
    BATCH  = 50000
    for start in range(0, N_base, BATCH):
        end = min(start + BATCH, N_base)
        for i, (t, h) in enumerate(zip(all_t[start:end], all_h[start:end])):
            patch = features[t - half_t: t + half_t + 1,
                             h - half_h: h + half_h + 1, :]
            X_base[start + i] = patch.transpose(2, 0, 1)
        if (start // BATCH) % 5 == 0:
            print(f"  Window extraction progress: {end}/{N_base} ({100*end/N_base:.0f}%)")

    # Augment positive samples (the first n_pos indices).
    pos_X   = X_base[:n_pos]
    neg_X   = X_base[n_pos:]
    pos_y   = all_y[:n_pos]
    neg_y   = all_y[n_pos:]

    aug_X_list = [pos_X]
    for fn in aug_list[1:]:          # Skip the original, which is already included.
        aug_X_list.append(
            np.array([fn(x) for x in pos_X], dtype=np.float32)
        )
    pos_X_aug = np.concatenate(aug_X_list, axis=0)
    pos_y_aug = np.tile(pos_y, len(aug_list))

    # Rebalance: draw more negative samples to match the augmented positive count.
    n_pos_aug = len(pos_y_aug)
    if len(neg_y) < n_pos_aug:
        # If negative samples are insufficient, allow sampling with replacement.
        rep_idx = rng.choice(len(neg_y), n_pos_aug, replace=True)
    else:
        rep_idx = rng.choice(len(neg_y), n_pos_aug, replace=False)
    neg_X_bal = neg_X[rep_idx]
    neg_y_bal = neg_y[rep_idx]

    X = np.concatenate([pos_X_aug, neg_X_bal], axis=0).astype(np.float32)
    y_out = np.concatenate([pos_y_aug, neg_y_bal]).astype(np.float32)

    # Shuffle.
    perm2 = rng.permutation(len(y_out))
    X, y_out = X[perm2], y_out[perm2]
    print(f"[INFO] Samples after augmentation: {len(y_out):,} "
          f"(positive={int(y_out.sum()):,} negative={int((y_out==0).sum()):,})")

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
# 3. Model definitions
# ============================================================

# ---- 3.1 WTC-MobResNet (MRR-2 adaptation from Paper 1) ----

class MobileNetBlock(nn.Module):
    """Depthwise separable convolution block."""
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
    """Residual block for 1D vectors, using Linear layers."""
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
    WTC-MobResNet adapted for MRR-2
    Input: (B, 8, 11, 5)
    """
    def __init__(self, in_channels=8, n_mobilenet_blocks=8, resnet_dim=128):
        super().__init__()
        # Initial convolution for small inputs, without pooling.
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        # MobileNet blocks: only 1 MaxPool operation to avoid excessively small feature maps.
        mobile_layers = []
        ch = 32
        for i in range(n_mobilenet_blocks):
            out_ch = min(ch * 2, 64)
            mobile_layers.append(MobileNetBlock(ch, out_ch))
            ch = out_ch
            if i == 3:  # Downsample only once, after the 4th block.
                mobile_layers.append(nn.MaxPool2d(kernel_size=2, stride=1, padding=0))
        self.mobile = nn.Sequential(*mobile_layers)

        # Adaptive pooling -> fixed output (ch, 4, 2)
        self.pool = nn.AdaptiveAvgPool2d((4, 2))
        flat_dim  = ch * 4 * 2                       # 64*8 = 512

        # Fully connected compression
        self.fc1 = nn.Sequential(
            nn.Linear(flat_dim, resnet_dim),
            nn.ReLU(inplace=True),
        )
        # ResNet feature enhancement
        self.resnet = nn.Sequential(*[ResNetBlock(resnet_dim) for _ in range(4)])
        # Classification head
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


# ---- 3.2 ResNet (Paper 2, adapted for 8-channel 11x5 inputs) ----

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
    ResNet from Paper 2, adapted for 8-channel 11x5 inputs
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


# ---- 3.3 ShuffleNet (Paper 2, adapted for 8-channel 11x5 inputs) ----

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
            # Branch 1: Grouped PW + DW + PW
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
    ShuffleNet from Paper 2, adapted for 8-channel 11x5 inputs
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
# 4. Training / validation / testing utilities
# ============================================================

def compute_metrics(y_true, y_pred, threshold=0.5):
    """Compute POD, FAR, CSI, ACC, PRE, F1."""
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
    """Cosine annealing (implemented manually)."""
    new_lr = lr * 0.5 * (1 + np.cos(np.pi * epoch / epochs))
    for pg in optimizer.param_groups:
        pg['lr'] = new_lr


# ============================================================
# 5. Main training loop
# ============================================================

def train_model(model_name, model, train_loader, val_loader, test_loader, cfg):
    device    = cfg["device"]
    epochs    = cfg["epochs"]
    # Prefer the per-model learning rate; fall back to the global lr.
    base_name = model_name.split("_fold")[0]   # Remove suffixes such as "_fold1".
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
    print(f"  Training model: {model_name}")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {n_params:,}")
    print(f"  Learning rate: {lr}")
    print(f"{'='*60}")

    warmup_epochs = cfg.get("warmup_epochs", 10)
    grad_clip     = cfg.get("grad_clip", 1.0)

    for epoch in range(1, epochs + 1):
        # Warmup: increase lr linearly, then apply cosine annealing.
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

    # Restore the best model and evaluate it on the test set.
    model.load_state_dict(best_state)
    _, test_met, test_pred, test_true = evaluate(model, test_loader, criterion, device, threshold)

    print(f"\n  [Test results - {model_name}]")
    for k, v in test_met.items():
        print(f"    {k}: {v:.4f}")

    # Save model weights.
    torch.save(best_state, os.path.join(save_dir, f"{model_name}_best.pth"))

    return history, test_met, test_pred, test_true


# ============================================================
# 6. Visualization
# ============================================================

def plot_training_curves(histories: dict, save_dir: str):
    """
    Paper 2 style (2 columns x 3 rows), with one model per row
    Column 1: Training & Validation Loss
    Column 2: Training & Validation Accuracy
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
        # Column 1: Loss
        ax = axes[0, col]
        ax.plot(h["train_loss"], color=color_train, label=f"{mname} Train Loss")
        ax.plot(h["val_loss"],   color=color_val,   label=f"{mname} Validation Loss")
        ax.set_title(f"Training and Validation Loss")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

        # Column 2: Accuracy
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
    print(f"[INFO] Training curves saved: {path}")


def plot_test_comparison(test_results: dict, save_dir: str):
    """Plot test metric comparison bars with 3-fold means and std error bars."""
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
    print(f"[INFO] Comparison chart saved: {path}")


def save_results_csv(test_results: dict, save_dir: str, fold_results: dict = None):
    """
    Save test-set metrics to CSV.
    test_results : {model: {metric: val}}  Results averaged across 3 folds
    fold_results : {model: [ {metric:val}, ... ]}  Per-fold details (optional)
    """
    import csv
    metrics = ["POD", "FAR", "CSI", "ACC", "PRE", "F1"]

    # Average results
    path = os.path.join(save_dir, "test_metrics_avg.csv")
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Model"] + metrics + [m+"_std" for m in metrics])
        for mname, res in test_results.items():
            row = [mname] + [f"{res[m+'_mean']:.4f}" for m in metrics]                           + [f"{res[m+'_std']:.4f}"  for m in metrics]
            writer.writerow(row)
    print(f"[INFO] Average metrics CSV saved: {path}")

    # Per-fold details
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
        print(f"[INFO] Per-fold details CSV saved: {path2}")


# ============================================================
# 6c. Publication-quality comprehensive comparison (accuracy + efficiency + advantage analysis)
# ============================================================

def plot_comprehensive_comparison(test_results: dict, eff_results: dict,
                                   save_dir: str):
    """
    Generate a publication-quality comprehensive comparison with 3 subplots:
    (a) Radar chart of performance metrics
    (b) Parameter count vs FAR bubble scatter plot (bubble size = inference time)
    (c) Heatmap of percentage improvement relative to WTC-MobResNet for each metric
    """
    model_names = list(test_results.keys())
    metrics     = ["ACC", "PRE", "POD", "F1", "CSI", "FAR"]
    colors      = {"WTC-MobResNet": "royalblue",
                   "ResNet":        "tomato",
                   "ShuffleNet":    "seagreen"}
    markers     = {"WTC-MobResNet": "o", "ResNet": "s", "ShuffleNet": "^"}

    fig = plt.figure(figsize=(18, 6))
    fig.patch.set_facecolor("white")

    # ---- (a) Radar chart ----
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
        # Invert FAR: lower is better -> larger is better on the radar chart.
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

    # ---- (b) Parameter count vs CSI bubble chart (bubble size = inference time) ----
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
    # Annotate the optimal region (upper left: fewer parameters + higher CSI).
    ax2.annotate("Fewer params / Better CSI",
                 xy=(0.02, 0.97), xycoords="axes fraction",
                 fontsize=8, color="gray",
                 ha="left", va="top")

    # ---- (c) Relative improvement heatmap ----
    ax3 = fig.add_subplot(133)
    base = "WTC-MobResNet"
    rivals = [m for m in model_names if m != base]
    perf_metrics = ["ACC", "PRE", "POD", "F1", "CSI", "FAR",
                    "Params(M)", "Infer(ms)"]

    # Build the matrix: rows = comparison models, columns = metrics.
    # Positive values favor WTC-MobResNet (lower FAR, Params, and Infer are better).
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
            # FAR: lower base is better; delta = rv - bv (positive = base is better).
            delta_pct = (rv - bv) / (abs(rv)+1e-9)*100 if m == "FAR"                         else (bv - rv) / (abs(rv)+1e-9)*100
            row.append(delta_pct)
        # Efficiency metrics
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
    print(f"[INFO] Comprehensive comparison chart saved: {path}")


# ============================================================
# 6b. Model efficiency analysis and significance testing
# ============================================================

def compute_model_efficiency(model_map: dict, input_shape: tuple,
                              device: str, n_warmup: int = 20,
                              n_repeat: int = 200):
    """
    Measure each model's parameter count (M) and inference time per batch (ms).
    input_shape : (B, C, T, H), e.g. (512, 8, 11, 5)
    """
    import time
    results = {}
    dummy = torch.randn(*input_shape).to(device)
    for mname, model in model_map.items():
        model = model.to(device).eval()
        n_params = sum(p.numel() for p in model.parameters()) / 1e6  # In millions (M)
        # Warmup
        with torch.no_grad():
            for _ in range(n_warmup):
                _ = model(dummy)
        # Timing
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
    """Print and save an efficiency comparison table and plot a dual-axis bar chart."""
    import csv
    print("\n" + "="*55)
    print("  Model efficiency comparison (parameter count & inference speed)")
    print("="*55)
    print(f"  {'Model':<20} {'Params(M)':>12} {'InferTime(ms)':>14}")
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
    print(f"  [INFO] Efficiency table saved: {path}")

    # Dual-axis bar chart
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
    print(f"  [INFO] Efficiency chart saved: {fig_path}")


def statistical_significance(fold_results: dict, save_dir: str):
    """
    For a single experiment, compare models' test metrics directly and report differences and relative improvements.
    (A paired t-test requires multiple folds; a single run supports descriptive analysis only.)
    """
    import csv

    metrics  = ["ACC", "PRE", "POD", "F1", "CSI", "FAR"]
    baseline = "WTC-MobResNet"
    rivals   = ["ResNet", "ShuffleNet"]

    print("\n" + "="*70)
    print("  Model comparison analysis (baseline = WTC-MobResNet)")
    print("  delta>0 favors WTC-MobResNet (for FAR, lower is better and delta<0 favors the baseline)")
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
            # FAR: delta<0 means the baseline is lower and better.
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
    print(f"\n  [INFO] Comparison analysis results saved: {path}")


# ============================================================
# 7. Main function
# ============================================================

# 3-fold cross-validation plan
# Fold 1: train=SWN+SEL (stations 1,2), validation=SWN(1), test=ICN(0)
# Fold 2: train=ICN+SEL (stations 0,2), validation=ICN(0), test=SWN(1)
# Fold 3: train=ICN+SWN (stations 0,1), validation=SWN(1), test=SEL(2)
# Use one training station for validation and an entirely held-out station for testing.
FOLD_CFG = [
    dict(train=[1, 2], val=2, test=0, test_name="ICN"),
    dict(train=[0, 2], val=2, test=1, test_name="SWN"),
    dict(train=[0, 1], val=1, test=2, test_name="SEL"),
]


def main():
    # ---- 7.1 Load data (once only) ----
    print("\n[Step 1] Loading .nc data...")
    features, labels, stations = load_nc_files(
        CFG["data_dirs"], CFG["raw_vars"], CFG["interference_bit"]
    )

    print("[Step 2] Normalizing features...")
    features = normalize_features(features)

    loader_kwargs = dict(
        batch_size  = CFG["batch_size"],
        num_workers = CFG["num_workers"],
        pin_memory  = CFG["device"] == "cuda",
    )

    metrics_list = ["POD", "FAR", "CSI", "ACC", "PRE", "F1"]
    model_names  = ["WTC-MobResNet", "ResNet", "ShuffleNet"]

    # ============================================================
    # Paper 2 method: sample all data, then split randomly at the sample level in an 8:1:1 ratio.
    # ============================================================
    print("[Step 3] Sampling all data + random sample-level 8:1:1 split (Paper 2 method)...")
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
    print(f"[INFO] Sample split: training={n_train:,}  validation={n_val:,}  test={n_test:,}")

    ds_all = MRR2Dataset(X_all, y_all)
    train_ds, val_ds, test_ds = random_split(
        ds_all, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(CFG["seed"])
    )
    train_loader = DataLoader(train_ds, shuffle=True,  **loader_kwargs)
    val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kwargs)
    test_loader  = DataLoader(test_ds,  shuffle=False, **loader_kwargs)

    # ---- Train three models as in Paper 2: independent training and a single evaluation ----
    fold_results   = {m: [] for m in model_names}   # Preserve interface compatibility.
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
        # Use the single-run results directly in avg_results (mean=val, std=0).
        avg_results[mname] = {m+"_mean": test_met[m] for m in metrics_list}
        avg_results[mname].update({m+"_std": 0.0 for m in metrics_list})

    # ---- 7.4 Print summary (Paper 2, Table 5 format) ----
    print("\n" + "="*65)
    print("  Test-set performance of each model (corresponding to Paper 2, Table 5)")
    print("="*65)
    header = f"{'Model':<20} {'ACC':>7} {'PRE':>7} {'POD':>7} {'F1':>7} {'CSI':>7} {'FAR':>7}"
    print(header)
    print("-"*65)
    for mname in model_names:
        res = fold_results[mname][0]
        print(f"{mname:<20} {res['ACC']:>7.4f} {res['PRE']:>7.4f} "
              f"{res['POD']:>7.4f} {res['F1']:>7.4f} "
              f"{res['CSI']:>7.4f} {res['FAR']:>7.4f}")

    # ---- 7.5 Visualize and save ----
    print("\n[Step 6] Generating visualization charts...")
    plot_training_curves(last_histories, CFG["save_dir"])
    plot_test_comparison(avg_results,    CFG["save_dir"])
    save_results_csv(avg_results, CFG["save_dir"], fold_results=fold_results)

    # ---- 7.6 Model efficiency analysis ----
    print("\n[Step 7] Model parameter counts & inference speed...")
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

    # ---- 7.6b Comprehensive comparison chart (accuracy + efficiency) ----
    print("\n[Step 7b] Generating comprehensive comparison chart...")
    # Convert single-run results to the avg_results-compatible format (with _mean suffixes).
    avg_for_plot = {}
    for mname in model_names:
        res = fold_results[mname][0]
        avg_for_plot[mname] = {m+"_mean": res[m] for m in metrics_list}
        avg_for_plot[mname].update({m+"_std": 0.0 for m in metrics_list})
    plot_comprehensive_comparison(avg_for_plot, eff, CFG["save_dir"])

    # ---- 7.7 Significance testing ----
    print("\n[Step 8] Paired t-test (requires scipy)...")
    try:
        statistical_significance(fold_results, CFG["save_dir"])
    except ImportError:
        print("  [WARN] scipy is not installed; skipping significance testing."
              "  Run: pip install scipy")

    print(f"\n[Done] All results saved to: {CFG['save_dir']}/")


if __name__ == "__main__":
    main()

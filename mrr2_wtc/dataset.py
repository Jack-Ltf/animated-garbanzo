"""
dataset.py -- Dataset module for MRR-2 interference-line detection
Supported variable names: Ze, W, spectralWidth, peakVelLeftBorder,
           peakVelRightBorder, leftSlope, rightSlope
Data dimensions: (time=1440, range=31); each file covers one day
"""

import os, glob
import numpy as np
import netCDF4 as nc
from scipy.ndimage import uniform_filter1d
from torch.utils.data import Dataset, DataLoader, random_split
import torch


# ─────────────────────────────────────────────
# 1. Read a single NC file and compute all 8 channels
# ─────────────────────────────────────────────

def load_and_compute_channels(filepath):
    """
    Read an MK12-processed MRR-2 NC file and return 8-channel arrays.

    Variable mapping (based on Kim & Lee 2024):
      Ch0  Ze    ← Ze
      Ch1  Vr    ← W (fall velocity)
      Ch2  SW    ← spectralWidth
      Ch3  PL    ← peakVelLeftBorder
      Ch4  PW    ← peakVelRightBorder - peakVelLeftBorder
      Ch5  PS    ← (|leftSlope| + |rightSlope|) / 2
      Ch6  PSs   ← PS smoothed along the time axis (window=11)
      Ch7  CS    ← Vertical continuity of W (window=5 range gates)
      Ch8  CSs   ← CS smoothed along the time axis (window=11)

    Returns:
        channels (dict): Each key maps to a float32 array with shape=(T, H)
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

    # Compute derived channels
    PW  = PR - PL                                        # Peak width
    PS  = (np.abs(LS) + np.abs(RS)) / 2.0               # Peak slope

    # Temporal smoothing (axis=0, window=11); replace NaNs with 0 before smoothing
    PSs = uniform_filter1d(np.nan_to_num(PS), size=11, axis=0).astype(np.float32)

    # Vertical continuity CS: count valid W grid points within +/-2 range gates and normalize to [0,1]
    CS  = _spatial_continuity(W, window=5)
    CSs = uniform_filter1d(np.nan_to_num(CS), size=11, axis=0).astype(np.float32)

    return {
        'Ze': Ze, 'Vr': W, 'SW': SW,
        'PL': PL, 'PW': PW, 'PS': PS,
        'PSs': PSs, 'CS': CS, 'CSs': CSs,
    }


def _spatial_continuity(vr_field, window=5):
    """Compute the vertical spatial continuity of Doppler velocity, normalized to [0,1]."""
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
# 2. Pseudo-label generation (based on the fuzzy-logic criteria in Kim & Lee 2024)
# ─────────────────────────────────────────────

def generate_pseudo_labels(channels, 
                            min_gate=21,
                            agg_thresh=0.5):
    """
    Generate pseudo-labels using simplified fuzzy-logic rules in place of manual annotations.
    Rules are taken from Kim & Lee (2024), Table 1 & Table 3.

    Interference-line characteristics:
      - Range gate >= min_gate (approximately >= 3.15km, corresponding to range index 21+)
      - PL  >= 4 m/s
      - PW  <= 2 m/s
      - PS  >= 10
      - CSs <= 0.6 (shallow vertical extent)
      - Ze  between -5 and 20 dBZ

    Args:
        channels   (dict): Output of load_and_compute_channels
        min_gate   (int):  Lowest range gate with interference lines (default: 21, approximately 3.15km)
        agg_thresh (float): Aggregate score threshold for identifying interference lines

    Returns:
        labels (ndarray): shape=(T, H), 1=interference line, 0=precipitation, -1=unlabeled
    """
    T, H = channels['Ze'].shape
    labels = np.full((T, H), -1, dtype=np.int8)

    Ze   = channels['Ze']
    PL   = channels['PL']
    PW   = channels['PW']
    PS   = channels['PS']
    CSs  = channels['CSs']

    # ── Fuzzy membership functions (sigmoid form)──
    def sigmoid(x, a, b):
        return 1.0 / (1.0 + np.exp(a * (x - b)))

    # Parameters from Table 2 of the paper
    mf_Ze  = sigmoid(Ze,   0.145,  8.732)   # Lower Ze values indicate interference lines
    mf_PL  = sigmoid(PL,  -1.444,  4.646)   # Higher PL values indicate interference lines
    mf_PW  = sigmoid(PW,   1.042,  2.148)   # Lower PW values indicate interference lines (narrow)
    mf_PS  = sigmoid(PS,  -0.277, 10.648)   # Higher PS values indicate interference lines (steep)
    mf_CS  = sigmoid(CSs,  9.073,  0.648)   # Lower CS values indicate interference lines (shallow)

    # Weighted aggregation (weights from Table 3 of the paper)
    w = {'Ze': 0.518, 'PL': 0.835, 'PW': 0.679, 'PS': 0.699, 'CS': 0.731}
    w_sum = sum(w.values())

    AGG = (w['Ze'] * mf_Ze +
           w['PL'] * mf_PL +
           w['PW'] * mf_PW +
           w['PS'] * mf_PS +
           w['CS'] * mf_CS) / w_sum

    # ── Assign labels ──
    for h in range(H):
        for t in range(T):
            if np.isnan(Ze[t, h]):
                continue  # Skip NaNs
            if h >= min_gate and AGG[t, h] >= agg_thresh:
                labels[t, h] = 1   # Interference line (positive sample)
            elif AGG[t, h] < agg_thresh:
                labels[t, h] = 0   # Precipitation/no echo (negative sample)

    return labels


# ─────────────────────────────────────────────
# 3. Sliding-window extraction
# ─────────────────────────────────────────────

CHANNEL_KEYS = ['Ze', 'Vr', 'SW', 'PL', 'PW', 'PS', 'PSs', 'CS']  # Use the first 8 channels

def sliding_window_samples(channels, labels_2d,
                            win_t=11, win_h=5,
                            stride_t=1, stride_h=1,
                            nan_thresh=0.4):
    """Extract sliding windows to generate samples with shape (N, 8, 11, 5)."""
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

            # Fill NaNs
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
# 4. Process a folder in batches
# ─────────────────────────────────────────────

def build_dataset_from_folder(folder_path, win_t=11, win_h=5,
                               nan_thresh=0.4, min_gate=21,
                               max_files=None):
    """
    Scan all .nc files in a folder, generate pseudo-labels, and build a dataset.

    Args:
        folder_path (str): Folder containing NC files, e.g., 'D:/LTF/MK12/ICN/2023'
        max_files   (int): Maximum number of files to process (for debugging); None=all

    Returns:
        all_samples (ndarray): shape=(N, 8, win_t, win_h)
        all_labels  (ndarray): shape=(N,)
    """
    nc_files = sorted(glob.glob(os.path.join(folder_path, '*.nc')))
    if not nc_files:
        raise FileNotFoundError(f"No .nc files found in folder: {folder_path}")
    if max_files:
        nc_files = nc_files[:max_files]

    print(f"  Found {len(nc_files)} NC files. Starting processing...")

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
                  f"→ Positive:{n_pos:5d}  Negative:{n_neg:5d}")
            if len(samples) > 0:
                all_samples.append(samples)
                all_labels.append(slabels)
        except Exception as e:
            print(f"  [{i+1:3d}/{len(nc_files)}] {fname} Failed to read: {e}")
            continue

    if not all_samples:
        raise RuntimeError("Failed to read all files. Please check the data!")

    X = np.concatenate(all_samples, axis=0)
    y = np.concatenate(all_labels,  axis=0)
    return X, y


# ─────────────────────────────────────────────
# 5. Data augmentation & class balancing
# ─────────────────────────────────────────────

def augment_samples(samples, labels):
    """Reverse the time axis, keeping the height axis unchanged to preserve physical meaning."""
    flipped = samples[:, :, ::-1, :].copy()
    return (np.concatenate([samples, flipped], axis=0),
            np.concatenate([labels,  labels],  axis=0))


def undersample(samples, labels, random_seed=42):
    """Randomly undersample the majority class to balance positive and negative samples."""
    rng = np.random.default_rng(random_seed)
    pos = np.where(labels == 1)[0]
    neg = np.where(labels == 0)[0]
    n   = min(len(pos), len(neg))
    if n == 0:
        raise RuntimeError("The positive or negative sample count is 0. Please check the pseudo-label generation parameters!")
    idx = np.concatenate([rng.choice(pos, n, replace=False),
                          rng.choice(neg, n, replace=False)])
    rng.shuffle(idx)
    return samples[idx], labels[idx]


def channel_normalize(samples, means=None, stds=None):
    """Apply Z-score normalization to each channel."""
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
    print(f"  DataLoader → Train:{nt}  Validation:{nv}  Test:{nte}")
    return (DataLoader(tr,  batch_size=batch_size, shuffle=True,  **kw),
            DataLoader(va,  batch_size=batch_size, shuffle=False, **kw),
            DataLoader(te,  batch_size=batch_size, shuffle=False, **kw))

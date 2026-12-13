"""
visualize.py -- Standalone inference and visualization script
"""
import os
import numpy as np
import torch
import matplotlib
matplotlib.rcParams['font.family'] = 'Microsoft YaHei'
import matplotlib.pyplot as plt
import glob

from dataset import load_and_compute_channels, CHANNEL_KEYS
from model import WTCMobResNet_MRR2

# ── Configuration ──
SAVE_DIR  = 'D:/LTF/MK12/checkpoints'
FIG_DIR   = 'D:/LTF/MK12/figures'
# Automatically find a file with interference lines (scan ICN 2021)
SEARCH_FOLDER = 'D:/LTF/MK12/SEL/2021'

os.makedirs(FIG_DIR, exist_ok=True)


def run_inference(nc_path, model, stats, device, threshold=0.5):
    """Run inference on a single NC file and return a (1440,31) result map."""
    channels = load_and_compute_channels(nc_path)
    Ze = channels['Ze'].copy()
    Ze = np.where(Ze < -50, np.nan, Ze)
    T, H = channels['Ze'].shape
    win_t, win_h = 11, 5

    # Collect all windows
    blocks, positions = [], []
    for t in range(T - win_t + 1):
        for h in range(H - win_h + 1):
            block = np.zeros((8, win_t, win_h), dtype=np.float32)
            for ci, key in enumerate(CHANNEL_KEYS):
                patch = channels[key][t:t+win_t, h:h+win_h]
                patch = np.nan_to_num(patch, nan=0.0)
                # Standardize
                patch = (patch - stats['means'][ci]) / stats['stds'][ci]
                block[ci] = patch
            blocks.append(block)
            positions.append((t + win_t//2, h + win_h//2))

    # Run inference in batches
    blocks_tensor = torch.tensor(np.array(blocks), dtype=torch.float32)
    loader = torch.utils.data.DataLoader(blocks_tensor, batch_size=1024)
    probs = []
    with torch.no_grad():
        for X in loader:
            probs.extend(model(X.to(device)).squeeze(1).cpu().numpy())
    probs = np.array(probs)

    # Reconstruct the probability map
    prob_map  = np.zeros((T, H), dtype=np.float32)
    count_map = np.zeros((T, H), dtype=np.int32)
    for (ct, ch), p in zip(positions, probs):
        prob_map[ct, ch]  += p
        count_map[ct, ch] += 1
    count_map = np.where(count_map == 0, 1, count_map)
    prob_map /= count_map
    result = (prob_map >= threshold).astype(np.uint8)

    # Apply the height prior: interference lines occur only at higher gates
    result[:, :21] = 0
    prob_map[:, :21] = 0

    return result, prob_map, Ze   # ← Updated return values


def find_file_with_interference(folder, model, stats, device, n_check=10):
    """Scan a folder for an NC file containing interference lines."""
    files = sorted(glob.glob(os.path.join(folder, '*.nc')))[:n_check]
    for fp in files:
        result, prob, Ze = run_inference(fp, model, stats, device)
        n_det = result.sum()
        print(f"  {os.path.basename(fp)}: Detected {n_det} grid points with interference lines")
        if n_det > 200:
            return fp, result, prob, Ze
    # If no match is found, return the result for the last file
    result, prob, Ze = run_inference(files[-1], model, stats, device)
    return files[-1], result, prob, Ze


def plot_result(nc_path, result, prob_map, Ze, save_dir):
    """Plot time-height maps with detection results overlaid."""
    fname = os.path.basename(nc_path)

    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)

    # ── Figure 1: original Ze ──
    im0 = axes[1].imshow(Ze.T, aspect='auto', origin='lower',
                          cmap='hot', vmin=-10, vmax=40)
    plt.colorbar(im0, ax=axes[0], label='Ze (dBZ)')
    axes[0].set_ylabel('Height Gate')
    axes[0].set_title(f'(a) Original Ze — {fname}')
    axes[0].set_ylim(0, 31)

    # ── Figure 2: probability map ──
    im1 = axes[1].imshow(prob_map.T, aspect='auto', origin='lower',
                          cmap='RdYlGn_r', vmin=0, vmax=1)
    plt.colorbar(im1, ax=axes[1], label='Interference Probability')
    axes[1].set_ylabel('Height Gate')
    axes[1].set_title('(b) WTC-MobResNet Interference Probability')
    axes[1].set_ylim(0, 31)

    # ── Figure 3: Ze with detection results overlaid ──
    axes[2].imshow(Ze.T, aspect='auto', origin='lower',
                   cmap='jet', vmin=-10, vmax=40)
    # Mark interference line locations in bright magenta
    interference_overlay = np.zeros((*result.T.shape, 4))  # RGBA
    interference_overlay[result.T == 1] = [1, 0, 1, 1]     # Fully opaque magenta
    axes[2].imshow(interference_overlay, aspect='auto', origin='lower')
    axes[2].set_ylabel('Height Gate')
    axes[2].set_xlabel('Time (min)')
    axes[2].set_title('(c) Detection Result (magenta = interference line)')
    axes[2].set_ylim(0, 31)

    n_det = result[:, 21:].sum()  # Count only the higher gates
    axes[2].text(0.01, 0.95,
                 f'Detected: {n_det} gates (gate>=21)',
                 transform=axes[2].transAxes,
                 color='white', fontsize=10,
                 bbox=dict(facecolor='black', alpha=0.5))

    plt.tight_layout()
    save_path = os.path.join(save_dir, f'detection_{fname.replace(".nc","")}.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Figure saved: {save_path}")


if __name__ == '__main__':
    device = torch.device('cpu')

    # Load the model
    model = WTCMobResNet_MRR2(in_channels=8, win_t=11, win_h=5,
                               mobile_blocks=8, resnet_blocks=4, fc_dim=128)
    ckpt = torch.load(os.path.join(SAVE_DIR, 'best_model.pt'),
                      map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    # Load normalization parameters
    stats = np.load(os.path.join(SAVE_DIR, 'channel_stats.npy'),
                    allow_pickle=True).item()

    # Specify the file directly
    nc_path = 'D:/LTF/MK12/ICN/2022/0627.nc'
    result, prob, Ze = run_inference(nc_path, model, stats, device)

    print(f"Detected interference lines: {result.sum()} grid points")
    plot_result(nc_path, result, prob, Ze, FIG_DIR)
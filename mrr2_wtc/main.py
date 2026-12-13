"""
main.py -- Main script for WTC-MobResNet (MRR-2 version)

Usage: edit CONFIG below, then run python main.py
"""

import os, glob
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import (build_dataset_from_folder, augment_samples,
                     undersample, channel_normalize,
                     get_dataloaders, MRR2Dataset,
                     load_and_compute_channels, generate_pseudo_labels,
                     sliding_window_samples)
from model  import WTCMobResNet_MRR2, model_summary
from train  import train, test, plot_training_curves


# ══════════════════════════════════════════════
#  Configuration (edit this section)
# ══════════════════════════════════════════════
CONFIG = {
    # ── Training data folders (multiple sites supported)──
    'train_folders': [
       'D:/LTF/MK12/ICN/2021',
        'D:/LTF/MK12/ICN/2022',
        'D:/LTF/MK12/ICN/2023',
        'D:/LTF/MK12/SWN/2021',
        'D:/LTF/MK12/SWN/2022',
        'D:/LTF/MK12/SWN/2023',
        'D:/LTF/MK12/SEL/2021',
        'D:/LTF/MK12/SEL/2022',
        'D:/LTF/MK12/SEL/2023',
    ],

    # ── Independent test folders (cross-site generalization; use an empty list if unavailable)──
    'test_folders': [
      'D:/LTF/MK12/SWN/2021',
        'D:/LTF/MK12/SWN/2022',
        'D:/LTF/MK12/SWN/2023',
    ],

    # ── Debug mode: use only the first N files per folder; set to None to process all files ──
    'debug_max_files': None,

    # ── Pseudo-label parameters ──
    'min_gate':   21,    # Lowest range gate for interference lines (0-based; 21 is approximately 3.15 km)
    'agg_thresh': 0.5,   # Fuzzy-logic aggregate score threshold

    # ── Sliding-window parameters ──
    'win_t':      11,
    'win_h':       5,
    'nan_thresh':  0.4,

    # ── Model parameters ──
    'in_channels':    8,
    'mobile_blocks':  8,
    'resnet_blocks':  4,
    'fc_dim':       128,

    # ── Training parameters ──
    'batch_size':   256,
    'n_epochs':     230,
    'lr':          1e-3,
    'weight_decay': 0.01,
    'early_stop':    30,

    # ── Output directories ──
    'save_dir': 'D:/LTF/MK12/checkpoints',
    'fig_dir':  'D:/LTF/MK12/figures',
}
# ══════════════════════════════════════════════


def main():
    cfg = CONFIG
    os.makedirs(cfg['save_dir'], exist_ok=True)
    os.makedirs(cfg['fig_dir'],  exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")

    # ── Step 1: Build the training dataset ──
    print("\n[1/5] Building the training dataset...")
    all_X, all_y = [], []
    for folder in cfg['train_folders']:
        print(f"\n  → Processing folder: {folder}")
        X, y = build_dataset_from_folder(
            folder,
            win_t=cfg['win_t'], win_h=cfg['win_h'],
            nan_thresh=cfg['nan_thresh'],
            min_gate=cfg['min_gate'],
            max_files=cfg['debug_max_files'],
        )
        all_X.append(X); all_y.append(y)

    samples = np.concatenate(all_X, axis=0)
    labels  = np.concatenate(all_y, axis=0)
    print(f"\n  After merging -> Positive:{(labels==1).sum()}  Negative:{(labels==0).sum()}")

    # Data augmentation + class balancing
    samples, labels = augment_samples(samples, labels)
    samples, labels = undersample(samples, labels)
    print(f"  After augmentation and balancing -> Positive:{(labels==1).sum()}  Negative:{(labels==0).sum()}")

    # Channel normalization
    samples, ch_means, ch_stds = channel_normalize(samples)
    np.save(os.path.join(cfg['save_dir'], 'channel_stats.npy'),
            {'means': ch_means, 'stds': ch_stds})

    train_loader, val_loader, test_loader = get_dataloaders(
        samples, labels, batch_size=cfg['batch_size']
    )

    # ── Step 2: Independent test set (optional) ──
    independent_loader = None
    if cfg['test_folders']:
        print("\n[2/5] Building the independent test dataset...")
        tX, ty = [], []
        for folder in cfg['test_folders']:
            X, y = build_dataset_from_folder(
                folder, win_t=cfg['win_t'], win_h=cfg['win_h'],
                nan_thresh=cfg['nan_thresh'], min_gate=cfg['min_gate'],
                max_files=cfg['debug_max_files'],
            )
            tX.append(X); ty.append(y)
        ts = np.concatenate(tX, axis=0)
        tl = np.concatenate(ty, axis=0)
        ts, _, _ = channel_normalize(ts, ch_means, ch_stds)
        independent_loader = DataLoader(
            MRR2Dataset(ts, tl),
            batch_size=cfg['batch_size'], shuffle=False, num_workers=0
        )
    else:
        print("\n[2/5] No independent test folders; skipping")

    # ── Step 3: Initialize the model ──
    print("\n[3/5] Initializing the model...")
    model = WTCMobResNet_MRR2(
        in_channels=cfg['in_channels'],
        win_t=cfg['win_t'], win_h=cfg['win_h'],
        mobile_blocks=cfg['mobile_blocks'],
        resnet_blocks=cfg['resnet_blocks'],
        fc_dim=cfg['fc_dim'],
    )
    model_summary(model, cfg['in_channels'], cfg['win_t'], cfg['win_h'])

    # -- Step 4: Training --
    print("\n[4/5] Starting training...")
    history = train(
        model, train_loader, val_loader,
        n_epochs=cfg['n_epochs'], lr=cfg['lr'],
        weight_decay=cfg['weight_decay'],
        save_dir=cfg['save_dir'], device=device,
        early_stop_patience=cfg['early_stop'],
    )
    plot_training_curves(
        history,
        save_path=os.path.join(cfg['fig_dir'], 'training_curves.png')
    )

    # -- Step 5: Evaluation --
    print("\n[5/5] Evaluating on the test set...")
    print("\n── Internal test set ──")
    test(model, test_loader, save_dir=cfg['save_dir'], device=device)
    if independent_loader:
        print("\n── Independent test set (cross-site generalization) ──")
        test(model, independent_loader, save_dir=cfg['save_dir'], device=device)


# ─────────────────────────────────────────────
# Inference interface: generate a detection map for a single NC file
# ─────────────────────────────────────────────

def inference(nc_path, model_path=None, cfg=CONFIG, device=None):
    """
    Run interference-line inference on a single MRR-2 NC file.

    Usage:
        result, prob = inference('D:/LTF/MK12/ICN/2023/0701.nc')

    Returns:
        result (ndarray): shape=(1440, 31), 1=interference line
        prob   (ndarray): shape=(1440, 31), probability values
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if model_path is None:
        model_path = os.path.join(cfg['save_dir'], 'best_model.pt')

    # Load the model
    model = WTCMobResNet_MRR2(
        in_channels=cfg['in_channels'],
        win_t=cfg['win_t'], win_h=cfg['win_h'],
        mobile_blocks=cfg['mobile_blocks'],
        resnet_blocks=cfg['resnet_blocks'],
        fc_dim=cfg['fc_dim'],
    )
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state'])
    model.eval().to(device)

    # Load normalization statistics
    stats = np.load(os.path.join(cfg['save_dir'], 'channel_stats.npy'),
                    allow_pickle=True).item()

    # Read the data and compute the 8 channels
    channels = load_and_compute_channels(nc_path)
    T, H = channels['Ze'].shape
    win_t, win_h = cfg['win_t'], cfg['win_h']

    # Build samples for the full map (all positions, with zero-valued placeholder labels)
    labels_dummy = np.zeros((T, H), dtype=np.int8)
    samples, _ = sliding_window_samples(
        channels, labels_dummy,
        win_t=win_t, win_h=win_h, nan_thresh=1.0  # nan_thresh=1.0 keeps all patches
    )
    # Normalize
    for c in range(8):
        samples[:, c] = (samples[:, c] - stats['means'][c]) / stats['stds'][c]

    # Batch inference
    prob_flat = []
    loader = DataLoader(
        torch.tensor(samples, dtype=torch.float32),
        batch_size=512, shuffle=False
    )
    with torch.no_grad():
        for X in loader:
            prob_flat.extend(model(X.to(device)).squeeze(1).cpu().numpy())
    prob_flat = np.array(prob_flat, dtype=np.float32)

    # Reconstruct the 2D probability map
    prob_map   = np.full((T, H), np.nan, dtype=np.float32)
    count_map  = np.zeros((T, H), dtype=np.int32)
    idx = 0
    for t in range(T - win_t + 1):
        for h in range(H - win_h + 1):
            ct = t + win_t // 2
            ch = h + win_h // 2
            prob_map[ct, ch]  = prob_flat[idx] if np.isnan(prob_map[ct, ch]) \
                                 else prob_map[ct, ch] + prob_flat[idx]
            count_map[ct, ch] += 1
            idx += 1

    count_map = np.where(count_map == 0, 1, count_map)
    prob_map  = prob_map / count_map
    result    = (prob_map >= 0.5).astype(np.uint8)
    print(f"Inference complete [{os.path.basename(nc_path)}]: detected interference lines at "
          f"{result.sum()} grid points ({result.sum()/result.size*100:.2f}%)")
    return result, prob_map


if __name__ == '__main__':
    main()
if __name__ == '__main__':
    # main()  # Comment out after training

    # Run inference on a single file
    result, prob = inference('D:/LTF/MK12/ICN/2023/0701.nc')
    
    # Visualization
    import matplotlib.pyplot as plt
    plt.figure(figsize=(12, 4))
    plt.imshow(result.T, aspect='auto', origin='lower', cmap='Reds')
    plt.colorbar(label='Interference line (1=yes)')
    plt.xlabel('Time (minutes)'); plt.ylabel('Range gate')
    plt.title('WTC-MobResNet interference-line detection results')
    plt.savefig('D:/LTF/MK12/figures/detection_result.png', dpi=150)
    plt.show()

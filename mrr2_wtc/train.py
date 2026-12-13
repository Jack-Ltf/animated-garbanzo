"""
train.py
WTC-MobResNet (MRR-2 version) training and evaluation module

Includes:
  - Training loop (BCE loss + L2 regularization)
  - Evaluation functions (ACC, PRE, POD, F1, CSI, FAR)
  - Checkpoint saving and loading
  - Evaluation interface for comparison with the fuzzy-logic baseline from Paper 2 (Kim & Lee 2024)
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'  # Avoid issues with Chinese fonts


# ──────────────────────────────────────────────
# 1. Evaluation metrics
# ──────────────────────────────────────────────

def compute_metrics(y_true, y_pred, threshold=0.5):
    """
    Compute evaluation metrics commonly used in radar meteorology.

    Args:
        y_true (array-like): Ground-truth labels (0/1)
        y_pred (array-like): Predicted probabilities [0,1]
        threshold (float):   Classification threshold; default: 0.5

    Returns:
        dict: ACC, PRE, POD, F1, CSI, FAR
    """
    y_pred_bin = (np.array(y_pred) >= threshold).astype(int)
    y_true     = np.array(y_true).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_bin, labels=[0, 1]).ravel()

    acc = (tp + tn) / (tp + tn + fp + fn + 1e-9)
    pre = tp / (tp + fp + 1e-9)
    pod = tp / (tp + fn + 1e-9)   # Recall / Hit Rate
    f1  = 2 * pre * pod / (pre + pod + 1e-9)
    csi = tp / (tp + fn + fp + 1e-9)
    far = fp / (tp + fp + 1e-9)

    return {
        'ACC': acc, 'PRE': pre, 'POD': pod,
        'F1':  f1,  'CSI': csi, 'FAR': far,
        'TP': tp,   'FP':  fp,  'FN':  fn,  'TN': tn
    }


# ──────────────────────────────────────────────
# 2. Single-epoch training
# ──────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, device):
    """
    Run one training epoch.

    Returns:
        avg_loss (float), avg_acc (float)
    """
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for X, y in loader:
        X, y = X.to(device), y.to(device).unsqueeze(1)

        optimizer.zero_grad()
        pred = model(X)                    # (B, 1)
        loss = criterion(pred, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y)
        correct    += ((pred >= 0.5).float() == y).sum().item()
        total      += len(y)

    return total_loss / total, correct / total


# ──────────────────────────────────────────────
# 3. Validation/test evaluation
# ──────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """
    Evaluate the model on the validation or test set.

    Returns:
        avg_loss (float), metrics (dict)
    """
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for X, y in loader:
        X, y = X.to(device), y.to(device).unsqueeze(1)
        pred = model(X)
        loss = criterion(pred, y)
        total_loss += loss.item() * len(y)
        all_preds.extend(pred.squeeze(1).cpu().numpy().tolist())
        all_labels.extend(y.squeeze(1).cpu().numpy().tolist())

    avg_loss = total_loss / len(all_labels)
    metrics  = compute_metrics(all_labels, all_preds)
    return avg_loss, metrics


# ──────────────────────────────────────────────
# 4. Main training loop
# ──────────────────────────────────────────────

def train(model, train_loader, val_loader,
          n_epochs=230, lr=1e-3, weight_decay=0.01,
          save_dir='./checkpoints', device=None,
          early_stop_patience=30):
    """
    Run the full training pipeline using the configuration from the original paper.

    Args:
        model           : WTCMobResNet_MRR2 instance
        train_loader    : Training-set DataLoader
        val_loader      : Validation-set DataLoader
        n_epochs        : Maximum training epochs; default: 230 (original paper)
        lr              : Learning rate; default: 1e-3
        weight_decay    : L2 regularization coefficient; default: 0.01 (original paper: λ=0.01)
        save_dir        : Directory for saving checkpoints
        device          : torch.device
        early_stop_patience: Number of epochs without improvement before early stopping

    Returns:
        history (dict): Training-curve data
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    os.makedirs(save_dir, exist_ok=True)

    # BCE loss + L2 regularization (implemented via optimizer weight_decay, equivalent to Lreg in the original paper)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    # Learning-rate decay: reduce lr when validation loss stops improving
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, 
    )

    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc':  [], 'val_acc':  [],
        'val_pod':    [], 'val_far':  [], 'val_csi': []
    }

    best_val_loss = float('inf')
    no_improve    = 0
    best_epoch    = 0

    print(f"\n{'='*60}")
    print(f"  Starting training | Device: {device} | Max epochs: {n_epochs}")
    print(f"  Optimizer: Adam | lr={lr} | weight_decay={weight_decay}")
    print(f"{'='*60}")

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()

        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        # Validate
        val_loss, val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        # Record history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_metrics['ACC'])
        history['val_pod'].append(val_metrics['POD'])
        history['val_far'].append(val_metrics['FAR'])
        history['val_csi'].append(val_metrics['CSI'])

# Save the best model
        is_spike = val_loss > 5.0 * (best_val_loss + 1e-9)

        if is_spike:
            pass
        elif val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch    = epoch
            no_improve    = 0
            torch.save({
                'epoch':       epoch,
                'model_state': model.state_dict(),
                'optim_state': optimizer.state_dict(),
                'val_loss':    val_loss,
                'val_metrics': val_metrics,
            }, os.path.join(save_dir, 'best_model.pt'))
        else:
            no_improve += 1

        elapsed = time.time() - t0
        if epoch % 10 == 0 or epoch == 1:
            print(
                f"  Epoch {epoch:3d}/{n_epochs} [{elapsed:.1f}s] | "
                f"Loss: {train_loss:.4f}/{val_loss:.4f} | "
                f"Acc: {train_acc:.4f}/{val_metrics['ACC']:.4f} | "
                f"POD: {val_metrics['POD']:.4f} | "
                f"FAR: {val_metrics['FAR']:.4f} | "
                f"CSI: {val_metrics['CSI']:.4f}"
            )

        # Early stopping
        if no_improve >= early_stop_patience:
            print(f"\n  Early stopping triggered! Validation loss has not improved for {early_stop_patience} consecutive epochs.")
            break

    print(f"\n  Training complete! Best model at Epoch {best_epoch}, validation loss={best_val_loss:.4f}")
    return history


# ──────────────────────────────────────────────
# 5. Final test-set evaluation
# ──────────────────────────────────────────────

def test(model, test_loader, save_dir='./checkpoints', device=None):
    """
    Load the best model and run the final evaluation on the test set.
    Also compare the metrics with those from Paper 2 (Kim & Lee 2024).

    Returns:
        metrics (dict)
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load the best model
    ckpt = torch.load(os.path.join(save_dir, 'best_model.pt'),
                      map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state'])
    model = model.to(device)

    criterion = nn.BCELoss()
    test_loss, metrics = evaluate(model, test_loader, criterion, device)

    # Baseline metrics from Paper 2 (Kim & Lee 2024)
    baseline = {'POD': 0.9906, 'FAR': 0.1696, 'CSI': 0.8240}

    print(f"\n{'='*60}")
    print("  Final test-set results")
    print(f"{'='*60}")
    print(f"  {'Metric':<8} {'Our model':>12} {'Kim&Lee 2024':>14} {'Improvement':>10}")
    print(f"  {'-'*50}")
    for k in ['POD', 'FAR', 'CSI']:
        our   = metrics[k]
        base  = baseline[k]
        delta = our - base
        sign  = '+' if delta >= 0 else ''
        # Lower FAR is better; reverse the improvement sign
        if k == 'FAR':
            sign = '+' if delta <= 0 else ''
        print(f"  {k:<8} {our:>12.4f} {base:>14.4f} {sign}{delta:>9.4f}")
    print(f"  {'-'*50}")
    print(f"  ACC      {metrics['ACC']:>12.4f}")
    print(f"  PRE      {metrics['PRE']:>12.4f}")
    print(f"  F1       {metrics['F1']:>12.4f}")
    print(f"{'='*60}")
    print(f"  Confusion matrix: TP={metrics['TP']} FP={metrics['FP']} "
          f"FN={metrics['FN']} TN={metrics['TN']}")
    print(f"{'='*60}")

    return metrics


# ──────────────────────────────────────────────
# 6. Training-curve visualization
# ──────────────────────────────────────────────

def plot_training_curves(history, save_path='./training_curves.png'):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    epochs = range(1, len(history['train_loss']) + 1)

    # ── Loss (limit the y-axis to reduce visual distraction from spikes)──
    ax = axes[0, 0]
    ax.plot(epochs, history['train_loss'], label='Train Loss', color='#2196F3')
    ax.plot(epochs, history['val_loss'],   label='Val Loss',   color='#F44336')
    ax.set_title('Loss')
    ax.set_xlabel('Epoch'); ax.set_ylabel('BCE Loss')
    ax.set_ylim(0, 0.06)        # ← Limit the y-axis
    ax.legend(); ax.grid(alpha=0.3)

    # ── Accuracy ──
    ax = axes[0, 1]
    ax.plot(epochs, history['train_acc'], label='Train ACC', color='#2196F3')
    ax.plot(epochs, history['val_acc'],   label='Val ACC',   color='#F44336')
    ax.axhline(y=0.9906, color='gray', linestyle='--',
               linewidth=1, label='Kim&Lee POD=0.9906')
    ax.set_title('Accuracy')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Accuracy')
    ax.set_ylim(0.982, 1.000)   # ← Limit the y-axis
    ax.legend(); ax.grid(alpha=0.3)

    # ── POD & FAR ──
    ax = axes[1, 0]
    ax.plot(epochs, history['val_pod'], label='Val POD', color='#4CAF50')
    ax.plot(epochs, history['val_far'], label='Val FAR', color='#FF9800')
    ax.axhline(y=0.9906, color='#4CAF50', linestyle='--',
               linewidth=1, alpha=0.5, label='KL24 POD')
    ax.axhline(y=0.1696, color='#FF9800', linestyle='--',
               linewidth=1, alpha=0.5, label='KL24 FAR')
    ax.set_title('POD & FAR')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Score')
    ax.legend(); ax.grid(alpha=0.3)

    # ── CSI ──
    ax = axes[1, 1]
    ax.plot(epochs, history['val_csi'], label='Val CSI', color='#9C27B0')
    ax.axhline(y=0.8240, color='#9C27B0', linestyle='--',
               linewidth=1, alpha=0.5, label='KL24 CSI=0.824')
    ax.set_title('CSI (Critical Success Index)')
    ax.set_xlabel('Epoch'); ax.set_ylabel('CSI')
    ax.set_ylim(0.82, 1.005)    # ← Limit the y-axis
    ax.legend(); ax.grid(alpha=0.3)

    plt.suptitle('WTC-MobResNet (MRR-2 Version) Training Curves',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Training curves saved: {save_path}")

"""
train.py
WTC-MobResNet (MRR-2版) 训练与评估模块

包含：
  - 训练循环（BCE Loss + L2正则）
  - 评估函数（ACC, PRE, POD, F1, CSI, FAR）
  - 检查点保存与加载
  - 对比论文2（Kim & Lee 2024）模糊逻辑基线的评估接口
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
matplotlib.rcParams['font.family'] = 'DejaVu Sans'  # 避免中文字体问题


# ──────────────────────────────────────────────
# 1. 评估指标
# ──────────────────────────────────────────────

def compute_metrics(y_true, y_pred, threshold=0.5):
    """
    计算雷达气象常用评估指标。

    参数:
        y_true (array-like): 真实标签 (0/1)
        y_pred (array-like): 模型输出概率 [0,1]
        threshold (float):   分类阈值，默认0.5

    返回:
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
# 2. 单个 epoch 训练
# ──────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, device):
    """
    执行一个训练 epoch。

    返回:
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
# 3. 验证/测试评估
# ──────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """
    在验证集或测试集上评估模型。

    返回:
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
# 4. 主训练循环
# ──────────────────────────────────────────────

def train(model, train_loader, val_loader,
          n_epochs=230, lr=1e-3, weight_decay=0.01,
          save_dir='./checkpoints', device=None,
          early_stop_patience=30):
    """
    完整训练流程（参照原论文配置）。

    参数:
        model           : WTCMobResNet_MRR2 实例
        train_loader    : 训练集 DataLoader
        val_loader      : 验证集 DataLoader
        n_epochs        : 最大训练轮数，默认230（原论文）
        lr              : 学习率，默认1e-3
        weight_decay    : L2 正则系数，默认0.01（原论文 λ=0.01）
        save_dir        : 检查点保存目录
        device          : torch.device
        early_stop_patience: 早停耐心轮数

    返回:
        history (dict): 训练曲线数据
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    os.makedirs(save_dir, exist_ok=True)

    # BCE Loss + L2正则（通过 optimizer weight_decay 实现，等价于原论文 Lreg）
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    # 学习率衰减：验证loss不改善时降低lr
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
    print(f"  开始训练 | 设备: {device} | 最大轮数: {n_epochs}")
    print(f"  优化器: Adam | lr={lr} | weight_decay={weight_decay}")
    print(f"{'='*60}")

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()

        # 训练
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        # 验证
        val_loss, val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        # 记录历史
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_metrics['ACC'])
        history['val_pod'].append(val_metrics['POD'])
        history['val_far'].append(val_metrics['FAR'])
        history['val_csi'].append(val_metrics['CSI'])

# 保存最优模型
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

        # 早停
        if no_improve >= early_stop_patience:
            print(f"\n  早停触发！验证Loss连续{early_stop_patience}轮无改善。")
            break

    print(f"\n  训练完成！最优模型在 Epoch {best_epoch}，验证Loss={best_val_loss:.4f}")
    return history


# ──────────────────────────────────────────────
# 5. 测试集最终评估
# ──────────────────────────────────────────────

def test(model, test_loader, save_dir='./checkpoints', device=None):
    """
    加载最优模型，在测试集上进行最终评估。
    同时与论文2（Kim & Lee 2024）的指标进行对比。

    返回:
        metrics (dict)
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载最优模型
    ckpt = torch.load(os.path.join(save_dir, 'best_model.pt'),
                      map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state'])
    model = model.to(device)

    criterion = nn.BCELoss()
    test_loss, metrics = evaluate(model, test_loader, criterion, device)

    # 论文2（Kim & Lee 2024）基线指标
    baseline = {'POD': 0.9906, 'FAR': 0.1696, 'CSI': 0.8240}

    print(f"\n{'='*60}")
    print("  测试集最终结果")
    print(f"{'='*60}")
    print(f"  {'指标':<8} {'本文模型':>12} {'Kim&Lee 2024':>14} {'改善量':>10}")
    print(f"  {'-'*50}")
    for k in ['POD', 'FAR', 'CSI']:
        our   = metrics[k]
        base  = baseline[k]
        delta = our - base
        sign  = '+' if delta >= 0 else ''
        # FAR越低越好，改善量取反
        if k == 'FAR':
            sign = '+' if delta <= 0 else ''
        print(f"  {k:<8} {our:>12.4f} {base:>14.4f} {sign}{delta:>9.4f}")
    print(f"  {'-'*50}")
    print(f"  ACC      {metrics['ACC']:>12.4f}")
    print(f"  PRE      {metrics['PRE']:>12.4f}")
    print(f"  F1       {metrics['F1']:>12.4f}")
    print(f"{'='*60}")
    print(f"  混淆矩阵：TP={metrics['TP']} FP={metrics['FP']} "
          f"FN={metrics['FN']} TN={metrics['TN']}")
    print(f"{'='*60}")

    return metrics


# ──────────────────────────────────────────────
# 6. 训练曲线可视化
# ──────────────────────────────────────────────

def plot_training_curves(history, save_path='./training_curves.png'):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    epochs = range(1, len(history['train_loss']) + 1)

    # ── Loss（限制纵轴，忽略尖峰视觉干扰）──
    ax = axes[0, 0]
    ax.plot(epochs, history['train_loss'], label='Train Loss', color='#2196F3')
    ax.plot(epochs, history['val_loss'],   label='Val Loss',   color='#F44336')
    ax.set_title('Loss')
    ax.set_xlabel('Epoch'); ax.set_ylabel('BCE Loss')
    ax.set_ylim(0, 0.06)        # ← 限制纵轴
    ax.legend(); ax.grid(alpha=0.3)

    # ── Accuracy ──
    ax = axes[0, 1]
    ax.plot(epochs, history['train_acc'], label='Train ACC', color='#2196F3')
    ax.plot(epochs, history['val_acc'],   label='Val ACC',   color='#F44336')
    ax.axhline(y=0.9906, color='gray', linestyle='--',
               linewidth=1, label='Kim&Lee POD=0.9906')
    ax.set_title('Accuracy')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Accuracy')
    ax.set_ylim(0.982, 1.000)   # ← 限制纵轴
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
    ax.set_ylim(0.82, 1.005)    # ← 限制纵轴
    ax.legend(); ax.grid(alpha=0.3)

    plt.suptitle('WTC-MobResNet (MRR-2 Version) Training Curves',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  训练曲线已保存: {save_path}")

"""
visualize.py —— 独立推理与可视化脚本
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

# ── 配置 ──
SAVE_DIR  = 'D:/LTF/MK12/checkpoints'
FIG_DIR   = 'D:/LTF/MK12/figures'
# 自动找一个有干扰线的文件（扫描ICN 2021）
SEARCH_FOLDER = 'D:/LTF/MK12/SEL/2021'

os.makedirs(FIG_DIR, exist_ok=True)


def run_inference(nc_path, model, stats, device, threshold=0.5):
    """对单个NC文件推理，返回(1440,31)的结果图"""
    channels = load_and_compute_channels(nc_path)
    Ze = channels['Ze'].copy()
    Ze = np.where(Ze < -50, np.nan, Ze)
    T, H = channels['Ze'].shape
    win_t, win_h = 11, 5

    # 收集所有窗口
    blocks, positions = [], []
    for t in range(T - win_t + 1):
        for h in range(H - win_h + 1):
            block = np.zeros((8, win_t, win_h), dtype=np.float32)
            for ci, key in enumerate(CHANNEL_KEYS):
                patch = channels[key][t:t+win_t, h:h+win_h]
                patch = np.nan_to_num(patch, nan=0.0)
                # 标准化
                patch = (patch - stats['means'][ci]) / stats['stds'][ci]
                block[ci] = patch
            blocks.append(block)
            positions.append((t + win_t//2, h + win_h//2))

    # 批量推理
    blocks_tensor = torch.tensor(np.array(blocks), dtype=torch.float32)
    loader = torch.utils.data.DataLoader(blocks_tensor, batch_size=1024)
    probs = []
    with torch.no_grad():
        for X in loader:
            probs.extend(model(X.to(device)).squeeze(1).cpu().numpy())
    probs = np.array(probs)

    # 重建概率图
    prob_map  = np.zeros((T, H), dtype=np.float32)
    count_map = np.zeros((T, H), dtype=np.int32)
    for (ct, ch), p in zip(positions, probs):
        prob_map[ct, ch]  += p
        count_map[ct, ch] += 1
    count_map = np.where(count_map == 0, 1, count_map)
    prob_map /= count_map
    result = (prob_map >= threshold).astype(np.uint8)

    # 高度先验过滤：干扰线只出现在高层
    result[:, :21] = 0
    prob_map[:, :21] = 0

    return result, prob_map, Ze   # ← 新的return


def find_file_with_interference(folder, model, stats, device, n_check=10):
    """扫描文件夹，找到有干扰线的NC文件"""
    files = sorted(glob.glob(os.path.join(folder, '*.nc')))[:n_check]
    for fp in files:
        result, prob, Ze = run_inference(fp, model, stats, device)
        n_det = result.sum()
        print(f"  {os.path.basename(fp)}: 检测到 {n_det} 个干扰线格点")
        if n_det > 200:
            return fp, result, prob, Ze
    # 没找到则返回最后一个文件的结果
    result, prob, Ze = run_inference(files[-1], model, stats, device)
    return files[-1], result, prob, Ze


def plot_result(nc_path, result, prob_map, Ze, save_dir):
    """绘制时间-高度图 + 检测结果叠加"""
    fname = os.path.basename(nc_path)

    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)

    # ── 图1：原始Ze ──
    im0 = axes[1].imshow(Ze.T, aspect='auto', origin='lower',
                          cmap='hot', vmin=-10, vmax=40)
    plt.colorbar(im0, ax=axes[0], label='Ze (dBZ)')
    axes[0].set_ylabel('Height Gate')
    axes[0].set_title(f'(a) Original Ze — {fname}')
    axes[0].set_ylim(0, 31)

    # ── 图2：概率图 ──
    im1 = axes[1].imshow(prob_map.T, aspect='auto', origin='lower',
                          cmap='RdYlGn_r', vmin=0, vmax=1)
    plt.colorbar(im1, ax=axes[1], label='Interference Probability')
    axes[1].set_ylabel('Height Gate')
    axes[1].set_title('(b) WTC-MobResNet Interference Probability')
    axes[1].set_ylim(0, 31)

    # ── 图3：Ze + 检测结果叠加 ──
    axes[2].imshow(Ze.T, aspect='auto', origin='lower',
                   cmap='jet', vmin=-10, vmax=40)
    # 干扰线位置用醒目的品红色标记
    interference_overlay = np.zeros((*result.T.shape, 4))  # RGBA
    interference_overlay[result.T == 1] = [1, 0, 1, 1]     # 品红色，完全不透明
    axes[2].imshow(interference_overlay, aspect='auto', origin='lower')
    axes[2].set_ylabel('Height Gate')
    axes[2].set_xlabel('Time (min)')
    axes[2].set_title('(c) Detection Result (magenta = interference line)')
    axes[2].set_ylim(0, 31)

    n_det = result[:, 21:].sum()  # 只统计高层
    axes[2].text(0.01, 0.95,
                 f'Detected: {n_det} gates (gate>=21)',
                 transform=axes[2].transAxes,
                 color='white', fontsize=10,
                 bbox=dict(facecolor='black', alpha=0.5))

    plt.tight_layout()
    save_path = os.path.join(save_dir, f'detection_{fname.replace(".nc","")}.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"图像已保存: {save_path}")


if __name__ == '__main__':
    device = torch.device('cpu')

    # 加载模型
    model = WTCMobResNet_MRR2(in_channels=8, win_t=11, win_h=5,
                               mobile_blocks=8, resnet_blocks=4, fc_dim=128)
    ckpt = torch.load(os.path.join(SAVE_DIR, 'best_model.pt'),
                      map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    # 加载归一化参数
    stats = np.load(os.path.join(SAVE_DIR, 'channel_stats.npy'),
                    allow_pickle=True).item()

    # 直接指定文件
    nc_path = 'D:/LTF/MK12/ICN/2022/0627.nc'
    result, prob, Ze = run_inference(nc_path, model, stats, device)

    print(f"检测到干扰线: {result.sum()} 个格点")
    plot_result(nc_path, result, prob, Ze, FIG_DIR)
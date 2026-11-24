"""
main.py —— WTC-MobResNet (MRR-2版) 主运行脚本

使用方式：直接修改下方 CONFIG，然后运行 python main.py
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
#  配置区（只需修改这里）
# ══════════════════════════════════════════════
CONFIG = {
    # ── 训练数据文件夹（可填多个站点）──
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

    # ── 独立测试文件夹（跨站点泛化验证，没有可留空列表）──
    'test_folders': [
      'D:/LTF/MK12/SWN/2021',
        'D:/LTF/MK12/SWN/2022',
        'D:/LTF/MK12/SWN/2023',
    ],

    # ── 调试模式：每个文件夹只取前 N 个文件；设为 None 处理全部 ──
    'debug_max_files': None,

    # ── 伪标签参数 ──
    'min_gate':   21,    # 干扰线出现的最低高度库（0-based，21≈3.15km）
    'agg_thresh': 0.5,   # 模糊逻辑综合分数阈值

    # ── 滑窗参数 ──
    'win_t':      11,
    'win_h':       5,
    'nan_thresh':  0.4,

    # ── 模型参数 ──
    'in_channels':    8,
    'mobile_blocks':  8,
    'resnet_blocks':  4,
    'fc_dim':       128,

    # ── 训练参数 ──
    'batch_size':   256,
    'n_epochs':     230,
    'lr':          1e-3,
    'weight_decay': 0.01,
    'early_stop':    30,

    # ── 输出目录 ──
    'save_dir': 'D:/LTF/MK12/checkpoints',
    'fig_dir':  'D:/LTF/MK12/figures',
}
# ══════════════════════════════════════════════


def main():
    cfg = CONFIG
    os.makedirs(cfg['save_dir'], exist_ok=True)
    os.makedirs(cfg['fig_dir'],  exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")

    # ── Step 1：构建训练数据集 ──
    print("\n[1/5] 构建训练数据集...")
    all_X, all_y = [], []
    for folder in cfg['train_folders']:
        print(f"\n  → 处理文件夹: {folder}")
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
    print(f"\n  合并后 → 正:{(labels==1).sum()}  负:{(labels==0).sum()}")

    # 数据增强 + 样本平衡
    samples, labels = augment_samples(samples, labels)
    samples, labels = undersample(samples, labels)
    print(f"  增强平衡后 → 正:{(labels==1).sum()}  负:{(labels==0).sum()}")

    # 通道标准化
    samples, ch_means, ch_stds = channel_normalize(samples)
    np.save(os.path.join(cfg['save_dir'], 'channel_stats.npy'),
            {'means': ch_means, 'stds': ch_stds})

    train_loader, val_loader, test_loader = get_dataloaders(
        samples, labels, batch_size=cfg['batch_size']
    )

    # ── Step 2：独立测试集（可选）──
    independent_loader = None
    if cfg['test_folders']:
        print("\n[2/5] 构建独立测试数据集...")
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
        print("\n[2/5] 无独立测试文件夹，跳过")

    # ── Step 3：初始化模型 ──
    print("\n[3/5] 初始化模型...")
    model = WTCMobResNet_MRR2(
        in_channels=cfg['in_channels'],
        win_t=cfg['win_t'], win_h=cfg['win_h'],
        mobile_blocks=cfg['mobile_blocks'],
        resnet_blocks=cfg['resnet_blocks'],
        fc_dim=cfg['fc_dim'],
    )
    model_summary(model, cfg['in_channels'], cfg['win_t'], cfg['win_h'])

    # ── Step 4：训练 ──
    print("\n[4/5] 开始训练...")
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

    # ── Step 5：评估 ──
    print("\n[5/5] 测试集评估...")
    print("\n── 内部测试集 ──")
    test(model, test_loader, save_dir=cfg['save_dir'], device=device)
    if independent_loader:
        print("\n── 独立测试集（跨站点泛化） ──")
        test(model, independent_loader, save_dir=cfg['save_dir'], device=device)


# ─────────────────────────────────────────────
# 推理接口：对单个 NC 文件生成检测图
# ─────────────────────────────────────────────

def inference(nc_path, model_path=None, cfg=CONFIG, device=None):
    """
    对单个 MRR-2 NC 文件做干扰线推理。

    用法：
        result, prob = inference('D:/LTF/MK12/ICN/2023/0701.nc')

    返回：
        result (ndarray): shape=(1440, 31)，1=干扰线
        prob   (ndarray): shape=(1440, 31)，概率值
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if model_path is None:
        model_path = os.path.join(cfg['save_dir'], 'best_model.pt')

    # 加载模型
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

    # 加载归一化参数
    stats = np.load(os.path.join(cfg['save_dir'], 'channel_stats.npy'),
                    allow_pickle=True).item()

    # 读取并计算8通道
    channels = load_and_compute_channels(nc_path)
    T, H = channels['Ze'].shape
    win_t, win_h = cfg['win_t'], cfg['win_h']

    # 构建全图样本（所有位置，标签全置0占位）
    labels_dummy = np.zeros((T, H), dtype=np.int8)
    samples, _ = sliding_window_samples(
        channels, labels_dummy,
        win_t=win_t, win_h=win_h, nan_thresh=1.0  # nan_thresh=1.0 不丢弃任何块
    )
    # 标准化
    for c in range(8):
        samples[:, c] = (samples[:, c] - stats['means'][c]) / stats['stds'][c]

    # 批量推理
    prob_flat = []
    loader = DataLoader(
        torch.tensor(samples, dtype=torch.float32),
        batch_size=512, shuffle=False
    )
    with torch.no_grad():
        for X in loader:
            prob_flat.extend(model(X.to(device)).squeeze(1).cpu().numpy())
    prob_flat = np.array(prob_flat, dtype=np.float32)

    # 重建二维概率图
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
    print(f"推理完成 [{os.path.basename(nc_path)}]：检测到干扰线 "
          f"{result.sum()} 个格点 ({result.sum()/result.size*100:.2f}%)")
    return result, prob_map


if __name__ == '__main__':
    main()
if __name__ == '__main__':
    # main()  # 训练完成后注释掉

    # 推理单个文件
    result, prob = inference('D:/LTF/MK12/ICN/2023/0701.nc')
    
    # 可视化
    import matplotlib.pyplot as plt
    plt.figure(figsize=(12, 4))
    plt.imshow(result.T, aspect='auto', origin='lower', cmap='Reds')
    plt.colorbar(label='干扰线(1=是)')
    plt.xlabel('时间（分钟）'); plt.ylabel('高度库')
    plt.title('WTC-MobResNet 干扰线检测结果')
    plt.savefig('D:/LTF/MK12/figures/detection_result.png', dpi=150)
    plt.show()
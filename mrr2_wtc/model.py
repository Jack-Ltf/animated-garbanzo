"""
model.py
WTC-MobResNet 迁移版 —— 适配 MRR-2 干扰线检测

架构修改点（相对原论文）：
  1. 输入通道：6 → 8（新增 PL, PW, PS, PSs, CS, CSs 替代双极化变量）
  2. 输入空间尺寸：8×8 → 11×5（时间×高度窗口）
  3. MobileNet块数量：15 → 8（适应更小的空间尺寸，避免过度下采样）
  4. 其余架构（ResNet块、分类头）保持不变
"""

import torch
import torch.nn as nn


# ──────────────────────────────────────────────
# 1. MobileNet 块（深度可分离卷积）
# ──────────────────────────────────────────────

class MobileNetBlock(nn.Module):
    """
    深度可分离卷积块：
      Depthwise Conv (3×3, grouped) → BN → ReLU
      → Pointwise Conv (1×1)       → BN → ReLU
    """
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.dw_conv = nn.Sequential(
            # 深度卷积：每个通道独立卷积
            nn.Conv2d(in_channels, in_channels,
                      kernel_size=3, stride=stride,
                      padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            # 逐点卷积：通道融合
            nn.Conv2d(in_channels, out_channels,
                      kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.dw_conv(x)


# ──────────────────────────────────────────────
# 2. ResNet 块（残差连接）
# ──────────────────────────────────────────────

class ResNetBlock(nn.Module):
    """
    标准残差块（1D特征向量版本）：
      Linear → BN → ReLU → Linear → BN → (+skip) → ReLU
    """
    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim, bias=False),
            nn.BatchNorm1d(dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, dim, bias=False),
            nn.BatchNorm1d(dim),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.block(x))


# ──────────────────────────────────────────────
# 3. WTC-MobResNet（MRR-2 适配版）
# ──────────────────────────────────────────────

class WTCMobResNet_MRR2(nn.Module):
    """
    WTC-MobResNet 迁移版，专为 MRR-2 干扰线检测设计。

    参数:
        in_channels  (int): 输入通道数，默认8
                            [Ze, Vr, SW, PL, PW, PS, PSs, CS, CSs] 中取8个
        win_t        (int): 时间窗口大小，默认11
        win_h        (int): 高度窗口大小，默认5
        mobile_blocks(int): MobileNet块数量，默认8
        resnet_blocks(int): ResNet块数量，默认4
        fc_dim       (int): 中间全连接层维度，默认128
    """
    def __init__(self,
                 in_channels=8,
                 win_t=11,
                 win_h=5,
                 mobile_blocks=8,
                 resnet_blocks=4,
                 fc_dim=128):
        super().__init__()
        self.in_channels   = in_channels
        self.mobile_blocks = mobile_blocks
        self.resnet_blocks = resnet_blocks

        # ── Stage 1：特征提取（MobileNet） ──
        # 第一层：标准卷积适配8通道输入
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3,
                      stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            # 注意：只做一次池化，保留空间分辨率
            # 11×5 → 5×2（stride=2 pooling一次即可）
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # MobileNet 块序列：32→64通道
        # 空间尺寸保持不变（padding=1，无额外池化）
        mob_layers = []
        ch_in = 32
        ch_schedule = [32] * (mobile_blocks // 2) + [64] * (mobile_blocks // 2)
        for ch_out in ch_schedule:
            mob_layers.append(MobileNetBlock(ch_in, ch_out))
            ch_in = ch_out
        self.mobile_net = nn.Sequential(*mob_layers)

        # 计算展平后的维度
        # stem后：11×5 → 5×2（MaxPool stride=2）
        # MobileNet不改变空间尺寸
        # 5×2 × 64channels = 640
        flat_dim = 64 * self._calc_spatial(win_t, win_h)
        self.flatten = nn.Flatten()

        # FC：压缩到 fc_dim（对应原论文1024→128）
        self.fc_compress = nn.Sequential(
            nn.Linear(flat_dim, fc_dim),
            nn.ReLU(inplace=True),
        )

        # ── Stage 2：特征增强（ResNet） ──
        resnet_layers = [ResNetBlock(fc_dim) for _ in range(resnet_blocks)]
        self.res_net = nn.Sequential(*resnet_layers)

        # ── Stage 3：分类输出 ──
        self.classifier = nn.Sequential(
            nn.Linear(fc_dim, 1),
            nn.Sigmoid(),
        )

        self._init_weights()

    def _calc_spatial(self, win_t, win_h):
        """计算经过stem后的空间尺寸（高×宽）乘积"""
        # MaxPool(stride=2)：向下取整
        h_after = win_t // 2
        w_after = win_h // 2
        # 防止为0
        h_after = max(h_after, 1)
        w_after = max(w_after, 1)
        return h_after * w_after

    def _init_weights(self):
        """Xavier 初始化"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        """
        前向传播

        参数:
            x (Tensor): shape = (B, C, win_t, win_h)

        返回:
            out (Tensor): shape = (B, 1)，[0,1] 区间概率
        """
        # Stage 1
        x = self.stem(x)          # (B, 32, win_t//2, win_h//2)
        x = self.mobile_net(x)    # (B, 64, win_t//2, win_h//2)
        x = self.flatten(x)       # (B, flat_dim)
        x = self.fc_compress(x)   # (B, fc_dim)

        # Stage 2
        x = self.res_net(x)       # (B, fc_dim)

        # Stage 3
        out = self.classifier(x)  # (B, 1)
        return out


# ──────────────────────────────────────────────
# 4. 模型信息打印
# ──────────────────────────────────────────────

def count_parameters(model):
    """统计可训练参数数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_summary(model, in_channels=8, win_t=11, win_h=5):
    """打印模型结构摘要"""
    print("=" * 55)
    print("  WTC-MobResNet (MRR-2 版) 模型摘要")
    print("=" * 55)
    print(f"  输入通道数   : {in_channels}")
    print(f"  输入尺寸     : {win_t} (时间) × {win_h} (高度)")
    print(f"  MobileNet块  : {model.mobile_blocks}")
    print(f"  ResNet块     : {model.resnet_blocks}")
    print(f"  可训练参数量 : {count_parameters(model):,}")
    print("=" * 55)

    # 测试前向传播
    device = next(model.parameters()).device
    dummy = torch.zeros(4, in_channels, win_t, win_h).to(device)
    with torch.no_grad():
        out = model(dummy)
    print(f"  输入 shape   : {tuple(dummy.shape)}")
    print(f"  输出 shape   : {tuple(out.shape)}")
    print("=" * 55)


if __name__ == '__main__':
    model = WTCMobResNet_MRR2(
        in_channels=8, win_t=11, win_h=5,
        mobile_blocks=8, resnet_blocks=4, fc_dim=128
    )
    model_summary(model)

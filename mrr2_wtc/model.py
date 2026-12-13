"""
model.py
Adapted WTC-MobResNet -- MRR-2 interference-line detection

Architecture changes relative to the original paper:
  1. Input channels: 6 → 8 (add PL, PW, PS, PSs, CS, CSs in place of dual-polarization variables)
  2. Input spatial dimensions: 8×8 → 11×5 (time×height window)
  3. Number of MobileNet blocks: 15 → 8 (accommodate smaller spatial dimensions and avoid excessive downsampling)
  4. The remaining architecture (ResNet blocks and classification head) is unchanged
"""

import torch
import torch.nn as nn


# ──────────────────────────────────────────────
# 1. MobileNet blocks (depthwise separable convolution)
# ──────────────────────────────────────────────

class MobileNetBlock(nn.Module):
    """
    Depthwise separable convolution block:
      Depthwise Conv (3×3, grouped) → BN → ReLU
      → Pointwise Conv (1×1)       → BN → ReLU
    """
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.dw_conv = nn.Sequential(
            # Depthwise convolution: convolve each channel independently
            nn.Conv2d(in_channels, in_channels,
                      kernel_size=3, stride=stride,
                      padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            # Pointwise convolution: mix channels
            nn.Conv2d(in_channels, out_channels,
                      kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.dw_conv(x)


# ──────────────────────────────────────────────
# 2. ResNet blocks (residual connections)
# ──────────────────────────────────────────────

class ResNetBlock(nn.Module):
    """
    Standard residual block (1D feature-vector version):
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
# 3. WTC-MobResNet (MRR-2 adaptation)
# ──────────────────────────────────────────────

class WTCMobResNet_MRR2(nn.Module):
    """
    Adapted WTC-MobResNet designed for MRR-2 interference-line detection.

    Args:
        in_channels  (int): Number of input channels; default: 8
                            Select 8 from [Ze, Vr, SW, PL, PW, PS, PSs, CS, CSs]
        win_t        (int): Time-window size; default: 11
        win_h        (int): Height-window size; default: 5
        mobile_blocks(int): Number of MobileNet blocks; default: 8
        resnet_blocks(int): Number of ResNet blocks; default: 4
        fc_dim       (int): Intermediate fully connected layer dimension; default: 128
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

        # ── Stage 1: Feature extraction (MobileNet) ──
        # First layer: standard convolution for 8-channel input
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3,
                      stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            # Use only one pooling operation to preserve spatial resolution
            # 11×5 → 5×2 (one pooling operation with stride=2 is sufficient)
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # MobileNet block sequence: 32→64 channels
        # Keep spatial dimensions unchanged (padding=1, no additional pooling)
        mob_layers = []
        ch_in = 32
        ch_schedule = [32] * (mobile_blocks // 2) + [64] * (mobile_blocks // 2)
        for ch_out in ch_schedule:
            mob_layers.append(MobileNetBlock(ch_in, ch_out))
            ch_in = ch_out
        self.mobile_net = nn.Sequential(*mob_layers)

        # Compute the flattened dimension
        # After the stem: 11×5 → 5×2 (MaxPool stride=2)
        # MobileNet does not change spatial dimensions
        # 5×2 × 64channels = 640
        flat_dim = 64 * self._calc_spatial(win_t, win_h)
        self.flatten = nn.Flatten()

        # FC: compress to fc_dim (corresponding to 1024→128 in the original paper)
        self.fc_compress = nn.Sequential(
            nn.Linear(flat_dim, fc_dim),
            nn.ReLU(inplace=True),
        )

        # ── Stage 2: Feature enhancement (ResNet) ──
        resnet_layers = [ResNetBlock(fc_dim) for _ in range(resnet_blocks)]
        self.res_net = nn.Sequential(*resnet_layers)

        # ── Stage 3: Classification output ──
        self.classifier = nn.Sequential(
            nn.Linear(fc_dim, 1),
            nn.Sigmoid(),
        )

        self._init_weights()

    def _calc_spatial(self, win_t, win_h):
        """Compute the product of spatial dimensions (height×width) after the stem."""
        # MaxPool(stride=2): round down
        h_after = win_t // 2
        w_after = win_h // 2
        # Prevent zero dimensions
        h_after = max(h_after, 1)
        w_after = max(w_after, 1)
        return h_after * w_after

    def _init_weights(self):
        """Xavier initialization"""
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
        Forward pass

        Args:
            x (Tensor): shape = (B, C, win_t, win_h)

        Returns:
            out (Tensor): shape = (B, 1), probabilities in [0,1]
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
# 4. Print model information
# ──────────────────────────────────────────────

def count_parameters(model):
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_summary(model, in_channels=8, win_t=11, win_h=5):
    """Print a summary of the model architecture."""
    print("=" * 55)
    print("  WTC-MobResNet (MRR-2 version) model summary")
    print("=" * 55)
    print(f"  Input channels       : {in_channels}")
    print(f"  Input dimensions     : {win_t} (time) × {win_h} (height)")
    print(f"  MobileNet blocks     : {model.mobile_blocks}")
    print(f"  ResNet blocks        : {model.resnet_blocks}")
    print(f"  Trainable parameters : {count_parameters(model):,}")
    print("=" * 55)

    # Test the forward pass
    device = next(model.parameters()).device
    dummy = torch.zeros(4, in_channels, win_t, win_h).to(device)
    with torch.no_grad():
        out = model(dummy)
    print(f"  Input shape          : {tuple(dummy.shape)}")
    print(f"  Output shape         : {tuple(out.shape)}")
    print("=" * 55)


if __name__ == '__main__':
    model = WTCMobResNet_MRR2(
        in_channels=8, win_t=11, win_h=5,
        mobile_blocks=8, resnet_blocks=4, fc_dim=128
    )
    model_summary(model)

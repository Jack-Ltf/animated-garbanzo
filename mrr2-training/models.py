"""MRR-2 window classifiers that return one raw logit per window."""
from torch import nn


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
        )

    def forward(self, x):
        return self.pw(self.dw(x))


class ResNetBlock(nn.Module):
    """Fully connected residual block for feature vectors."""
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
        self.use_shortcut = True

    def forward(self, x):
        out = self.block(x)
        return self.relu(out + x if self.use_shortcut else out)


class WTCMobResNet(nn.Module):
    """
    WTC-MobResNet as configured in Fig. 1 and sections 2.3-2.5.
    The input shape is (B, 8, 11, 5).
    """
    def __init__(self, in_channels=8, n_mobilenet_blocks=8, resnet_dim=128):
        super().__init__()
        # The stem keeps the spatial resolution of the small input.
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        # A single max-pool keeps the feature maps large enough.
        mobile_layers = []
        ch = 32
        for i in range(n_mobilenet_blocks):
            out_ch = min(ch * 2, 64)
            mobile_layers.append(MobileNetBlock(ch, out_ch))
            ch = out_ch
            if i == 3:  # Pool after the fourth block.
                mobile_layers.append(nn.MaxPool2d(kernel_size=2, stride=1, padding=0))
        self.mobile = nn.Sequential(*mobile_layers)

        # Adaptive pooling gives a fixed (ch, 4, 2) output.
        self.pool = nn.AdaptiveAvgPool2d((4, 2))
        flat_dim  = ch * 4 * 2                       # 64*8 = 512

        # Fully connected projection.
        self.fc1 = nn.Sequential(
            nn.Linear(flat_dim, resnet_dim),
            nn.ReLU(inplace=True),
        )
        # Residual refinement.
        self.resnet = nn.Sequential(*[ResNetBlock(resnet_dim) for _ in range(4)])
        # Classification head.
        self.classifier = nn.Linear(resnet_dim, 1)

    def forward(self, x):
        x = self.stem(x)
        x = self.mobile(x)
        x = self.pool(x)
        x = x.flatten(1)
        x = self.fc1(x)
        x = self.resnet(x)
        return self.classifier(x).squeeze(1)


# ---- ResNet baseline ----

class ResNetConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1  = nn.Conv2d(in_ch,  out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1    = nn.BatchNorm2d(out_ch)
        self.conv2  = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2    = nn.BatchNorm2d(out_ch)
        self.relu   = nn.ReLU(inplace=True)
        self.use_shortcut = True
        self.downsample = None
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.use_shortcut:
            out = out + (self.downsample(x) if self.downsample else x)
        return self.relu(out)


class ResNetModel(nn.Module):
    """
    ResNet from the comparison script, adapted to 8-channel 11-by-5 inputs.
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
        self.classifier = nn.Linear(128, 1)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x).squeeze(1)


# ---- ShuffleNet baseline ----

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
        self.use_shuffle = True
        self.use_shortcut = True
        self.branch1 = nn.Sequential(
            # Grouped pointwise, depthwise, then pointwise convolution.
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
        if self.use_shuffle:
            out = channel_shuffle(out, self.groups)
        if self.use_shortcut:
            out = out + self.shortcut(x)
        return self.relu(out)


class ShuffleNetModel(nn.Module):
    """
    ShuffleNet from the comparison script, adapted to 8-channel 11-by-5 inputs.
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
        self.classifier = nn.Linear(256, 1)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x).squeeze(1)


MODEL_TYPES = {
    "WTC-MobResNet": WTCMobResNet,
    "ResNet": ResNetModel,
    "ShuffleNet": ShuffleNetModel,
}


def make_model(name):
    """Create a randomly initialized model using the training entry point seed."""
    return MODEL_TYPES[name]()


def layer_parameters(model):
    """Count trainable parameters per layer, including bias and batch normalization."""
    counts = {}
    for name, layer in model.named_modules():
        size = sum(parameter.numel() for parameter in layer.parameters(recurse=False))
        if size:
            counts[name] = size
    return counts

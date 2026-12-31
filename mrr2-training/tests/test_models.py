"""Verify the architectures against the paper and the comparison script."""
import unittest

import torch
from torch import nn

from models import (
    MODEL_TYPES, MobileNetBlock, ResNetBlock, channel_shuffle,
    layer_parameters, make_model,
)


class ModelTests(unittest.TestCase):
    def test_wtc_sequence_and_shapes(self):
        model = make_model("WTC-MobResNet").eval()
        stages = list(model.mobile)
        self.assertEqual([type(m) for m in stages],
                         [MobileNetBlock] * 4 + [nn.MaxPool2d] + [MobileNetBlock] * 4)
        self.assertEqual(sum(isinstance(m, nn.MaxPool2d) for m in model.modules()), 1)
        self.assertEqual((stages[4].kernel_size, stages[4].stride, stages[4].padding), (2, 1, 0))
        self.assertEqual([type(m) for m in model.stem], [nn.Conv2d, nn.BatchNorm2d, nn.ReLU])
        for stage in stages[:4] + stages[5:]:
            self.assertEqual([type(m) for m in stage.dw], [nn.Conv2d, nn.BatchNorm2d, nn.ReLU])
            self.assertEqual([type(m) for m in stage.pw], [nn.Conv2d, nn.BatchNorm2d])
            conv = stage.dw[0]
            self.assertEqual((conv.kernel_size, conv.padding, conv.stride), ((3, 3), (1, 1), (1, 1)))
            self.assertEqual(conv.groups, conv.in_channels)
            self.assertEqual((stage.pw[0].kernel_size, stage.pw[0].out_channels), ((1, 1), 64))
        observed = {}
        def capture(name):
            def hook(layer, args, output):
                observed[name] = tuple(output.shape)
            return hook
        layers = {"stem": model.stem, "pool": model.pool, "fc": model.fc1, "head": model.classifier}
        layers.update({str(i): layer for i, layer in enumerate(stages)})
        hooks = [layer.register_forward_hook(capture(name)) for name, layer in layers.items()]
        try:
            with torch.inference_mode():
                out = model(torch.zeros(2, 8, 11, 5))
        finally:
            for handle in hooks:
                handle.remove()
        for i in range(9):
            self.assertEqual(observed[str(i)], (2, 64, 11, 5) if i < 4 else (2, 64, 10, 4))
        self.assertEqual(observed["stem"], (2, 32, 11, 5))
        self.assertEqual(observed["pool"], (2, 64, 4, 2))
        self.assertEqual((model.fc1[0].in_features, observed["fc"]), (512, (2, 128)))
        self.assertEqual(observed["head"], (2, 1))
        self.assertEqual(tuple(out.shape), (2,))

    def test_fc_residual_connections(self):
        blocks = list(make_model("WTC-MobResNet").eval().resnet)
        self.assertEqual([type(b) for b in blocks], [ResNetBlock] * 4)
        self.assertEqual(len({id(b.block[0].weight) for b in blocks}), 4)
        x = torch.linspace(-1, 1, 128).view(1, 128)
        with torch.inference_mode():
            for block in blocks:
                self.assertEqual([type(m) for m in block.block],
                                 [nn.Linear, nn.BatchNorm1d, nn.ReLU, nn.Linear, nn.BatchNorm1d])
                for parameter in block.parameters():
                    parameter.zero_()
                torch.testing.assert_close(block(x), x.relu())

    def test_baseline_blocks(self):
        model = make_model("ResNet")
        for block, sizes in zip([model.layer1, model.layer2, model.layer3, model.layer4],
                                [(32, 64), (64, 128), (128, 128), (128, 128)]):
            self.assertEqual((block.conv1.in_channels, block.conv1.out_channels), sizes)
            self.assertEqual(block.downsample is not None, sizes[0] != sizes[1])
        model = make_model("ShuffleNet")
        for width, stage in zip([64, 128, 256], [model.stage2, model.stage3, model.stage4]):
            self.assertEqual(len(stage), 2)
            for i, unit in enumerate(stage):
                self.assertEqual(unit.branch1[0].groups, i + 1)
                self.assertEqual(unit.branch1[3].groups, width // 2)
                self.assertEqual(unit.branch1[5].out_channels, width)
                self.assertEqual(unit.groups, 2)
                self.assertEqual(len(unit.shortcut), 2 if i == 0 else 0)
        channels = torch.arange(8).view(1, 8, 1, 1)
        self.assertEqual(channel_shuffle(channels, 2).flatten().tolist(), [0, 4, 1, 5, 2, 6, 3, 7])

    def test_raw_logits_and_singleton_inference(self):
        for name in MODEL_TYPES:
            with self.subTest(model=name), torch.inference_mode():
                model = make_model(name).eval()
                model.classifier.weight.zero_()
                model.classifier.bias.fill_(2.5)
                for size in (1, 3):
                    logits = model(torch.zeros(size, 8, 11, 5))
                    torch.testing.assert_close(logits, torch.full((size,), 2.5))
                self.assertEqual(sum(layer_parameters(model).values()),
                                 sum(parameter.numel() for parameter in model.parameters()))


if __name__ == "__main__":
    unittest.main()

"""Validate that each ablation changes only its designated component."""
import unittest

import torch
from torch import nn

from ablate import VARIANTS, make_variant
from models import MobileNetBlock, ResNetConvBlock, ShuffleNetUnit, make_model


class AblationTests(unittest.TestCase):
    def test_blocks_and_paired_initialization(self):
        device = "cpu"
        torch.set_num_threads(1)
        x = torch.randn(2,8,11,5,device=device)
        for name,(parent,_) in VARIANTS.items():
            with self.subTest(name=name):
                torch.manual_seed(42)
                full = make_model(parent)
                torch.manual_seed(42)
                model = make_variant(name)
                original = full.state_dict()
                for key,value in model.state_dict().items():
                    if (name=="wtc-standard-conv" and key.endswith(".dw.0.weight")
                            or name=="shufflenet-dense-pointwise" and value.shape!=original[key].shape):
                        continue
                    self.assertTrue(torch.equal(original[key],value),key)
                if name=="wtc-no-refinement":
                    self.assertIsInstance(model.resnet,nn.Identity)
                elif name=="wtc-no-shortcut":
                    self.assertTrue(all(not b.use_shortcut for b in model.resnet))
                elif name=="wtc-standard-conv":
                    blocks = [m for m in model.mobile if isinstance(m,MobileNetBlock)]
                    self.assertEqual(len(blocks),8)
                    self.assertTrue(all(b.dw[0].groups==1 and b.pw[0].kernel_size==(1,1) for b in blocks))
                elif name=="resnet-no-shortcut":
                    blocks = [m for m in model.modules() if isinstance(m,ResNetConvBlock)]
                    self.assertEqual(len(blocks),4)
                    self.assertTrue(all(not b.use_shortcut and b.downsample is None for b in blocks))
                elif name=="shufflenet-no-shuffle":
                    blocks = [m for m in model.modules() if isinstance(m,ShuffleNetUnit)]
                    self.assertEqual(len(blocks),6)
                    self.assertTrue(all(not b.use_shuffle for b in blocks))
                elif name=="shufflenet-dense-pointwise":
                    blocks = [m for m in model.modules() if isinstance(m,ShuffleNetUnit)]
                    self.assertEqual(len(blocks),6)
                    self.assertTrue(all(b.branch1[0].groups==1 and b.use_shuffle for b in blocks))
                elif name=="shufflenet-no-shortcut":
                    blocks = [m for m in model.modules() if isinstance(m,ShuffleNetUnit)]
                    self.assertEqual(len(blocks),6)
                    self.assertTrue(all(not b.use_shortcut and b.shortcut is None for b in blocks))
                self.assertEqual(model(x).shape,(2,))
                with torch.inference_mode():
                    self.assertEqual(model.eval()(x[:1]).shape,(1,))

"""TEED (Tiny and Efficient Edge Detector) inference with the authors' BIPED weights.

The network definition is a trimmed port of `ted.py` from https://github.com/xavysp/TEED
(MIT License, Copyright (c) 2022 Xavier Soria Poma). Module and attribute names are kept
identical so that the published state dict loads unchanged.
"""

from functools import cache
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

WEIGHTS_URL = "https://raw.githubusercontent.com/xavysp/TEED/main/checkpoints/BIPED/5/5_model.pth"
WEIGHTS_PATH = Path(__file__).resolve().parents[2] / "weights" / "teed_biped_5.pth"
MEAN_BGR = np.array([104.007, 116.669, 122.679], np.float32)


def smish(x: torch.Tensor) -> torch.Tensor:
    return x * torch.tanh(torch.log(1 + torch.sigmoid(x)))


class Smish(nn.Module):
    def forward(self, x):
        return smish(x)


class DoubleFusion(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.DWconv1 = nn.Conv2d(in_ch, in_ch * 8, 3, padding=1, groups=in_ch)
        self.PSconv1 = nn.PixelShuffle(1)
        self.DWconv2 = nn.Conv2d(24, 24, 3, padding=1, groups=24)
        self.AF = Smish()

    def forward(self, x):
        attn = self.PSconv1(self.DWconv1(self.AF(x)))
        attn2 = self.PSconv1(self.DWconv2(self.AF(attn)))
        return smish((attn2 + attn).sum(1, keepdim=True))


class _DenseLayer(nn.Sequential):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.add_module("conv1", nn.Conv2d(in_features, out_features, 3, padding=2))
        self.add_module("smish1", Smish())
        self.add_module("conv2", nn.Conv2d(out_features, out_features, 3))

    def forward(self, x):
        x1, x2 = x
        return 0.5 * (super().forward(smish(x1)) + x2), x2


class _DenseBlock(nn.Sequential):
    def __init__(self, num_layers, in_features, out_features):
        super().__init__()
        for i in range(num_layers):
            self.add_module(f"denselayer{i + 1}", _DenseLayer(in_features, out_features))
            in_features = out_features


class UpConvBlock(nn.Module):
    def __init__(self, in_features, up_scale):
        super().__init__()
        pad = [0, 0, 1, 3, 7][up_scale]
        layers = []
        for i in range(up_scale):
            out_features = 1 if i == up_scale - 1 else 16
            layers += [
                nn.Conv2d(in_features, out_features, 1),
                Smish(),
                nn.ConvTranspose2d(out_features, out_features, 2**up_scale, stride=2, padding=pad),
            ]
            in_features = out_features
        self.features = nn.Sequential(*layers)

    def forward(self, x):
        return self.features(x)


class SingleConvBlock(nn.Module):
    def __init__(self, in_features, out_features, stride):
        super().__init__()
        self.conv = nn.Conv2d(in_features, out_features, 1, stride=stride)

    def forward(self, x):
        return self.conv(x)


class DoubleConvBlock(nn.Module):
    def __init__(self, in_features, mid_features, out_features=None, stride=1, use_act=True):
        super().__init__()
        self.use_act = use_act
        self.conv1 = nn.Conv2d(in_features, mid_features, 3, padding=1, stride=stride)
        self.conv2 = nn.Conv2d(mid_features, out_features or mid_features, 3, padding=1)
        self.smish = Smish()

    def forward(self, x):
        x = self.conv2(self.smish(self.conv1(x)))
        return self.smish(x) if self.use_act else x


class TED(nn.Module):
    def __init__(self):
        super().__init__()
        self.block_1 = DoubleConvBlock(3, 16, 16, stride=2)
        self.block_2 = DoubleConvBlock(16, 32, use_act=False)
        self.dblock_3 = _DenseBlock(1, 32, 48)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.side_1 = SingleConvBlock(16, 32, 2)
        self.pre_dense_3 = SingleConvBlock(32, 48, 1)
        self.up_block_1 = UpConvBlock(16, 1)
        self.up_block_2 = UpConvBlock(32, 1)
        self.up_block_3 = UpConvBlock(48, 2)
        self.block_cat = DoubleFusion(3)

    def forward(self, x):
        block_1 = self.block_1(x)
        block_2 = self.block_2(block_1)
        block_2_down = self.maxpool(block_2)
        block_2_add = block_2_down + self.side_1(block_1)
        block_3, _ = self.dblock_3([block_2_add, self.pre_dense_3(block_2_down)])
        outs = [self.up_block_1(block_1), self.up_block_2(block_2), self.up_block_3(block_3)]
        return self.block_cat(torch.cat(outs, dim=1))


def download_weights(path: Path = WEIGHTS_PATH) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(WEIGHTS_URL, path)
    return path


@cache
def load_model() -> TED:
    torch.set_num_threads(max(1, torch.get_num_threads()))
    model = TED()
    model.load_state_dict(torch.load(download_weights(), map_location="cpu", weights_only=True))
    return model.eval()


@torch.inference_mode()
def teed_strength(image: np.ndarray) -> np.ndarray:
    """Edge strength map in [0, 1] for an RGB or grayscale float image in [0, 1]."""
    rgb = np.repeat(image[..., None], 3, axis=2) if image.ndim == 2 else image[..., :3]
    bgr = rgb[..., ::-1] * 255.0 - MEAN_BGR
    h, w = bgr.shape[:2]
    x = torch.from_numpy(np.ascontiguousarray(bgr.transpose(2, 0, 1)))[None].float()
    # The network needs sides divisible by 8; the reference code resizes, we pad instead
    # so that edge positions stay exactly aligned with the input.
    ph, pw = -h % 8, -w % 8
    x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    prob = torch.sigmoid(load_model()(x))[0, 0, :h, :w].numpy()
    # The last activation (smish) is bounded below, so the sigmoid output never drops much
    # under ~0.44. Rescale to [0, 1] per image, like the classical strength maps.
    lo, hi = float(prob.min()), float(prob.max())
    return ((prob - lo) / max(hi - lo, 1e-6)).astype(np.float32)

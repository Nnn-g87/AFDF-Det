"""Target-Aware Reliability-Guided Feature Refinement (TARF).

TARF is designed as a conservative post-neck refinement module for RGB-T
object detection. It does not replace MADF. MADF handles cross-modal fusion in
the backbone stage, while TARF refines final detection features with small,
reliability-guided residual compensation before the detection head.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TARF(nn.Module):
    """Target-aware reliability-guided residual refinement.

    Args:
        channels: Detection feature channels.
        rgb_channels: RGB guide feature channels. Defaults to channels.
        ir_channels: IR guide feature channels. Defaults to channels.
        reduction: Channel reduction ratio in lightweight branches.
        init_alpha: Initial residual strength. Small values protect precision.
    """

    def __init__(self, channels, rgb_channels=None, ir_channels=None, reduction=4, init_alpha=0.03):
        super().__init__()
        self.channels = channels
        rgb_channels = channels if rgb_channels is None else rgb_channels
        ir_channels = channels if ir_channels is None else ir_channels
        hidden = max(channels // reduction, 32)

        self.rgb_proj = nn.Sequential(
            nn.Conv2d(rgb_channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        self.ir_proj = nn.Sequential(
            nn.Conv2d(ir_channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

        reliability_in = channels * 5
        self.reliability = nn.Sequential(
            nn.Conv2d(reliability_in, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 3, 1),
        )

        self.target_map = nn.Sequential(
            nn.Conv2d(channels, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 1, 1),
            nn.Sigmoid(),
        )

        self.delta = nn.Sequential(
            nn.Conv2d(channels * 2, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

        init_alpha = min(max(float(init_alpha), 1e-4), 0.5)
        self.alpha_raw = nn.Parameter(torch.tensor(math.log(init_alpha / (1.0 - init_alpha)), dtype=torch.float32))
        self._init_identity()

    def _init_identity(self):
        # Make the residual branch start as an exact no-op, then learn useful compensation.
        last_bn = self.delta[-1]
        if isinstance(last_bn, nn.BatchNorm2d):
            nn.init.zeros_(last_bn.weight)
            nn.init.zeros_(last_bn.bias)

    @staticmethod
    def _resize_like(x, ref):
        if x.shape[-2:] == ref.shape[-2:]:
            return x
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def get_alpha(self):
        return torch.sigmoid(self.alpha_raw)

    def forward(self, x):
        """Run TARF.

        Input can be [detect_feat, rgb_guide, ir_guide]. Passing a single tensor
        is supported for ablations and returns a shape-preserving refinement.
        """
        if isinstance(x, (list, tuple)):
            detect_feat = x[0]
            rgb_guide = x[1] if len(x) > 1 else x[0]
            ir_guide = x[2] if len(x) > 2 else x[-1]
        else:
            detect_feat = x
            rgb_guide = x
            ir_guide = x

        rgb_guide = self._resize_like(rgb_guide, detect_feat)
        ir_guide = self._resize_like(ir_guide, detect_feat)
        rgb_feat = self.rgb_proj(rgb_guide)
        ir_feat = self.ir_proj(ir_guide)

        rel_input = torch.cat(
            [detect_feat, rgb_feat, ir_feat, torch.abs(detect_feat - rgb_feat), torch.abs(detect_feat - ir_feat)],
            dim=1,
        )
        weights = torch.softmax(self.reliability(rel_input), dim=1)
        w_det, w_rgb, w_ir = weights[:, 0:1], weights[:, 1:2], weights[:, 2:3]

        reliable_feat = w_det * detect_feat + w_rgb * rgb_feat + w_ir * ir_feat
        target = self.target_map(detect_feat)
        delta = self.delta(torch.cat([detect_feat, reliable_feat], dim=1))

        return detect_feat + self.get_alpha() * target * delta

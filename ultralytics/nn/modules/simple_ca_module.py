"""
简单的 Cross-Attention 融合模块
用于 RGB-IR 双模态特征融合
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCrossAttention(nn.Module):
    """
    简化的 Cross-Attention 融合模块
    直接在通道维度上做交互，避免复杂的序列转换
    """
    def __init__(self, dim, reduction=8):
        super().__init__()
        self.dim = dim
        self.reduction = reduction

        # 跨模态通道注意力
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim * 2, dim // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // reduction, dim * 2, 1, bias=False),
            nn.Sigmoid()
        )

        # 跨模态空间注意力
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(dim * 2, dim // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // reduction, 2, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x1: 模态1特征 (RGB)
            x2: 模态2特征 (IR)
        Returns:
            融合后的特征
        """
        # 兼容 YOLO 模型调用方式
        if isinstance(x1, (list, tuple)):
            if len(x1) >= 2:
                x1, x2 = x1[0], x1[1]
            else:
                x1, x2 = x1[0], x1[0]
        if x2 is None:
            x2 = x1

        # 确保空间尺寸一致
        if x1.shape[2:] != x2.shape[2:]:
            x2 = F.interpolate(x2, size=x1.shape[2:], mode='bilinear', align_corners=False)

        # 确保通道数一致
        if x1.shape[1] != x2.shape[1]:
            max_c = max(x1.shape[1], x2.shape[1])
            if x1.shape[1] < max_c:
                x1 = F.pad(x1, (0, 0, 0, 0, 0, max_c - x1.shape[1]))
            if x2.shape[1] < max_c:
                x2 = F.pad(x2, (0, 0, 0, 0, 0, max_c - x2.shape[1]))

        # 拼接两个模态
        x_cat = torch.cat([x1, x2], dim=1)

        # 通道注意力
        channel_w = self.channel_attn(x_cat)
        w1, w2 = channel_w[:, :self.dim], channel_w[:, self.dim:]

        # 空间注意力
        spatial_w = self.spatial_attn(x_cat)
        sw1, sw2 = spatial_w[:, :1], spatial_w[:, 1:]

        # 加权融合
        fused = w1 * sw1 * x1 + w2 * sw2 * x2

        return fused


class SimpleFusionWithResidual(nn.Module):
    """
    带残差连接的简单融合模块
    在通道和空间两个层面做跨模态交互
    """
    def __init__(self, dim, fusion_mode='add'):
        super().__init__()
        self.dim = dim
        self.fusion_mode = fusion_mode

        # 模态特定投影
        self.proj1 = nn.Conv2d(dim, dim, 1, bias=False)
        self.proj2 = nn.Conv2d(dim, dim, 1, bias=False)

        # 融合权重
        self.alpha = nn.Parameter(torch.ones(1))
        self.beta = nn.Parameter(torch.ones(1))

        # 通道校正
        self.channel_calibration = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim * 2, dim // 4, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 4, dim * 2, 1, bias=False),
            nn.Sigmoid()
        )

        # 最终投影
        self.final_conv = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU(inplace=True)
        )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor = None) -> torch.Tensor:
        # 兼容 YOLO 调用
        if isinstance(x1, (list, tuple)):
            if len(x1) >= 2:
                x1, x2 = x1[0], x1[1]
            else:
                x1, x2 = x1[0], x1[0]
        if x2 is None:
            x2 = x1

        # 投影
        p1 = self.proj1(x1)
        p2 = self.proj2(x2)

        # 简单加权融合
        fused = self.alpha * p1 + self.beta * p2

        # 通道校正
        x_cat = torch.cat([p1, p2], dim=1)
        cal_w = self.channel_calibration(x_cat)
        w1, w2 = cal_w[:, :self.dim], cal_w[:, self.dim:]
        fused = w1 * fused + w2 * fused

        # 残差连接
        fused = fused + x1 + x2

        # 最终投影
        fused = self.final_conv(fused)

        return fused

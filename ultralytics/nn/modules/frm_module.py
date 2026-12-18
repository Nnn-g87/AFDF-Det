"""
Feature Rectify Module (FRM) for RGBT Fusion
基于CMX和DCNet的灵感实现的特征校正模块

核心思想：
- 通道校正权重：通过学习RGB和IR通道间的相关性，动态调整每个模态的通道权重
- 空间校正权重：在空间位置上对两个模态进行相互校正
- 双向信息交互：每个模态都能"看到"并利用另一个模态的信息

创新点：
1. 通道-空间双校正机制，比单一注意力更全面
2. 双向信息流，确保模态间充分交互
3. 轻量级设计，计算开销小
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class FRMChannelWeights(nn.Module):
    """
    通道校正权重模块

    使用平均池化和最大池化的组合，结合MLP网络预测每个模态的通道权重
    """
    def __init__(self, dim, reduction=1):
        super().__init__()
        self.dim = dim

        # 使用均值和最大值混合的特征提取
        self.mlp = nn.Sequential(
            nn.Linear(dim * 4, dim * 4 // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(dim * 4 // reduction, dim * 2, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x1: 模态1特征 (B, C, H, W)
            x2: 模态2特征 (B, C, H, W)
        Returns:
            通道权重 (2, B, C, 1, 1) - 分别对应两个模态的权重
        """
        B, C, H, W = x1.shape

        # 拼接两个模态的特征
        x = torch.cat([x1, x2], dim=1)

        # 全局平均池化 + 全局最大池化
        avg = torch.mean(x, dim=[2, 3], keepdim=True).view(B, self.dim * 2)
        max_val = F.adaptive_max_pool2d(x, 1).view(B, self.dim * 2)

        # 拼接并通过MLP
        y = torch.cat([avg, max_val], dim=1)  # B, 4C
        y = self.mlp(y).view(B, self.dim * 2, 1, 1, 1)

        # 重排列为 (2, B, C, 1, 1)
        channel_weights = y.view(B, 2, self.dim, 1, 1).permute(1, 0, 2, 3, 4)

        return channel_weights


class FRMSpatialWeights(nn.Module):
    """
    空间校正权重模块

    使用卷积网络预测每个空间位置的校正权重
    """
    def __init__(self, dim, reduction=1):
        super().__init__()
        self.dim = dim

        self.mlp = nn.Sequential(
            nn.Conv2d(dim * 2, dim // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // reduction, 2, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x1: 模态1特征 (B, C, H, W)
            x2: 模态2特征 (B, C, H, W)
        Returns:
            空间权重 (2, B, 1, H, W) - 分别对应两个模态的权重
        """
        B, C, H, W = x1.shape

        # 拼接两个模态
        x = torch.cat([x1, x2], dim=1)

        # 预测空间权重
        spatial_weights = self.mlp(x).view(B, 2, 1, H, W).permute(1, 0, 2, 3, 4)

        return spatial_weights


class FRM(nn.Module):
    """
    特征校正模块 (Feature Rectify Module)

    核心创新：双向通道-空间校正机制
    - 每个模态都能根据另一个模态的信息进行自我校正
    - 通道校正：调整通道间的权重关系
    - 空间校正：调整空间位置的权重关系

    公式：
        out_x1 = x1 + λc * w_c[1] * x2 + λs * w_s[1] * x2
        out_x2 = x2 + λc * w_c[0] * x1 + λs * w_s[0] * x1

    其中 w_c 和 w_s 是通过学习得到的通道和空间权重

    Args:
        dim: 输入通道数
        reduction: MLP中的通道缩减比例
        lambda_c: 通道校正强度
        lambda_s: 空间校正强度
    """
    def __init__(
        self,
        dim: int,
        reduction: int = 1,
        lambda_c: float = 0.5,
        lambda_s: float = 0.5
    ):
        super().__init__()
        self.dim = dim
        self.lambda_c = lambda_c
        self.lambda_s = lambda_s

        self.channel_weights = FRMChannelWeights(dim=dim, reduction=reduction)
        self.spatial_weights = FRMSpatialWeights(dim=dim, reduction=reduction)

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # 确保权重维度有效
                if m.weight.numel() > 0 and m.weight.shape[0] > 0 and m.weight.shape[1] > 0:
                    nn.init.xavier_uniform_(m.weight)
                if m.bias is not None and m.bias.numel() > 0:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Conv2d):
                fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                if m.groups > 0:
                    fan_out //= m.groups
                if fan_out > 0:
                    nn.init.normal_(m.weight, 0, math.sqrt(2.0 / fan_out))
                if m.bias is not None and m.bias.numel() > 0:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> tuple:
        """
        前向传播

        Args:
            x1: RGB模态特征 (B, C, H, W)
            x2: IR模态特征 (B, C, H, W)
        Returns:
            校正后的两个模态特征元组 (out_x1, out_x2)
        """
        c1, c2 = x1.shape[1], x2.shape[1]

        # 始终构建投影层（支持不同通道数的输入），更新 self.dim
        proj_c = max(c1, c2)
        if not hasattr(self, '_proj_c') or self._proj_c != proj_c:
            self._x1_proj = nn.Sequential(nn.Conv2d(c1, proj_c, 1, bias=False), nn.BatchNorm2d(proj_c))
            self._x2_proj = nn.Sequential(nn.Conv2d(c2, proj_c, 1, bias=False), nn.BatchNorm2d(proj_c))
            self._proj_c = proj_c
            # 更新 channel_weights 和 spatial_weights 的 dim
            self.channel_weights = FRMChannelWeights(dim=proj_c, reduction=1)
            self.spatial_weights = FRMSpatialWeights(dim=proj_c, reduction=1)
            self.dim = proj_c
        x1_p = self._x1_proj(x1)
        x2_p = self._x2_proj(x2)

        # 获取通道和空间校正权重
        channel_weights = self.channel_weights(x1_p, x2_p)  # (2, B, C, 1, 1)
        spatial_weights = self.spatial_weights(x1_p, x2_p)   # (2, B, 1, H, W)

        # 双向校正
        out_x1 = x1 + self.lambda_c * channel_weights[1] * x2 + self.lambda_s * spatial_weights[1] * x2
        out_x2 = x2 + self.lambda_c * channel_weights[0] * x1 + self.lambda_s * spatial_weights[0] * x1

        return out_x1, out_x2


class FRMSimple(nn.Module):
    """
    简化版FRM - 只进行单向校正，更轻量

    适用于计算资源受限的场景
    """
    def __init__(
        self,
        dim: int,
        lambda_c: float = 0.3,
        lambda_s: float = 0.3
    ):
        super().__init__()
        self.lambda_c = lambda_c
        self.lambda_s = lambda_s

        # 简化的权重生成
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim * 2, dim // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 4, 2, 1),
            nn.Sigmoid()
        )

        self.spatial_attn = nn.Sequential(
            nn.Conv2d(dim * 2, dim // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 4, 2, 1),
            nn.Sigmoid()
        )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        简化版前向传播 - 输出融合特征而非两个校正后的特征

        Args:
            x1: RGB模态特征
            x2: IR模态特征
        Returns:
            融合后的特征
        """
        B, C, H, W = x1.shape

        # 拼接
        x_cat = torch.cat([x1, x2], dim=1)

        # 通道注意力
        channel_w = self.channel_attn(x_cat)  # (B, 2, 1, 1)
        channel_w = channel_w.view(B, 2, 1, 1, 1).permute(1, 0, 2, 3, 4)

        # 空间注意力
        spatial_w = self.spatial_attn(x_cat)  # (B, 2, H, W)
        spatial_w = spatial_w.view(B, 2, 1, H, W).permute(1, 0, 2, 3, 4)

        # 加权融合
        fused = (
            channel_w[0] * spatial_w[0] * x1 +
            channel_w[1] * spatial_w[1] * x2
        )

        return fused


class FRMFusion(nn.Module):
    """
    FRM融合模块 - 直接输出融合特征

    将FRM的思想与加权融合结合，输出单一融合特征而非两个校正特征
    用于MADF融合前的预处理，增强融合效果
    """
    def __init__(
        self,
        dim: int,
        reduction: int = 1,
        lambda_c: float = 0.5,
        lambda_s: float = 0.5,
        fusion_mode: str = 'add'  # 'add' or 'cat'
    ):
        super().__init__()
        self.fusion_mode = fusion_mode
        self.frm = FRM(dim, reduction, lambda_c, lambda_s)

        if fusion_mode == 'cat':
            self.fuse_conv = nn.Sequential(
                nn.Conv2d(dim * 2, dim, 1, bias=False),
                nn.BatchNorm2d(dim),
                nn.SiLU(inplace=True)
            )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x1: RGB模态特征
            x2: IR模态特征
        Returns:
            融合后的特征
        """
        # FRM校正
        out_x1, out_x2 = self.frm(x1, x2)

        if self.fusion_mode == 'add':
            # 加法融合
            return out_x1 + out_x2
        else:
            # 拼接融合
            return self.fuse_conv(torch.cat([out_x1, out_x2], dim=1))


class FRMBeforeMADF(nn.Module):
    """
    MADF融合前的FRM预处理模块

    专门用于在MADF融合之前对RGB和IR特征进行校正
    输出: 融合后的单一特征（与MADF输出形状兼容）

    forward接受列表参数 [x1, x2]，与MADF保持一致
    """
    def __init__(
        self,
        dim: int,
        reduction: int = 1,
        lambda_c: float = 0.4,
        lambda_s: float = 0.4
    ):
        super().__init__()
        self.frm = FRM(dim, reduction, lambda_c, lambda_s)
        # 输出投影层，确保通道数正确
        self.out_proj = nn.Conv2d(dim, dim, 1, bias=False) if dim != dim else nn.Identity()

    def forward(self, x):
        """
        Args:
            x: List of [rgb_feat, ir_feat] feature maps
        Returns:
            融合后的特征 (B, C, H, W)
        """
        # 解包输入，与MADF保持一致
        rgb_feat, ir_feat = x[0], x[1]

        # FRM校正后直接加法融合
        out_rgb, out_ir = self.frm(rgb_feat, ir_feat)
        fused = out_rgb + out_ir
        return self.out_proj(fused)


class FRMChannelCorrection(nn.Module):
    """
    通道校正模块 - 轻量级版本

    接受单一特征输入，使用通道注意力机制增强特征表达
    适合在融合后的特征上使用
    """
    def __init__(self, dim: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # 通道注意力 MLP
        self.channel_attn = nn.Sequential(
            nn.Conv2d(dim, dim // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // reduction, dim, 1, bias=False)
        )

        # 初始化
        nn.init.constant_(self.channel_attn[2].weight, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 特征张量 (B, C, H, W)
        Returns:
            校正后的特征 (B, C, H, W)
        """
        avg_out = self.channel_attn(self.avg_pool(x))
        max_out = self.channel_attn(self.max_pool(x))
        scale = torch.sigmoid(avg_out + max_out)
        return x * scale


# ====================== 单元测试 ======================
if __name__ == '__main__':
    # 测试FRM模块
    print("=" * 50)
    print("测试 FRM 模块")
    print("=" * 50)

    # 随机输入
    B, C, H, W = 2, 64, 32, 32
    rgb = torch.randn(B, C, H, W)
    ir = torch.randn(B, C, H, W)

    # 测试完整版FRM
    frm = FRM(dim=C, reduction=1, lambda_c=0.5, lambda_s=0.5)
    out_rgb, out_ir = frm(rgb, ir)
    print(f"输入 RGB: {rgb.shape}")
    print(f"输入 IR: {ir.shape}")
    print(f"输出 RGB: {out_rgb.shape}")
    print(f"输出 IR: {out_ir.shape}")
    print(f"FRM 参数量: {sum(p.numel() for p in frm.parameters()):,}")

    # 测试简化版FRM
    print("\n" + "=" * 50)
    print("测试 FRMSimple 模块")
    print("=" * 50)

    frm_simple = FRMSimple(dim=C)
    fused = frm_simple(rgb, ir)
    print(f"输入: ({rgb.shape}, {ir.shape})")
    print(f"输出融合: {fused.shape}")
    print(f"FRMSimple 参数量: {sum(p.numel() for p in frm_simple.parameters()):,}")

    # 测试FRMFusion
    print("\n" + "=" * 50)
    print("测试 FRMFusion 模块")
    print("=" * 50)

    frm_fusion_add = FRMFusion(dim=C, fusion_mode='add')
    frm_fusion_cat = FRMFusion(dim=C, fusion_mode='cat')

    out_add = frm_fusion_add(rgb, ir)
    out_cat = frm_fusion_cat(rgb, ir)

    print(f"加法融合输出: {out_add.shape}")
    print(f"拼接融合输出: {out_cat.shape}")

    print("\n" + "=" * 50)
    print("所有测试通过!")
    print("=" * 50)

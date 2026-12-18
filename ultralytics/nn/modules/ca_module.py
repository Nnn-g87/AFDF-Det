"""
Cross-Attention 跨模态融合模块

基于 code/code/models/cmx.py 的 CrossPath 和 FFM 灵感设计

核心创新：
1. 双向 Cross-Attention：RGB 和 IR 互相作为 Query 进行跨模态注意力计算
2. Channel Embedding：将注意力结果投影回空间特征
3. 与 FRM 双层融合：FRM 做通道/空间校正，Cross-Attention 做深层语义交互

适用场景：
- Backbone 深层（layer 8-10，通道数 512-1024）
- Neck 融合节点前的特征增强
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ChannelWeights(nn.Module):
    """
    通道权重计算模块

    通过拼接两个模态的特征，计算通道级别的交叉权重
    用于 Cross-Attention 中的 Key/Value 生成
    """
    def __init__(self, dim, reduction=1):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim * 4, dim * 4 // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(dim * 4 // reduction, dim * 2, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x1.shape
        x = torch.cat([x1, x2], dim=1)
        avg = torch.mean(x, dim=[2, 3], keepdim=True).view(B, self.dim * 2)
        max_val = F.adaptive_max_pool2d(x, 1).view(B, self.dim * 2)
        y = torch.cat([avg, max_val], dim=1)
        y = self.mlp(y).view(B, self.dim * 2, 1, 1, 1)
        channel_weights = y.view(B, 2, self.dim, 1, 1).permute(1, 0, 2, 3, 4)
        return channel_weights


class CrossAttention(nn.Module):
    """
    双向跨模态注意力

    RGB 的 Query 与 IR 的 Key/Value 交互，同时 IR 的 Query 与 RGB 的 Key/Value 交互
    实现真正的双向语义融合
    """
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."

        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or (head_dim ** -0.5 if head_dim > 0 else 1.0)

        # 模态1 (RGB) 的 Key/Value 投影
        self.kv1 = nn.Linear(dim, dim * 2, bias=qkv_bias)
        # 模态2 (IR) 的 Key/Value 投影
        self.kv2 = nn.Linear(dim, dim * 2, bias=qkv_bias)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> tuple:
        """
        Args:
            x1: RGB 特征 (B, C, H, W) 或 (B, N, C) N=H*W
            x2: IR 特征 (B, C, H, W) 或 (B, N, C)
        Returns:
            交叉注意力增强后的两个特征
        """
        # 判断输入格式
        if x1.dim() == 4:
            B, C, H, W = x1.shape
            x1 = x1.flatten(2).transpose(1, 2)  # (B, N, C)
            x2 = x2.flatten(2).transpose(1, 2)

        B, N, C = x1.shape

        # 生成 Query（不区分模态，使用共享或各自生成）
        q1 = x1.reshape(B, -1, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3).contiguous()
        q2 = x2.reshape(B, -1, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3).contiguous()

        # 生成 Key/Value
        k1, v1 = self.kv1(x1).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4).contiguous()
        k2, v2 = self.kv2(x2).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4).contiguous()

        # Cross-Attention: x1 的 Query 与 x2 的 Key/Value
        ctx1 = (k2.transpose(-2, -1) @ v2) * self.scale
        ctx1 = ctx1.softmax(dim=-2)

        # Cross-Attention: x2 的 Query 与 x1 的 Key/Value
        ctx2 = (k1.transpose(-2, -1) @ v1) * self.scale
        ctx2 = ctx2.softmax(dim=-2)

        # 加权聚合
        x1_out = (q1 @ ctx2).permute(0, 2, 1, 3).reshape(B, N, C).contiguous()
        x2_out = (q2 @ ctx1).permute(0, 2, 1, 3).reshape(B, N, C).contiguous()

        # 如果原输入是 4D 格式，恢复形状
        if x1.dim() == 4 or (hasattr(self, '_restore_shape') and self._restore_shape):
            x1_out = x1_out.transpose(1, 2).reshape(B, C, H, W).contiguous()
            x2_out = x2_out.transpose(1, 2).reshape(B, C, H, W).contiguous()

        return x1_out, x2_out


class CrossPath(nn.Module):
    """
    Cross-Path 交叉路径模块

    包含 Cross-Attention 和前馈网络，用于深层特征交互
    """
    def __init__(self, dim, reduction=1, num_heads=8, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim

        # 通道投影（将特征分为两部分：一部分直接传递，一部分参与注意力）
        self.channel_proj1 = nn.Linear(dim, dim // reduction * 2)
        self.channel_proj2 = nn.Linear(dim, dim // reduction * 2)
        self.act1 = nn.ReLU(inplace=True)
        self.act2 = nn.ReLU(inplace=True)

        # 跨模态注意力
        self.cross_attn = CrossAttention(dim // reduction, num_heads=num_heads)

        # 输出投影
        self.end_proj1 = nn.Linear(dim // reduction * 2, dim)
        self.end_proj2 = nn.Linear(dim // reduction * 2, dim)

        # LayerNorm
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> tuple:
        B, C, H, W = x1.shape

        # 转换为序列格式
        x1_seq = x1.flatten(2).transpose(1, 2)  # (B, N, C)
        x2_seq = x2.flatten(2).transpose(1, 2)

        # 通道投影并分割
        y1, u1 = self.act1(self.channel_proj1(x1_seq)).chunk(2, dim=-1)
        y2, u2 = self.act2(self.channel_proj2(x2_seq)).chunk(2, dim=-1)

        # 跨模态注意力
        v1, v2 = self.cross_attn(u1, u2)

        # 拼接并投影
        y1 = torch.cat((y1, v1), dim=-1)
        y2 = torch.cat((y2, v2), dim=-1)

        # 残差连接 + LayerNorm
        out_x1 = self.norm1(x1_seq + self.end_proj1(y1))
        out_x2 = self.norm2(x2_seq + self.end_proj2(y2))

        # 恢复空间格式
        out_x1 = out_x1.transpose(1, 2).reshape(B, C, H, W).contiguous()
        out_x2 = out_x2.transpose(1, 2).reshape(B, C, H, W).contiguous()

        return out_x1, out_x2


class ChannelEmbed(nn.Module):
    """
    通道嵌入模块

    将 Cross-Attention 的序列输出转换回空间特征图
    """
    def __init__(self, in_channels, out_channels, reduction=1, norm_layer=nn.BatchNorm2d):
        super().__init__()
        self.out_channels = out_channels
        reduction = max(reduction, 1)
        out_channels = max(out_channels, 1)
        in_channels = max(in_channels, 1)

        # 残差路径
        self.residual = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

        # 嵌入路径（深度可分离卷积）
        mid_channels = max(out_channels // reduction, 1)
        groups_val = max(mid_channels, 1)
        self.channel_embed = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=True),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=1, padding=1,
                      bias=True, groups=groups_val),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=True),
            norm_layer(out_channels)
        )
        self.norm = norm_layer(out_channels)

    def forward(self, x, H, W):
        B, N, _C = x.shape
        x = x.permute(0, 2, 1).reshape(B, _C, H, W).contiguous()
        residual = self.residual(x)
        x = self.channel_embed(x)
        out = self.norm(residual + x)
        return out


class CrossAttentionFusion(nn.Module):
    """
    Cross-Attention 融合模块 (CAFM)

    结合 CrossPath 和 ChannelEmbed，实现完整的跨模态语义融合

    流程：
    1. CrossPath: RGB 和 IR 通过双向 Cross-Attention 交互
    2. ChannelEmbed: 将交互结果投影回空间特征
    3. 融合: 输出增强后的单一特征

    特点：
    - 双向语义交互，捕获跨模态依赖关系
    - 轻量级设计，计算效率高
    - 与 FRM 正交，可叠加使用
    """
    def __init__(
        self,
        dim: int,
        reduction: int = 1,
        num_heads: int = 8,
        norm_layer=nn.BatchNorm2d,
        fusion_mode: str = 'add'  # 'add' | 'cat'
    ):
        super().__init__()
        self.fusion_mode = fusion_mode

        # Cross-Path 跨模态交互
        self.cross_path = CrossPath(dim=dim, reduction=reduction, num_heads=num_heads)

        # 通道嵌入（用于将序列特征转回空间格式）
        self.channel_emb = ChannelEmbed(
            in_channels=dim * 2,
            out_channels=dim,
            reduction=reduction,
            norm_layer=norm_layer
        )

        # 可选：额外的通道校正（类似 FRM）
        self.channel_weights = ChannelWeights(dim=dim, reduction=reduction)

        # 融合投影
        if fusion_mode == 'cat':
            self.fuse_conv = nn.Sequential(
                nn.Conv2d(dim * 2, dim, 1, bias=False),
                nn.BatchNorm2d(dim),
                nn.SiLU(inplace=True)
            )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor = None) -> torch.Tensor:
        # 兼容 YOLO 模型调用方式：如果 x1 是列表，则解包
        if isinstance(x1, (list, tuple)):
            x1, x2 = x1[0], x1[1] if len(x1) > 1 else x1[0]
        if x2 is None:
            x2 = x1
        B, C, H, W = x1.shape

        # Cross-Attention 交互
        x1_cross, x2_cross = self.cross_path(x1, x2)

        # 通道校正权重
        channel_weights = self.channel_weights(x1_cross, x2_cross)

        # 加权融合
        if self.fusion_mode == 'add':
            # 加法融合 + 通道校正
            fused = (
                channel_weights[0] * x1_cross +
                channel_weights[1] * x2_cross
            )
        else:
            # 拼接融合
            fused = torch.cat([x1_cross, x2_cross], dim=1)
            fused = self.fuse_conv(fused)

        return fused


class CrossAttentionFusionWithFRM(nn.Module):
    """
    FRM + Cross-Attention 双层融合模块

    结合 FRM 的通道/空间校正和 Cross-Attention 的语义交互

    流程：
    1. FRM: 通道 + 空间双重校正
    2. Cross-Attention: 深层语义交互
    3. 融合: 输出增强特征
    """
    def __init__(
        self,
        dim: int,
        reduction: int = 1,
        num_heads: int = 8,
        lambda_c: float = 0.5,
        lambda_s: float = 0.5,
        fusion_mode: str = 'add'
    ):
        super().__init__()
        self.fusion_mode = fusion_mode
        self.dim = dim

        # 投影层（延迟初始化）
        self.proj1 = None
        self.proj2 = None

        # 第一层：FRM 通道/空间校正
        from .frm_module import FRM
        self.frm = FRM(dim, reduction, lambda_c, lambda_s)

        # 第二层：Cross-Attention 语义交互
        self.caf = CrossAttentionFusion(
            dim=dim,
            reduction=reduction,
            num_heads=num_heads,
            fusion_mode='add'
        )

        # 最终融合投影
        if fusion_mode == 'cat':
            self.final_conv = nn.Sequential(
                nn.Conv2d(dim * 2, dim, 1, bias=False),
                nn.BatchNorm2d(dim),
                nn.SiLU(inplace=True)
            )

    def _build_projection(self, c1_orig, c2_orig):
        """构建投影层以处理不同通道数的输入"""
        if c1_orig != self.dim:
            self.proj1 = nn.Sequential(
                nn.Conv2d(c1_orig, self.dim, 1, bias=False),
                nn.BatchNorm2d(self.dim)
            )
        if c2_orig != self.dim:
            self.proj2 = nn.Sequential(
                nn.Conv2d(c2_orig, self.dim, 1, bias=False),
                nn.BatchNorm2d(self.dim)
            )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor = None) -> torch.Tensor:
        # 兼容 YOLO 模型调用方式：如果 x1 是列表，则解包
        if isinstance(x1, (list, tuple)):
            x1, x2 = x1[0], x1[1] if len(x1) > 1 else x1[0]
        if x2 is None:
            x2 = x1

        # 保存原始通道数
        c1_orig, c2_orig = x1.shape[1], x2.shape[1]

        # 延迟构建投影层（投影到 self.dim）
        if not hasattr(self, '_proj_built'):
            self._build_projection(c1_orig, c2_orig)
            self._proj_built = True

        # 处理不同通道数的输入
        if self.proj1 is not None:
            x1 = self.proj1(x1)
        if self.proj2 is not None:
            x2 = self.proj2(x2)

        # 第一层：FRM 校正
        x1_frm, x2_frm = self.frm(x1, x2)

        # 第二层：Cross-Attention 融合
        fused = self.caf(x1_frm, x2_frm)

        if self.fusion_mode == 'cat':
            fused = torch.cat([fused, x1_frm + x2_frm], dim=1)
            fused = self.final_conv(fused)

        return fused

    def _build_projection(self, c1, c2):
        """构建通道投影层，投影到 self.dim"""
        self.proj1 = nn.Conv2d(c1, self.dim, 1, bias=False) if c1 != self.dim else None
        self.proj2 = nn.Conv2d(c2, self.dim, 1, bias=False) if c2 != self.dim else None


class LightCrossAttention(nn.Module):
    """
    轻量级 Cross-Attention 模块

    用于浅层特征融合，减少计算开销
    使用简化的注意力机制（无序列转换）
    """
    def __init__(self, dim=0, reduction=8):
        super().__init__()
        self.dim = dim
        self.reduction = reduction
        # 预创建的层会在 build_model 时根据实际通道数初始化
        self.channel_proj1 = None
        self.channel_proj2 = None
        self.cross_channel = None
        self.cross_spatial = None
        self.registered = False

    def _build_layers(self, c1, c2):
        """根据实际通道数构建层"""
        # 处理不同通道数的投影
        if c1 != c2:
            max_c = max(c1, c2)
            if c1 < max_c:
                self.channel_proj1 = nn.Conv2d(c1, max_c, 1, bias=False)
            if c2 < max_c:
                self.channel_proj2 = nn.Conv2d(c2, max_c, 1, bias=False)
            c1 = c2 = max_c

        # 跨模态通道注意力
        self.cross_channel = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c1 * 2, c1 // self.reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1 // self.reduction, c1 * 2, 1, bias=False),
            nn.Sigmoid()
        )

        # 跨模态空间注意力
        self.cross_spatial = nn.Sequential(
            nn.Conv2d(c1 * 2, c1 // self.reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1 // self.reduction, 2, 1, bias=False),
            nn.Sigmoid()
        )

        self.out_channels = c1
        self.registered = True

    def forward(self, x1: torch.Tensor, x2: torch.Tensor = None) -> torch.Tensor:
        # 兼容 YOLO 模型调用方式：如果 x1 是列表，则解包
        if isinstance(x1, (list, tuple)):
            if len(x1) >= 2:
                x1, x2 = x1[0], x1[1]
            else:
                x1, x2 = x1[0], x1[0]
        if x2 is None:
            x2 = x1

        c1, c2 = x1.shape[1], x2.shape[1]

        # 延迟构建层
        if not self.registered:
            self._build_layers(c1, c2)

        # 处理不同尺度的输入：将 x2 上采样到 x1 的尺寸
        if x1.shape[2:] != x2.shape[2:]:
            x2 = F.interpolate(x2, size=x1.shape[2:], mode='bilinear', align_corners=False)

        # 处理不同通道数的输入
        if c1 != c2:
            max_c = max(c1, c2)
            if c1 < max_c:
                x1 = self.channel_proj1(x1)
            if c2 < max_c:
                x2 = self.channel_proj2(x2)
            c1 = c2 = max_c

        # 拼接两个模态
        x_cat = torch.cat([x1, x2], dim=1)

        # 跨模态通道注意力
        channel_w = self.cross_channel(x_cat)
        w1, w2 = channel_w[:, :c1], channel_w[:, c1:]

        # 跨模态空间注意力
        spatial_w = self.cross_spatial(x_cat)
        sw1, sw2 = spatial_w[:, :1], spatial_w[:, 1:]

        # 加权融合
        fused = w1 * sw1 * x1 + w2 * sw2 * x2

        return fused


# ====================== 单元测试 ======================
if __name__ == '__main__':
    print("=" * 60)
    print("测试 Cross-Attention 融合模块")
    print("=" * 60)

    B, C, H, W = 2, 256, 32, 32
    rgb = torch.randn(B, C, H, W)
    ir = torch.randn(B, C, H, W)

    # 测试 CrossAttentionFusion
    print("\n[1] CrossAttentionFusion (完整版)")
    caf = CrossAttentionFusion(dim=C, reduction=1, num_heads=8)
    out = caf(rgb, ir)
    print(f"  输入: ({rgb.shape}, {ir.shape})")
    print(f"  输出: {out.shape}")
    print(f"  参数量: {sum(p.numel() for p in caf.parameters()):,}")

    # 测试 CrossAttentionFusionWithFRM
    print("\n[2] CrossAttentionFusionWithFRM (双层融合)")
    caf_frm = CrossAttentionFusionWithFRM(dim=C, reduction=1, num_heads=8)
    out = caf_frm(rgb, ir)
    print(f"  输入: ({rgb.shape}, {ir.shape})")
    print(f"  输出: {out.shape}")
    print(f"  参数量: {sum(p.numel() for p in caf_frm.parameters()):,}")

    # 测试 LightCrossAttention
    print("\n[3] LightCrossAttention (轻量版)")
    lca = LightCrossAttention(dim=C, reduction=8)
    out = lca(rgb, ir)
    print(f"  输入: ({rgb.shape}, {ir.shape})")
    print(f"  输出: {out.shape}")
    print(f"  参数量: {sum(p.numel() for p in lca.parameters()):,}")

    print("\n" + "=" * 60)
    print("所有测试通过!")
    print("=" * 60)

"""
Small Target Enhancement Module (SME) for RGBT-YOLO
专为小目标检测设计的增强模块

核心策略:
1. 浅层特征增强: 增强P3/P4层的特征表达
2. 上下文感知: 使用大感受野捕获小目标周围的环境信息
3. 多尺度融合: 融合不同层次的特征增强小目标检测
4. 注意力增强: 通道和空间注意力强化小目标特征

适用场景: DVTOD航拍数据集, 人、车、自行车等小目标检测
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SMECtxBlock(nn.Module):
    """
    上下文感知块 - 使用空洞卷积增加感受野

    小目标检测的关键是捕获足够的上下文信息
    使用不同膨胀率的空洞卷积来捕获多尺度上下文
    """
    def __init__(self, dim: int, dilations: list = [1, 2, 4, 8]):
        super().__init__()
        self.dim = dim
        self.dilations = dilations

        # 多个不同膨胀率的空洞卷积
        self.convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(dim, dim // 4, 3, padding=d, dilation=d, bias=False),
                nn.BatchNorm2d(dim // 4),
                nn.SiLU(inplace=True)
            ) for d in dilations
        ])

        # 融合不同膨胀率的输出
        self.fusion = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU(inplace=True)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 输入特征 (B, C, H, W)
        Returns:
            增强上下文后的特征 (B, C, H, W)
        """
        # 多尺度空洞卷积
        outputs = [conv(x) for conv in self.convs]
        # 拼接所有感受野的特征
        out = torch.cat(outputs, dim=1)
        # 融合
        out = self.fusion(out)
        # 残差连接
        return x + out


class SMEChannelAttention(nn.Module):
    """
    通道注意力模块 - 增强小目标相关通道

    使用全局和局部的通道统计来增强特征表达
    """
    def __init__(self, dim: int, reduction: int = 16):
        super().__init__()
        self.dim = dim
        self.reduction = reduction

        # 通道注意力 MLP
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.channel_attn = nn.Sequential(
            nn.Conv2d(dim, dim // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // reduction, dim, 1, bias=False)
        )

        # 小目标专用增强分支
        self.small_target_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(8),  # 捕获局部区域特征
            nn.Conv2d(dim, dim // 8, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 8, dim, 1, bias=False)
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.constant_(self.channel_attn[2].weight, 0)
        nn.init.xavier_uniform_(self.small_target_branch[2].weight)
        nn.init.xavier_uniform_(self.small_target_branch[4].weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 输入特征 (B, C, H, W)
        Returns:
            通道增强后的特征 (B, C, H, W)
        """
        # 全局通道注意力
        avg_out = self.channel_attn(self.avg_pool(x))
        max_out = self.channel_attn(self.max_pool(x))

        # 小目标局部注意力
        small_out = self.small_target_branch(x)

        # 融合
        scale = torch.sigmoid(avg_out + max_out + small_out)
        return x * scale


class SMESpatialAttention(nn.Module):
    """
    空间注意力模块 - 增强小目标区域

    特别针对小目标的稀疏分布进行优化
    """
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.kernel_size = kernel_size
        padding = kernel_size // 2

        # 空间注意力分支
        self.conv = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 输入特征 (B, C, H, W)
        Returns:
            空间增强后的特征 (B, C, H, W)
        """
        # 全局平均池化和最大池化
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)

        # 拼接
        scale = torch.cat([avg_out, max_out], dim=1)
        scale = self.conv(scale)

        return x * scale


class SMEFeatureFusion(nn.Module):
    """
    特征融合模块 - 融合多尺度特征

    将深层语义信息和浅层细节信息融合
    特别增强小目标的高分辨率特征
    """
    def __init__(self, dim: int, fusion_type: str = 'add'):
        super().__init__()
        self.dim = dim
        self.fusion_type = fusion_type

        # 语义增强分支
        self.semantic_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // 4, 1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim // 4, dim, 1, bias=False)
        )

        # 细节增强分支
        self.detail_branch = nn.Sequential(
            nn.Conv2d(dim, dim // 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(dim // 4),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim // 4, dim // 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(dim // 4),
            nn.SiLU(inplace=True)
        )

        # 融合权重学习
        if fusion_type == 'gate':
            self.fusion_gate = nn.Sequential(
                nn.Conv2d(dim * 2, 2, 1, bias=False),
                nn.Softmax(dim=1)
            )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x_shallow: torch.Tensor, x_deep: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_shallow: 浅层特征 (高分辨率)
            x_deep: 深层特征 (高语义)
        Returns:
            融合后的特征
        """
        # 确保尺寸一致
        if x_shallow.shape[2:] != x_deep.shape[2:]:
            x_deep = F.interpolate(x_deep, size=x_shallow.shape[2:], mode='bilinear', align_corners=False)

        # 语义增强
        semantic_weight = torch.sigmoid(self.semantic_branch(x_deep))

        # 细节增强
        detail_feat = self.detail_branch(x_shallow)

        if self.fusion_type == 'gate':
            # 门控融合
            fused = torch.cat([x_shallow, x_deep], dim=1)
            gate = self.fusion_gate(fused)
            out = gate[:, 0:1] * x_shallow + gate[:, 1:2] * x_deep
        else:
            # 加法融合 + 语义权重
            out = x_shallow * (1 + semantic_weight) + detail_feat

        return out


class SMEBlock(nn.Module):
    """
    小目标增强块 (SME Block)

    整合通道注意力、空间注意力和上下文感知
    用于增强浅层特征图中的小目标表达

    位置: 适用于FPN的P3/P4层
    """
    def __init__(
        self,
        dim: int,
        use_ctx: bool = True,
        use_channel_attn: bool = True,
        use_spatial_attn: bool = True
    ):
        super().__init__()
        self.dim = dim

        modules = []

        # 上下文感知
        if use_ctx:
            modules.append(SMECtxBlock(dim))

        # 通道注意力
        if use_channel_attn:
            modules.append(SMEChannelAttention(dim))

        # 空间注意力
        if use_spatial_attn:
            modules.append(SMESpatialAttention())

        self.enhance = nn.Sequential(*modules) if modules else nn.Identity()

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Sequential):
                for sub_m in m.modules():
                    if isinstance(sub_m, nn.Conv2d):
                        nn.init.kaiming_normal_(sub_m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 输入特征 (B, C, H, W)
        Returns:
            增强后的特征 (B, C, H, W)
        """
        return self.enhance(x)


class SMEModule(nn.Module):
    """
    小目标增强模块 - 端到端的小目标检测增强

    功能:
    1. 多尺度上下文融合
    2. 通道和空间注意力
    3. 残差增强连接
    4. 可选的FPN特征融合

    适用于:
    - FPN的P3/P4层 (小目标主要分布层)
    - 浅层特征图 (H>20)
    - 融合后的多模态特征
    """
    def __init__(
        self,
        dim: int,
        enhance_deep_dim: int = None,
        use_ctx: bool = True,
        use_attn: bool = True,
        use_fpn_fusion: bool = False
    ):
        super().__init__()
        self.dim = dim
        self.use_fpn_fusion = use_fpn_fusion

        # 主增强模块
        self.main_enhance = SMEBlock(
            dim,
            use_ctx=use_ctx,
            use_channel_attn=use_attn,
            use_spatial_attn=use_attn
        )

        # 深层特征融合
        if enhance_deep_dim is not None and use_fpn_fusion:
            self.deep_fusion = SMEFeatureFusion(dim, fusion_type='gate')
            self.deep_proj = nn.Sequential(
                nn.Conv2d(enhance_deep_dim, dim, 1, bias=False),
                nn.BatchNorm2d(dim)
            )

        # 残差增强
        self.residual_enhance = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(dim)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor, deep_feat: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: 输入特征 (B, C, H, W)
            deep_feat: 深层FPN特征 (可选)
        Returns:
            增强后的特征 (B, C, H, W)
        """
        # 主增强
        out = self.main_enhance(x)

        # 深层特征融合
        if self.use_fpn_fusion and deep_feat is not None:
            deep_feat = self.deep_proj(deep_feat)
            if deep_feat.shape[2:] != out.shape[2:]:
                deep_feat = F.interpolate(deep_feat, size=out.shape[2:], mode='bilinear', align_corners=False)
            out = self.deep_fusion(out, deep_feat)

        # 残差增强
        out = out + self.residual_enhance(out)

        return out


class SMEPredictHead(nn.Module):
    """
    小目标专用检测头

    特点:
    - 更小的卷积核 (3x3)
    - 更高的通道密度
    - 多尺度特征融合

    用于替换或增强原始检测头
    """
    def __init__(
        self,
        in_channels: list,
        num_classes: int,
        reg_max: int = 16,
        num_layers: int = 2
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.reg_max = reg_max
        self.nk = in_channels[0]  # 通道数

        # 检测头分支
        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()

        for in_ch in in_channels:
            cls_branch = []
            reg_branch = []

            for i in range(num_layers):
                in_c = in_ch if i == 0 else self.nk
                cls_branch.extend([
                    nn.Conv2d(in_c, self.nk, 3, padding=1, bias=False),
                    nn.BatchNorm2d(self.nk),
                    nn.SiLU(inplace=True)
                ])
                reg_branch.extend([
                    nn.Conv2d(in_c, self.nk, 3, padding=1, bias=False),
                    nn.BatchNorm2d(self.nk),
                    nn.SiLU(inplace=True)
                ])

            self.cls_convs.append(nn.Sequential(*cls_branch))
            self.reg_convs.append(nn.Sequential(*reg_branch))

        # 最终分类层
        self.cls_pred = nn.ModuleList([
            nn.Conv2d(self.nk, num_classes, 1) for _ in in_channels
        ])

        # 最终回归层
        self.reg_pred = nn.ModuleList([
            nn.Conv2d(self.nk, 4 * reg_max, 1) for _ in in_channels
        ])

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        # 初始化分类偏置
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        for cls_pred in self.cls_pred:
            nn.init.constant_(cls_pred.bias, bias_value)

    def forward(self, x: list) -> tuple:
        """
        Args:
            x: 特征列表
        Returns:
            cls_scores: 分类分数列表
            bbox_preds: 边界框预测列表
        """
        cls_scores = []
        bbox_preds = []

        for i, feat in enumerate(x):
            cls_feat = self.cls_convs[i](feat)
            reg_feat = self.reg_convs[i](feat)

            cls_scores.append(self.cls_pred[i](cls_feat))
            bbox_preds.append(self.reg_pred[i](reg_feat))

        return cls_scores, bbox_preds


# ====================== 单元测试 ======================
if __name__ == '__main__':
    print("=" * 60)
    print("测试 SME (Small Target Enhancement) 模块")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 测试各组件
    B, C, H, W = 2, 256, 40, 40

    # 1. 测试 SMEBlock
    print("\n[1] SMEBlock 测试")
    x = torch.randn(B, C, H, W).to(device)
    sme = SMEBlock(dim=C, use_ctx=True, use_channel_attn=True, use_spatial_attn=True).to(device)
    out = sme(x)
    print(f"  输入: {x.shape}")
    print(f"  输出: {out.shape}")
    print(f"  参数量: {sum(p.numel() for p in sme.parameters()):,}")

    # 2. 测试 SMEModule
    print("\n[2] SMEModule 测试")
    sme_full = SMEModule(dim=C, enhance_deep_dim=C*2, use_fpn_fusion=True).to(device)
    deep_feat = torch.randn(B, C*2, H, W).to(device)
    out_full = sme_full(x, deep_feat)
    print(f"  输入: {x.shape}, 深层特征: {deep_feat.shape}")
    print(f"  输出: {out_full.shape}")
    print(f"  参数量: {sum(p.numel() for p in sme_full.parameters()):,}")

    # 3. 测试上下文感知块
    print("\n[3] SMECtxBlock (空洞卷积上下文) 测试")
    ctx_block = SMECtxBlock(dim=C, dilations=[1, 2, 4, 8]).to(device)
    out_ctx = ctx_block(x)
    print(f"  输入: {x.shape}")
    print(f"  输出: {out_ctx.shape}")
    print(f"  参数量: {sum(p.numel() for p in ctx_block.parameters()):,}")

    # 4. 测试通道注意力
    print("\n[4] SMEChannelAttention 测试")
    channel_attn = SMEChannelAttention(dim=C).to(device)
    out_channel = channel_attn(x)
    print(f"  输入: {x.shape}")
    print(f"  输出: {out_channel.shape}")

    # 5. 测试特征融合
    print("\n[5] SMEFeatureFusion 测试")
    fusion = SMEFeatureFusion(dim=C, fusion_type='gate').to(device)
    shallow = torch.randn(B, C, H, W).to(device)
    deep = torch.randn(B, C*2, H//2, W//2).to(device)
    out_fusion = fusion(shallow, deep)
    print(f"  浅层: {shallow.shape}, 深层: {deep.shape}")
    print(f"  输出: {out_fusion.shape}")

    print("\n" + "=" * 60)
    print("所有 SME 模块测试通过!")
    print("=" * 60)

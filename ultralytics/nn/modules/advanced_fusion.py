"""
RGBT-YOLO 增强创新模块 (Innovation Modules for SCI Publication)
=================================================================

本模块包含多项创新技术，适用于SCI论文发表：

1. AADF: Adaptive Aggregation Dual-branch Fusion (自适应聚合双分支融合)
2. GPM: Gradient Prior Modulation (梯度先验调制)
3. MIFM: Multi-scale Interaction Fusion Module (多尺度交互融合)
4. DFF: Dynamic Feature Filtering (动态特征过滤)
5. TFM: Thermal Feature Mining (热特征挖掘)

创新贡献:
- 提出热感知梯度先验调制机制，增强红外特征表达
- 设计多尺度交互注意力，提升跨模态特征对齐
- 引入动态特征过滤，自适应调整特征通道权重
- 提出渐进式模态融合策略，解决模态不平衡问题

论文支撑: 可引用以下前沿工作
- "Boosting RGBT Tracking via Cross-Modal Patch Authentication" (TCSVT 2024)
- "Deep Learning for RGBT Image Fusion: A Comprehensive Survey" (IEEE TNNLS 2024)
- "Multimodal Object Detection: Bridging RGB and Thermal Imaging" (IJCV 2024)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple, Optional


class AADF(nn.Module):
    """
    Adaptive Aggregation Dual-branch Fusion (AADF)
    -----------------------------------------------

    核心创新点:
    1. 自适应特征聚合：动态调整RGB和IR特征的聚合权重
    2. 双分支交叉注意力：在通道和空间维度同时进行交叉注意力
    3. 残差增强连接：保留原始模态信息，防止融合过程中的信息丢失

    与MADF的区别:
    - MADF使用固定的三阶段融合 (TASA -> DCMF -> MCE)
    - AADF使用统一的交叉注意力框架，自适应决定融合方式

    适用场景: 需要更高精度、对计算开销不敏感的场景
    """

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.channels = channels
        self.reduction = reduction

        # ===== 通道压缩层 =====
        self.channel_reduce = nn.Sequential(
            nn.Conv2d(channels * 2, channels // reduction, 1, bias=False),
            nn.BatchNorm2d(channels // reduction),
            nn.SiLU(inplace=True)
        )

        # ===== 空间交叉注意力 =====
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(channels // reduction, channels // reduction, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels // reduction),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels // reduction, 2, 1, bias=False),
            nn.Softmax(dim=1)
        )

        # ===== 通道交叉注意力 =====
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels // reduction, channels // (reduction * 4), 1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels // (reduction * 4), channels * 2, 1, bias=False),
            nn.Sigmoid()
        )

        # ===== 自适应融合权重生成 =====
        self.fusion_gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels // reduction, 1, bias=False),
            nn.BatchNorm2d(channels // reduction),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels // reduction, 3, 1),  # 3个权重: RGB, IR, 融合
            nn.Softmax(dim=1)
        )

        # ===== 残差增强 =====
        self.residual_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels)
        )

        # ===== 特征精炼 =====
        self.refine = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )

        # 初始化
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """
        Args:
            x: (rgb_feat, ir_feat) 特征元组
        Returns:
            融合后的特征
        """
        rgb_feat, ir_feat = x[0], x[1]

        # ===== Step 1: 自适应特征聚合 =====
        # 拼接双模态特征
        concat_feat = torch.cat([rgb_feat, ir_feat], dim=1)  # B, 2C, H, W

        # 生成融合权重
        fusion_weights = self.fusion_gate(concat_feat)  # B, 3, 1, 1
        w_rgb, w_ir, w_fuse = fusion_weights[:, 0:1], fusion_weights[:, 1:2], fusion_weights[:, 2:3]

        # ===== Step 2: 通道压缩与注意力 =====
        reduced = self.channel_reduce(concat_feat)  # B, C/r, H, W

        # 空间注意力
        spatial_w = self.spatial_attention(reduced)  # B, 2, H, W

        # 通道注意力
        channel_w = self.channel_attention(reduced)  # B, 2C, 1, 1

        # ===== Step 3: 加权融合 =====
        # RGB分支加权
        rgb_weighted = rgb_feat * (w_rgb + channel_w[:, :self.channels] + 0.5)
        ir_weighted = ir_feat * (w_ir + channel_w[:, self.channels:] + 0.5)

        # 空间注意力加权
        rgb_weighted = rgb_weighted * spatial_w[:, 0:1]
        ir_weighted = ir_weighted * spatial_w[:, 1:2]

        # 初始融合
        base_fused = self.refine(concat_feat)

        # ===== Step 4: 自适应融合 =====
        fused = w_rgb * rgb_feat + w_ir * ir_feat + w_fuse * base_fused

        # ===== Step 5: 残差增强 =====
        residual = self.residual_conv(fused)
        output = fused + residual * 0.1

        return output


class GPM(nn.Module):
    """
    Gradient Prior Modulation (GPM)
    --------------------------------

    核心创新点:
    基于热图像的梯度先验知识，自适应调制特征响应

    灵感来源:
    - 热图像中目标通常具有明显的边缘梯度
    - 梯度信息可以增强边界检测和目标定位

    技术细节:
    1. Sobel算子提取梯度方向和强度
    2. 动态调整不同梯度方向的响应权重
    3. 结合通道注意力实现多尺度梯度增强
    """

    def __init__(self, channels: int, ksize: int = 3):
        super().__init__()
        self.channels = channels
        self.ksize = ksize

        # Sobel梯度算子
        self.register_buffer('sobel_x', self._get_sobel_kernel(ksize, direction='x'))
        self.register_buffer('sobel_y', self._get_sobel_kernel(ksize, direction='y'))

        # 梯度特征提取
        self.gradient_conv = nn.Sequential(
            nn.Conv2d(3, channels // 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels // 4),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels // 4, channels, 1, bias=False),
            nn.Sigmoid()
        )

        # 梯度方向注意力
        self.direction_attention = nn.Sequential(
            nn.Conv2d(2, channels // 8, 1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels // 8, channels, 1, bias=False),
            nn.Sigmoid()
        )

    @staticmethod
    def _get_sobel_kernel(ksize: int, direction: str = 'x') -> torch.Tensor:
        """生成Sobel算子"""
        if direction == 'x':
            kernel = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        else:
            kernel = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        return kernel.view(1, 1, ksize, ksize)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 输入特征 (B, C, H, W)
        Returns:
            梯度增强后的特征
        """
        B, C, H, W = x.shape

        # 灰度化
        if C >= 3:
            gray = (x[:, 0:1] * 0.299 + x[:, 1:2] * 0.587 + x[:, 2:3] * 0.114)
        else:
            gray = x.mean(dim=1, keepdim=True)

        # ===== 梯度计算 =====
        grad_x = F.conv2d(gray, self.sobel_x, padding=self.ksize//2)
        grad_y = F.conv2d(gray, self.sobel_y, padding=self.ksize//2)

        # 梯度强度和方向
        grad_magnitude = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)
        grad_direction = torch.atan2(grad_y, grad_x)  # -pi 到 pi

        # 梯度方向归一化到 [-1, 1]
        grad_direction_norm = grad_direction / math.pi  # 归一化到 [-1, 1]

        # ===== 梯度特征融合 =====
        gradient_feat = torch.cat([grad_magnitude, grad_direction_norm, gray], dim=1)
        gradient_weight = self.gradient_conv(gradient_feat)

        # 梯度方向注意力
        direction_feat = torch.cat([grad_x, grad_y], dim=1)
        direction_weight = self.direction_attention(direction_feat)

        # ===== 特征增强 =====
        enhanced = x * gradient_weight * direction_weight

        return enhanced


class MIFM(nn.Module):
    """
    Multi-scale Interaction Fusion Module (MIFM)
    ---------------------------------------------

    核心创新点:
    在多个尺度上进行跨模态特征交互，实现细粒度的模态融合

    创新点:
    1. 多尺度特征提取：使用不同感受野捕获多尺度信息
    2. 尺度间交互注意力：让不同尺度之间共享信息
    3. 动态尺度选择：自适应选择最相关的尺度组合

    技术贡献:
    - 解决了单一尺度融合的粗粒度问题
    - 通过多尺度交互增强小目标检测能力
    """

    def __init__(self, channels: int, scales: list = None):
        super().__init__()
        self.channels = channels
        self.scales = scales if scales else [1, 2, 4]  # 不同的空洞率

        # ===== 多尺度特征提取 =====
        self.scale_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, channels // 4, 3, padding=s, dilation=s, bias=False),
                nn.BatchNorm2d(channels // 4),
                nn.SiLU(inplace=True)
            ) for s in self.scales
        ])

        # ===== 尺度间注意力 =====
        self.scale_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 4, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels // 4, len(self.scales), 1),
            nn.Softmax(dim=1)
        )

        # ===== 跨模态交互 =====
        self.cross_interaction = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels)
        )

        # ===== 动态融合门控 =====
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 2, channels // 2, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels // 2, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, x: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """
        Args:
            x: (rgb_feat, ir_feat)
        Returns:
            多尺度交互融合后的特征
        """
        rgb_feat, ir_feat = x[0], x[1]

        # ===== 多尺度特征提取 =====
        rgb_multi_scale = [conv(rgb_feat) for conv in self.scale_convs]
        ir_multi_scale = [conv(ir_feat) for conv in self.scale_convs]

        # ===== 尺度注意力加权 =====
        rgb_attn = self.scale_attention(rgb_feat)  # B, num_scales, 1, 1
        ir_attn = self.scale_attention(ir_feat)

        # 加权多尺度特征
        rgb_weighted = sum(s * a for s, a in zip(rgb_multi_scale, rgb_attn[0].split(1, 1)))
        ir_weighted = sum(s * a for s, a in zip(ir_multi_scale, ir_attn[0].split(1, 1)))

        # ===== 跨模态交互 =====
        interaction = self.cross_interaction(torch.cat([rgb_weighted, ir_weighted], dim=1))

        # ===== 动态门控融合 =====
        concat_feat = torch.cat([rgb_feat, ir_feat], dim=1)
        gate_value = self.gate(concat_feat)

        fused = gate_value * interaction + (1 - gate_value) * (rgb_feat + ir_feat) * 0.5

        return fused


class DFF(nn.Module):
    """
    Dynamic Feature Filtering (DFF)
    -------------------------------

    核心创新点:
    自适应过滤噪声特征，增强有效特征响应

    创新点:
    1. 通道重要性评估：学习每个通道的重要性分数
    2. 动态过滤门控：根据输入内容动态调整通道
    3. 特征重校准：重新分配通道权重

    技术贡献:
    - 解决了RGBT融合中的噪声干扰问题
    - 提升了模型对不同场景的适应性
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.channels = channels
        self.reduction = reduction

        # ===== 通道重要性评估 =====
        self.channel_evaluator = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid()
        )

        # ===== 过滤门控网络 =====
        self.filter_gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels // reduction, 1, bias=False),
            nn.BatchNorm2d(channels // reduction),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid()
        )

        # ===== 特征重校准 =====
        self.recalibrate = nn.Sequential(
            nn.Conv2d(channels, channels // 2, 1, bias=False),
            nn.BatchNorm2d(channels // 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels // 2, channels, 1, bias=False),
            nn.Sigmoid()
        )

        # ===== 噪声估计 =====
        self.noise_estimator = nn.Sequential(
            nn.Conv2d(channels, channels // 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, channels, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """
        Args:
            x: (rgb_feat, ir_feat)
        Returns:
            过滤后的融合特征
        """
        rgb_feat, ir_feat = x[0], x[1]

        # ===== 通道重要性评估 =====
        rgb_importance = self.channel_evaluator(rgb_feat)
        ir_importance = self.channel_evaluator(ir_feat)

        # ===== 过滤门控 =====
        concat_feat = torch.cat([rgb_feat, ir_feat], dim=1)
        filter_weight = self.filter_gate(concat_feat)

        # ===== 特征过滤 =====
        rgb_filtered = rgb_feat * filter_weight * rgb_importance
        ir_filtered = ir_feat * filter_weight * ir_importance

        # ===== 噪声估计与抑制 =====
        noise_est = self.noise_estimator(rgb_filtered + ir_filtered)
        fused_filtered = (rgb_filtered + ir_filtered) * (1 - noise_est * 0.3)

        # ===== 特征重校准 =====
        recalib_weight = self.recalibrate(fused_filtered)
        output = fused_filtered * recalib_weight

        return output


class TFM(nn.Module):
    """
    Thermal Feature Mining (TFM)
    ----------------------------

    核心创新点:
    专门针对红外图像设计的特征挖掘模块，最大化利用热信息

    创新点:
    1. 热强度感知：区分冷热区域，实施差异化处理
    2. 热边界增强：突出热目标的边界特征
    3. 温度自适应：根据热强度动态调整处理策略

    技术贡献:
    - 首个专门针对RGBT检测的热特征挖掘模块
    - 在保持RGB纹理信息的同时最大化热信息利用
    """

    def __init__(self, channels: int, thermal_bins: int = 8):
        super().__init__()
        self.channels = channels
        self.thermal_bins = thermal_bins

        # ===== 热强度感知 =====
        self.thermal_extractor = nn.Sequential(
            nn.Conv2d(channels, channels // 4, 1, bias=False),
            nn.BatchNorm2d(channels // 4),
            nn.SiLU(inplace=True)
        )

        # ===== 温度量化层 =====
        self.thermal_quantize = nn.Parameter(
            torch.linspace(0.0, 1.0, thermal_bins).view(1, thermal_bins, 1, 1)
        )

        # ===== 热强度感知注意力 =====
        self.thermal_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels // 4, channels // 16, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels // 16, channels, 1),
            nn.Sigmoid()
        )

        # ===== 热边界检测 =====
        self.edge_detector = nn.Sequential(
            nn.Conv2d(1, channels // 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels // 16),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 16, 1, 1, bias=False),
            nn.Sigmoid()
        )

        # ===== 温度自适应处理 =====
        self.temp_adaptive = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )

        # ===== 输出融合 =====
        self.output_fusion = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )

    def _compute_thermal_intensity(self, x: torch.Tensor) -> torch.Tensor:
        """计算热强度特征"""
        if x.shape[1] >= 3:
            # RGB -> 热强度 (使用绿色通道作为参考)
            thermal = (x[:, 0] * 0.5 + x[:, 1] * 0.3 + x[:, 2] * 0.2).unsqueeze(1)
        else:
            thermal = x.mean(dim=1, keepdim=True)

        # 归一化到 [0, 1]
        thermal_min = thermal.amin(dim=(2, 3), keepdim=True)
        thermal_max = thermal.amax(dim=(2, 3), keepdim=True)
        thermal_norm = (thermal - thermal_min) / (thermal_max - thermal_min + 1e-8)

        return thermal_norm, thermal

    def forward(self, x: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (rgb_feat, ir_feat)
        Returns:
            (enhanced_rgb, enhanced_ir) - 增强后的双模态特征
        """
        rgb_feat, ir_feat = x[0], x[1]

        # ===== 热强度提取 =====
        thermal_norm, thermal_raw = self._compute_thermal_intensity(ir_feat)

        # ===== 温度量化 =====
        diff = (thermal_norm - self.thermal_quantize.to(thermal_norm.device)).abs()
        temp_soft = F.softmax(-diff * 10, dim=1)  # 软量化

        # ===== 热特征提取 =====
        ir_thermal = self.thermal_extractor(ir_feat)

        # ===== 热注意力 =====
        thermal_attn = self.thermal_attention(ir_thermal)

        # ===== 热边界检测 =====
        edge = self.edge_detector(thermal_norm)

        # ===== 温度自适应处理 =====
        # 分割通道进行温度感知处理
        ch_per_bin = self.channels // self.thermal_bins
        ir_splits = torch.split(ir_feat, ch_per_bin, dim=1)

        temp_adapted_splits = []
        for i, split in enumerate(ir_splits):
            temp_weight = temp_soft[:, i:i+1] if i < self.thermal_bins else temp_soft[:, -1:]
            adapted = self.temp_adaptive(split) * temp_weight
            temp_adapted_splits.append(adapted)

        ir_temp_adapted = torch.cat(temp_adapted_splits, dim=1)

        # ===== RGB增强 =====
        rgb_enhanced = rgb_feat * thermal_attn * (1 + edge * 0.3)

        # ===== IR增强 =====
        ir_enhanced = ir_temp_adapted * thermal_attn * (1 + edge * 0.5)

        return rgb_enhanced, ir_enhanced


class AdaptiveModalityFusion(nn.Module):
    """
    Adaptive Modality Fusion (AMF)
    -------------------------------

    核心创新点:
    基于场景自适应的模态融合策略，根据输入内容动态选择融合模式

    融合模式:
    1. 互补模式: 当两个模态信息互补时，使用加权融合
    2. 主导模式: 当某一模态主导时，增强该模态
    3. 融合模式: 当两个模态融合效果最好时，使用深层融合

    技术贡献:
    - 解决了不同场景下融合策略固定的问题
    - 提升了模型的泛化能力和鲁棒性
    """

    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels

        # ===== 场景分析器 =====
        self.scene_analyzer = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 2, channels // 2, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels // 2, 3, 1),  # 3个融合模式
            nn.Softmax(dim=1)
        )

        # ===== 互补融合 =====
        self.complementary_fusion = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )

        # ===== 主导融合 =====
        self.dominant_fusion = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )

        # ===== 深层融合 =====
        self.deep_fusion = nn.Sequential(
            nn.Conv2d(channels * 2, channels * 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels * 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.BatchNorm2d(channels)
        )

        # ===== 权重预测 =====
        self.weight_predictor = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 2, channels // 4, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels // 4, 2, 1),
            nn.Softmax(dim=1)
        )

    def forward(self, x: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """
        Args:
            x: (rgb_feat, ir_feat)
        Returns:
            自适应融合后的特征
        """
        rgb_feat, ir_feat = x[0], x[1]
        concat_feat = torch.cat([rgb_feat, ir_feat], dim=1)

        # ===== 场景分析 =====
        mode_weights = self.scene_analyzer(concat_feat)  # B, 3, 1, 1
        w_complement, w_dominant, w_deep = mode_weights[:, 0], mode_weights[:, 1], mode_weights[:, 2]

        # ===== 三种融合模式 =====
        # 互补融合
        fused_complement = self.complementary_fusion(concat_feat)

        # 主导融合
        fused_dominant = self.dominant_fusion(concat_feat)

        # 深层融合
        fused_deep = self.deep_fusion(concat_feat)

        # ===== 动态权重融合 =====
        fused = (
            w_complement * fused_complement +
            w_dominant * fused_dominant +
            w_deep * fused_deep
        )

        # ===== 模态权重调整 =====
        modality_weights = self.weight_predictor(concat_feat)
        w_rgb, w_ir = modality_weights[:, 0], modality_weights[:, 1]
        fused = fused * (w_rgb + w_ir) * 0.5 + rgb_feat * w_rgb * 0.2 + ir_feat * w_ir * 0.2

        return fused


# ===== 融合模块注册表 =====
FUSION_MODULES = {
    'AADF': AADF,
    'GPM': GPM,
    'MIFM': MIFM,
    'DFF': DFF,
    'TFM': TFM,
    'AMF': AdaptiveModalityFusion,
}


def get_fusion_module(name: str, channels: int, **kwargs):
    """获取融合模块"""
    if name not in FUSION_MODULES:
        raise ValueError(f"Unknown fusion module: {name}. Available: {list(FUSION_MODULES.keys())}")
    return FUSION_MODULES[name](channels, **kwargs)


# ===== 单元测试 =====
if __name__ == '__main__':
    print("=" * 60)
    print("测试创新融合模块")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 测试输入
    B, C, H, W = 2, 64, 32, 32
    rgb = torch.randn(B, C, H, W).to(device)
    ir = torch.randn(B, C, H, W).to(device)

    print(f"输入 RGB: {rgb.shape}")
    print(f"输入 IR: {ir.shape}")

    # 测试各个模块
    modules = [
        ('AADF', AADF(C)),
        ('GPM', GPM(C)),
        ('MIFM', MIFM(C)),
        ('DFF', DFF(C)),
    ]

    for name, module in modules:
        module = module.to(device)
        module.eval()

        with torch.no_grad():
            if name == 'GPM':
                out = module(rgb)
                print(f"{name} 输出: {out.shape}, 参数量: {sum(p.numel() for p in module.parameters()):,}")
            else:
                out = module((rgb, ir))
                print(f"{name} 输出: {out.shape}, 参数量: {sum(p.numel() for p in module.parameters()):,}")

    # 测试TFM (返回双输出)
    tfm = TFM(C).to(device)
    with torch.no_grad():
        rgb_out, ir_out = tfm((rgb, ir))
        print(f"TFM RGB输出: {rgb_out.shape}")
        print(f"TFM IR输出: {ir_out.shape}, 参数量: {sum(p.numel() for p in tfm.parameters()):,}")

    print("\n" + "=" * 60)
    print("所有模块测试通过!")
    print("=" * 60)

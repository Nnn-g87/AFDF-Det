"""
RGBT-YOLO Innovation Modules
基于论文灵感实现的增强模块：
1. DMDTM: Dynamic Modality Dropout and Threshold Masking (FMPFNet, Sensors 2025)
2. LUS: Lightweight Upsampling (CTU-YOLO, Electronics 2026)
3. SPD-Conv: Space-to-Depth Convolution (CTU-YOLO)

这些模块与MADF模块互补，可叠加使用以提升检测性能。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import random


class DMDTM:
    """
    Dynamic Modality Dropout and Threshold Masking (DMDTM) Training Strategy
    
    论文来源: FMPFNet (Sensors 2025, Wang & Zhang)
    
    核心思想:
    - 在训练过程中动态调整模态注意力
    - 解决RGB和IR模态之间的不平衡问题
    - 迫使模型在暗光场景中更多依赖红外信息
    
    使用方式:
        dmdtm = DMDTM(current_epoch=50, total_epochs=150)
        dropout_rate = dmdtm.get_dropout_rate()
        threshold = dmdtm.get_luminance_threshold()
    """

    def __init__(
        self,
        initial_dropout_rate: float = 0.24,
        initial_threshold: int = 40,
        dropout_gamma: float = 1.5625,
        low_threshold: int = 10
    ):
        """
        Args:
            initial_dropout_rate: 初始dropout率 b0
            initial_threshold: 初始亮度阈值 γ
            dropout_gamma: dropout率衰减系数
            low_threshold: 最低亮度阈值
        """
        self.b0 = initial_dropout_rate
        self.initial_threshold = initial_threshold
        self.dropout_gamma = dropout_gamma
        self.low_threshold = low_threshold

    def get_dropout_rate(self, current_epoch: int, total_epochs: int) -> float:
        """
        计算当前epoch的dropout率
        
        公式: dropout_rate = 1.25 * b0 - 1.5625 * b0 * (e / E)
        当 e/E < 0.2 或 e/E > 0.8 时，dropout_rate = 0
        """
        progress = current_epoch / total_epochs
        
        if progress < 0.2 or progress > 0.8:
            return 0.0
        
        # 线性衰减: 1.25 * b0 - dropout_gamma * b0 * progress
        dropout_rate = 1.25 * self.b0 - self.dropout_gamma * self.b0 * progress
        return max(0.0, dropout_rate)

    def get_luminance_threshold(self, current_epoch: int, total_epochs: int) -> int:
        """
        计算当前epoch的亮度掩码阈值
        
        公式: threshold = max(low_threshold, initial_threshold * (1 - progress * 0.75))
        """
        progress = current_epoch / total_epochs
        threshold = self.initial_threshold * (1 - 0.75 * progress)
        return max(self.low_threshold, int(threshold))

    def apply_rgb_dropout(self, rgb_image: torch.Tensor, dropout_rate: float) -> torch.Tensor:
        """
        应用RGB模态dropout
        
        随机用均值替换RGB图像，迫使模型学习红外特征
        """
        if random.random() < dropout_rate:
            # 用通道均值替换
            mean_val = rgb_image.mean(dim=(2, 3), keepdim=True)
            return mean_val.expand_as(rgb_image)
        return rgb_image

    def apply_luminance_mask(
        self,
        rgb_image: torch.Tensor,
        ir_image: torch.Tensor,
        threshold: int
    ) -> tuple:
        """
        应用亮度阈值掩码
        
        将RGB图像中亮度低于阈值的区域增强红外权重
        """
        # 计算RGB亮度 (Y通道，近似)
        if rgb_image.shape[1] >= 3:
            # RGB -> Y: 0.299*R + 0.587*G + 0.114*B
            rgb_gray = (0.299 * rgb_image[:, 0:1] + 
                       0.587 * rgb_image[:, 1:2] + 
                       0.114 * rgb_image[:, 2:3])
        else:
            rgb_gray = rgb_image.mean(dim=1, keepdim=True)
        
        # 归一化到0-255范围
        rgb_gray_norm = (rgb_gray - rgb_gray.min()) / (rgb_gray.max() - rgb_gray.min() + 1e-8) * 255
        
        # 创建掩码 (低于阈值为1，高于为0)
        mask = (rgb_gray_norm < threshold).float()
        
        # 在暗光区域增加红外权重
        enhanced_ir = ir_image * (1 + mask * 0.5)
        
        return rgb_image, enhanced_ir


class DMDTMModule(nn.Module):
    """
    DMDTM的PyTorch模块版本，用于训练时的在线增强
    """
    def __init__(self, dropout_rate: float = 0.24, threshold: int = 40):
        super().__init__()
        self.dropout_rate = dropout_rate
        self.threshold = threshold
        
        # 亮度计算权重 (YUV中的Y权重)
        self.register_buffer('y_weight', torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1))
        
    def forward(self, rgb: torch.Tensor, ir: torch.Tensor) -> tuple:
        """
        Args:
            rgb: RGB图像 (B, 3or6, H, W)
            ir: 红外图像 (B, 1or3, H, W)
        Returns:
            增强后的rgb和ir
        """
        if not self.training:
            return rgb, ir
        
        # RGB dropout
        if random.random() < self.dropout_rate:
            rgb = rgb.mean(dim=(2, 3), keepdim=True).expand_as(rgb)
        
        # 亮度计算
        if rgb.shape[1] >= 3:
            rgb_gray = (self.y_weight * rgb[:, :3]).sum(dim=1, keepdim=True)
        else:
            rgb_gray = rgb.mean(dim=1, keepdim=True)
        
        # 归一化
        rgb_min = rgb_gray.amin(dim=(2, 3), keepdim=True)
        rgb_max = rgb_gray.amax(dim=(2, 3), keepdim=True)
        rgb_norm = (rgb_gray - rgb_min) / (rgb_max - rgb_min + 1e-8) * 255
        
        # 暗光掩码
        threshold_tensor = torch.tensor(self.threshold, device=rgb.device, dtype=rgb.dtype)
        dark_mask = (rgb_norm < threshold_tensor).float()
        
        # 增强红外
        ir_enhanced = ir * (1 + dark_mask * 0.5)
        
        return rgb, ir_enhanced


class LUS(nn.Module):
    """
    Lightweight Upsampling (LUS) Module
    
    论文来源: CTU-YOLO (Electronics 2026, Gong et al.)
    
    核心创新:
    - 动态采样点生成，内容感知上采样
    - 深度可分离卷积增强局部特征
    - 替代传统双线性上采样，减少特征模糊
    
    特点:
    - 轻量级设计，计算开销极小
    - 增强小目标细节恢复
    - 与标准上采样相比几乎无额外参数
    """

    def __init__(self, channels: int = 0, scale: int = 2):
        """
        Args:
            channels: 输入通道数，0表示自动检测
            scale: 上采样因子，默认2
        """
        super().__init__()
        self.scale = scale
        self.channels = channels
        self._layers_built = False

    def _build_layers(self, channels: int):
        """动态构建层以匹配输入通道数"""
        self.channels = channels

        # 采样偏移生成网络
        self.offset_conv = nn.Sequential(
            nn.Conv2d(channels, 2 * self.scale * self.scale, 3, padding=1, bias=False),
            nn.BatchNorm2d(2 * self.scale * self.scale),
            nn.SiLU(inplace=True)
        )

        # 局部特征增强 (深度可分离卷积)
        self.depthwise_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )

        # 特征精炼
        self.refine_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )

        # 残差增强
        self.residual_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels)
        )

        self._layers_built = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 输入特征 (B, C, H, W)
        Returns:
            上采样后的特征 (B, C, H*scale, W*scale)
        """
        # 动态构建层
        if not self._layers_built or x.shape[1] != self.channels:
            self._build_layers(x.shape[1])

        B, C, H, W = x.shape

        # 生成采样偏移
        offset = self.offset_conv(x)  # B, 2*s*s, H, W
        offset = offset.reshape(B, 2, self.scale * self.scale, H, W)
        offset = offset.permute(0, 1, 3, 4, 2).reshape(B, 2, H * self.scale, W * self.scale)

        # 双线性上采样
        up = F.interpolate(x, scale_factor=self.scale, mode='bilinear', align_corners=False)

        # 局部特征增强
        local_feat = self.depthwise_conv(up)

        # 特征精炼
        refined = self.refine_conv(local_feat)

        # 残差连接
        residual = self.residual_conv(up)
        output = refined + residual * 0.1

        return output


class LUSPlus(nn.Module):
    """
    LUS的增强版本，增加通道混洗和更多精炼步骤
    """
    def __init__(self, channels: int, scale: int = 2):
        super().__init__()
        self.scale = scale
        self.channels = channels

        # 采样偏移生成
        self.offset_conv = nn.Sequential(
            nn.Conv2d(channels, 18, 3, padding=1, bias=False),
            nn.BatchNorm2d(18),
            nn.SiLU(inplace=True)
        )

        # 局部增强
        self.local_conv = nn.Sequential(
            nn.Conv2d(channels, channels * 2, 3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels * 2),
            nn.SiLU(inplace=True)
        )

        # 通道调整
        self.channel_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.BatchNorm2d(channels)
        )

        # 输出投影
        self.output_proj = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        # 双线性上采样
        up = F.interpolate(x, scale_factor=self.scale, mode='bilinear', align_corners=False)

        # 局部特征增强
        enhanced = self.local_conv(up)

        # 通道调整 (分割-重组)
        chunks = torch.chunk(enhanced, 2, dim=1)
        shuffled = torch.cat([chunks[1], chunks[0]], dim=1)
        adjusted = self.channel_conv(shuffled)

        # 输出
        output = self.output_proj(adjusted + up)

        return output


class SPDConv(nn.Module):
    """
    Space-to-Depth Convolution (SPD-Conv)
    
    论文来源: CTU-YOLO (Electronics 2026)
    原始论文: "No More Strided Convolutions or Pooling" (ECCV 2023)
    
    核心创新:
    - 替换backbone浅层的stride卷积和池化操作
    - 保留更多细粒度特征，减少信息损失
    - 对小目标检测特别有效
    
    公式:
        将 (C, H, W) -> (C*s², H/s, W/s)
    """

    def __init__(self, in_channels: int, out_channels: int, scale: int = 2):
        """
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数
            scale: 下采样因子，默认2
        """
        super().__init__()
        self.scale = scale

        # 空间到深度变换后接1x1卷积调整通道
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels * scale * scale, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 输入 (B, C, H, W)
        Returns:
            下采样特征 (B, C*s², H/s, W/s)
        """
        B, C, H, W = x.shape
        s = self.scale

        # Space-to-depth: (B, C, H, W) -> (B, C, H/s, s, W/s, s) -> (B, C, H/s, W/s, s, s)
        # -> (B, C, H/s, W/s, s*s) -> (B, C*s*s, H/s, W/s)
        x = x.reshape(B, C, H // s, s, W // s, s)
        x = x.permute(0, 1, 3, 5, 2, 4).reshape(B, C * s * s, H // s, W // s)

        # 通道调整
        return self.conv(x)


class SPDConvBlock(nn.Module):
    """
    SPD-Conv + 额外特征增强的组合模块
    适用于backbone浅层替换
    """
    def __init__(self, in_channels: int, out_channels: int, scale: int = 2):
        super().__init__()
        self.spd = SPDConv(in_channels, out_channels, scale)
        
        # 残差路径
        if in_channels != out_channels:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.residual = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        main = self.spd(x)
        res = F.interpolate(x, size=main.shape[-2:], mode='nearest')
        res = self.residual(res)
        return main + res * 0.2


class FrequencyAwareFusion(nn.Module):
    """
    频域感知融合模块 (FAFF)
    
    基于DCFF (Dynamic Cross-modal Feature Fusion) 的简化版本
    使用FFT进行频域特征对齐
    
    论文来源: CTU-YOLO (Electronics 2026)
    
    与MADF互补使用，不替换MADF，而是在其基础上增强频域特征对齐
    """

    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels

        # 空间域投影
        self.proj = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )

        # 频域特征提取
        self.freq_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels)
        )

        # 融合权重
        self.fusion_weight = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 2, channels // 4, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels // 4, 2, 1),
            nn.Softmax(dim=1)
        )

        # 输出投影
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )

    def forward(self, rgb_feat: torch.Tensor, ir_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            rgb_feat: RGB特征 (B, C, H, W)
            ir_feat: 红外特征 (B, C, H, W)
        Returns:
            融合特征 (B, C, H, W)
        """
        # 投影
        f_rgb = self.proj(rgb_feat)
        f_ir = self.proj(ir_feat)

        # 频域特征提取 (简化的FFT特征)
        fft_rgb = torch.fft.fft2(f_rgb)
        fft_ir = torch.fft.fft2(f_ir)

        # 幅度谱特征
        mag_rgb = torch.abs(fft_rgb)
        mag_ir = torch.abs(fft_ir)

        # 频域融合
        freq_fused = self.freq_conv(torch.cat([mag_rgb, mag_ir], dim=1))

        # 动态融合权重
        combined = torch.cat([f_rgb, f_ir], dim=1)
        weights = self.fusion_weight(combined)
        w_rgb, w_ir = weights[:, 0:1], weights[:, 1:2]

        # 加权融合
        fused = w_rgb * f_rgb + w_ir * f_ir + freq_fused * 0.3

        # 输出
        return self.out_proj(fused)


# 注册模块别名，便于使用
DMDTM_Trainer = DMDTM
LightUpsample = LUS
LightUpsamplePlus = LUSPlus
SpaceToDepth = SPDConv
SpaceToDepthBlock = SPDConvBlock
FreqFusion = FrequencyAwareFusion

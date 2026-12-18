"""
ICA: Inter-modality Cross-Attention Module
基于 C2Former (IEEE TGRS 2024) 的创新模态交叉注意力校准模块

核心创新:
1. Cross-Attention校准: 通过交叉注意力机制同时完成模态校准和特征融合
   - 以一个模态的Query去匹配另一个模态的Key/Value
   - 最相关的特征点获得最高注意力分数，实现自动对齐
2. Modality Normalization: 解决RGB-IR特征分布不一致问题
   - 将一个模态的特征分布转换到另一个模态的分布空间
3. Adaptive Feature Sampling (AFS): 可变形卷积采样
   - 预测RGB-IR之间的偏移量
   - 根据偏移量采样特征，降低计算复杂度

公式:
Mrgb = Softmax(qir @ kT / sqrt(d))   # RGB对IR的注意力矩阵
Mir = Softmax(qrgb @ kiT / sqrt(d))  # IR对RGB的注意力矩阵
yrgb = W m @ Reshape(Mrgb @ vrgb)    # RGB的互补特征
yir = W n @ Reshape(Mir @ vir)       # IR的互补特征
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ModalityNorm(nn.Module):
    """
    Modality Normalization
    将一个模态的特征分布转换到另一个模态的分布空间
    解决RGB-IR特征分布不一致问题
    """
    def __init__(self, c):
        super().__init__()
        self.c = c
        
        # 预测归一化参数 (从另一个模态获取统计量)
        self.beta_conv = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 1),
        )
        self.gamma_conv = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 1),
        )
        
    def forward(self, x, ref_stats):
        """
        Args:
            x: 要归一化的特征
            ref_stats: 参考模态的统计量 (beta, gamma)
        Returns:
            归一化后的特征
        """
        # Instance Normalization (clamp std to avoid division by zero at small spatial scales)
        mean = x.mean(dim=[2, 3], keepdim=True)
        std = x.std(dim=[2, 3], keepdim=True).clamp(min=1e-4)
        x_norm = (x - mean) / std
        
        # 注入参考统计量
        beta = self.beta_conv(ref_stats)
        gamma = self.gamma_conv(ref_stats)
        
        return x_norm * (gamma + 1) + beta


class ICACrossAttention(nn.Module):
    """
    Inter-modality Cross-Attention
    交叉注意力机制实现模态校准和特征融合
    """
    def __init__(self, c, num_heads=4, sampling_stride=2):
        super().__init__()
        self.c = c
        self.num_heads = num_heads
        self.head_dim = c // num_heads
        self.sampling_stride = sampling_stride
        
        assert c % num_heads == 0, f"c={c} must be divisible by num_heads={num_heads}"
        
        # QKV投影
        self.qkv_rgb = nn.Sequential(
            nn.Conv2d(c, c * 3, 1),
        )
        self.qkv_ir = nn.Sequential(
            nn.Conv2d(c, c * 3, 1),
        )
        
        # 模态归一化
        self.mod_norm_rgb = ModalityNorm(c)
        self.mod_norm_ir = ModalityNorm(c)
        
        # AFS: 自适应特征采样
        self.offset_conv = nn.Sequential(
            nn.Conv2d(c * 2, c, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, 4, 1),  # 2个模态的偏移量
        )
        
        # 注意力输出投影
        self.out_proj_rgb = nn.Sequential(
            nn.Conv2d(c, c, 1),
        )
        self.out_proj_ir = nn.Sequential(
            nn.Conv2d(c, c, 1),
        )
        
        # 互补特征投影
        self.comp_conv = nn.Sequential(
            nn.Conv2d(c, c, 1),
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True),
            nn.Conv2d(c, c, 3, 1, 1),
        )

        # 逐通道交叉注意力
        self.kv_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c * 2, c, 1, groups=2),  # grouped split: 前C给k，后C给v
            nn.SiLU(inplace=True),
            nn.Conv2d(c, c, 1),
        )
        self.q_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, c // 2, 1),  # Q 压缩到 C//2，与 K/V 通道数一致
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(c // 2, c, 1),
        )
        
    def adaptive_sample(self, x, offset):
        """
        可变形卷积采样
        Args:
            x: 特征 (B, C, H, W)
            offset: 偏移量 (B, 2, H, W)
        Returns:
            采样后的特征
        """
        B, C, H, W = x.shape
        
        # 生成网格
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, H, device=x.device),
            torch.linspace(-1, 1, W, device=x.device),
            indexing='ij'
        )
        grid = torch.stack([grid_x, grid_y], dim=0).unsqueeze(0).repeat(B, 1, 1, 1).to(x.dtype)
        
        # 添加偏移
        offset_scaled = offset.to(x.dtype).tanh() * 0.5  # 限制偏移范围
        grid = grid + offset_scaled
        
        # 双线性采样
        x_sampled = F.grid_sample(x, grid.permute(0, 2, 3, 1), mode='bilinear', padding_mode='zeros', align_corners=True)
        
        return x_sampled
    
    def efficient_cross_attention(self, q, kv):
        """
        逐通道交叉注意力: 稳定、简洁、有效
        - kv_attn 用 grouped conv 处理 concat(k,v)，自动 split
        - 全局平均池化消除空间尺寸依赖
        - Sigmoid 注意力，数值稳定无 NaN
        """
        B, C, H, W = q.shape

        # Q 投影: (B, C, H, W) -> (B, C//2, 1, 1)
        q_g = self.q_attn(q)  # (B, C//2, 1, 1)

        # KV 投影: (B, 2C, H, W) -> (B, C, 1, 1)，grouped conv 自动 split
        kv_g = self.kv_attn(kv)  # (B, C, 1, 1)

        # 分割 k, v: 各 C/2 通道
        k, v = kv_g.chunk(2, dim=1)  # 各 (B, C//2, 1, 1)

        # Sigmoid 注意力: 0-1 范围，数值稳定
        attn = (q_g * k).sum(dim=1, keepdim=True).sigmoid()  # (B, 1, 1, 1)

        # 加权输出并广播到空间
        out = (v * attn).expand(B, C // 2, H, W)
        out = self.out_proj(out)  # (B, C, H, W)

        # 残差连接
        out = out + q

        return out

    def cross_attention(self, q, kv):
        return self.efficient_cross_attention(q, kv)
    
    def forward(self, rgb_feat, ir_feat):
        """
        Args:
            rgb_feat: RGB特征 (B, C, H, W)
            ir_feat: 红外特征 (B, C, H, W)
        Returns:
            rgb_comp: RGB的互补特征
            ir_comp: 红外互补特征
        """
        # 1. 预测偏移量用于AFS
        concat_feat = torch.cat([rgb_feat, ir_feat], dim=1)
        offset = self.offset_conv(concat_feat)
        
        # 2. AFS采样
        offset_rgb, offset_ir = offset[:, :2], offset[:, 2:]
        rgb_sampled = self.adaptive_sample(rgb_feat, offset_rgb)
        ir_sampled = self.adaptive_sample(ir_feat, offset_ir)
        
        # 3. 模态归一化
        rgb_norm = self.mod_norm_rgb(rgb_sampled, ir_feat)
        ir_norm = self.mod_norm_ir(ir_sampled, rgb_feat)
        
        # 4. QKV投影
        qrgb, krgb, vrgb = self.qkv_rgb(rgb_norm).chunk(3, dim=1)
        qir, kir, vir = self.qkv_ir(ir_norm).chunk(3, dim=1)
        
        # 5. 交叉注意力: RGB Query with IR K,V
        rgb_comp = self.cross_attention(qrgb, torch.cat([kir, vir], dim=1))
        
        # 6. 交叉注意力: IR Query with RGB K,V
        ir_comp = self.cross_attention(qir, torch.cat([krgb, vrgb], dim=1))
        
        # 7. 互补特征增强
        rgb_comp = self.comp_conv(rgb_comp)
        ir_comp = self.comp_conv(ir_comp)
        
        return rgb_comp, ir_comp


class ICAFusion(nn.Module):
    """
    ICA Fusion Module
    完整的ICA融合模块，直接输出融合特征
    """
    def __init__(self, c1, c2, num_heads=4):
        super().__init__()
        self.c1 = c1
        self.c2 = c2
        
        # 输入投影
        self.rgb_proj = nn.Conv2d(c1, c2, 1) if c1 != c2 else nn.Identity()
        self.ir_proj = nn.Conv2d(c1, c2, 1) if c1 != c2 else nn.Identity()
        
        # ICA
        self.ica = ICACrossAttention(c2, num_heads=num_heads)
        
        # 融合
        self.fusion = nn.Sequential(
            nn.Conv2d(c2 * 2, c2, 1),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True),
            nn.Conv2d(c2, c2, 3, 1, 1),
        )
        
    def forward(self, x):
        """
        Args:
            x: [rgb_feat, ir_feat] 列表
        Returns:
            融合特征
        """
        rgb_feat, ir_feat = x[0], x[1]
        
        # 投影
        rgb_feat = self.rgb_proj(rgb_feat)
        ir_feat = self.ir_proj(ir_feat)
        
        # ICA交叉注意力
        rgb_comp, ir_comp = self.ica(rgb_feat, ir_feat)
        
        # 融合
        fused = self.fusion(torch.cat([rgb_feat + rgb_comp, ir_feat + ir_comp], dim=1))
        
        return fused


class LightICA(nn.Module):
    """
    Lightweight ICA Module
    轻量级版本，减少注意力头数和层数
    """
    def __init__(self, c1, c2):
        super().__init__()
        self.c1 = c1
        self.c2 = c2
        
        # 输入投影
        self.rgb_proj = nn.Conv2d(c1, c2, 1) if c1 != c2 else nn.Identity()
        self.ir_proj = nn.Conv2d(c1, c2, 1) if c1 != c2 else nn.Identity()
        
        # 简化版交叉注意力
        self.cross_attn = nn.Sequential(
            nn.Conv2d(c2 * 2, c2, 1),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True),
            nn.Conv2d(c2, c2, 3, 1, 1, groups=c2 // 8),
        )
        
        # 融合
        self.fusion = nn.Sequential(
            nn.Conv2d(c2 * 2, c2, 1),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True),
        )
        
    def forward(self, x):
        rgb_feat, ir_feat = x[0], x[1]
        
        rgb_feat = self.rgb_proj(rgb_feat)
        ir_feat = self.ir_proj(ir_feat)
        
        # 简单交叉
        cross = self.cross_attn(torch.cat([rgb_feat, ir_feat], dim=1))
        
        # 融合
        fused = self.fusion(torch.cat([rgb_feat + cross, ir_feat + cross], dim=1))
        
        return fused

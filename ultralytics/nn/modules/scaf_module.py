import torch
import torch.nn as nn
import torch.nn.functional as F
from .conv import Conv, autopad


class MS_CAM(nn.Module):
    """
    Multi-Scale Channel Attention Module (MS-CAM).
    Conducts channel attention at both local and global spatial scales.
    This is a key component in SSIAF and SCSF for multi-spectral feature refinement.

    Paper: MS-CAM (Multi-Scale Channel Attention Module)
    """

class MS_CAM(nn.Module):
    """
    Multi-Scale Channel Attention Module (MS-CAM).
    Conducts channel attention at both local and global spatial scales.
    This is a key component in SSIAF and SCSF for multi-spectral feature refinement.

    Paper: MS-CAM (Multi-Scale Channel Attention Module)
    """

    def __init__(self, channels, reduction=4):
        super().__init__()
        self.channels = channels
        inter_c = max(channels // reduction, 8)

        # Local branch: standard conv for local spatial refinement, preserves channels
        self.local_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1, bias=False),
        )

        # Global branch: GAP + 1x1 conv for global channel relationships
        self.global_conv = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, inter_c, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_c, channels, 1, bias=False),
        )

        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x):
        """
        Args:
            x: Input feature map (B, C, H, W)
        Returns:
            Refined feature map with multi-scale channel attention
        """
        # Local branch: local spatial refinement
        w_local = self.local_conv(x)
        # Global branch: compresses spatially then expands to per-channel weights
        w_global = self.global_conv(x)  # (B, C, 1, 1)

        # Combine local and global channel attention
        w = torch.sigmoid(self.bn(w_local + w_global))
        return x * w


class ECA(nn.Module):
    """
    Efficient Channel Attention (ECA).

    Uses 1D convolution to model local cross-channel interaction
    with adaptive kernel size based on channel count, avoiding
    dimensionality reduction.

    Paper: ECA-Net (Efficient Channel Attention)
    """

    def __init__(self, channels, gamma=2, b=1):
        super().__init__()
        self.channels = channels

        # Adaptive kernel size based on channel count
        kernel_size = max(3, int((torch.log2(torch.tensor(channels, dtype=torch.float32)) + b) / gamma) * 2 + 1)
        kernel_size = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
        kernel_size = min(kernel_size, 15)  # Cap at 15 to keep efficiency

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size,
                               padding=(kernel_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        Args:
            x: Input feature map (B, C, H, W)
        Returns:
            Channel-attended feature map
        """
        # Global average pooling
        y = self.avg_pool(x)  # (B, C, 1, 1)
        y = y.squeeze(-1).transpose(-1, -2)  # (B, 1, C)
        # 1D conv for local cross-channel interaction
        y = self.conv(y)  # (B, 1, C)
        y = y.transpose(-1, -2).unsqueeze(-1)  # (B, C, 1, 1)
        # Sigmoid gating
        y = self.sigmoid(y)
        return x * y.expand_as(x)


class SCAB(nn.Module):
    """
    Spatial-Channel Collaborative Attention Block (SCAB).

    Core component of SCSF. Composed of two parallel branches:
    1. MS branch: Multi-scale depthwise separable convolutions (3x3, 5x5, 7x7)
       for spatial context at multiple receptive fields.
    2. ECA branch: Efficient channel attention for channel-wise recalibration.

    The outputs of both branches are concatenated and then spatially attended
    to produce a collaborative spatial-channel attention map.

    This replaces the traditional SE/CBAM attention in a multi-spectral context.
    """

    def __init__(self, channels):
        super().__init__()
        self.channels = channels

        # MS Branch: Multi-scale depthwise separable convolutions with element-wise sum
        # (memory-efficient: no intermediate concatenation of 3C channels)
        self.ms_conv1 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.ms_bn1 = nn.BatchNorm2d(channels)
        self.ms_conv2 = nn.Conv2d(channels, channels, 5, padding=2, groups=channels, bias=False)
        self.ms_bn2 = nn.BatchNorm2d(channels)
        self.ms_conv3 = nn.Conv2d(channels, channels, 7, padding=3, groups=channels, bias=False)
        self.ms_bn3 = nn.BatchNorm2d(channels)

        # ECA Branch: Efficient channel attention
        self.eca = ECA(channels)

        # Collaborative attention fusion
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, 1, 1),
            nn.Sigmoid()
        )

        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x):
        """
        Args:
            x: Input feature map (B, C, H, W)
        Returns:
            Refined feature map with spatial-channel collaborative attention
        """
        # MS Branch: multi-scale spatial context (element-wise sum, memory efficient)
        ms1 = self.ms_bn1(self.ms_conv1(x))
        ms2 = self.ms_bn2(self.ms_conv2(x))
        ms3 = self.ms_bn3(self.ms_conv3(x))
        ms_out = (ms1 + ms2 + ms3) * 0.3333  # (B, C, H, W) average of multi-scale features

        # ECA Branch: channel attention
        eca_out = self.eca(x)  # (B, C, H, W) channel-refined

        # Collaborative fusion: combine MS and ECA branches
        collaborative = torch.cat([ms_out, eca_out], dim=1)
        sc_attn = self.fuse_conv(collaborative)  # (B, 1, H, W) collaborative attention

        # Apply attention and add residual
        out = x * sc_attn
        out = self.bn(out)
        return out + x * 0.1  # residual connection


class SCSF(nn.Module):
    """
    Spatial-Channel Synergistic Fusion (SCSF) module.

    Located in the Neck, replaces simple Concat + FullPAD_Tunnel operations.
    Uses a C3-like CSP structure with SCAB as the core computing unit.

    The SCSF module synergistically fuses multi-scale spatial details and
    channel semantics, which is particularly important for RGBT detection where:
    - RGB provides spatial texture details
    - IR provides thermal/semantic information
    - Different scales capture objects of different sizes

    The C3-like structure provides a residual path while SCAB performs
    fine-grained spatial-channel modulation.
    """

    def __init__(self, c1, c2, n=1, shortcut=False):
        """
        Args:
            c1: Sum of input channels from concatenated features
            c2: Output channels
            n: Number of SCAB blocks to stack
            shortcut: Whether to use residual connection
        """
        super().__init__()
        self.c = c2 // 2
        self.cv1 = Conv(c1, self.c, 1, 1)
        self.cv2 = Conv(c1, self.c, 1, 1)

        # Stack of SCAB blocks in the bottleneck
        self.m = nn.ModuleList(SCAB(self.c) for _ in range(n))

        # Output projection
        self.cv3 = Conv(self.c * 2, c2, 1)
        self.shortcut = shortcut and c1 == c2

    def forward(self, x):
        """
        Args:
            x: List of feature maps from different scales/branches, or a single tensor
        Returns:
            Fused feature map with spatial-channel synergistic attention
        """
        if isinstance(x, list) or isinstance(x, tuple):
            x = torch.cat(x, dim=1)

        # C3-like structure: split input channels
        # Branch A: process through bottleneck (SCAB blocks)
        # Branch B: direct shortcut
        a = self.cv1(x)  # (B, c, H, W) main branch
        b = self.cv2(x)  # (B, c, H, W) shortcut branch

        # Process main branch through SCAB blocks
        for blk in self.m:
            a = blk(a)

        # Residual connection if enabled
        if self.shortcut:
            a = a + b

        # Concatenate and project to output
        out = torch.cat([a, b], dim=1)
        return self.cv3(out)


class SGDSStem(nn.Module):
    """
    Spectral Gated Downsampling Stem (SGDS).

    Innovation Module 1 from SG-YOLO paper, adapted for RGBT input.

    Core Problem: For multi-spectral (RGBT) input, early convolution
    immediately mixes all channels, losing spectral specificity.
    This is especially problematic when RGB channels are dim/dark
    while IR is informative.

    Solution: SGDS applies spectral decoupling + adaptive recalibration:
    1. Two layers of grouped depthwise convolution (groups=N) with stride=2
       to downsample while keeping each spectral band (R, G, B, I) processing
       independent in early layers.
    2. A spectral gate (GAP + bottleneck 1x1 convs + Sigmoid) generates
       per-channel weights to adaptively recalibrate spectral responses.

    Key insight for RGBT: The grouped convolution preserves each modality's
    unique frequency response characteristics before fusion, enabling the
    network to learn what to keep/suppress from each band.

    Args:
        c1: Input channels (4 for RGBT: RGB 3 + IR 1)
        c2: Output channels after downsampling
    """

    def __init__(self, c1, c2):
        super().__init__()
        self.c1 = c1
        self.c2 = c2
        self.groups = c1  # groups = number of input channels (4 for RGBT)

        # Spectral decoupling: grouped depthwise conv for spectral independence
        self.grouped_conv1 = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, stride=2, padding=1, groups=self.groups, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, groups=self.groups, bias=False),
            nn.BatchNorm2d(c2),
        )

        # Spectral gate: generates adaptive per-channel recalibration weights
        # Note: no BatchNorm after AvgPool (causes issues with batch=1 at 1x1 spatial size)
        self.spectral_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c2, c2 // 4, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(c2 // 4, c2, 1, bias=False),
            nn.Sigmoid()
        )

        # Fusion: combines grouped features + residual from strided pooling
        self.fusion = nn.Sequential(
            nn.Conv2d(c2, c2, 1, bias=False),
            nn.BatchNorm2d(c2),
        )

        # Skip connection with strided pooling to match dimensions
        self.skip = nn.Sequential(
            nn.AvgPool2d(kernel_size=4, stride=4),
            nn.Conv2d(c1, c2, 1),
        )

    def forward(self, x):
        """
        Args:
            x: 4-channel input (B, 4, H, W) - [R, G, B, I]
            or a tuple (original_4ch, ...) from previous SGDSStem output.
        Returns:
            A tuple (original_4ch_tensor, downsampled_gated_feature_map).
            - Element 0: original 4ch input (B, 4, H, W) for downstream SilenceChannel.
            - Element 1: downsampled gated feature (B, c2, H/4, W/4) for main branch.
        """
        # Handle tuple input (from previous SGDSStem output)
        if isinstance(x, tuple):
            original = x[0]  # Preserve the original 4ch input through the chain
        else:
            original = x

        # Grouped downsampling - preserves spectral decoupling
        feat = self.grouped_conv1(original)

        # Spectral gate: generates per-channel weights
        gate = self.spectral_gate(feat)

        # Apply gating
        gated = feat * gate

        # Fusion
        out = self.fusion(gated)

        # Residual from skip
        skip_feat = self.skip(original)
        out = out + skip_feat

        return (original, out)


class SSIAF(nn.Module):
    """
    Spectral-Spatial Iterative Attentional Fusion (SSIAF).

    Innovation Module 2 from SG-YOLO paper, adapted for RGBT.

    Core Problem: In multi-spectral detection, simple residual structures
    (like C3K2) with single-pass attention fail to capture the complex
    spectral-spatial correlations. Both local texture (RGB) and global
    thermal patterns (IR) need iterative refinement.

    Solution: SSIAF uses iAFF (iterative Attentional Feature Fusion) + MS-CAM
    to perform two rounds of attention refinement:

    Round 1: CBS + depthwise separable conv → first MS-CAM attention → fusion
    Round 2: Take Round 1 result → second MS-CAM → further refinement

    This "iterative" approach progressively refines features rather than
    doing a single attention pass, which is crucial for small objects
    where initial features may be weak.

    The module also naturally handles RGBT by processing all spectral
    channels through MS-CAM's multi-scale channel attention.

    Args:
        c1: Input channels
        c2: Output channels
    """

    def __init__(self, c1, c2, c_mid=None):
        super().__init__()
        self.c1 = c1
        self.c2 = c2

        # c_mid: intermediate channel count for the conv branch.
        # Must be based on c1 (input channels), NOT c2 (output channels).
        # If None, compute from c1 to ensure correct channel flow.
        if c_mid is None:
            c_mid = max(c1 // 2, 8)
        c_mid = max(c_mid, 8)

        # Conv branch: CBS + depthwise separable convolution
        self.conv_branch = nn.Sequential(
            nn.Conv2d(c1, c_mid, 1, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_mid, c_mid, 3, padding=1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Output projection
        self.out_conv = nn.Sequential(
            nn.Conv2d(c_mid + c1, c2, 1, bias=False),
            nn.BatchNorm2d(c2),
        )

        # MS-CAM for iterative refinement (used twice)
        self.mscam1 = MS_CAM(c_mid, reduction=4)
        self.mscam2 = MS_CAM(c2, reduction=4)

        # Skip connection projection if channel mismatch
        self.skip_conv = nn.Conv2d(c1, c2, 1) if c1 != c2 else nn.Identity()

    def forward(self, x):
        """
        Args:
            x: Input feature map (B, C, H, W)
        Returns:
            Iteratively refined feature map
        """
        # Skip connection
        skip = self.skip_conv(x)

        # Conv branch
        conv_feat = self.conv_branch(x)  # (B, c_mid, H, W)

        # Round 1: MS-CAM on conv features
        conv_refined = self.mscam1(conv_feat)

        # First fusion: combine original conv branch with refined conv branch
        fused1 = conv_feat + conv_refined  # residual in feature space

        # Concatenate with original input features
        concat1 = torch.cat([fused1, x], dim=1)
        out1 = self.out_conv(concat1)  # (B, c2, H, W)

        # Round 2: Second MS-CAM iteration for further refinement
        out2 = self.mscam2(out1)

        # Final output with residual
        out = out2 + skip * 0.5

        return out

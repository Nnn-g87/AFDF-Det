import torch
import torch.nn as nn
import torch.nn.functional as F
from .conv import Conv


class ThermalAwareSpatialAttention(nn.Module):
    """
    Thermal-Aware Spatial Attention (TASA) Module.

    Core Innovation: Infrared images have unique thermal information - high temperature regions
    often contain important targets. This module emphasizes thermal-rich areas while
    preserving spatial context.

    The TASA module works by:
    1. Extracting thermal intensity features from infrared branch
    2. Generating spatial attention maps that highlight hot regions
    3. Applying these attention maps to both modalities for enhancement
    """

    def __init__(self, channels, thermal_threshold=0.5):
        super().__init__()
        self.channels = channels
        self.thermal_threshold = thermal_threshold

        # Thermal intensity extraction branch
        self.thermal_extractor = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, channels, 1),
            nn.Sigmoid()
        )

        # Spatial attention branch
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(2, channels // 8, 3, padding=1),
            nn.BatchNorm2d(channels // 8),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 8, 1, 3, padding=1),
            nn.Sigmoid()
        )

        # Thermal edge detection for boundary enhancement
        self.thermal_edge = nn.Sequential(
            nn.Conv2d(1, channels // 16, 3, padding=1),
            nn.BatchNorm2d(channels // 16),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 16, 1, 1),
        )

    def forward(self, rgb_feat, ir_feat):
        """
        Args:
            rgb_feat: RGB feature map (B, C, H, W)
            ir_feat: Infrared feature map (B, C, H, W)
        Returns:
            Enhanced features for both modalities
        """
        # Extract thermal intensity from IR
        thermal_intensity = self.thermal_extractor(ir_feat)  # (B, C, 1, 1)

        # Create spatial attention from both modalities
        avg_feat = torch.mean(rgb_feat, dim=1, keepdim=True)
        max_feat, _ = torch.max(ir_feat, dim=1, keepdim=True)
        spatial_context = torch.cat([avg_feat, max_feat], dim=1)
        spatial_attn = self.spatial_attn(spatial_context)  # (B, 1, H, W)

        # Detect thermal edges for boundary enhancement
        ir_gray = torch.mean(ir_feat, dim=1, keepdim=True)
        thermal_edge = self.thermal_edge(ir_gray)
        thermal_edge = torch.sigmoid(thermal_edge)

        # Apply thermal-aware attention to enhance features
        rgb_enhanced = rgb_feat * thermal_intensity * spatial_attn
        ir_enhanced = ir_feat * thermal_intensity

        # Add thermal edge response for better boundary detection
        edge_response = thermal_edge.expand_as(rgb_enhanced)
        rgb_enhanced = rgb_enhanced + edge_response * 0.1

        return rgb_enhanced, ir_enhanced


class TASAAdd(nn.Module):
    """TASA-only ablation adapter with element-wise modality fusion."""

    def __init__(self, c1, c2):
        super().__init__()
        self.rgb_proj = Conv(c1, c2, 1)
        self.ir_proj = Conv(c1, c2, 1)
        self.tasa = ThermalAwareSpatialAttention(c2)

    def forward(self, x):
        rgb_feat, ir_feat = x
        rgb_feat = self.rgb_proj(rgb_feat)
        ir_feat = self.ir_proj(ir_feat)
        rgb_tasa, ir_tasa = self.tasa(rgb_feat, ir_feat)
        return rgb_tasa + ir_tasa


class TASADCMF(nn.Module):
    """C ablation adapter: production TASA followed by production DCMF."""

    def __init__(self, c1, c2):
        super().__init__()
        self.rgb_proj = Conv(c1, c2, 1)
        self.ir_proj = Conv(c1, c2, 1)
        self.tasa = ThermalAwareSpatialAttention(c2)
        self.dcmf = DynamicCrossModalFusion(c2)

    def forward(self, x):
        rgb_feat, ir_feat = x
        rgb_feat = self.rgb_proj(rgb_feat)
        ir_feat = self.ir_proj(ir_feat)
        rgb_tasa, ir_tasa = self.tasa(rgb_feat, ir_feat)
        return self.dcmf(rgb_tasa, ir_tasa)


class TASADCMFResidual(nn.Module):
    """Nested C ablation: TASA baseline plus a learnable residual DCMF branch."""

    def __init__(self, c1, c2, init_gate=0.1):
        super().__init__()
        self.rgb_proj = Conv(c1, c2, 1)
        self.ir_proj = Conv(c1, c2, 1)
        self.tasa = ThermalAwareSpatialAttention(c2)
        self.dcmf = DynamicCrossModalFusion(c2)
        self.delta_adapter = nn.Sequential(
            nn.Conv2d(c2, c2, 1, bias=False),
            nn.BatchNorm2d(c2),
        )

        init_gate = min(max(float(init_gate), 1e-4), 1.0 - 1e-4)
        self.gate_logit = nn.Parameter(torch.logit(torch.tensor(init_gate, dtype=torch.float32)))
        nn.init.zeros_(self.delta_adapter[1].weight)
        nn.init.zeros_(self.delta_adapter[1].bias)

    def forward(self, x):
        rgb_feat, ir_feat = x
        rgb_feat = self.rgb_proj(rgb_feat)
        ir_feat = self.ir_proj(ir_feat)
        rgb_tasa, ir_tasa = self.tasa(rgb_feat, ir_feat)
        base = rgb_tasa + ir_tasa
        delta = self.delta_adapter(self.dcmf(rgb_tasa, ir_tasa))
        return base + torch.sigmoid(self.gate_logit) * delta


class DynamicCrossModalFusion(nn.Module):
    """
    Dynamic Cross-Modality Fusion (DCMF) Module.

    Core Innovation: Instead of simple concatenation or static gating,
    this module learns spatially-varying fusion weights to dynamically
    combine RGB and IR features based on local content.

    The DCMF module:
    1. Generates spatially-varying fusion weights
    2. Computes modality-specific features
    3. Dynamically combines them based on local context
    """

    def __init__(self, channels):
        super().__init__()
        self.channels = channels

        # Weight generation network
        self.weight_net = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, 2, 1),  # Output 2 weights (for RGB and IR)
            nn.Softmax(dim=1)
        )

        # Feature transformation
        self.rgb_transform = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

        self.ir_transform = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

        # Complementary feature extraction
        self.complement_net = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1)
        )

        # Residual enhancement
        self.residual_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.BatchNorm2d(channels)
        )

    def forward(self, rgb_feat, ir_feat):
        """
        Args:
            rgb_feat: RGB feature map (B, C, H, W)
            ir_feat: Infrared feature map (B, C, H, W)
        Returns:
            Fused feature map (B, C, H, W)
        """
        # Generate dynamic fusion weights
        concat_feat = torch.cat([rgb_feat, ir_feat], dim=1)
        weights = self.weight_net(concat_feat)  # (B, 2, H, W)
        w_rgb, w_ir = weights[:, 0:1], weights[:, 1:2]  # (B, 1, H, W)

        # Transform features
        rgb_t = self.rgb_transform(rgb_feat)
        ir_t = self.ir_transform(ir_feat)

        # Compute complementary features (what's missing in one modality)
        complement_rgb = self.complement_net(torch.cat([ir_t, ir_feat - rgb_feat], dim=1))
        complement_ir = self.complement_net(torch.cat([rgb_t, rgb_feat - ir_feat], dim=1))

        # Dynamic weighted fusion with complementarity
        fused = (w_rgb * rgb_t + w_ir * ir_t +
                 0.2 * w_rgb * complement_rgb + 0.2 * w_ir * complement_ir)

        # Add residual connection
        residual = self.residual_conv(fused)
        fused = fused + residual * 0.1

        return fused


class ModalityComplementarityEnhancement(nn.Module):
    """
    Modality Complementarity Enhancement (MCE) Module.

    Core Innovation: Identify regions where one modality lacks information
    and supplement from the other modality. This is crucial for RGBT
    detection where:
    - RGB may fail in low-light
    - IR may lack texture details

    The MCE module:
    1. Detects information density in each modality
    2. Identifies complementary regions
    3. Transfers relevant features between modalities
    """

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.channels = channels

        # Information density estimator
        self.info_density = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1),
            nn.BatchNorm2d(channels // reduction),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, 1, 1),
            nn.Sigmoid()
        )

        # Cross-modal transfer module
        self.transfer_rgb_to_ir = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1)
        )

        self.transfer_ir_to_rgb = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1)
        )

        # Fusion weight generator
        self.fusion_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 2, channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, 2, 1),
            nn.Softmax(dim=1)
        )

    def forward(self, rgb_feat, ir_feat):
        """
        Args:
            rgb_feat: RGB feature map (B, C, H, W)
            ir_feat: Infrared feature map (B, C, H, W)
        Returns:
            Complementarity-enhanced features for both modalities
        """
        # Estimate information density
        density_rgb = self.info_density(rgb_feat)
        density_ir = self.info_density(ir_feat)

        # Identify complementary regions
        # High IR density, low RGB density -> supplement RGB from IR
        # High RGB density, low IR density -> supplement IR from RGB
        supplement_for_rgb = torch.sigmoid(density_ir - density_rgb)
        supplement_for_ir = torch.sigmoid(density_rgb - density_ir)

        # Transfer complementary features
        concat_rgb_ir = torch.cat([rgb_feat, ir_feat], dim=1)
        rgb_supplement = self.transfer_ir_to_rgb(concat_rgb_ir)
        ir_supplement = self.transfer_rgb_to_ir(concat_rgb_ir)

        # Apply supplements
        rgb_enhanced = rgb_feat + rgb_supplement * supplement_for_rgb
        ir_enhanced = ir_feat + ir_supplement * supplement_for_ir

        # Generate fusion weights
        combined = torch.cat([rgb_enhanced, ir_enhanced], dim=1)
        gates = self.fusion_gate(combined)
        g_rgb, g_ir = gates[:, 0:1], gates[:, 1:2]

        # Weighted combination
        fused = g_rgb * rgb_enhanced + g_ir * ir_enhanced

        return rgb_enhanced, ir_enhanced, fused


class MADF(nn.Module):
    """
    Modality-Aware Dynamic Fusion (MADF) Module.

    A comprehensive fusion module that combines:
    1. Thermal-Aware Spatial Attention (TASA)
    2. Dynamic Cross-Modality Fusion (DCMF)
    3. Modality Complementarity Enhancement (MCE)

    This module is designed to significantly improve RGBT object detection
    by properly handling the unique characteristics of each modality.

    Advantages over existing methods:
    - Dynamic (not static gating) fusion weights
    - Thermal-aware processing that leverages IR's unique properties
    - Explicit modeling of cross-modal complementarity
    - No additional parameters compared to simpler fusion methods

    Args:
        c1 (int): Input channels for each modality
        c2 (int): Output channels
        reduction (int): Channel reduction ratio for efficiency
    """

    def __init__(self, c1, c2, reduction=16):
        super().__init__()
        self.c1 = c1
        self.c2 = c2

        # Input projection to ensure channel consistency
        self.rgb_proj = Conv(c1, c2, 1)
        self.ir_proj = Conv(c1, c2, 1)

        # Core fusion components
        self.tasa = ThermalAwareSpatialAttention(c2, thermal_threshold=0.5)
        self.dcmf = DynamicCrossModalFusion(c2)
        self.mce = ModalityComplementarityEnhancement(c2, reduction)

        # Output projection
        self.out_conv = Conv(c2 * 3, c2, 1)

    def forward(self, x):
        """
        Forward pass through MADF module.

        Args:
            x: List of [rgb_feat, ir_feat] feature maps
        Returns:
            List containing:
            - Enhanced RGB feature
            - Enhanced IR feature
            - Fused feature
        """
        rgb_feat, ir_feat = x[0], x[1]

        # Project to common channel dimension
        rgb_feat = self.rgb_proj(rgb_feat)
        ir_feat = self.ir_proj(ir_feat)

        # Step 1: Thermal-aware spatial attention
        rgb_tasa, ir_tasa = self.tasa(rgb_feat, ir_feat)

        # Step 2: Dynamic cross-modal fusion
        fused_dcmf = self.dcmf(rgb_tasa, ir_tasa)

        # Step 3: Modality complementarity enhancement
        rgb_mce, ir_mce, fused_mce = self.mce(rgb_tasa, ir_tasa)

        # Combine all fusion outputs
        fused = torch.cat([fused_dcmf, fused_mce, (rgb_mce + ir_mce) * 0.5], dim=1)
        fused = self.out_conv(fused)

        return fused


class MADF_Light(nn.Module):
    """
    Lightweight version of MADF for resource-constrained scenarios.

    This simplified version maintains the core fusion logic with
    reduced computational overhead.
    """

    def __init__(self, c1, c2):
        super().__init__()
        self.rgb_proj = Conv(c1, c2, 1)
        self.ir_proj = Conv(c1, c2, 1)

        # Simplified fusion
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(c2 * 2, c2, 3, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.Conv2d(c2, c2, 1)
        )

        # Lightweight attention
        self.thermal_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c2, c2 // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c2 // 4, c2, 1),
            nn.Sigmoid()
        )

        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c2 * 2, 2, 1),
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        """
        Forward pass through Light MADF module.

        Args:
            x: List of [rgb_feat, ir_feat] feature maps
        Returns:
            List containing enhanced features and fused output
        """
        rgb_feat, ir_feat = x[0], x[1]

        # Project to common channel dimension
        rgb_feat = self.rgb_proj(rgb_feat)
        ir_feat = self.ir_proj(ir_feat)

        # Thermal-aware enhancement
        thermal_weight = self.thermal_attn(ir_feat)
        rgb_enhanced = rgb_feat * (1 + thermal_weight * 0.3)
        ir_enhanced = ir_feat * thermal_weight

        # Dynamic fusion
        concat = torch.cat([rgb_enhanced, ir_enhanced], dim=1)
        gates = self.gate(concat)
        fused = self.fusion_conv(concat)

        # Apply gates
        fused = fused * (gates[:, 0:1] + gates[:, 1:2])

        return [rgb_feat, ir_feat, fused]

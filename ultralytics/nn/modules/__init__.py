# Ultralytics 馃殌 AGPL-3.0 License - https://ultralytics.com/license
"""
Ultralytics modules.

Example:
    Visualize a module with Netron.
    ```python
    from ultralytics.nn.modules import *
    import torch
    import os

    x = torch.ones(1, 128, 40, 40)
    m = Conv(128, 128)
    f = f"{m._get_name()}.onnx"
    torch.onnx.export(m, x, f)
    os.system(f"onnxslim {f} {f} && open {f}")  # pip install onnxslim
    ```
"""

import torch.nn as nn

from .block import (
    C1,
    C2,
    C2PSA,
    C3,
    C3TR,
    CIB,
    DFL,
    ELAN1,ELAN_t,ELAN_H,ELAN,SPPCSPCSIM,SPPCSPC,MP_2,MP_1,YOLOv4_BottleneckCSP,YOLOv4_Bottleneck,
    PSA,CrossAttentionShared, CrossMLCA , TensorSelector,CrossMLCAv2,DeepDiverseBranchBlock,RecursionDiverseBranchBlock,
    C3k2_DeepDBB,C3k2_DBB,C3k2_WDBB,C2f_DeepDBB,C2f_WDBB,C2f_DBB,C3k_RDBB,C2f_RDBB,C3k2_RDBB,A2C2f,
    ConvNormLayer, BasicBlock, BottleNeck,Blocks,
    GPT,Add2,Add,CrossTransformerFusion,
    MANet, HyperComputeModule, MANet_FasterBlock, MANet_FasterCGLU, MANet_Star,
    CrossC2f ,  CrossC3k2,
    CBH , ES_Bottleneck, DWConvblock,ADD,
    SPP,
    SPPELAN,
    SPPF,
    AConv,
    ADown,
    Attention,
    BNContrastiveHead,
    Bottleneck,
    BottleneckCSP,
    C2f,
    C2fAttn,
    C2fCIB,
    C2fPSA,
    C3Ghost,
    C3k2,
    C3x,
    CBFuse,
    CBLinear,
    ContrastiveHead,
    GhostBottleneck,
    HGBlock,
    HGStem,
    ImagePoolingAttn,
    Proto,
    RepC3,
    RepNCSPELAN4,
    RepVGGDW,
    ResNetLayer,
    SCDown,
    TorchVision,
)
from .conv import (
    CBAM,
    ChannelAttention,
    Concat,
    Conv,
    Conv2,
    ConvTranspose,
    DWConv,
    DWConvTranspose2d,
    Focus,
    GhostConv,
    Index,
    LightConv,
    RepConv,
    SpatialAttention,Silence,SilenceChannel,ChannelToNumber,NumberToChannel,ZeroConv2d,ZeroConv1d,
    TransformerFusionBlock, NiNfusion,

)

from .rep_block import  DiverseBranchBlock, WideDiverseBranchBlock, DeepDiverseBranchBlock,FeaturePyramidAggregationAttention,SilenceLayer

from .madf_module import MADF, MADF_Light, TASAAdd, TASADCMF, TASADCMFResidual, ThermalAwareSpatialAttention, DynamicCrossModalFusion, ModalityComplementarityEnhancement

# 瀵煎叆FRM妯″潡
from .frm_module import FRM, FRMSimple, FRMFusion, FRMBeforeMADF

# 瀵煎叆SME灏忕洰鏍囧寮烘ā鍧?from .sme_module import SMECtxBlock, SMEChannelAttention, SMESpatialAttention, SMEFeatureFusion, SMEBlock, SMEModule

# 瀵煎叆楂樼骇铻嶅悎妯″潡 (SCI璁烘枃鍒涙柊)
from .advanced_fusion import AADF, GPM, MIFM, DFF, TFM, AdaptiveModalityFusion

# 瀵煎叆DGC-Mamba铻嶅悎妯″潡 (MambaRefine-YOLO鍒涙柊)
# from .dgcmamba_module import DGCMambaFusion, LightDGCModule

# 瀵煎叆ICA浜ゅ弶娉ㄦ剰鍔涙牎鍑嗘ā鍧?(C2Former鍒涙柊)
from .ica_module import ICAFusion, LightICA
from .tarf_module import TARF

# 瀵煎叆HFAN Neck澧炲己妯″潡 (MambaRefine-YOLO鍒涙柊)
# from .hfan_module import HFANNeck, AdaptiveScaleFusionBlock, RefineThenFuse

# 瀵煎叆DecomNet鍜孧utualAlign妯″潡 (RGFNet鍒涙柊)
# from .decom_module import DecomNet, DecomNetPlus, DecomNetWrapper, ReflectanceFusion, MutualAlign, MutualAlignLite, MutualAlignChain, MutualAlignFuse, DeformableConv2d

from .head import OBB, Classify, Detect, Pose, RTDETRDecoder, Segment, WorldDetect, v10Detect, DetectDeepDBB, DetectWDBB,DetectV8,DetectAux,Detect_LSCD, Segment_LSCD, Pose_LSCD, OBB_LSCD
from .transformer import (
    AIFI,
    MLP,
    DeformableTransformerDecoder,
    DeformableTransformerDecoderLayer,
    LayerNorm2d,
    MLPBlock,
    MSDeformAttn,
    TransformerBlock,
    TransformerEncoderLayer,
    TransformerLayer,
)

__all__ = (
    "Conv",
    "Conv2",
    "LightConv",
    "RepConv",
    "DWConv",
    "DWConvTranspose2d",
    "ConvTranspose",
    "Focus",
    "GhostConv",
    "ChannelAttention",
    "SpatialAttention",
    "CBAM",
    "Concat",
    "TransformerLayer",
    "TransformerBlock",
    "MLPBlock",
    "LayerNorm2d",
    "DFL",
    "HGBlock",
    "HGStem",
    "SPP",
    "SPPF",
    "C1",
    "C2",
    "C3",
    "C2f",
    "C3k2",
    "SCDown",
    "C2fPSA",
    "C2PSA",
    "C2fAttn",
    "C3x",
    "C3TR",
    "C3Ghost",
    "GhostBottleneck",
    "Bottleneck",
    "BottleneckCSP",
    "Proto",
    "Detect",'DetectAux',
    "Segment",
    "Pose",
    "Classify",
    "TransformerEncoderLayer",
    "RepC3",
    "RTDETRDecoder",
    "AIFI",
    "DeformableTransformerDecoder",
    "DeformableTransformerDecoderLayer",
    "MSDeformAttn",
    "MLP",
    "ResNetLayer",
    "OBB",
    "WorldDetect",
    "v10Detect",
    "ImagePoolingAttn",
    "ContrastiveHead",
    "BNContrastiveHead",
    "RepNCSPELAN4",
    "ADown",
    "SPPELAN",
    "CBFuse",
    "CBLinear",
    "AConv",
    "ELAN1","ELAN","ELAN_H",'MP_1','MP_2','ELAN_t','SPPCSPCSIM','SPPCSPC',
    "RepVGGDW",
    "CIB",
    "C2fCIB",
    "Attention",
    "PSA",
    "TorchVision",
    "Index", 'Silence','SilenceChannel','ChannelToNumber','NumberToChannel', 'ZeroConv1d','ZeroConv2d',
    'DiverseBranchBlock', 'WideDiverseBranchBlock', 'DeepDiverseBranchBlock','FeaturePyramidAggregationAttention','SilenceLayer',
    "CrossAttentionShared","CrossMLCA","TensorSelector","CrossMLCAv2",'YOLOv4_BottleneckCSP','YOLOv4_Bottleneck',
    'DiverseBranchBlock', 'WideDiverseBranchBlock', 'DeepDiverseBranchBlock','FeaturePyramidAggregationAttention',
    "C3k2_DeepDBB","C3k2_DBB","C3k2_WDBB",'C2f_DeepDBB','C2f_WDBB','C2f_DBB','C3k_RDBB','C2f_RDBB','C3k2_RDBB','A2C2f',
    'ConvNormLayer', 'BasicBlock', 'BottleNeck', 'Blocks',
    "CrossC2f", "CrossC3k2",
    "CBH","ES_Bottleneck","DWConvblock","ADD",
    'MANet', 'HyperComputeModule', 'MANet_FasterBlock', 'MANet_FasterCGLU', 'MANet_Star',

    "GPT","Add2","Add","CrossTransformerFusion", 'TransformerFusionBlock','NiNfusion',
    "MADF", "MADF_Light", "TASAAdd", "TASADCMF", "TASADCMFResidual", "ThermalAwareSpatialAttention", "DynamicCrossModalFusion", "ModalityComplementarityEnhancement",
    # FRM妯″潡
    "FRM", "FRMSimple", "FRMFusion", "FRMBeforeMADF",
    # SME灏忕洰鏍囧寮烘ā鍧?    "SMECtxBlock", "SMEChannelAttention", "SMESpatialAttention", "SMEFeatureFusion", "SMEBlock", "SMEModule",
    # SCI鍒涙柊妯″潡
    "AADF", "GPM", "MIFM", "DFF", "TFM", "AdaptiveModalityFusion",
    # DGC-Mamba铻嶅悎妯″潡 (MambaRefine-YOLO鍒涙柊)
    "DGCMambaFusion", "LightDGCModule",
    # ICA浜ゅ弶娉ㄦ剰鍔涙牎鍑嗘ā鍧?(C2Former鍒涙柊)
    "ICAFusion", "LightICA",
    "TARF",
    # HFAN Neck澧炲己妯″潡 (MambaRefine-YOLO鍒涙柊)
    "HFANNeck", "AdaptiveScaleFusionBlock", "RefineThenFuse",
    # DecomNet鍜孧utualAlign妯″潡 (RGFNet鍒涙柊)
    "DecomNet", "DecomNetPlus", "DecomNetWrapper", "ReflectanceFusion",
    "MutualAlign", "MutualAlignLite", "MutualAlignChain", "MutualAlignFuse", "DeformableConv2d",
)

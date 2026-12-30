# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import contextlib
import math
import pickle
import re
import threading
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn

from ultralytics.nn.modules.routed_attention import C2fMoA, C2fMoT
from ultralytics.nn.modules.moe import ES_MOE, HybridAdaptiveGateMoE, LowRankHybridAdaptiveGateMoE, ModularRouterExpertMoE, OptimizedMOEImproved
from ultralytics.nn.modules.FasterViT_AttnRes import faster_vit_0_AttnRes
from ultralytics.nn.modules.NextViT_AttnRes import nextvit_small_attnres
from ultralytics.nn.modules.conv import RFAConv
from ultralytics.nn.modules.block import EffectiveSE
from ultralytics.nn.modules.catalog import Detect_ASFF, MLA, MSFM, Multiin, PoseNeckMoE, RestorationStem, SelfCalibratedConv
from ultralytics.nn.modules.GhostNetv2 import Ghostnetv2
from ultralytics.nn.modules.GSPN import gspn_tiny
from ultralytics.nn.modules.MLLA import C2fMLLABlock
from ultralytics.nn.modules.MobileViTv1 import InvertedResidual as MV2Block, MobileViTBlock
from ultralytics.nn.autobackend import check_class_names
from ultralytics.nn.modules import (
    OBB26,
    Pose26,
    Segment26,
    SemanticSegment,
    YOLOESegment26,
    RTMOPose,
    RLEPose,
    MP,
    SP,
    AIFI,
    C1,
    C2,
    C2PSA,
    C3,
    C3TR,
    ELAN1,
    OBB,
    PSA,
    SPP,
    SPPELAN,
    SPPF,
    SPPF_AttnRes_Pyramid,
    AConv,
    ADown,
    Bottleneck,
    CSPNeXtBlock,
    BottleneckCSP,
    BottleneckCSP2,
    BottleneckCSPA,
    BottleneckCSPB, 
    BottleneckCSPC,
    C2f,
    RTMBlock,
    C2fAttn,
    C2fCIB,
    C2fPSA,
    C3Ghost,
    C3k2,
    C3x,
    CBFuse,
    CBLinear,
    Classify,
    Concat,
    Conv,
    Conv_BCN,
    FDConv_cfg,
    FDConv_v2,
    DualConv,
    Conv2,
    ConvTranspose,
    Detect,
    DWConv,
    DWConvTranspose2d,
    Focus,
    GhostBottleneck,
    GhostConv,
    HGBlock,
    HGNetv2Stage,
    HGNetv2Stem,
    HGStem,
    ImageNetNormalize,  # noqa: F401 (resolved by name from model YAML in parse_model)
    ImagePoolingAttn,
    LightlyDINOv3Backbone,  # noqa: F401 (resolved by name from model YAML in parse_model)
    Pose,
    RepC3,
    RepConv,
    RepNCSPELAN4,
    RepVGGDW,
    ResNetLayer,
    RTDETRDecoder,
    DINODetectDecoder,
    DINOEncoderInput,
    DINOEncoderLayer,
    DINOEncoderOutput,
    DINOInputProj,
    DINOQueryDecoder,
    DINOQuerySelect,
    DINOResizeAdd,
    MaskDINOProjection,
    MaskDINOQueryDecoder,
    MaskDINOSegmentDecoder,
    H2ViTBackbone,
    LoopDVRBackbone,
    LoopRiOv2OBBDecoder,
    LoopRTDETRv4DetectDecoder,
    LoopRTDETRv4PoseDecoder,
    LoopRTDETRv4SegmentDecoder,
    RTDETRv4Detect,  # noqa: F401 (resolved by name from model YAML in parse_model)
    RTDETRv4DetectDecoder,
    RTDETRv4EdgeDetect,
    RTDETRv4EdgeDetectDecoder,
    RTDETRv4InputProj,
    RiOv2OBB,
    RTDETRv4Pose,
    RTDETRv4PoseDecoder,
    RTDETRv4RepNCSPELAN4,
    RTDETRv4SCDown,
    RTDETRv4Segment,
    RTDETRv4SegmentDecoder,
    RTDETRv4TaskHead,
    SCDown,
    Segment,
    WorldDetect,
    v10Detect,
    SPPCSP,
    SPPCSPC,
    SPPFCSPC,
    DepthSepConv,
    C2f_DCN, 
    C3_DCN, 
    DCNv2,
    SimFusion_4in, 
    SimFusion_3in, 
    InjectionMultiSum_Auto_pool,
    PyramidPoolAgg,
    TopBasicLayer, 
    AdvPoolFusion, 
    IFM, 
    Shortcut, 
    DownC,
    RepConv_v7,
    ReOrg,
    SimSPPF,
    SimConv,
    RepBlock,
    RepVGGBlock,
    Transpose,
    CBH,
    LC_Block,
    Dense,
    conv_bn_relu_maxpool,
    Shuffle_Block,
    DWConvblock,
    CPCAChannelAttention,
    C3C2,
    LayerNorm_s,
    ConvNextBlock,
    CNeB,
    GAMAttention,
    Res,
    ResCSPA,
    ResCSPB,
    ResCSPC,
    ResXCSPA,
    ResXCSPB,
    ResXCSPC,
    SegNext_Attention,
    LayerNormProxy,
    DAttention,
    ShuffleAttention,
    ES_SEModule,
    ES_Bottleneck, 
    DepthWiseConv,
    PointWiseConv,
    MobileOneBlock,
    MobileOne,
    HorLayerNorm,
    gnconv,
    HorBlock,
    CrissCrossAttention,
    SEAttention,
    SKAttention,
    ECAAttention,
    CAConv,
    BasicConv,
    ZPool,
    AttentionGate,
    TripletAttention,
    Bottleneck_TripletAt,
    C2f_TripletAt,
    C3_TripletAt,
    DeformConv,
    deformable_LKA,
    deformable_LKA_Attention,
    Bottleneck_DLKA,
    C2f_DLKA,
    C3_DLKA,
    SELayer,
    conv_bn_hswish,
    MobileNetV3_InvertedResidual,
    mobilev3_bneck,
    SimAM,
    IDetect,
    ISegment,
    IOBB,
    IPose,
    ImplicitA,
    ImplicitM,
    RepConvN,
    RepNCSPELAN4, 
    OREPANBottleneck,
    OREPANCSP,
    OREPANCSPELAN4,
    ResSPP,
    CSPResNet,
    CSPResNet_CBS,
    ConvBNLayer,
    CSPResStage,
    RepVggBlock,
    EffectiveSELayer,
    BasicBlock,
    AKConv,
    RepNCSP_AKConv,
    RepNCSPELAN4AKConv, 
    KANRepNCSPELAN4,
    FasterRepNCSPELAN4,
    PRepNCSPELAN4,
    PConv,
    DCNV3_YoLo,
    DCNV3RepNCSPELAN4,
    Bottleneck_DCNV3,
    C2f_DCNV3,
    ODConv2d_3rd,
    ODConv_3rd,
    ConvNextBlock,
    LayerNorm_s,
    DropPath,
    Yolov7_Tiny_E_ELAN,
    Yolov7_Tiny_SPP,
    Yolov7_Tiny_E_ELANMO,
    Yolov7_E_ELAN,
    V7DownSampling,
    MobileOneBlock_origin,
    MobileOne_origin,
    MHSA,
    BottleneckTransformer,
    BoT3,
    ADD,
    ELAN1,
    CSPStage,
    CoordAtt,
    DySample,
    CARAFE,
    CoordConv,
    RFCBAMConv,
    RFCAConv,
    RepViTBlock,
    LSKblock,
    PSAFLA,
    C2f_FLA,
    C2f_Context,
    ContextGuidedBlock_Down,
    MultiDilatelocalAttention, 
    PSAMSDA,
    ASPP,
    C2f_Dual,
    C2f_WT,
    BasicRFB,
    BiLevelRoutingAttention,
    DiverseBranchBlock, 
    C2f_DBB,
    SEAM, 
    MultiSEAM,
    FFA,
    MB_TaylorFormer,
    CPA_arch,
    iRMB, 
    C2f_iRMB,
    HAT,
    Down_wt,
    RetinexFormer,
    C2f_SCConv,
    C2f_GhostModule_DynamicConv,
    C2f_ODConv, 
    ODConv2d,
    C2f_DWRSeg,
    SAConv2d, 
    C2f_SAConv,
    C2f_MSBlock,
    C2f_MSBlockv2,
    OREPA, 
    C3_OREPA,
    C2f_OREPA,
    RepNCSPELAN4_low,
    RepNCSPELAN4_high,
    DynamicConv, 
    C2f_DynamicConv,
    IAT,
    SPDConv,
    EMA,
    C2f_FasterBlock,
    C2f_FasterBlock_EMA,
    C3_Faster_CGLU, 
    C2f_Faster_CGLU,
    C3k2_FasterBlock,
    C2f_SENetV1, 
    SELayerV1,
    C2f_SENetV2, 
    SELayerV2, 
    PSASENetV2,
    Light_HGBlock,
    GSConv,
    VoVGSCSP,
    LSKA,
    RCSOSA,
    RepVGG,
    Bi_FPN,
    RIDNET,
    ADNet,
    mn_conv, 
    InvertedBottleneck, 
    MobileNetV3_BLOCK,
    CSPHet,
    CSPPC,
    FocalModulation,
    Zoom_cat, 
    Add, 
    ScalSeq, 
    attention_model,
    EVCBlock,
    DSConv2D,
    C2f_DSConv,
    CBAM,
    VanillaStem, 
    VanillaBlock,
    C3_Star, 
    C3_Star_CAA,
    C2f_Star, 
    C2f_Star_CAA,
    C3_EMBC, 
    C2f_EMBC,
    C3_EMSC, 
    C2f_EMSC,
    C3_EMSCP, 
    C2f_EMSCP,
    C3_UniRepLKNetBlock, 
    C2f_UniRepLKNetBlock, 
    C3_DRB, 
    C2f_DRB,
    C2f_DAttention,
    DilatedReparamBlock, 
    UniRepLKNetBlock,
    MobileOneBlockv5,
    MobileOnev5,
    C3_RetBlock, 
    C2f_RetBlock,
    C3_REPVGGOREPA, 
    C2f_REPVGGOREPA,
    C3_RFAConv, 
    C2f_RFAConv, 
    C3_RFCBAMConv, 
    C2f_RFCBAMConv, 
    C3_RFCAConv, 
    C2f_RFCAConv,
    C3_RVB, 
    C2f_RVB,
    C3_RVB_EMA, 
    C2f_RVB_EMA,
    C2f_UIB,
    PatchMerging, 
    PatchEmbed, 
    SwinStage,
    Concat_BiFPN,
    C3k2_ConvNeXtV2Block, 
    C3k_ConvNeXtV2Block,
    C3k2_WTConv,
    C3k2_SAConv,
    C3k2_RepVGG,
    C2PSA_DAT,
    DAttentionBaseline,
    LAE, 
    C2PSA_SENetV2, 
    SPPFSENetV2,
    RBFKANConv2d,
    ReLUKANConv2d, 
    KANConv2d, 
    FasterKANConv2d, 
    WavKANConv2d, 
    ChebyKANConv2d, 
    JacobiKANConv2d, 
    FastKANConv2d, 
    GRAMKANConv2d,
    C2PSA_MSDA,
    OREPA_2, 
    C3k2_OREPA_backbone, 
    C3k2_OREPA_neck,
    stem, 
    MBConvBlock,
    C2PSA_CGA, 
    LocalWindowAttention,
    C3k2_MLLABlock1, 
    C3k2_MLLABlock2,
    C2PSAMLLA,
    DiTBlock,
    C2PSA_DiTBlock,
    C3k2_DiTBlock,
    C3k2_UIB,
    RepHDW,
    AVG,
    RepHMS,
    ConvMS,
    UniRepLKNetBlock_pro,
    SDFM,
    MANet,
    HyperComputeModule,
    HyperComputeModule_11,
    ALSS,
    LCA,
    EMCAD_block,
    AAttn,
    ABlock,
    A2C2f,
    LaSt_A2C2f,
    A2C2f_5,
    A2C2f_5_RoPEMixed,
    A2C2f_5_AttnRes,
    A2C2f_5_RoPEMixed_AttnRes,
    A2C2f_AttnRes,
    TTTC2f_AttnRes,
    HybridA2C2f_TTT_AttnRes,
    C3k2_AttnRes,
    HybridA2C2f_TTT, 
    TTTC2f,
    MSCAM, 
    MSCAMv2, 
    MSCAMv3, 
    MSCAMv4, 
    MSCAMv5,
    LDConv,
    StripBottleneck,
    C2f_Strip,
    RepDWConvS, 
    RepDWConvM, 
    ConvNorm,

    pvt_v2_b0, 
    pvt_v2_b1,
    pvt_v2_b2, 
    pvt_v2_b3, 
    pvt_v2_b4, 
    pvt_v2_b5,
    MobileNetV1,
    MobileNetV2_n,
    MobileNetV2_s,
    MobileNetV2_m,
    MobileNetV3_large_n,
    MobileNetV3_large_s,
    MobileNetV3_large_m,
    MobileNetV3_small_n,
    MobileNetV3_small_s,
    MobileNetV3_small_m,
    MobileNetV4ConvLarge, 
    MobileNetV4ConvSmall, 
    MobileNetV4ConvMedium, 
    MobileNetV4HybridMedium, 
    MobileNetV4HybridLarge,
    mobile_vit_xx_small, 
    mobile_vit_x_small, 
    mobile_vit_small,
    mobile_vit2_xx_small,
    efficient,
    efficientnet_v2,
    Ghostnetv1,
    GhostNetV2,
    GhostNet_1_0,
    convnextv2_atto, 
    convnextv2_femto, 
    convnext_tiny, 
    convnext_small,
    convnext_base, 
    convnext_large, 
    convnext_xlarge,
    convnext_pico, 
    convnextv2_nano, 
    convnextv2_tiny, 
    convnextv2_base, 
    convnextv2_large, 
    convnextv2_huge,
    EfficientViT_M0, 
    EfficientViT_M1, 
    EfficientViT_M2, 
    EfficientViT_M3, 
    EfficientViT_M4, 
    EfficientViT_M5,
    efficientvit_backbone_b0, 
    efficientvit_backbone_b1, 
    efficientvit_backbone_b2, 
    efficientvit_backbone_b3,
    repvit_m0_6, 
    repvit_m0_9, 
    repvit_m1_0, 
    repvit_m1_1, 
    repvit_m1_5, 
    repvit_m2_3,
    starnet_s050, 
    starnet_s100,
    starnet_s150, 
    starnet_s1, 
    starnet_s2, 
    starnet_s3, 
    starnet_s4,
    fasternet_t0, 
    fasternet_t1, 
    fasternet_t2, 
    fasternet_s, 
    fasternet_m, 
    fasternet_l,
    RepLKNet31B, 
    RepLKNet31L, 
    RepLKNetXL,
    unireplknet_a, 
    unireplknet_f, 
    unireplknet_p,
    unireplknet_n, 
    unireplknet_t, 
    unireplknet_s, 
    unireplknet_b, 
    unireplknet_l, 
    unireplknet_xl,
    LSKNET_T, 
    LSKNET_S,
    moganet_xtiny,
    moganet_tiny, 
    moganet_small, 
    moganet_base, 
    moganet_large, 
    moganet_xlarge,
    vanillanet_5, 
    vanillanet_6, 
    vanillanet_7, 
    vanillanet_8, 
    vanillanet_9, 
    vanillanet_10, 
    vanillanet_11, 
    vanillanet_12, 
    vanillanet_13, 
    vanillanet_13_x1_5, 
    vanillanet_13_x1_5_ada_pool,
    mambaout_femto, 
    mambaout_kobe, 
    mambaout_tiny, 
    mambaout_small, 
    mambaout_base,
    RMT_T, 
    RMT_S, 
    RMT_B, 
    RMT_L,
    revcol_tiny, 
    revcol_small, 
    revcol_base, 
    revcol_large, 
    revcol_xlarge,
    SwinTransformer_Tiny, 
    SwinTransformer_Tiny_c24, 
    SwinTransformer_Small, 
    SwinTransformer_Base, 
    SwinTransformer_Large,
    SwinTransformer_mona_Tiny,
    SwinTransformer_mona_Small, 
    SwinTransformer_mona_Base, 
    SwinTransformer_mona_Large,
    swin_transformer_v2_t,
    swin_transformer_v2_s, 
    swin_transformer_v2_b, 
    swin_transformer_v2_l, 
    swin_transformer_v2_h, 
    swin_transformer_v2_g,
    SlabSwinTransformer_T, 
    SlabSwinTransformer_S, 
    SlabSwinTransformer_B,
    SwinTransformer_RoPE_Tiny, 
    SwinTransformer_RoPE_Tiny_c24, 
    SwinTransformer_RoPE_Small, 
    SwinTransformer_RoPE_Base, 
    SwinTransformer_RoPE_Large,
    SwinTransformer_ViT5_Tiny, 
    SwinTransformer_ViT5_Small, 
    SwinTransformer_ViT5_Base, 
    SwinTransformer_ViT5_Large,
    EMO_1M, 
    EMO_2M, 
    EMO_5M, 
    EMO_6M,
    EMO2_1M_k5_hybrid, 
    EMO2_1M_k5_hybrid_256, 
    EMO2_1M_k5_hybrid_512, 
    EMO2_2M_k5_hybrid, 
    EMO2_2M_k5_hybrid_256, 
    EMO2_2M_k5_hybrid_512, 
    EMO2_5M_k5_hybrid, 
    EMO2_5M_k5_hybrid_256, 
    EMO2_5M_k5_hybrid_512, 
    EMO2_20M_k5_hybrid, 
    EMO2_20M_k5_hybrid_256, 
    EMO2_50M_k5_hybrid,
    ShuffleNetG1, 
    ShuffleNetG2, 
    ShuffleNetG3, 
    ShuffleNetG4, 
    ShuffleNetG8,
    shufflenetv2_05, 
    shufflenetv2_10, 
    shufflenetv2_15, 
    shufflenetv2_20,
    VGG11, 
    VGG13, 
    VGG16,
    VGG19,
    ResNet18, 
    ResNet34, 
    ResNet50, 
    ResNet101, 
    ResNet152,
    resnet18_moe,
    resnet34_moe, 
    resnet50_moe, 
    resnet101_moe, 
    resnet152_moe,
    uni_resnet50, 
    uni_resnet101,
    orthonet34, 
    orthonet50, 
    orthonet101, 
    orthonet152,
    sa_resnet50, 
    sa_resnet101, 
    sa_resnet152,
    epsanet50, 
    epsanet101, 
    mspanet50,
    mspanet101,
    kw_resnet18, 
    kw_resnet50,
    overlock_xt, 
    overlock_t, 
    overlock_s, 
    overlock_b,
    rdnet_tiny, 
    rdnet_small, 
    rdnet_base, 
    rdnet_large,
    smt_t, 
    smt_s, 
    smt_b, 
    smt_l,
    GroupMixFormerMiny,
    GroupMixFormerTiny, 
    GroupMixFormerSmall, 
    GroupMixFormerBase,
    GroupMixFormerLarge,
    pola_pvt_tiny, 
    pola_pvt_small, 
    pola_pvt_medium,
    pola_pvt_large,
    nextvit_small, 
    nextvit_base, 
    nextvit_large, 
    focalnet_tiny_srf, 
    focalnet_tiny_lrf, 
    focalnet_small_srf, 
    focalnet_small_lrf, 
    focalnet_base_srf, 
    focalnet_base_lrf, 
    focalnet_large_fl3, 
    focalnet_large_fl4, 
    focalnet_xlarge_fl3, 
    focalnet_xlarge_fl4, 
    focalnet_huge_fl3, 
    focalnet_huge_fl4,
    poolformer_s12, 
    poolformer_s24, 
    poolformer_s36, 
    poolformer_m48, 
    poolformer_m36,
    inceptionnext_tiny, 
    inceptionnext_small, 
    inceptionnext_base, 
    inceptionnext_base_384,
    fastvit_t8, 
    fastvit_t12, 
    fastvit_s12, 
    fastvit_sa12, 
    fastvit_sa24, 
    fastvit_sa36, 
    fastvit_ma36,
    NFNetF0, 
    NFNetF1, 
    NFNetF2, 
    NFNetF3, 
    NFNetF4, 
    NFNetF5, 
    NFNetF6, 
    NFNetF7, 
    DFormerv2_S, 
    DFormerv2_B, 
    DFormerv2_L,
    dfformer_s18,
    dfformer_s36, 
    dfformer_m36, 
    dfformer_b36, 
    gfformer_s18, 
    cdfformer_s18, 
    cdfformer_s36, 
    cdfformer_m36, 
    cdfformer_b36, 
    dfformer_s18_gelu, 
    dfformer_s18_relu, 
    dfformer_s18_k2, 
    dfformer_s18_d8, 
    dfformer_s18_afno,
    GhostNet_Reparam,
    efficientformerv2_s0, 
    efficientformerv2_s1, 
    efficientformerv2_s2, 
    efficientformerv2_l,
    EdgeVitXXS, 
    EdgeVitXS, 
    EdgeVitS,
    GreedyViG_S, 
    GreedyViG_M, 
    GreedyViG_B,
    mobilevigv2_ti, 
    mobilevigv2_s, 
    mobilevigv2_m, 
    mobilevigv2_b,
    uniformer_light_xxs, 
    uniformer_light_xs,
    SwiftFormer_XS,
    SwiftFormer_S, 
    SwiftFormer_L1,
    SwiftFormer_L3,
    pvtv2_b0, 
    pvtv2_b1, 
    pvtv2_b2, 
    pvtv2_b2_li, 
    pvtv2_b3, 
    pvtv2_b4, 
    pvtv2_b5,
    slab_pvt_v2_b0, 
    slab_pvt_v2_b1, 
    slab_pvt_v2_b2, 
    slab_pvt_v2_b2_li, 
    slab_pvt_v2_b3, 
    slab_pvt_v2_b4, 
    slab_pvt_v2_b5,
    conv2former_n, 
    conv2former_t, 
    conv2former_s, 
    conv2former_b, 
    conv2former_b_22k, 
    conv2former_l,
    LWGANet_L0_1242_e32_k11_GELU, 
    LWGANet_L1_1242_e64_k11_GELU, 
    LWGANet_L2_1442_e96_k11_ReLU,
    hornet_tiny_7x7, 
    hornet_tiny_gf, 
    hornet_small_7x7, 
    hornet_small_gf, 
    hornet_base_7x7, 
    hornet_base_gf, 
    hornet_base_gf_img384,
    hornet_large_7x7, 
    hornet_large_gf, 
    hornet_large_gf_img384,
    EfficientViM_M1,
    EfficientViM_M2, 
    EfficientViM_M3, 
    EfficientViM_M4,
    SHViT_S1, 
    SHViT_S2, 
    SHViT_S3, 
    SHViT_S4,
    microvit_1, 
    microvit_2, 
    microvit_3,
    microvitv2_1, 
    microvitv2_2, 
    microvitv2_2_mdta,
    microvitv2_3,
    RCViT_XS, 
    RCViT_S, 
    RCViT_M, 
    RCViT_T,
    gc_vit_xxtiny, 
    gc_vit_xtiny, 
    gc_vit_tiny, 
    gc_vit_tiny2, 
    gc_vit_small, 
    gc_vit_small2, 
    gc_vit_base, 
    gc_vit_large, 
    gc_vit_large_224_21k, 
    gc_vit_large_384_21k, 
    gc_vit_large_512_21k,
    convit_tiny_backbone, 
    convit_small_backbone, 
    convit_base_backbone,
    RepVGG_A0, 
    RepVGG_A1, 
    RepVGG_A2, 
    RepVGG_B0, 
    RepVGG_B1, 
    RepVGG_B1g2, 
    RepVGG_B1g4, 
    RepVGG_B2, 
    RepVGG_B2g2, 
    RepVGG_B2g4, 
    RepVGG_B3, 
    RepVGG_B3g2, 
    RepVGG_B3g4, 
    RepVGG_D2se,
    QARepVGG_A0, 
    QARepVGGV1_A0, 
    QARepVGGV2_A0, 
    QARepVGGV2_A0_d01,
    QARepVGGV2_A0_DW, 
    QARepVGGV6_A0, 
    QARepVGG_A0_ReLU6, 
    QARepVGGV2_A0_PReLU, 
    QARepVGGV2_A1, 
    QARepVGGV2_A2, 
    QARepVGGV2_B0, 
    QARepVGGV2_B1, 
    QARepVGGV2_B1g2, 
    QARepVGGV2_B1g4, 
    QARepVGGV2_D2se,
    decouplenet_d0, 
    decouplenet_d1, 
    decouplenet_d2,
    sbcformer_xs, 
    sbcformer_s, 
    sbcformer_b, 
    sbcformer_l,
    fanet_tiny, 
    fanet_small,
    cosnet_tiny, 
    cosnet_small, 
    cosnet_base,
    wtconvnext_tiny, 
    wtconvnext_small, 
    wtconvnext_base,
    wtconvnext_large, 
    wtconvnext_xlarge,
    MLLA_Tiny, 
    MLLA_Small, 
    MLLA_Base,
    pkinet_t, 
    pkinet_s, 
    pkinet_b,
    pkinetv2_t, 
    pkinetv2_s, 
    pkinetv2_s_branchsqrt5,
    glnet_stl, 
    glnet_stl_paramslot, 
    glnet_4g, 
    glnet_9g, 
    glnet_16g,
    RAVLT_T, 
    RAVLT_S, 
    RAVLT_B, 
    RAVLT_L,
    slak_tiny, 
    slak_small, 
    slak_base, 
    slak_large,
    svt_s, 
    svt_b, 
    svt_l,
    EViT_Tiny, 
    EViT_Small, 
    EViT_Base, 
    EViT_Large,
    sgformer_s, 
    sgformer_m, 
    sgformer_b,
    spanet_s, 
    spanet_m, 
    spanet_mx, 
    spanet_b, 
    spanet_bx,
    StripMLPNet_LightTiny, 
    StripMLPNet_Tiny, 
    StripMLPNet_Small, 
    StripMLPNet_Base,
    identityformer_s12, 
    identityformer_s24, 
    identityformer_s36, 
    identityformer_m36, 
    identityformer_m48, 
    randformer_s12, 
    randformer_s24, 
    randformer_s36, 
    randformer_m36, 
    randformer_m48, 
    poolformerv2_s12, 
    poolformerv2_s24, 
    poolformerv2_s36, 
    poolformerv2_m36, 
    poolformerv2_m48, 
    convformer_s18, 
    convformer_s36, 
    convformer_m36, 
    convformer_b36, 
    caformer_s18, 
    caformer_s36, 
    caformer_m36, 
    caformer_b36,
    iformer_small, 
    iformer_base, 
    iformer_large, 
    van_b0, 
    van_b1, 
    van_b2, 
    van_b3, 
    van_b4, 
    van_b5, 
    van_b6,
    vheat_tiny, 
    vheat_small, 
    vheat_base,
    vHeat_MoE_t, 
    vHeat_MoE_s, 
    vHeat_MoE_b,
    LSNet_T,
    LSNet_S,
    LSNet_B,
    StripNet_tiny, 
    StripNet_small,
    transxnet_tiny, 
    transxnet_small, 
    transxnet_base,
    transnext_micro, 
    transnext_tiny, 
    transnext_small, 
    transnext_base,
    parcnetv2_xt, 
    parcnetv2_tiny, 
    parcnetv2_small, 
    parcnetv2_base,
    MALA_T, 
    MALA_S, 
    MALA_B, 
    MALA_L,
    mpvit_tiny, 
    mpvit_xsmall, 
    mpvit_small, 
    mpvit_base,
    uninext_t, 
    uninext_s, 
    uninext_b,
    stvit_small, 
    stvit_base, 
    stvit_large,
    fat_b0, 
    fat_b1, 
    fat_b2, 
    fat_b3,
    debi_tiny, 
    debi_small, 
    debi_base,
    maxvit_tiny, 
    maxvit_small, 
    maxvit_base, 
    maxvit_large,
    scalable_vit_s, 
    scalable_vit_b, 
    scalable_vit_l,
    rest_lite, 
    rest_small, 
    rest_base, 
    rest_large, 
    restv2_tiny, 
    restv2_small, 
    restv2_base, 
    restv2_large,
    medformer_tiny, 
    medformer_small, 
    medformer_base,
    tiny_vit_5m, 
    tiny_vit_11m, 
    tiny_vit_21m,
    partialnet_s, 
    partialnet_m, 
    partialnet_l,
    waveformer_tiny, 
    waveformer_small, 
    waveformer_base,
    faster_vit_0, 
    faster_vit_1, 
    faster_vit_2, 
    faster_vit_3, 
    faster_vit_4, 
    faster_vit_5, 
    faster_vit_6,
    efficientMod_xxs, 
    efficientMod_xs, 
    efficientMod_s, 
    efficientMod_s_Conv,
    repnext_m0, 
    repnext_m1, 
    repnext_m2, 
    repnext_m3, 
    repnext_m4, 
    repnext_m5,
    repnext_attnres_m0, 
    repnext_attnres_m1, 
    repnext_attnres_m2, 
    repnext_attnres_m3, 
    repnext_attnres_m4, 
    repnext_attnres_m5,
    h_vittt_tiny, 
    h_vittt_small, 
    h_vittt_base,
    vit5_tiny,
    vit5_small, 
    vit5_base, 
    vit5_large, 
    vit5_xlarge,
    vit5_attnres_tiny, 
    vit5_attnres_small, 
    vit5_attnres_base, 
    vit5_attnres_large, 
    vit5_attnres_xlarge,
    cpubone_nano, 
    cpubone_t0, 
    cpubone_s0, 
    cpubone_s1, 
    cpubone_b0, 
    cpubone_b1, 
    cpubone_b15, 
    cpubone_b2, 
    cpubone_b25, 
    cpubone_b3, 
    cpubone_b4, 
    cpubone_b5,
    cpubone_nano_blockattnres, 
    cpubone_t0_blockattnres, 
    cpubone_s0_blockattnres, 
    cpubone_s1_blockattnres, 
    cpubone_b0_blockattnres, 
    cpubone_b1_blockattnres, 
    cpubone_b15_blockattnres, 
    cpubone_b2_blockattnres, 
    cpubone_b25_blockattnres, 
    cpubone_b3_blockattnres, 
    cpubone_b4_blockattnres, 
    cpubone_b5_blockattnres,
    cpubone_nano_fullattnres, 
    cpubone_t0_fullattnres, 
    cpubone_s0_fullattnres, 
    cpubone_s1_fullattnres, 
    cpubone_b0_fullattnres, 
    cpubone_b1_fullattnres, 
    cpubone_b15_fullattnres, 
    cpubone_b2_fullattnres, 
    cpubone_b25_fullattnres, 
    cpubone_b3_fullattnres, 
    cpubone_b4_fullattnres, 
    cpubone_b5_fullattnres,
    tinyvim_s, 
    tinyvim_b, 
    tinyvim_l,
    mamba_vision_T, 
    mamba_vision_T2, 
    mamba_vision_S, 
    mamba_vision_B, 
    mamba_vision_L, 
    mamba_vision_L2,
    flash_intern_image_t, 
    flash_intern_image_s, 
    flash_intern_image_b,
    dsan_t,
    dsan_s, 
    dsan_b,
    vssd_micro_e300, 
    vssd_tiny_e300, 
    vssd_small_e300, 
    vssd_base_e300,
    sparx_mamba_t, 
    sparx_mamba_s, 
    sparx_mamba_b,
    groupmamba_tiny,
    groupmamba_small,
    groupmamba_base,
    MobileMamba_T2,
    MobileMamba_T4, 
    MobileMamba_S6, 
    MobileMamba_B1, 
    MobileMamba_B2, 
    MobileMamba_B4,
    vcmamba_efficientformer_s, 
    vcmamba_efficientformer_m, 
    vcmamba_efficientformer_b,
    defm_tiny, 
    defm_small, 
    defm_base,
    a2mamba_n, 
    a2mamba_t, 
    a2mamba_s, 
    a2mamba_b, 
    a2mamba_l,
    VanillaNet,
    UniRepLKNet,
    OverLoCK,
    RepViT,
    FastViT,
    MobileViG,
    RepVGGBlock,
    QARepVGGBlock,
    C2PSA_HV_LCA,
    C2PSA_HV_LCA_DynamicTanh,
    LCA_Concat,
    LCA_DynamicTanh_Concat,
    Conv_DynamicTanh,
    C2f_MultiOGA, 
    ChannelAggregationFFN, 
    MultiOrderGatedAggregation,
    C2PSA_Agent,
    C2PSA_KS,
    MAFOBB,
    MAFDetect,
    MAFSegment,
    MAFPose,
    FCM, 
    Pzconv,  
    FCM_3,
    FCM_2, 
    FCM_1, 
    Down,
    CSP_EIMS,
    HRIF,
    MyConcat4, 
    MyConcat6, 
    CST, 
    MCS,
    DySnakeConv,
    C3k2_DSConv,
    DySnakeRepNCSPELAN4,
    SFS_Conv,
    SNI, 
    GSConvE,
    GSConvE2, 
    ESD, 
    ESD2,
    DSConv,
    HyperACE,
    DownsampleConv,
    FullPAD_Tunnel,
    DSC3k2,
    F2SoftHG, 
    ShapeAlignConv, 
    MergeConv,
    Index,
    LRPCHead,
    TorchVision,
    YOLOEDetect,
    YOLOESegment,
    MFAM,
    IEMA,
    DASI,
    PST,
    VSSBlock, 
    SimpleStem, 
    VisionClueMerge, 
    XSSBlock,
    UPA,
    MambaNeXt, 
    IRDCB,
    VajraV1MerudandaX, 
    VajraV1AttentionBhag6, 
    VajraV1MerudandaBhag15,
    C2PBA, 
    C3k2PBA,
    LateralConnection,
    C2PCA, 
    C3k2PCA,
    ViT5Block,
    FreqFusion,
    FdamBlock,
    AttnResDetect, 
    AttnResSegment, 
    AttnResOBB, 
    AttnResPose,
    BlockAttnResMerge,
    C2f_FullAttnRes,
    D3Block,
    D3C2f,
    RepDown,
    C3k2_MixStructureBlock, 
    C2PSA_EMA,
    C2fMarine, 
    CoastSeaStem,
    
    PatchEmbed_Faster, 
    PatchMerging_Faster,
    FasterNetLayer,
    Partial_PatchEmbed, 
    Partial_Block, 
    Partial_Downsample, 
    ParCDown, 
    ParCBlock,
    StripDownsample, 
    StripBlock,
    StackConvPatchEmbed, 
    MogaStage, 
    ConvPatchEmbed,
    vHeatStem, 
    vHeatStage, 
    vHeatDownsample,
    TinyViM_Stem, 
    TinyViM_Stage, 
    TinyViM_Downsample,
    MV_Stem, 
    MV_Downsample, 
    MV_Stage,
    Stem_VSSD, 
    VSSLayer, 
    PatchMerging_VSSD,
    SparXStem, 
    SparXStage, 
    SparXDownsample,
    GMStem, 
    GMBlock, 
    GMDown,
    MobileMamba_Stem, 
    MobileMamba_Block, 
    MobileMamba_Downsample,
)
from ultralytics.nn.rtdetrv4 import GTRBackbone, GTRProjector, GTRSegmentDecoder, RiOv2Conv, RiOv2CSP, RiOv2OBBDecoder
from ultralytics.nn.rtdetrv4.hgnetv2 import HGNetv2  # noqa: F401 (model YAML)
from ultralytics.utils import (
    DEFAULT_CFG_DICT,
    LOGGER,
    SAFE_LOAD,
    SETTINGS,
    WINDOWS,
    YAML,
    IterableSimpleNamespace,
    colorstr,
    emojis,
)
from ultralytics.utils.checks import REMOTE_FILE_PREFIXES, check_file, check_requirements, check_suffix, check_yaml
from ultralytics.utils.loss import (
    E2ELoss,
    PoseLoss26,
    RTMOPoseLoss,
    RLEPoseLoss,
    SemanticSegmentationLoss,
    v8ClassificationLoss,
    v8DetectionLoss,
    v8OBBLoss,
    v8PoseLoss,
    v8SegmentationLoss,
)
from ultralytics.utils.ops import make_divisible
from ultralytics.utils.patches import torch_load
from ultralytics.utils.plotting import feature_visualization
from ultralytics.utils.torch_utils import (
    fuse_conv_and_bn,
    fuse_deconv_and_bn,
    initialize_weights,
    intersect_dicts,
    model_info,
    scale_img,
    smart_inference_mode,
    time_sync,
)


class BaseModel(torch.nn.Module):
    """Base class for all YOLO models in the Ultralytics family.

    This class provides common functionality for YOLO models including forward pass handling, model fusion, information
    display, and weight loading capabilities.

    Attributes:
        model (torch.nn.Sequential): The neural network model.
        save (list): List of layer indices to save outputs from.
        stride (torch.Tensor): Model stride values.

    Methods:
        forward: Perform forward pass for training or inference.
        predict: Perform inference on input tensor.
        fuse: Fuse Conv/BatchNorm layers and reparameterize for optimization.
        info: Print model information.
        load: Load weights into the model.
        loss: Compute loss for training.

    Examples:
        Create a BaseModel instance
        >>> model = BaseModel()
        >>> model.info()  # Display model information
    """

    def forward(self, x, *args, **kwargs):
        """Perform forward pass of the model for either training or inference.

        If x is a dict, calculates and returns the loss for training. Otherwise, returns predictions for inference.

        Args:
            x (torch.Tensor | dict): Input tensor for inference, or dict with image tensor and labels for training.
            *args (Any): Variable length argument list.
            **kwargs (Any): Arbitrary keyword arguments.

        Returns:
            (torch.Tensor): Loss if x is a dict (training), or network predictions (inference).
        """
        if isinstance(x, dict):  # for cases of training and validating while training.
            return self.loss(x, *args, **kwargs)
        return self.predict(x, *args, **kwargs)

    def predict(self, x, profile=False, visualize=False, augment=False, embed=None):
        """Perform a forward pass through the network.

        Args:
            x (torch.Tensor): The input tensor to the model.
            profile (bool): Print the computation time of each layer if True.
            visualize (bool): Save the feature maps of the model if True.
            augment (bool): Augment image during prediction.
            embed (list, optional): A list of layer indices to return embeddings from.

        Returns:
            (torch.Tensor): The last output of the model.
        """
        if augment:
            return self._predict_augment(x)
        return self._predict_once(x, profile, visualize, embed)

    def _predict_once(self, x, profile=False, visualize=False, embed=None):
        """Perform a forward pass through the network.

        Args:
            x (torch.Tensor): The input tensor to the model.
            profile (bool): Print the computation time of each layer if True.
            visualize (bool): Save the feature maps of the model if True.
            embed (list, optional): A list of layer indices to return embeddings from.

        Returns:
            (torch.Tensor): The last output of the model.
        """
        y, dt, embeddings = [], [], []  # outputs
        embed = frozenset(embed) if embed else {-1}
        max_idx = max(embed)
        for m in self.model:
            if m.f != -1:  # if not from previous layer
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]  # from earlier layers
            if profile:
                self._profile_one_layer(m, x, dt)
                
             # 1. 處理自定義主幹網絡 (如 MambaVision)
            if getattr(m, 'backbone', False) is True:
                features = list(m(x))
                x = [None] * (5 - len(features)) + features
                for index, i in enumerate(x):
                    if index in self.save:
                        y.append(i)
                    else:
                        y.append(None)
                x = x[-1]  # 最後一個輸出傳給下一層
                
            # 2. 處理普通 YOLO 網絡層    
            else:
                x = m(x)  # run
                y.append(x if m.i in self.save else None)  # save output
                
            if visualize:
                feature_visualization(x, m.type, m.i, save_dir=visualize)
            if m.i in embed:
                embeddings.append(torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1))  # flatten
                if m.i == max_idx:
                    return torch.unbind(torch.cat(embeddings, 1), dim=0)
        return x

    def _predict_augment(self, x):
        """Perform augmentations on input image x and return augmented inference."""
        LOGGER.warning(
            f"{self.__class__.__name__} does not support 'augment=True' prediction. "
            f"Reverting to single-scale prediction."
        )
        return self._predict_once(x)

    def _profile_one_layer(self, m, x, dt):
        """Profile the computation time and FLOPs of a single layer of the model on a given input.

        Args:
            m (torch.nn.Module): The layer to be profiled.
            x (torch.Tensor): The input data to the layer.
            dt (list): A list to store the computation time of the layer.
        """
        try:
            import thop
        except ImportError:
            thop = None  # conda support without 'ultralytics-thop' installed

        c = m == self.model[-1] and isinstance(x, list)  # is final layer list, copy input as inplace fix
        flops = thop.profile(m, inputs=[x.copy() if c else x], verbose=False)[0] / 1e9 * 2 if thop else 0  # GFLOPs
        t = time_sync()
        for _ in range(10):
            m(x.copy() if c else x)
        dt.append((time_sync() - t) * 100)
        if m == self.model[0]:
            LOGGER.info(f"{'time (ms)':>10s} {'GFLOPs':>10s} {'params':>10s}  module")
        LOGGER.info(f"{dt[-1]:10.2f} {flops:10.2f} {m.np:10.0f}  {m.type}")
        if c:
            LOGGER.info(f"{sum(dt):10.2f} {'-':>10s} {'-':>10s}  Total")

    def fuse(self, verbose=True):
        """Fuse Conv/ConvTranspose and BatchNorm layers, and reparameterize RepConv/RepVGGDW for improved efficiency.

        Args:
            verbose (bool): Whether to print model information after fusion.

        Returns:
            (torch.nn.Module): The fused model is returned.
        """
        if not self.is_fused():
            for m in self.model.modules():
                if isinstance(m, (Conv, FDConv_cfg, Conv2, DWConv)) and hasattr(m, "bn"):
                    if isinstance(m, Conv2):
                        m.fuse_convs()
                    m.conv = fuse_conv_and_bn(m.conv, m.bn)  # update conv
                    delattr(m, "bn")  # remove batchnorm
                    m.forward = m.forward_fuse  # update forward
                if isinstance(m, ConvTranspose) and hasattr(m, "bn"):
                    m.conv_transpose = fuse_deconv_and_bn(m.conv_transpose, m.bn)
                    delattr(m, "bn")  # remove batchnorm
                    m.forward = m.forward_fuse  # update forward
                if isinstance(m, RepConv):
                    m.fuse_convs()
                    m.forward = m.forward_fuse  # update forward
                if isinstance(m, (RepConvN)) and hasattr(m, 'fuse_convs'):
                    m.fuse_convs()
                    m.forward = m.forward_fuse  # update forward
                if isinstance(m, RepConv_v7):
                    m.fuse_repvgg_block()
                if isinstance(m, (MobileOneBlock_origin, MobileOne_origin, MobileOneBlockv5, MobileOnev5, FastViT, MobileViG)) and hasattr(m, 'reparameterize'):
                    m.reparameterize()
                if isinstance(m, (UniRepLKNet)) and hasattr(m, 'reparameterize'):
                    m.switch_to_deploy()
                if isinstance(m, (RepVGGBlock)) and hasattr(m, 'rbr_reparam'):
                    m.switch_to_deploy()
                if isinstance(m, (QARepVGGBlock)) and hasattr(m, 'rbr_reparam'):
                    m.switch_to_deploy()
                if isinstance(m, (OverLoCK)):
                    m.reparm()
                if isinstance(m, (OREPA, OREPA_2, VanillaStem, VanillaBlock, DilatedReparamBlock, UniRepLKNetBlock, RepViT, VanillaNet)):
                    m.switch_to_deploy()
                if isinstance(m, UniRepLKNetBlock_pro):
                    m.reparameterize()
                    LOGGER.info("Switch model to UniRepLKNetBlock")
                if isinstance(m, RepVGGDW):
                    m.fuse()
                    m.forward = m.forward_fuse
                if isinstance(m, (RepDWConvS, RepDWConvM, ConvNorm)):
                    m.fuse()
                if isinstance(m, (Detect, AttnResDetect)) and getattr(m, "end2end", False):
                    m.fuse()  # remove one2many head
            self.info(verbose=verbose)

        return self

    def is_fused(self, thresh=10):
        """Check if the model has less than a certain threshold of normalization layers.

        Args:
            thresh (int, optional): The threshold number of normalization layers.

        Returns:
            (bool): True if the number of normalization layers in the model is less than the threshold, False otherwise.
        """
        bn = tuple(v for k, v in torch.nn.__dict__.items() if "Norm" in k)  # normalization layers, i.e. BatchNorm2d()
        return sum(isinstance(v, bn) for v in self.modules()) < thresh  # True if < 'thresh' BatchNorm layers in model

    def info(self, detailed=False, verbose=True, imgsz=640):
        """Print model information.

        Args:
            detailed (bool): If True, prints out detailed information about the model.
            verbose (bool): If True, prints out the model information.
            imgsz (int): The size of the image used for computing model information.
        """
        return model_info(self, detailed=detailed, verbose=verbose, imgsz=imgsz)

    def _apply(self, fn):
        """Apply a function to all tensors in the model, including Detect head attributes like stride and anchors.

        Args:
            fn (function): The function to apply to the model.

        Returns:
            (BaseModel): An updated BaseModel object.
        """
        self = super()._apply(fn)
        m = self.model[-1]  # Detect()
        if isinstance(
            m, (Detect, MAFDetect, IDetect, AttnResDetect)
        ):  # includes all Detect subclasses like Segment, Pose, OBB, WorldDetect, YOLOEDetect, YOLOESegment
            m.stride = fn(m.stride)
            m.anchors = fn(m.anchors)
            m.strides = fn(m.strides)
        return self

    def load(self, weights, verbose=True):
        """Load weights into the model.

        Args:
            weights (dict | torch.nn.Module): The pre-trained weights to be loaded.
            verbose (bool, optional): Whether to log the transfer progress.
        """
        model = weights["model"] if isinstance(weights, dict) else weights  # torchvision models are not dicts
        csd = model.float().state_dict()  # checkpoint state_dict as FP32
        if isinstance(self, RTDETRDetectionModel) and isinstance(self.model[-1], DINOQueryDecoder):
            from ultralytics.nn.dino.transfer import remap_dino_state

            csd = remap_dino_state(csd, model, self)

        # Remap classification head rows by class-name when nc differs (e.g. Obj365 -> COCO fine-tune)
        cls_remapped = self._remap_cls_by_names(csd, model, verbose=verbose)

        updated_csd = intersect_dicts(csd, self.state_dict())  # intersect
        self.load_state_dict(updated_csd, strict=False)  # load
        len_updated_csd = len(updated_csd) + cls_remapped
        first_conv = "model.0.conv.weight"  # hard-coded to yolo models for now
        # mostly used to boost multi-channel training
        state_dict = self.state_dict()
        if first_conv not in updated_csd and first_conv in state_dict:
            c1, c2, h, w = state_dict[first_conv].shape
            cc1, cc2, ch, cw = csd[first_conv].shape
            if ch == h and cw == w:
                c1, c2 = min(c1, cc1), min(c2, cc2)
                state_dict[first_conv][:c1, :c2] = csd[first_conv][:c1, :c2]
                len_updated_csd += 1
        if verbose:
            LOGGER.info(f"Transferred {len_updated_csd}/{len(self.model.state_dict())} items from pretrained weights")

    def _remap_cls_by_names(self, csd, src_model, verbose=True):
        """Remap pretrained classification head rows to current class order by name.

        Copies rows from pretrained cls layers into the current model's state_dict where the destination class name
        matches a source class name (case-insensitive, whitespace-stripped). Useful when fine-tuning across datasets
        with overlapping classes, whether the class counts differ (e.g. Objects365 -> COCO) or match but the class
        order differs. Mutates the destination tensors in-place via state_dict references; matched cls tensors are
        removed from `csd` so the subsequent intersect_dicts skips them.

        Args:
            csd (dict): Pretrained checkpoint state_dict (will be mutated).
            src_model (torch.nn.Module): Pretrained module, used to read `.names` and `.nc`.
            verbose (bool): Log mapping summary.

        Returns:
            (int): Number of cls tensors remapped (counted toward "Transferred" log line).
        """
        src_names = getattr(src_model, "names", None)
        tgt_names = getattr(self, "names", None)
        if not (isinstance(src_names, dict) and isinstance(tgt_names, dict)):
            return 0
        src_nc, tgt_nc = len(src_names), len(tgt_names)

        def _norm(s):
            return str(s).strip().lower()

        # Skip default placeholder names {0:"0", 1:"1", ...} (also catches empty dicts) — nothing to match on
        if any(all(str(k) == str(v) for k, v in n.items()) for n in (src_names, tgt_names)):
            return 0

        src_lookup = {_norm(v): k for k, v in src_names.items()}
        idx = torch.tensor([src_lookup.get(_norm(tgt_names.get(k)), -1) for k in range(tgt_nc)], dtype=torch.long)
        n_match = int((idx >= 0).sum())
        # Skip if nothing matches, or class names already share order and count (intersect_dicts copies directly)
        if n_match == 0 or (src_nc == tgt_nc and torch.equal(idx, torch.arange(tgt_nc))):
            return 0

        valid = idx >= 0
        state_dict = self.state_dict()
        # Exact class-logit conv weight/bias keys from the detection head(s) — restricting to these avoids
        # class-ordering tensors that merely share the nc dimension (backbone blocks, box/mask/pose branches).
        cls_keys = {
            f"{name}.{attr}.{i}.{len(seq) - 1}.{p}"
            for name, m in self.named_modules()
            if isinstance(m, Detect)
            for attr in ("cv3", "one2one_cv3")
            for i, seq in enumerate(getattr(m, attr, ()))
            if getattr(seq[-1], "out_channels", None) == tgt_nc
            for p in ("weight", "bias")
        }
        remapped = 0
        for k in cls_keys & csd.keys():
            v_src, v_tgt = csd[k], state_dict[k]
            if v_src.shape[1:] != v_tgt.shape[1:]:  # cls-conv weight input width (c3) differs across nc; copy bias only
                continue
            v_tgt[valid] = v_src[idx[valid]].to(v_tgt.dtype)
            csd.pop(k)  # prevent intersect_dicts from copying these rows in the wrong (source) order
            remapped += 1
        if verbose and remapped:
            LOGGER.info(f"Remapped {n_match}/{tgt_nc} cls head rows from pretrained weights by class name")
        return remapped

    def loss(self, batch, preds=None):
        """Compute loss.

        Args:
            batch (dict): Batch to compute loss on.
            preds (torch.Tensor | list[torch.Tensor], optional): Predictions.
        """
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()

        if preds is None:
            preds = self.forward(batch["img"])
        return self.criterion(preds, batch)

    def init_criterion(self):
        """Initialize the loss criterion for the BaseModel."""
        raise NotImplementedError("compute_loss() needs to be implemented by task heads")


def _initialize_yolo_model(model, cfg, ch, nc, verbose):
    """Initialize common YOLO model attributes from a YAML config."""
    model.yaml = cfg if isinstance(cfg, dict) else yaml_model_load(cfg)  # cfg dict
    if model.yaml["backbone"][0][2] == "Silence":
        LOGGER.warning(
            "YOLOv9 `Silence` module is deprecated in favor of torch.nn.Identity. "
            "Please delete local *.pt file and re-download the latest model checkpoint."
        )
        model.yaml["backbone"][0][2] = "nn.Identity"

    ch = model.yaml.get("ch", ch)
    model.yaml["channels"] = ch  # save channels
    if nc and nc != model.yaml["nc"]:
        LOGGER.info(f"Overriding model.yaml nc={model.yaml['nc']} with nc={nc}")
        model.yaml["nc"] = nc  # override YAML value
    model.model, model.save = parse_model(deepcopy(model.yaml), ch=ch, verbose=verbose)  # model, savelist
    model.names = {i: f"{i}" for i in range(model.yaml["nc"])}  # default names dict
    model.inplace = model.yaml.get("inplace", True)


class DetectionModel(BaseModel):
    """YOLO detection model.

    This class implements the YOLO detection architecture, handling model initialization, forward pass, augmented
    inference, and loss computation for object detection tasks.

    Attributes:
        yaml (dict): Model configuration dictionary.
        model (torch.nn.Sequential): The neural network model.
        save (list): List of layer indices to save outputs from.
        names (dict): Class names dictionary.
        inplace (bool): Whether to use inplace operations.
        end2end (bool): Whether the model uses end-to-end detection.
        stride (torch.Tensor): Model stride values.

    Methods:
        __init__: Initialize the YOLO detection model.
        _predict_augment: Perform augmented inference.
        _descale_pred: De-scale predictions following augmented inference.
        _clip_augmented: Clip YOLO augmented inference tails.
        init_criterion: Initialize the loss criterion.

    Examples:
        Initialize a detection model
        >>> model = DetectionModel("yolo26n.yaml", ch=3, nc=80)
        >>> results = model.predict(image_tensor)
    """

    def __init__(self, cfg="yolo26n.yaml", ch=3, nc=None, verbose=True):
        """Initialize the YOLO detection model with the given config and parameters.

        Args:
            cfg (str | dict): Model configuration file path or dictionary.
            ch (int): Number of input channels.
            nc (int, optional): Number of classes.
            verbose (bool): Whether to display model information.
        """
        super().__init__()
        _initialize_yolo_model(self, cfg, ch, nc, verbose)
        ch = self.yaml["channels"]

        # Build strides
        m = self.model[-1]  # Detect()
        if isinstance(m, (Detect, MAFDetect, IDetect, AttnResDetect)):  # includes all Detect subclasses like Segment, Pose, OBB, YOLOEDetect, YOLOESegment
            s = self.yaml.get("fixed_size", 256)  # fixed-resolution backbones
            m.inplace = self.inplace

            def _forward(x):
                """Perform a forward pass through the model, handling different Detect subclass types accordingly."""
                output = self.forward(x)
                if self.end2end:
                    output = output["one2many"]
                return output["feats"]

            self.model.eval()  # Avoid changing batch statistics until training begins
            m.training = True  # Setting it to True to properly return strides
            m.stride = torch.tensor([s / x.shape[-2] for x in _forward(torch.zeros(1, ch, s, s))])  # forward
            self.stride = m.stride
            self.model.train()  # Set model back to training(default) mode
            m.bias_init()  # only run once
        else:
            self.stride = torch.Tensor([32])  # default stride, e.g., RTDETR

        # Init weights, biases
        initialize_weights(self)
        # Restore the PyTorch BatchNorm settings used by the released H2ViT weights.
        for layer in self.model:
            if isinstance(layer, H2ViTBackbone):
                for module in layer.modules():
                    if isinstance(module, nn.BatchNorm2d):
                        module.eps, module.momentum = 1e-5, 0.1
        if verbose:
            self.info()
            LOGGER.info("")

    def load_h2_pretrained(self, source="auto") -> dict:
        """Initialize only the native H2ViT stages, leaving the neck and task head untouched."""
        layers = [m for m in self.model if isinstance(m, H2ViTBackbone)]
        if len(layers) != 1:
            raise ValueError("h2_pretrained requires exactly one H2ViTBackbone in the model YAML.")
        result = layers[0].load_pretrained(source)
        LOGGER.info(f"H2ViT: loaded {result['loaded']} tensors for {result['model_id']}.")
        return result

    @property
    def end2end(self):
        """Return whether the model uses end-to-end NMS-free detection."""
        return getattr(self.model[-1], "end2end", False)

    @end2end.setter
    def end2end(self, value):
        """Override the end-to-end detection mode."""
        self.set_head_attr(end2end=value)

    def set_head_attr(self, **kwargs):
        """Set attributes of the model head (last layer).

        Args:
            **kwargs (Any): Arbitrary keyword arguments representing attributes to set.
        """
        head = self.model[-1]
        for k, v in kwargs.items():
            if not hasattr(head, k):
                LOGGER.warning(f"Head has no attribute '{k}'.")
                continue
            setattr(head, k, v)

    def _predict_augment(self, x):
        """Perform augmentations on input image x and return augmented inference and train outputs.

        Args:
            x (torch.Tensor): Input image tensor.

        Returns:
            (tuple[torch.Tensor, None]): Augmented inference output and None for train output.
        """
        if getattr(self, "end2end", False) or self.__class__.__name__ != "DetectionModel":
            LOGGER.warning("Model does not support 'augment=True', reverting to single-scale prediction.")
            return self._predict_once(x)
        img_size = x.shape[-2:]  # height, width
        s = [1, 0.83, 0.67]  # scales
        f = [None, 3, None]  # flips (2-ud, 3-lr)
        y = []  # outputs
        for si, fi in zip(s, f):
            xi = scale_img(x.flip(fi) if fi else x, si, gs=int(self.stride.max()))
            yi = super().predict(xi)[0]  # forward
            yi = self._descale_pred(yi, fi, si, img_size)
            y.append(yi)
        y = self._clip_augmented(y)  # clip augmented tails
        return torch.cat(y, -1), None  # augmented inference, train

    @staticmethod
    def _descale_pred(p, flips, scale, img_size, dim=1):
        """De-scale predictions following augmented inference (inverse operation).

        Args:
            p (torch.Tensor): Predictions tensor.
            flips (int | None): Flip type (None=none, 2=ud, 3=lr).
            scale (float): Scale factor.
            img_size (tuple): Original image size (height, width).
            dim (int): Dimension to split at.

        Returns:
            (torch.Tensor): De-scaled predictions.
        """
        p[:, :4] /= scale  # de-scale
        x, y, wh, cls = p.split((1, 1, 2, p.shape[dim] - 4), dim)
        if flips == 2:
            y = img_size[0] - y  # de-flip ud
        elif flips == 3:
            x = img_size[1] - x  # de-flip lr
        return torch.cat((x, y, wh, cls), dim)

    def _clip_augmented(self, y):
        """Clip YOLO augmented inference tails.

        Args:
            y (list[torch.Tensor]): List of detection tensors.

        Returns:
            (list[torch.Tensor]): Clipped detection tensors.
        """
        nl = self.model[-1].nl  # number of detection layers (P3-P5)
        g = sum(4**x for x in range(nl))  # grid points
        e = 1  # exclude layer count
        i = (y[0].shape[-1] // g) * sum(4**x for x in range(e))  # indices
        y[0] = y[0][..., :-i]  # large
        i = (y[-1].shape[-1] // g) * sum(4 ** (nl - 1 - x) for x in range(e))  # indices
        y[-1] = y[-1][..., i:]  # small
        return y

    def init_criterion(self):
        """Initialize the loss criterion for the DetectionModel."""
        return E2ELoss(self) if getattr(self, "end2end", False) else v8DetectionLoss(self)


class OBBModel(DetectionModel):
    """YOLO Oriented Bounding Box (OBB) model.

    This class extends DetectionModel to handle oriented bounding box detection tasks, providing specialized loss
    computation for rotated object detection.

    Methods:
        __init__: Initialize YOLO OBB model.
        init_criterion: Initialize the loss criterion for OBB detection.

    Examples:
        Initialize an OBB model
        >>> model = OBBModel("yolo26n-obb.yaml", ch=3, nc=80)
        >>> results = model.predict(image_tensor)
    """

    def __init__(self, cfg="yolo26n-obb.yaml", ch=3, nc=None, verbose=True):
        """Initialize YOLO OBB model with given config and parameters.

        Args:
            cfg (str | dict): Model configuration file path or dictionary.
            ch (int): Number of input channels.
            nc (int, optional): Number of classes.
            verbose (bool): Whether to display model information.
        """
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)

    def init_criterion(self):
        """Initialize the loss criterion for the model."""
        return E2ELoss(self, v8OBBLoss) if getattr(self, "end2end", False) else v8OBBLoss(self)


class SegmentationModel(DetectionModel):
    """YOLO segmentation model.

    This class extends DetectionModel to handle instance segmentation tasks, providing specialized loss computation for
    pixel-level object detection and segmentation.

    Methods:
        __init__: Initialize YOLO segmentation model.
        init_criterion: Initialize the loss criterion for segmentation.

    Examples:
        Initialize a segmentation model
        >>> model = SegmentationModel("yolo26n-seg.yaml", ch=3, nc=80)
        >>> results = model.predict(image_tensor)
    """

    def __init__(self, cfg="yolo26n-seg.yaml", ch=3, nc=None, verbose=True):
        """Initialize Ultralytics YOLO segmentation model with given config and parameters.

        Args:
            cfg (str | dict): Model configuration file path or dictionary.
            ch (int): Number of input channels.
            nc (int, optional): Number of classes.
            verbose (bool): Whether to display model information.
        """
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)

    def init_criterion(self):
        """Initialize the loss criterion for the SegmentationModel."""
        return E2ELoss(self, v8SegmentationLoss) if getattr(self, "end2end", False) else v8SegmentationLoss(self)


class SemanticSegmentationModel(BaseModel):
    """YOLO semantic segmentation model.

    This class implements a semantic segmentation model that produces per-pixel class predictions. Unlike
    SegmentationModel (instance segmentation), this does not produce bounding boxes.

    Methods:
        __init__: Initialize the semantic segmentation model.
        init_criterion: Initialize the loss criterion for semantic segmentation.

    Examples:
        Initialize a semantic segmentation model
        >>> model = SemanticSegmentationModel("yolo26n-sem.yaml", ch=3, nc=19)
    """

    def __init__(self, cfg="yolo26n-sem.yaml", ch=3, nc=None, verbose=True):
        """Initialize the YOLO semantic segmentation model.

        Args:
            cfg (str | dict): Model configuration file path or dictionary.
            ch (int): Number of input channels.
            nc (int, optional): Number of classes.
            verbose (bool): Whether to display model information.
        """
        super().__init__()
        _initialize_yolo_model(self, cfg, ch, nc, verbose)
        ch = self.yaml["channels"]

        # Build strides: track smallest spatial size across all layers to find the deepest
        # backbone stride (e.g. P5/32). Head input alone is insufficient: the FPN upsamples
        # P5 away before the head, but the encoder still requires inputs aligned to that
        # deepest stride or FPN concats fail on rounding mismatches.
        m = self.model[-1]
        if isinstance(m, SemanticSegment):
            s = 256
            self.model.eval()
            m.training = True  # get training output (stride-4)
            min_h = [s]

            def _record(_m, _inp, out, _h=min_h):
                if isinstance(out, torch.Tensor) and out.ndim == 4:
                    _h[0] = min(_h[0], out.shape[-2])

            hooks = [layer.register_forward_hook(_record) for layer in self.model]
            try:
                self.forward(torch.zeros(1, ch, s, s))
            finally:
                for h in hooks:
                    h.remove()
            m.stride = torch.tensor([s / min_h[0]], dtype=torch.float32)  # e.g., 256/8 = 32
            self.stride = m.stride
            self.model.train()
        else:
            self.stride = torch.Tensor([32])

        initialize_weights(self)
        if verbose:
            self.info()
            LOGGER.info("")

    def init_criterion(self):
        """Initialize the loss criterion for semantic segmentation."""
        return SemanticSegmentationLoss(self)

    def _apply(self, fn):
        """Apply a function to all tensors in the model."""
        self = super()._apply(fn)
        m = self.model[-1]
        if isinstance(m, SemanticSegment):
            m.stride = fn(m.stride)
        return self


class PoseModel(DetectionModel):
    """YOLO pose model.

    This class extends DetectionModel to handle human pose estimation tasks, providing specialized loss computation for
    keypoint detection and pose estimation.

    Attributes:
        kpt_shape (tuple): Shape of keypoints data (num_keypoints, num_dimensions).

    Methods:
        __init__: Initialize YOLO pose model.
        init_criterion: Initialize the loss criterion for pose estimation.

    Examples:
        Initialize a pose model
        >>> model = PoseModel("yolo26n-pose.yaml", ch=3, nc=1, data_kpt_shape=(17, 3))
        >>> results = model.predict(image_tensor)
    """

    def __init__(self, cfg="yolo26n-pose.yaml", ch=3, nc=None, data_kpt_shape=(None, None), verbose=True):
        """Initialize Ultralytics YOLO Pose model.

        Args:
            cfg (str | dict): Model configuration file path or dictionary.
            ch (int): Number of input channels.
            nc (int, optional): Number of classes.
            data_kpt_shape (tuple): Shape of keypoints data.
            verbose (bool): Whether to display model information.
        """
        if not isinstance(cfg, dict):
            cfg = yaml_model_load(cfg)  # load model YAML
        if any(data_kpt_shape) and list(data_kpt_shape) != list(cfg["kpt_shape"]):
            LOGGER.info(f"Overriding model.yaml kpt_shape={cfg['kpt_shape']} with kpt_shape={data_kpt_shape}")
            cfg["kpt_shape"] = data_kpt_shape
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        self.kpt_shape = tuple(self.model[-1].kpt_shape)

    def init_criterion(self):
        """Initialize the loss criterion for the PoseModel."""
        # 1. 檢查 YAML 配置中是否啟用了 RTMO
        # 通常 cfg 內容會被儲存在 self.yaml 中
        is_rtmo = getattr(self, "yaml", {}).get("rtmo", False)
        is_rlepose = getattr(self, "yaml", {}).get("rlepose", False)

        if is_rtmo:
            return RTMOPoseLoss(self)

        if is_rlepose:
            return RLEPoseLoss(self)
        
        # 2. 原有的 End-to-End 或標準 Pose Loss 邏輯
        if getattr(self, "end2end", False):
            return E2ELoss(self, PoseLoss26)
        else:
            return v8PoseLoss(self)


class ClassificationModel(BaseModel):
    """YOLO classification model.

    This class implements the YOLO classification architecture for image classification tasks, providing model
    initialization, configuration, and output reshaping capabilities.

    Attributes:
        yaml (dict): Model configuration dictionary.
        model (torch.nn.Sequential): The neural network model.
        stride (torch.Tensor): Model stride values.
        names (dict): Class names dictionary.

    Methods:
        __init__: Initialize ClassificationModel.
        _from_yaml: Set model configurations and define architecture.
        reshape_outputs: Update model to specified class count.
        init_criterion: Initialize the loss criterion.

    Examples:
        Initialize a classification model
        >>> model = ClassificationModel("yolo26n-cls.yaml", ch=3, nc=1000)
        >>> results = model.predict(image_tensor)
    """

    def __init__(self, cfg="yolo26n-cls.yaml", ch=3, nc=None, verbose=True):
        """Initialize ClassificationModel with YAML, channels, number of classes, verbose flag.

        Args:
            cfg (str | dict): Model configuration file path or dictionary.
            ch (int): Number of input channels.
            nc (int, optional): Number of classes.
            verbose (bool): Whether to display model information.
        """
        super().__init__()
        self._from_yaml(cfg, ch, nc, verbose)

    def _from_yaml(self, cfg, ch, nc, verbose):
        """Set Ultralytics YOLO model configurations and define the model architecture.

        Args:
            cfg (str | dict): Model configuration file path or dictionary.
            ch (int): Number of input channels.
            nc (int, optional): Number of classes.
            verbose (bool): Whether to display model information.
        """
        self.yaml = cfg if isinstance(cfg, dict) else yaml_model_load(cfg)  # cfg dict

        # Define model
        ch = self.yaml["channels"] = self.yaml.get("channels", ch)  # input channels
        if nc and nc != self.yaml["nc"]:
            LOGGER.info(f"Overriding model.yaml nc={self.yaml['nc']} with nc={nc}")
            self.yaml["nc"] = nc  # override YAML value
        elif not nc and not self.yaml.get("nc", None):
            raise ValueError("nc not specified. Must specify nc in model.yaml or function arguments.")
        self.model, self.save = parse_model(deepcopy(self.yaml), ch=ch, verbose=verbose)  # model, savelist
        self.stride = torch.Tensor([1])  # no stride constraints
        self.names = {i: f"{i}" for i in range(self.yaml["nc"])}  # default names dict
        self.info()

    @staticmethod
    def reshape_outputs(model, nc):
        """Update a TorchVision classification model to class count 'nc' if required.

        Args:
            model (torch.nn.Module): Model to update.
            nc (int): New number of classes.
        """
        name, m = list((model.model if hasattr(model, "model") else model).named_children())[-1]  # last module
        if isinstance(m, Classify):  # YOLO Classify() head
            if m.linear.out_features != nc:
                m.linear = torch.nn.Linear(m.linear.in_features, nc)
        elif isinstance(m, torch.nn.Linear):  # ResNet, EfficientNet
            if m.out_features != nc:
                setattr(model, name, torch.nn.Linear(m.in_features, nc))
        elif isinstance(m, torch.nn.Sequential):
            types = [type(x) for x in m]
            if torch.nn.Linear in types:
                i = len(types) - 1 - types[::-1].index(torch.nn.Linear)  # last torch.nn.Linear index
                if m[i].out_features != nc:
                    m[i] = torch.nn.Linear(m[i].in_features, nc)
            elif torch.nn.Conv2d in types:
                i = len(types) - 1 - types[::-1].index(torch.nn.Conv2d)  # last torch.nn.Conv2d index
                if m[i].out_channels != nc:
                    m[i] = torch.nn.Conv2d(
                        m[i].in_channels, nc, m[i].kernel_size, m[i].stride, bias=m[i].bias is not None
                    )

    def init_criterion(self):
        """Initialize the loss criterion for the ClassificationModel."""
        return v8ClassificationLoss()


class RTDETRDetectionModel(DetectionModel):
    """RTDETR (Real-time DEtection and Tracking using Transformers) Detection Model class.

    This class is responsible for constructing the RTDETR architecture, defining loss functions, and facilitating both
    the training and inference processes. RTDETR is an object detection and tracking model that extends from the
    DetectionModel base class.

    Attributes:
        nc (int): Number of classes for detection.
        criterion (RTDETRDetectionLoss): Loss function for training.

    Methods:
        __init__: Initialize the RTDETRDetectionModel.
        init_criterion: Initialize the loss criterion.
        loss: Compute loss for training.
        predict: Perform forward pass through the model.

    Examples:
        Initialize an RTDETR model
        >>> model = RTDETRDetectionModel("rtdetr-l.yaml", ch=3, nc=80)
        >>> results = model.predict(image_tensor)
    """

    def __init__(self, cfg="rtdetr-l.yaml", ch=3, nc=None, verbose=True):
        """Initialize the RTDETRDetectionModel.

        Args:
            cfg (str | dict): Configuration file name or path.
            ch (int): Number of input channels.
            nc (int, optional): Number of classes.
            verbose (bool): Print additional information during initialization.
        """
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        self.nc = int(self.yaml["nc"])
        for layer in self.model:
            if isinstance(layer, (GTRBackbone, LoopDVRBackbone)):
                for module in layer.modules():
                    if isinstance(module, torch.nn.BatchNorm2d):
                        module.eps, module.momentum = 1e-5, 0.1

    def load_loopdvr_pretrained(self, source="auto") -> dict:
        """Initialize only the LoopDVR backbone from a release or local state dict."""
        from ultralytics.nn.rtdetrv4.loopdvr.pretrained import load_loopdvr_pretrained

        result = load_loopdvr_pretrained(self, source)
        LOGGER.info(f"LoopDVR backbone: loaded {result['loaded']} tensors from {result['model_id']}.")
        return result

    def load_gtr_pretrained(self, source="auto") -> dict:
        """Load GTR Objects365 backbone or native GTRSeg COCO weights."""
        from ultralytics.nn.rtdetrv4.gtr.pretrained import load_gtr_pretrained

        return load_gtr_pretrained(self, source)

    def _apply(self, fn):
        """Apply a function to all tensors in the model, including decoder anchors and valid mask.

        Args:
            fn (function): The function to apply to the model.

        Returns:
            (RTDETRDetectionModel): An updated RTDETRDetectionModel object.
        """
        self = super()._apply(fn)
        m = self.model[-1]
        if hasattr(m, "anchors"):
            m.anchors = fn(m.anchors)
        if hasattr(m, "valid_mask"):
            m.valid_mask = fn(m.valid_mask)
        return self

    def fuse(self, verbose=True):
        """Fuse native Ultralytics layers and convert the integrated RT-DETRv4 graph for deployment."""
        super().fuse(verbose=verbose)
        if isinstance(self.model[-1], RTDETRv4TaskHead):
            for module in list(self.model[:-1].modules()):
                if hasattr(module, "convert_to_deploy"):
                    module.convert_to_deploy()
            self.model[-1].convert_to_deploy()
        return self

    def init_criterion(self):
        """Initialize the loss criterion for the RTDETRDetectionModel."""
        if isinstance(self.model[-1], DINOQueryDecoder):
            from ultralytics.nn.dino.criterion import DINOCriterion

            head = self.model[-1]
            return DINOCriterion(True, head.mask_points) if head.segment else DINOCriterion()
        if isinstance(self.model[-1], RTDETRv4TaskHead):
            from ultralytics.nn.rtdetrv4.criteria import (
                build_detection_criterion,
                build_edge_detection_criterion,
                build_pose_criterion,
                build_segmentation_criterion,
            )

            if isinstance(self.model[-1], GTRSegmentDecoder):
                from ultralytics.nn.rtdetrv4.gtr.criterion import GTRSegCriterion

                decoder = self.model[-1].decoder
                return GTRSegCriterion(self.nc, decoder.reg_max, decoder.group_detr)
            if isinstance(self.model[-1], RTDETRv4Segment):
                return build_segmentation_criterion(self.nc)
            if isinstance(self.model[-1], RTDETRv4Pose):
                return build_pose_criterion(self.nc, self.model[-1].kpt_shape[0])
            if isinstance(self.model[-1], RTDETRv4EdgeDetect):
                return build_edge_detection_criterion(self.nc)
            return build_detection_criterion(self.nc)
        from ultralytics.models.utils.loss import RTDETRDetectionLoss

        return RTDETRDetectionLoss(nc=self.nc, use_vfl=True)

    def loss(self, batch, preds=None):
        """Compute the loss for the given batch of data.

        Args:
            batch (dict): Dictionary containing image and label data.
            preds (tuple, optional): Precomputed model predictions.

        Returns:
            (torch.Tensor): Total loss value.
            (torch.Tensor): Main three losses in a tensor.
        """
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()

        if isinstance(self.model[-1], RTDETRv4TaskHead):
            return self._loss_rtdetrv4(batch, preds)

        img = batch["img"]
        # NOTE: preprocess gt_bbox and gt_labels to list.
        bs = img.shape[0]
        batch_idx = batch["batch_idx"]
        gt_groups = [(batch_idx == i).sum().item() for i in range(bs)]
        targets = {
            "cls": batch["cls"].to(img.device, dtype=torch.long).view(-1),
            "bboxes": batch["bboxes"].to(device=img.device),
            "batch_idx": batch_idx.to(img.device, dtype=torch.long).view(-1),
            "gt_groups": gt_groups,
        }

        if preds is None:
            preds = self.predict(img, batch=targets)
        dec_bboxes, dec_scores, enc_bboxes, enc_scores, dn_meta = preds if self.training else preds[1]
        if dn_meta is None:
            dn_bboxes, dn_scores = None, None
        else:
            dn_bboxes, dec_bboxes = torch.split(dec_bboxes, dn_meta["dn_num_split"], dim=2)
            dn_scores, dec_scores = torch.split(dec_scores, dn_meta["dn_num_split"], dim=2)

        dec_bboxes = torch.cat([enc_bboxes.unsqueeze(0), dec_bboxes])  # (7, bs, 300, 4)
        dec_scores = torch.cat([enc_scores.unsqueeze(0), dec_scores])

        loss = self.criterion(
            (dec_bboxes, dec_scores), targets, dn_bboxes=dn_bboxes, dn_scores=dn_scores, dn_meta=dn_meta
        )
        # NOTE: There are like 12 losses in RTDETR, backward with all losses but only show the main three losses.
        return sum(loss.values()), torch.as_tensor(
            [loss[k].detach() for k in ["loss_giou", "loss_class", "loss_bbox"]], device=img.device
        )

    def _build_rtdetrv4_targets(self, batch: dict) -> list:
        """Convert an Ultralytics collated batch into per-image RT-DETRv4 task targets."""
        images = batch["img"]
        batch_idx = batch["batch_idx"].to(images.device, dtype=torch.long).view(-1)
        labels = batch["cls"].to(images.device, dtype=torch.long).view(-1)
        boxes = batch["bboxes"].to(images.device)
        head = self.model[-1]
        if isinstance(head, RiOv2OBB):
            from ultralytics.nn.rtdetrv4.riov2_geometry import canonicalize_targets

            boxes = canonicalize_targets(boxes, images.shape[-2:])
        valid_obb = (boxes[..., 2:4] > 0).all(-1) if isinstance(head, RiOv2OBB) else None
        masks = batch.get("masks")
        if masks is not None:
            masks = masks.to(images.device)
        keypoints = batch.get("keypoints")
        if keypoints is not None:
            keypoints = keypoints.to(images.device)

        targets = []
        for image_index in range(images.shape[0]):
            select = batch_idx == image_index
            if valid_obb is not None:
                select &= valid_obb
            target = {"labels": labels[select], "boxes": boxes[select]}
            if isinstance(head, (RTDETRv4Segment, GTRSegmentDecoder, MaskDINOQueryDecoder)):
                if masks is None:
                    raise KeyError("RT-DETRv4 segmentation training requires batch['masks'].")
                model_args = getattr(self, "args", None)
                overlap = bool(
                    model_args.get("overlap_mask", False)
                    if isinstance(model_args, dict)
                    else getattr(model_args, "overlap_mask", False)
                )
                if overlap and masks.ndim == 3 and masks.shape[0] == images.shape[0]:
                    count = int(select.sum())
                    instance_ids = torch.arange(1, count + 1, device=masks.device)[:, None, None]
                    target["masks"] = (masks[image_index][None] == instance_ids).to(images.dtype)
                else:
                    target["masks"] = masks[select].to(images.dtype)
                if target["masks"].shape[0] != target["labels"].shape[0]:
                    raise ValueError(
                        "RT-DETR segmentation requires one independent mask per instance. Train with "
                        "`overlap_mask=False mask_ratio=1`."
                    )
            elif isinstance(head, RTDETRv4Pose):
                if keypoints is None:
                    raise KeyError("RT-DETRv4 pose training requires batch['keypoints'].")
                pose = keypoints[select]
                xy = pose[..., :2].flatten(1)
                visibility = pose[..., 2] if pose.shape[-1] > 2 else torch.ones_like(pose[..., 0])
                target["keypoints"] = torch.cat((xy, visibility.gt(0).to(xy.dtype)), dim=1)
                _, _, width, height = target["boxes"].unbind(-1)
                target["area"] = (width * height * 0.53).clamp_min(1e-6)
            targets.append(target)
        return targets

    def _loss_rtdetrv4(self, batch: dict, preds=None):
        """Compute the native RT-DETRv4/EdgeCrafter criterion and grouped log items."""
        targets = self._build_rtdetrv4_targets(batch)
        if preds is None:
            preds = self.predict(batch["img"], batch=targets)
        raw = preds[-1] if isinstance(preds, (tuple, list)) else preds
        losses = self.criterion(raw, targets)
        # Summing many ordinary half-precision logits can overflow before the multiplication by zero.
        zero = raw["pred_logits"].sum(dtype=torch.float32) * 0

        def grouped(*parts: str) -> torch.Tensor:
            values = [value for name, value in losses.items() if any(part in name for part in parts)]
            return sum(values, zero)

        box_loss = grouped("loss_bbox", "loss_giou")
        dfine_loss = grouped("loss_fgl", "loss_ddf")
        cls_loss = grouped("loss_mal", "loss_vfl", "loss_focal", "loss_ce")
        head = self.model[-1]
        if isinstance(head, DINOQueryDecoder):
            parts = [grouped("loss_bbox"), cls_loss, grouped("loss_giou")]
            if head.segment:
                parts.extend((grouped("loss_mask_bce"), grouped("loss_mask_dice")))
            loss_items = torch.stack(parts)
        elif isinstance(head, RiOv2OBB):
            loss_items = torch.stack((grouped("loss_l1", "loss_kld"), cls_loss, dfine_loss, grouped("loss_angle_fgl")))
        elif isinstance(head, RTDETRv4Pose):
            loss_items = torch.stack((box_loss + dfine_loss, grouped("loss_keypoints", "loss_oks"), cls_loss))
        elif isinstance(head, (RTDETRv4Segment, GTRSegmentDecoder)):
            loss_items = torch.stack((box_loss, cls_loss, dfine_loss, grouped("loss_mask")))
        else:
            loss_items = torch.stack((box_loss, cls_loss, dfine_loss))
        return sum(losses.values(), zero), loss_items.detach()

    def predict(self, x, profile=False, visualize=False, batch=None, augment=False, embed=None):
        """Perform a forward pass through the model.

        Args:
            x (torch.Tensor): The input tensor.
            profile (bool): If True, profile the computation time for each layer.
            visualize (bool): If True, save feature maps for visualization.
            batch (dict, optional): Ground truth data for evaluation.
            augment (bool): If True, perform data augmentation during inference.
            embed (list, optional): A list of layer indices to return embeddings from.

        Returns:
            (torch.Tensor): Model's output tensor.
        """
        y, dt, embeddings = [], [], []  # outputs
        embed = frozenset(embed) if embed else {-1}
        max_idx = max(embed)
        for m in self.model[:-1]:  # except the head part
            if m.f != -1:  # if not from previous layer
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]  # from earlier layers
            if profile:
                self._profile_one_layer(m, x, dt)
            x = m(x)  # run
            y.append(x if m.i in self.save else None)  # save output
            if visualize and isinstance(x, torch.Tensor):
                feature_visualization(x, m.type, m.i, save_dir=visualize)
            if m.i in embed:
                embeddings.append(torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1))  # flatten
                if m.i == max_idx:
                    return torch.unbind(torch.cat(embeddings, 1), dim=0)
        head = self.model[-1]
        if head.f == -1:
            head_input = x
        elif isinstance(head.f, int):
            head_input = y[head.f]
        else:
            head_input = [x if j == -1 else y[j] for j in head.f]
        x = head(head_input, batch)  # head inference
        return x


class RTDETRSegmentationModel(RTDETRDetectionModel):
    """Ultralytics model wrapper for the RT-DETRv4 D-FINE-seg instance-segmentation head."""

    def load_dfine_seg_pretrained(self, source="auto") -> dict:
        """Import the scale-matched official D-FINE-seg mask, decoder, encoder, and backbone initialization."""
        from ultralytics.nn.rtdetrv4.dfine_seg_pretrained import load_dfine_seg_pretrained

        return load_dfine_seg_pretrained(self, source)


class RTDETROBBModel(RTDETRDetectionModel):
    """Ultralytics model wrapper for RiO-DETRv2 oriented detection."""

    def __init__(self, cfg="rtdetrv4-s-obb.yaml", ch=3, nc=None, verbose=True):
        if ch != 3:
            raise ValueError("RiO-DETRv2 requires RGB input with three channels.")
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        # DetectionModel's generic YOLO initialization changes BN hyperparameters.
        # The published RiO-DETRv2 checkpoints were trained with PyTorch defaults.
        for module in self.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.eps, module.momentum = 1e-5, 0.1

    def init_criterion(self):
        from ultralytics.nn.rtdetrv4.riov2_loss import RiOv2Criterion

        return RiOv2Criterion(self.model[-1].decoder.reg_max)

    def load_rio_obb_pretrained(self, source="auto") -> dict:
        """Import official RiO-DETRv2 EMA detector weights."""
        from ultralytics.nn.rtdetrv4.riov2_pretrained import load_riov2_pretrained

        return load_riov2_pretrained(self, source)

    def load(self, weights, verbose=True):
        """Transfer v10 RiO weights into the equivalent YAML-visible graph by component name."""
        source = weights["model"] if isinstance(weights, dict) else weights
        source_head = getattr(source, "model", [None])[-1]
        if isinstance(self.model[-1], RiOv2OBBDecoder) and type(source_head) is RiOv2OBB:
            from ultralytics.nn.rtdetrv4.riov2_pretrained import riov2_state_keys

            target_keys = riov2_state_keys(self)
            source_keys = riov2_state_keys(source)
            source_state, target_state = source.state_dict(), self.state_dict()
            transfer = {
                key: source_state[source_keys[name]]
                for name, key in target_keys.items()
                if name in source_keys and source_state[source_keys[name]].shape == target_state[key].shape
            }
            self.load_state_dict(transfer, strict=False)
            if verbose:
                LOGGER.info(f"Transferred {len(transfer)}/{len(target_state)} tensors from the v10 RiO-DETRv2 layout.")
        else:
            super().load(weights, verbose=verbose)


class RTDETRPoseModel(RTDETRDetectionModel):
    """Ultralytics wrapper for the RT-DETRv4 EdgeCrafter pose and D-FINE box head."""

    def __init__(self, cfg="rtdetrv4-s-pose.yaml", ch=3, nc=None, data_kpt_shape=(None, None), verbose=True):
        if not isinstance(cfg, dict):
            cfg = yaml_model_load(cfg)
        if any(data_kpt_shape) and list(data_kpt_shape) != list(cfg.get("kpt_shape", ())):
            LOGGER.info(f"Overriding model.yaml kpt_shape={cfg.get('kpt_shape')} with kpt_shape={data_kpt_shape}")
            cfg["kpt_shape"] = list(data_kpt_shape)
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        self.kpt_shape = tuple(self.model[-1].kpt_shape)


class WorldModel(DetectionModel):
    """YOLOv8 World Model.

    This class implements the YOLOv8 World model for open-vocabulary object detection, supporting text-based class
    specification and CLIP model integration for zero-shot detection capabilities.

    Attributes:
        txt_feats (torch.Tensor): Text feature embeddings for classes.
        clip_model (torch.nn.Module): CLIP model for text encoding.

    Methods:
        __init__: Initialize YOLOv8 world model.
        set_classes: Set classes for offline inference.
        get_text_pe: Get text positional embeddings.
        predict: Perform forward pass with text features.
        loss: Compute loss with text features.

    Examples:
        Initialize a world model
        >>> model = WorldModel("yolov8s-world.yaml", ch=3, nc=80)
        >>> model.set_classes(["person", "car", "bicycle"])
        >>> results = model.predict(image_tensor)
    """

    def __init__(self, cfg="yolov8s-world.yaml", ch=3, nc=None, verbose=True):
        """Initialize YOLOv8 world model with given config and parameters.

        Args:
            cfg (str | dict): Model configuration file path or dictionary.
            ch (int): Number of input channels.
            nc (int, optional): Number of classes.
            verbose (bool): Whether to display model information.
        """
        self.txt_feats = torch.randn(1, nc or 80, 512)  # features placeholder
        self.clip_model = None  # CLIP model placeholder
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)

    def set_classes(self, text, batch=80, cache_clip_model=True):
        """Set classes in advance so that model could do offline-inference without clip model.

        Args:
            text (list[str]): List of class names.
            batch (int): Batch size for processing text tokens.
            cache_clip_model (bool): Whether to cache the CLIP model.
        """
        self.txt_feats = self.get_text_pe(text, batch=batch, cache_clip_model=cache_clip_model)
        self.model[-1].nc = len(text)

    def get_text_pe(self, text, batch=80, cache_clip_model=True):
        """Get text positional embeddings using the CLIP model.

        Args:
            text (list[str]): List of class names.
            batch (int): Batch size for processing text tokens.
            cache_clip_model (bool): Whether to cache the CLIP model.

        Returns:
            (torch.Tensor): Text positional embeddings.
        """
        from ultralytics.nn.text_model import build_text_model

        device = next(self.model.parameters()).device
        if not getattr(self, "clip_model", None) and cache_clip_model:
            # For backwards compatibility of models lacking clip_model attribute
            self.clip_model = build_text_model("clip:ViT-B/32", device=device)
        model = self.clip_model if cache_clip_model else build_text_model("clip:ViT-B/32", device=device)
        text_token = model.tokenize(text)
        txt_feats = [model.encode_text(token).detach() for token in text_token.split(batch)]
        txt_feats = txt_feats[0] if len(txt_feats) == 1 else torch.cat(txt_feats, dim=0)
        return txt_feats.reshape(-1, len(text), txt_feats.shape[-1])

    def predict(self, x, profile=False, visualize=False, txt_feats=None, augment=False, embed=None):
        """Perform a forward pass through the model.

        Args:
            x (torch.Tensor): The input tensor.
            profile (bool): If True, profile the computation time for each layer.
            visualize (bool): If True, save feature maps for visualization.
            txt_feats (torch.Tensor, optional): The text features, use it if it's given.
            augment (bool): If True, perform data augmentation during inference.
            embed (list, optional): A list of layer indices to return embeddings from.

        Returns:
            (torch.Tensor): Model's output tensor.
        """
        txt_feats = (self.txt_feats if txt_feats is None else txt_feats).to(device=x.device, dtype=x.dtype)
        if txt_feats.shape[0] != x.shape[0] or self.model[-1].export:
            txt_feats = txt_feats.expand(x.shape[0], -1, -1)
        ori_txt_feats = txt_feats.clone()
        y, dt, embeddings = [], [], []  # outputs
        embed = frozenset(embed) if embed else {-1}
        max_idx = max(embed)
        for m in self.model:  # except the head part
            if m.f != -1:  # if not from previous layer
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]  # from earlier layers
            if profile:
                self._profile_one_layer(m, x, dt)
            if isinstance(m, C2fAttn):
                x = m(x, txt_feats)
            elif isinstance(m, WorldDetect):
                x = m(x, ori_txt_feats)
            elif isinstance(m, ImagePoolingAttn):
                txt_feats = m(x, txt_feats)
            else:
                x = m(x)  # run

            y.append(x if m.i in self.save else None)  # save output
            if visualize:
                feature_visualization(x, m.type, m.i, save_dir=visualize)
            if m.i in embed:
                embeddings.append(torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1))  # flatten
                if m.i == max_idx:
                    return torch.unbind(torch.cat(embeddings, 1), dim=0)
        return x

    def loss(self, batch, preds=None):
        """Compute loss.

        Args:
            batch (dict): Batch to compute loss on.
            preds (torch.Tensor | list[torch.Tensor], optional): Predictions.
        """
        if not hasattr(self, "criterion"):
            self.criterion = self.init_criterion()

        if preds is None:
            preds = self.forward(batch["img"], txt_feats=batch["txt_feats"])
        return self.criterion(preds, batch)


class YOLOEModel(DetectionModel):
    """YOLOE detection model.

    This class implements the YOLOE architecture for efficient object detection with text and visual prompts, supporting
    both prompt-based and prompt-free inference modes.

    Attributes:
        pe (torch.Tensor): Prompt embeddings for classes.
        clip_model (torch.nn.Module): CLIP model for text encoding.

    Methods:
        __init__: Initialize YOLOE model.
        get_text_pe: Get text positional embeddings.
        get_visual_pe: Get visual embeddings.
        set_vocab: Set vocabulary for prompt-free model.
        get_vocab: Get fused vocabulary layer.
        set_classes: Set classes for offline inference.
        get_cls_pe: Get class positional embeddings.
        predict: Perform forward pass with prompts.
        loss: Compute loss with prompts.

    Examples:
        Initialize a YOLOE model
        >>> model = YOLOEModel("yoloe-v8s.yaml", ch=3, nc=80)
        >>> results = model.predict(image_tensor, tpe=text_embeddings)
    """

    def __init__(self, cfg="yoloe-v8s.yaml", ch=3, nc=None, verbose=True):
        """Initialize YOLOE model with given config and parameters.

        Args:
            cfg (str | dict): Model configuration file path or dictionary.
            ch (int): Number of input channels.
            nc (int, optional): Number of classes.
            verbose (bool): Whether to display model information.
        """
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        self.text_model = self.yaml.get("text_model", "mobileclip:blt")

    @smart_inference_mode()
    def get_text_pe(self, text, batch=80, cache_clip_model=False, without_reprta=False):
        """Get text positional embeddings using the CLIP model.

        Args:
            text (list[str]): List of class names.
            batch (int): Batch size for processing text tokens.
            cache_clip_model (bool): Whether to cache the CLIP model.
            without_reprta (bool): Whether to return text embeddings without reprta module processing.

        Returns:
            (torch.Tensor): Text positional embeddings.
        """
        from ultralytics.nn.text_model import build_text_model

        device = next(self.model.parameters()).device
        if not getattr(self, "clip_model", None) and cache_clip_model:
            # For backwards compatibility of models lacking clip_model attribute
            self.clip_model = build_text_model(getattr(self, "text_model", "mobileclip:blt"), device=device)

        model = (
            self.clip_model
            if cache_clip_model
            else build_text_model(getattr(self, "text_model", "mobileclip:blt"), device=device)
        )
        text_token = model.tokenize(text)
        txt_feats = [model.encode_text(token).detach() for token in text_token.split(batch)]
        txt_feats = txt_feats[0] if len(txt_feats) == 1 else torch.cat(txt_feats, dim=0)
        txt_feats = txt_feats.reshape(-1, len(text), txt_feats.shape[-1])
        if without_reprta:
            return txt_feats

        head = self.model[-1]
        assert isinstance(head, YOLOEDetect)
        return head.get_tpe(txt_feats)  # run auxiliary text head

    @smart_inference_mode()
    def get_visual_pe(self, img, visual):
        """Get visual positional embeddings.

        Args:
            img (torch.Tensor): Input image tensor.
            visual (torch.Tensor): Visual features.

        Returns:
            (torch.Tensor): Visual positional embeddings.
        """
        return self(img, vpe=visual, return_vpe=True)

    def set_vocab(self, vocab, names):
        """Set vocabulary for the prompt-free model.

        Args:
            vocab (nn.ModuleList): List of vocabulary items.
            names (list[str]): List of class names.
        """
        assert not self.training
        head = self.model[-1]
        assert isinstance(head, YOLOEDetect)

        # Cache anchors for head
        device = next(self.parameters()).device
        self(torch.empty(1, 3, self.args["imgsz"], self.args["imgsz"]).to(device))  # warmup

        cv3 = getattr(head, "one2one_cv3", head.cv3)
        cv2 = getattr(head, "one2one_cv2", head.cv2)

        # re-parameterization for prompt-free model
        self.model[-1].lrpc = nn.ModuleList(
            LRPCHead(cls, pf[-1], loc[-1], enabled=i != 2) for i, (cls, pf, loc) in enumerate(zip(vocab, cv3, cv2))
        )
        for loc_head, cls_head in zip(head.cv2, head.cv3):
            assert isinstance(loc_head, nn.Sequential)
            assert isinstance(cls_head, nn.Sequential)
            del loc_head[-1]
            del cls_head[-1]
        self.model[-1].nc = len(names)
        self.names = check_class_names(names)

    def get_vocab(self, names):
        """Get fused vocabulary layer from the model.

        Args:
            names (list[str]): List of class names.

        Returns:
            (nn.ModuleList): List of vocabulary modules.
        """
        assert not self.training
        head = self.model[-1]
        assert isinstance(head, YOLOEDetect)
        assert not head.is_fused

        tpe = self.get_text_pe(names)
        self.set_classes(names, tpe)
        device = next(self.model.parameters()).device
        head.fuse(self.pe.to(device))  # fuse prompt embeddings to classify head

        cv3 = getattr(head, "one2one_cv3", head.cv3)
        vocab = nn.ModuleList()
        for cls_head in cv3:
            assert isinstance(cls_head, nn.Sequential)
            vocab.append(cls_head[-1])
        return vocab

    def set_classes(self, names, embeddings):
        """Set classes in advance so that model could do offline-inference without clip model.

        Args:
            names (list[str]): List of class names.
            embeddings (torch.Tensor): Embeddings tensor.
        """
        assert not hasattr(self.model[-1], "lrpc"), (
            "Prompt-free model does not support setting classes. Please try with Text/Visual prompt models."
        )
        assert embeddings.ndim == 3
        self.pe = embeddings
        self.model[-1].nc = len(names)
        self.names = check_class_names(names)

    def get_cls_pe(self, tpe, vpe):
        """Get class positional embeddings.

        Args:
            tpe (torch.Tensor | None): Text positional embeddings.
            vpe (torch.Tensor | None): Visual positional embeddings.

        Returns:
            (torch.Tensor): Class positional embeddings.
        """
        all_pe = []
        if tpe is not None:
            assert tpe.ndim == 3
            all_pe.append(tpe)
        if vpe is not None:
            assert vpe.ndim == 3
            all_pe.append(vpe)
        if not all_pe:
            all_pe.append(getattr(self, "pe", torch.zeros(1, 80, 512)))
        return torch.cat(all_pe, dim=1)

    def predict(
        self, x, profile=False, visualize=False, tpe=None, augment=False, embed=None, vpe=None, return_vpe=False
    ):
        """Perform a forward pass through the model.

        Args:
            x (torch.Tensor): The input tensor.
            profile (bool): If True, profile the computation time for each layer.
            visualize (bool): If True, save feature maps for visualization.
            tpe (torch.Tensor, optional): Text positional embeddings.
            augment (bool): If True, perform data augmentation during inference.
            embed (list, optional): A list of layer indices to return embeddings from.
            vpe (torch.Tensor, optional): Visual positional embeddings.
            return_vpe (bool): If True, return visual positional embeddings.

        Returns:
            (torch.Tensor): Model's output tensor.
        """
        y, dt, embeddings = [], [], []  # outputs
        b = x.shape[0]
        embed = frozenset(embed) if embed else {-1}
        max_idx = max(embed)
        for m in self.model:  # except the head part
            if m.f != -1:  # if not from previous layer
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]  # from earlier layers
            if profile:
                self._profile_one_layer(m, x, dt)
            if isinstance(m, YOLOEDetect):
                vpe = m.get_vpe(x, vpe) if vpe is not None else None
                if return_vpe:
                    assert vpe is not None
                    assert not self.training
                    return vpe
                cls_pe = self.get_cls_pe(m.get_tpe(tpe), vpe).to(device=x[0].device, dtype=x[0].dtype)
                if cls_pe.shape[0] != b or m.export:
                    cls_pe = cls_pe.expand(b, -1, -1)
                x.append(cls_pe)  # adding cls embedding
            x = m(x)  # run

            y.append(x if m.i in self.save else None)  # save output
            if visualize:
                feature_visualization(x, m.type, m.i, save_dir=visualize)
            if m.i in embed:
                embeddings.append(torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1))  # flatten
                if m.i == max_idx:
                    return torch.unbind(torch.cat(embeddings, 1), dim=0)
        return x

    def loss(self, batch, preds=None):
        """Compute loss.

        Args:
            batch (dict): Batch to compute loss on.
            preds (torch.Tensor | list[torch.Tensor], optional): Predictions.
        """
        if not hasattr(self, "criterion"):
            from ultralytics.utils.loss import TVPDetectLoss

            visual_prompt = batch.get("visuals", None) is not None  # TODO
            self.criterion = (
                (E2ELoss(self, TVPDetectLoss) if getattr(self, "end2end", False) else TVPDetectLoss(self))
                if visual_prompt
                else self.init_criterion()
            )
        if preds is None:
            preds = self.forward(
                batch["img"],
                tpe=None if "visuals" in batch else batch.get("txt_feats", None),
                vpe=batch.get("visuals", None),
            )
        return self.criterion(preds, batch)


class YOLOESegModel(YOLOEModel, SegmentationModel):
    """YOLOE segmentation model.

    This class extends YOLOEModel to handle instance segmentation tasks with text and visual prompts, providing
    specialized loss computation for pixel-level object detection and segmentation.

    Methods:
        __init__: Initialize YOLOE segmentation model.
        loss: Compute loss with prompts for segmentation.

    Examples:
        Initialize a YOLOE segmentation model
        >>> model = YOLOESegModel("yoloe-v8s-seg.yaml", ch=3, nc=80)
        >>> results = model.predict(image_tensor, tpe=text_embeddings)
    """

    def __init__(self, cfg="yoloe-v8s-seg.yaml", ch=3, nc=None, verbose=True):
        """Initialize YOLOE segmentation model with given config and parameters.

        Args:
            cfg (str | dict): Model configuration file path or dictionary.
            ch (int): Number of input channels.
            nc (int, optional): Number of classes.
            verbose (bool): Whether to display model information.
        """
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)

    def loss(self, batch, preds=None):
        """Compute loss.

        Args:
            batch (dict): Batch to compute loss on.
            preds (torch.Tensor | list[torch.Tensor], optional): Predictions.
        """
        if not hasattr(self, "criterion"):
            from ultralytics.utils.loss import TVPSegmentLoss

            visual_prompt = batch.get("visuals", None) is not None  # TODO
            self.criterion = (
                (E2ELoss(self, TVPSegmentLoss) if getattr(self, "end2end", False) else TVPSegmentLoss(self))
                if visual_prompt
                else self.init_criterion()
            )

        return super().loss(batch, preds)


class Ensemble(torch.nn.ModuleList):
    """Ensemble of models.

    This class allows combining multiple YOLO models into an ensemble for improved performance through model averaging
    or other ensemble techniques.

    Methods:
        __init__: Initialize an ensemble of models.
        forward: Generate predictions from all models in the ensemble.

    Examples:
        Create an ensemble of models
        >>> ensemble = Ensemble()
        >>> ensemble.append(model1)
        >>> ensemble.append(model2)
        >>> results = ensemble(image_tensor)
    """

    def __init__(self):
        """Initialize an ensemble of models."""
        super().__init__()

    def forward(self, x, augment=False, profile=False, visualize=False):
        """Run ensemble forward pass and concatenate predictions from all models.

        Args:
            x (torch.Tensor): Input tensor.
            augment (bool): Whether to augment the input.
            profile (bool): Whether to profile the model.
            visualize (bool): Whether to visualize the features.

        Returns:
            (torch.Tensor): Concatenated predictions from all models.
            (None): Always None for ensemble inference.
        """
        y = [module(x, augment, profile, visualize)[0] for module in self]
        # y = torch.stack(y).max(0)[0]  # max ensemble
        # y = torch.stack(y).mean(0)  # mean ensemble
        y = torch.cat(y, 2)  # nms ensemble, y shape(B, HW, C*num_models)
        return y, None  # inference, train output


# Functions ------------------------------------------------------------------------------------------------------------


@contextlib.contextmanager
def temporary_modules(modules=None, attributes=None):
    """Context manager for temporarily adding or modifying modules in Python's module cache (`sys.modules`).

    This function can be used to change the module paths during runtime. It's useful when refactoring code, where you've
    moved a module from one location to another, but you still want to support the old import paths for backwards
    compatibility.

    Args:
        modules (dict, optional): A dictionary mapping old module paths to new module paths.
        attributes (dict, optional): A dictionary mapping old module attributes to new module attributes.

    Examples:
        >>> with temporary_modules({"old.module": "new.module"}, {"old.module.attribute": "new.module.attribute"}):
        >>> import old.module  # this will now import new.module
        >>> from old.module import attribute  # this will now import new.module.attribute

    Notes:
        The changes are only in effect inside the context manager and are undone once the context manager exits.
        Be aware that directly manipulating `sys.modules` can lead to unpredictable results, especially in larger
        applications or libraries. Use this function with caution.
    """
    if modules is None:
        modules = {}
    if attributes is None:
        attributes = {}
    import sys
    from importlib import import_module

    try:
        # Set attributes in sys.modules under their old name
        for old, new in attributes.items():
            old_module, old_attr = old.rsplit(".", 1)
            new_module, new_attr = new.rsplit(".", 1)
            setattr(import_module(old_module), old_attr, getattr(import_module(new_module), new_attr))

        # Set modules in sys.modules under their old name
        for old, new in modules.items():
            sys.modules[old] = import_module(new)

        yield
    finally:
        # Remove the temporary module paths
        for old in modules:
            if old in sys.modules:
                del sys.modules[old]


class _SafeLoad:
    """Opt-in restricted checkpoint loading: reconstruct only known model classes (`weights_only=True` plus an
    allow-list) and build models without `eval()`.

    Enabled per-process by the `ULTRALYTICS_SAFE_LOAD` env flag, or per-call by `torch_safe_load(..., safe_only=True)`.
    Default loading (flag off) is unchanged.
    """

    # Restricted loading reconstructs allow-listed classes via the torch.serialization.safe_globals context manager,
    # added in torch 2.5. On older torch it is unavailable, so restricted loading degrades to a standard load there.
    SUPPORTED = hasattr(torch.serialization, "safe_globals")
    _globals = None  # cached allow-list, built once
    _local = threading.local()  # per-thread flag set while a weights_only load is in progress

    @classmethod
    def restricted(cls):
        """Whether model construction should use the no-eval, known-layer path (env flag or an in-progress load)."""
        return cls.SUPPORTED and (SAFE_LOAD or getattr(cls._local, "active", False))

    @classmethod
    @contextlib.contextmanager
    def loading(cls):
        """Load with `weights_only=True`: scope the allow-list to this load and mark the thread restricted, so a
        checkpoint that reaches model construction (parse_model) also uses the no-eval, known-layer path.
        """
        if cls._globals is None:
            cls._globals = cls._build()
        cls._local.active = True
        try:
            with torch.serialization.safe_globals(cls._globals):
                yield
        finally:
            cls._local.active = False

    @staticmethod
    def activation(act):
        """Resolve a model-yaml `activation` spec to a `torch.nn` module instance without `eval()`.

        Accepts only the documented `[torch.]nn.<Class>(literal args)` shape (e.g. `nn.SiLU()`,
        `torch.nn.LeakyReLU(0.1)`) with literal arguments, and rejects anything else.
        """
        import ast

        try:
            call = ast.parse(act.strip(), mode="eval").body
            assert isinstance(call, ast.Call)
            attrs = []
            node = call.func
            while isinstance(node, ast.Attribute):  # unwind e.g. torch.nn.SiLU -> ["SiLU","nn","torch"]
                attrs.append(node.attr)
                node = node.value
            assert isinstance(node, ast.Name)
            attrs.append(node.id)  # e.g. ["SiLU", "nn"] or ["SiLU", "nn", "torch"]
            assert attrs[1:] in (["nn"], ["nn", "torch"]), "activation must be a torch.nn class"
            klass = getattr(nn, attrs[0])
            assert isinstance(klass, type) and issubclass(klass, nn.Module)
            args = [ast.literal_eval(a) for a in call.args]
            kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
            return klass(*args, **kwargs)
        except Exception as e:
            raise TypeError(
                emojis(f"ERROR ❌️ unsupported activation '{act}' blocked during restricted model load.")
            ) from e

    @classmethod
    def _build(cls):
        """Auto-discover `nn.Module` subclasses across `torch.nn` and the ultralytics model families, registered under
        every namespace path they are reachable from (covering re-exports such as `block.RealNVP` as
        `head.RealNVP`), plus torchvision transforms and legacy aliases.

        Returns:
            (list): Items for `torch.serialization.safe_globals` — classes and `(obj, "module.Name")` aliases.
        """
        import enum
        import importlib
        import inspect
        import pathlib
        import pkgutil

        import torch.nn.modules as torch_nn

        import ultralytics.nn.dino as ul_dino
        import ultralytics.nn.modules as ul_nn
        import ultralytics.nn.rtdetrv4 as ul_rtdetrv4
        import ultralytics.nn.tasks as ul_tasks

        allow = []

        def _scan(pkg):
            mods = [pkg]
            if hasattr(pkg, "__path__"):  # package: include all submodules
                for info in pkgutil.iter_modules(pkg.__path__, f"{pkg.__name__}."):
                    try:
                        mods.append(importlib.import_module(info.name))
                    except Exception:  # optional/oddball submodule — skip
                        continue
            for mod in mods:
                for name, klass in inspect.getmembers(mod, inspect.isclass):
                    if issubclass(klass, nn.Module):
                        # Register under the path the class is reachable from — matches how a checkpoint pickled it.
                        allow.append((klass, f"{mod.__name__}.{name}"))

        _scan(torch_nn)  # PyTorch nn modules
        _scan(ul_nn)  # ultralytics block/conv/head/transformer
        _scan(ul_rtdetrv4)  # complete RT-DETRv4/EdgeCrafter architecture and task heads
        _scan(ul_dino)
        _scan(ul_rtdetrv4.gtr)
        _scan(ul_rtdetrv4.loopdvr)
        _scan(ul_tasks)  # ultralytics task models

        # Non-nn.Module data globals in official checkpoints, incl. the pre-8.0.44 `ultralytics.yolo.utils` path.
        allow.append(IterableSimpleNamespace)
        allow.append((IterableSimpleNamespace, "ultralytics.yolo.utils.IterableSimpleNamespace"))

        # Classification preprocessing transforms.
        try:
            import torchvision.transforms.transforms as tvt
            from torchvision.transforms.functional import InterpolationMode

            allow += [tvt.Compose, tvt.Normalize, tvt.Resize, tvt.CenterCrop, tvt.ToTensor, InterpolationMode]
        except ImportError:
            pass

        # Legacy/cross-platform aliases (pickled paths with no current class namespace), mirroring temporary_modules().
        from ultralytics.utils.loss import E2EDetectLoss

        def _getattr(obj, name):  # ckpts pickle `Detect.forward` and `InterpolationMode.BILINEAR` via getattr
            if isinstance(obj, type) and not name.startswith("__") and issubclass(obj, (nn.Module, enum.Enum)):
                return getattr(obj, name)
            raise pickle.UnpicklingError(f"unsafe getattr({obj!r}, {name!r}) blocked during restricted model load")

        allow += [
            (nn.Identity, "ultralytics.nn.modules.block.Silence"),  # YOLOv9e
            (DetectionModel, "ultralytics.nn.tasks.YOLOv10DetectionModel"),  # YOLOv10
            (E2EDetectLoss, "ultralytics.utils.loss.v10DetectLoss"),  # YOLOv10
            (_getattr, "builtins.getattr"),  # non-det YOLOv8, YOLO11 ckpts (restrict to nn.Module attrs)
        ]
        if WINDOWS:
            allow += [
                pathlib.WindowsPath,
                (pathlib.WindowsPath, "pathlib.WindowsPath"),
                (pathlib.WindowsPath, "pathlib.PosixPath"),
                (pathlib.WindowsPath, f"{pathlib.PosixPath.__module__}.{pathlib.PosixPath.__qualname__}"),
            ]
        else:
            allow += [
                pathlib.PosixPath,
                (pathlib.PosixPath, "pathlib.PosixPath"),
                (pathlib.PosixPath, "pathlib.WindowsPath"),
                (pathlib.PosixPath, f"{pathlib.WindowsPath.__module__}.{pathlib.WindowsPath.__qualname__}"),
            ]
        return allow


def torch_safe_load(weight, safe_only=None):
    """Attempt to load a PyTorch model with the torch.load() function. If a ModuleNotFoundError is raised, it catches
    the error, logs a warning message, and attempts to install the missing module via the check_requirements()
    function. After installation, the function again attempts to load the model using torch.load().

    Args:
        weight (str | Path): The file path of the PyTorch model.
        safe_only (bool, optional): Load with `torch.load(weights_only=True)`, reconstructing only the known
            Ultralytics/torch model classes on the allow-list. Defaults to the `ULTRALYTICS_SAFE_LOAD` environment
            variable (off), so standard usage is unchanged; set the env to opt in.

    Returns:
        (dict): The loaded model checkpoint.
        (str): The loaded filename.

    Examples:
        >>> from ultralytics.nn.tasks import torch_safe_load
        >>> ckpt, file = torch_safe_load("path/to/best.pt", safe_only=True)
    """
    from ultralytics.utils.downloads import GITHUB_ASSETS_NAMES, attempt_download_asset

    if safe_only is None:
        safe_only = SAFE_LOAD
    if safe_only and not _SafeLoad.SUPPORTED:
        safe_only = False
    check_suffix(file=weight, suffix=".pt")
    file = attempt_download_asset(weight)  # search online if missing locally

    def _load():
        with temporary_modules(
            modules={
                "ultralytics.yolo.utils": "ultralytics.utils",
                "ultralytics.yolo.v8": "ultralytics.models.yolo",
                "ultralytics.yolo.data": "ultralytics.data",
            },
            attributes={
                "ultralytics.nn.modules.block.Silence": "torch.nn.Identity",  # YOLOv9e
                "ultralytics.nn.tasks.YOLOv10DetectionModel": "ultralytics.nn.tasks.DetectionModel",  # YOLOv10
                "ultralytics.utils.loss.v10DetectLoss": "ultralytics.utils.loss.E2EDetectLoss",  # YOLOv10
                # resolve cross-platform pathlib pickle incompatibility
                **(
                    {"pathlib.PosixPath": "pathlib.WindowsPath"}
                    if WINDOWS
                    else {"pathlib.WindowsPath": "pathlib.PosixPath"}
                ),
            },
        ):
            if safe_only:
                with _SafeLoad.loading():  # weights_only load scoped to the known-class allow-list
                    return torch_load(file, map_location="cpu", weights_only=True)
            return torch_load(file, map_location="cpu")

    try:
        ckpt = _load()

    except RuntimeError as e:
        # Recover only a corrupt cached official asset requested by bare name; never touch user-supplied paths.
        name = Path(str(weight)).name
        if "PytorchStreamReader" not in str(e) or str(weight) != name or name not in GITHUB_ASSETS_NAMES:
            raise
        LOGGER.warning(f"Corrupt cache {file}, re-downloading {weight}...")
        Path(file).unlink(missing_ok=True)
        file = attempt_download_asset(weight)
        ckpt = _load()

    except ModuleNotFoundError as e:  # e.name is missing module name
        if e.name in {"models", "models.yolo", "models.common", "models.experimental"}:
            raise TypeError(
                emojis(
                    f"ERROR ❌️ {weight} appears to be an Ultralytics YOLOv5 model originally trained "
                    f"with https://github.com/ultralytics/yolov5. This model is NOT forwards compatible with "
                    f"YOLOv8 at https://github.com/ultralytics/ultralytics."
                    f"\nRecommend fixes are to train a new model using the latest 'ultralytics' package or to "
                    f"run a command with an official Ultralytics model, i.e. 'yolo predict model=yolo26n.pt'"
                )
            ) from e
        elif e.name == "numpy._core":
            raise ModuleNotFoundError(
                emojis(
                    f"ERROR ❌️ {weight} requires numpy>=1.26.1, however numpy=={__import__('numpy').__version__} is installed."
                )
            ) from e
        elif e.name and e.name.startswith("ultralytics."):
            raise ModuleNotFoundError(
                emojis(
                    f"ERROR ❌️ {weight} requires missing Ultralytics module '{e.name}'. "
                    "Train a new model using the latest 'ultralytics' package or run a command with an official "
                    "Ultralytics model, i.e. 'yolo predict model=yolo26n.pt'"
                )
            ) from e
        if safe_only:
            # Under weights_only loading, do not auto-install a module named by the checkpoint or fall back to a
            # weights_only=False reload.
            raise
        LOGGER.warning(
            f"{weight} appears to require '{e.name}', which is not in Ultralytics requirements."
            f"\nAutoInstall will run now for '{e.name}' but this feature will be removed in the future."
            f"\nRecommend fixes are to train a new model using the latest 'ultralytics' package or to "
            f"run a command with an official Ultralytics model, i.e. 'yolo predict model=yolo26n.pt'"
        )
        check_requirements(e.name)  # install missing module
        ckpt = torch_load(file, map_location="cpu")

    except pickle.UnpicklingError as e:
        # weights_only=True encountered a global outside the allow-list. The default (weights_only=False) path can also
        # raise this for a corrupt or legacy file, so re-raise verbatim there to preserve existing behavior.
        if not safe_only:
            raise
        raise TypeError(
            emojis(
                f"ERROR ❌️ {weight} references types outside the supported Ultralytics checkpoint format. "
                f"Use an official Ultralytics model, i.e. 'yolo predict model=yolo26n.pt'"
            )
        ) from e

    if not isinstance(ckpt, dict):
        # File is likely a YOLO instance saved with i.e. torch.save(model, "saved_model.pt")
        LOGGER.warning(
            f"The file '{weight}' appears to be improperly saved or formatted. "
            f"For optimal results, use model.save('filename.pt') to correctly save YOLO models."
        )
        ckpt = {"model": ckpt.model}

    return ckpt, file


def load_checkpoint(weight, device=None, inplace=True, fuse=False):
    """Load single model weights.

    Args:
        weight (str | Path): Model weight path.
        device (torch.device, optional): Device to load model to.
        inplace (bool): Whether to do inplace operations.
        fuse (bool): Whether to fuse model.

    Returns:
        (torch.nn.Module): Loaded model.
        (dict): Model checkpoint dictionary.
    """
    if str(weight).lower().startswith(REMOTE_FILE_PREFIXES):
        weight = check_file(weight, download_dir=SETTINGS["weights_dir"])
    ckpt, weight = torch_safe_load(weight)  # load ckpt
    args = {**DEFAULT_CFG_DICT, **(ckpt.get("train_args", {}))}  # combine model and default args, preferring model args
    candidate = ckpt.get("ema") or ckpt.get("model")
    if not isinstance(candidate, torch.nn.Module):
        raise TypeError(
            emojis(
                f"ERROR ❌️ {weight} references types outside the supported Ultralytics checkpoint format. "
                f"Use an official Ultralytics model, i.e. 'yolo predict model=yolo26n.pt'"
            )
        )
    model = candidate.float()  # FP32 model

    # Model compatibility updates
    if type(model) is SegmentationModel and isinstance(model.model[-1], GTRSegmentDecoder):
        # v11 could save a GTR YAML with a custom name in the YOLO segmentation wrapper.
        model.__class__ = RTDETRSegmentationModel
        model.nc = model.model[-1].nc
        model.task = "segment"
        model.criterion = None
    model.args = args  # attach args to model
    model.pt_path = str(weight)  # attach *.pt file path to model as string (avoids WindowsPath pickle issues)
    model.task = getattr(model, "task", guess_model_task(model))
    if not hasattr(model, "stride"):
        model.stride = torch.tensor([32.0])

    model = (model.fuse() if fuse and hasattr(model, "fuse") else model).eval().to(device)  # model in eval mode

    # Module updates
    for m in model.modules():
        if hasattr(m, "inplace"):
            m.inplace = inplace
        elif isinstance(m, torch.nn.Upsample) and not hasattr(m, "recompute_scale_factor"):
            m.recompute_scale_factor = None  # torch 1.11.0 compatibility

    # Return model and ckpt
    return model, ckpt


def parse_model(d, ch, verbose=True):
    """Parse a YOLO model.yaml dictionary into a PyTorch model.

    Args:
        d (dict): Model dictionary.
        ch (int): Input channels.
        verbose (bool): Whether to print model details.

    Returns:
        (torch.nn.Sequential): PyTorch model.
        (list): Sorted list of layer indices whose outputs need to be saved.
    """
    import ast

    # Args
    legacy = True  # backward compatibility for v3/v5/v8/v9 models
    max_channels = float("inf")
    nc, act, scales, end2end, rtmo, rlepose = (d.get(x) for x in ("nc", "activation", "scales", "end2end", "rtmo", "rlepose"))
    reg_max = d.get("reg_max", 16)
    depth, width, kpt_shape = (d.get(x, 1.0) for x in ("depth_multiple", "width_multiple", "kpt_shape"))
    scale = d.get("scale")
    threshold = 0
    if scales:
        if not scale:
            scale = next(iter(scales.keys()))
            LOGGER.warning(f"no model scale passed. Assuming scale='{scale}'.")
        if len(scales[scale]) == 4:
            depth, width, max_channels, threshold = scales[scale]
        else:
            depth, width, max_channels = scales[scale]

    Conv.default_act = nn.SiLU()

    restricted = _SafeLoad.restricted()
    if act:
        # redefine default activation, i.e. Conv.default_act = torch.nn.SiLU(). Under restricted loading, resolve the
        # spec without eval() (see _SafeLoad.activation).
        Conv.default_act = _SafeLoad.activation(act) if restricted else eval(act)
        if verbose:
            LOGGER.info(f"{colorstr('activation:')} {act}")  # print

    if verbose:
        LOGGER.info(f"\n{'':>3}{'from':>20}{'n':>3}{'params':>10}  {'module':<45}{'arguments':<30}")
    ch = [ch]
    layers, save, c2 = [], [], ch[-1]  # layers, savelist, ch out
    backbone = False

    base_modules = frozenset(
        {
            Classify,
            MV2Block,
            ES_MOE,
            OptimizedMOEImproved,
            HybridAdaptiveGateMoE,
            LowRankHybridAdaptiveGateMoE,
            RepConv,
            ConvMS,
            OREPA,
            C2fMLLABlock,
            C2fMoA,
            C2fMoT,
            MSFM,
            C2f_SCConv,
            Conv,
            Conv_BCN,
            FDConv_cfg,
            FDConv_v2,
            DualConv,
            ConvTranspose,
            GhostConv,
            Bottleneck,
            BottleneckCSP,
            BottleneckCSP2,
            BottleneckCSPA, 
            BottleneckCSPB, 
            BottleneckCSPC,
            GhostBottleneck,
            SPP,
            SPPF,
            SPPF_AttnRes_Pyramid,
            C2fPSA,
            C2PSA,
            FdamBlock,
            DWConv,
            Focus,
            C1,
            C2,
            C2f,
            RTMBlock,
            C3k2,
            RepNCSPELAN4,
            ELAN1,
            ADown,
            AConv,
            SPPELAN,
            C2fAttn,
            C3,
            C3TR,
            C3Ghost,
            nn.ConvTranspose2d,
            DWConvTranspose2d,
            C3x,
            RepC3,
            PSA,
            SCDown,
            C2fCIB,
            RepConv_v7,
            SPPCSP, 
            SPPCSPC,
            SPPFCSPC,
            DepthSepConv,
            C2f_DCN, 
            C3_DCN,
            DCNv2,
            DownC,
            RepBlock,
            SimConv,
            SimSPPF,
            RepVGGBlock,
            CBH,
            LC_Block,
            Dense,
            conv_bn_relu_maxpool,
            Shuffle_Block,
            DWConvblock,
            CPCAChannelAttention,
            C3C2,
            CNeB,
            GAMAttention,
            ResCSPA,
            ResCSPB,
            ResCSPC,
            ResXCSPA,
            ResXCSPB,
            ResXCSPC,
            ES_Bottleneck,
            MobileOneBlock,
            CAConv,
            C2f_TripletAt,
            C3_TripletAt,
            C2f_DLKA,
            C3_DLKA,
            conv_bn_hswish, 
            MobileNetV3_InvertedResidual,
            mobilev3_bneck,
            RepNCSPELAN4, 
            RepNCSPELAN4_low,
            RepNCSPELAN4_high,
            OREPANCSPELAN4,
            SimAM,
            AKConv,
            RepNCSP_AKConv,
            RepNCSPELAN4AKConv,
            KANRepNCSPELAN4,
            FasterRepNCSPELAN4,
            PRepNCSPELAN4,
            PConv,
            DCNV3_YoLo,
            DCNV3RepNCSPELAN4,
            Bottleneck_DCNV3,
            C2f_DCNV3,
            ODConv_3rd,
            ConvNextBlock,
            Yolov7_Tiny_E_ELAN,
            Yolov7_Tiny_SPP,
            Yolov7_Tiny_E_ELANMO,
            Yolov7_E_ELAN,
            V7DownSampling,
            MobileOneBlock_origin,
            BoT3,
            ELAN1,
            CSPStage,
            CoordAtt,
            CARAFE,
            CoordConv,
            RFAConv,
            RFCBAMConv,
            RFCAConv,
            RepViTBlock,
            PSAFLA,
            C2f_FLA,
            C2f_Context,
            PSAMSDA,
            ASPP,
            C2f_Dual,
            C2f_WT,
            BasicRFB,
            DiverseBranchBlock,
            C2f_DBB,
            C2f_iRMB,
            Down_wt,
            C2f_GhostModule_DynamicConv,
            ODConv2d,
            C2f_ODConv,
            SAConv2d,
            C2f_SAConv,
            C2f_MSBlock,
            C2f_MSBlockv2,
            C3_OREPA,
            C2f_OREPA,
            DynamicConv, 
            C2f_DynamicConv,
            SPDConv,
            C2f_FasterBlock,
            C2f_FasterBlock_EMA,
            C3_Faster_CGLU, 
            C2f_Faster_CGLU,
            C3k2_FasterBlock,
            C2f_SENetV1,
            C2f_SENetV2,  
            PSASENetV2,
            C2f_DWRSeg,
            GSConv,
            VoVGSCSP,
            RCSOSA,
            RepVGG,
            mn_conv, 
            InvertedBottleneck, 
            MobileNetV3_BLOCK,
            CSPHet,
            CSPPC,
            EVCBlock,
            DSConv2D,
            C2f_DSConv,
            VanillaStem, 
            VanillaBlock,
            C3_Star, 
            C3_Star_CAA,
            C2f_Star, 
            C2f_Star_CAA,
            C3_EMBC, 
            C2f_EMBC,
            C3_EMSC, 
            C2f_EMSC,
            C3_EMSCP, 
            C2f_EMSCP,
            C3_UniRepLKNetBlock, 
            C2f_UniRepLKNetBlock, 
            C3_DRB, 
            C2f_DRB,
            C2f_DAttention,
            MobileOnev5,
            C3_RetBlock, 
            C2f_RetBlock,
            C3_REPVGGOREPA, 
            C2f_REPVGGOREPA,
            C3_RFAConv, 
            C2f_RFAConv, 
            C3_RFCBAMConv, 
            C2f_RFCBAMConv, 
            C3_RFCAConv, 
            C2f_RFCAConv,
            C3_RVB, 
            C2f_RVB,
            C3_RVB_EMA, 
            C2f_RVB_EMA,
            C2f_UIB,
            PatchMerging, 
            PatchEmbed, 
            SwinStage,
            C3k2_ConvNeXtV2Block, 
            C3k2_WTConv,
            C3k2_SAConv,
            C3k2_RepVGG,
            C2PSA_DAT,
            C2PSA_SENetV2, 
            SPPFSENetV2,
            RBFKANConv2d, 
            ReLUKANConv2d, 
            KANConv2d, 
            FasterKANConv2d, 
            WavKANConv2d, 
            ChebyKANConv2d, 
            JacobiKANConv2d, 
            FastKANConv2d, 
            GRAMKANConv2d,
            C2PSA_MSDA,
            OREPA_2, 
            C3k2_OREPA_backbone, 
            C3k2_OREPA_neck,
            stem, 
            MBConvBlock,
            C2PSA_CGA, 
            LocalWindowAttention,
            C3k2_MLLABlock1, 
            C3k2_MLLABlock2,
            C2PSAMLLA,
            C2PSA_DiTBlock,
            C3k2_DiTBlock,
            C3k2_UIB,
            RepHDW,
            RepHMS,
            MANet,
            HyperComputeModule_11,
            ALSS,
            LCA,
            A2C2f,
            LaSt_A2C2f,
            A2C2f_5,
            A2C2f_5_RoPEMixed,
            A2C2f_5_AttnRes,
            A2C2f_5_RoPEMixed_AttnRes,
            A2C2f_AttnRes,
            TTTC2f_AttnRes,
            HybridA2C2f_TTT_AttnRes,
            C3k2_AttnRes,
            HybridA2C2f_TTT, 
            TTTC2f,
            LDConv,
            C2PSA_HV_LCA,
            C2PSA_HV_LCA_DynamicTanh,
            Conv_DynamicTanh,
            C2f_MultiOGA,
            C2PSA_Agent,
            C2PSA_KS,
            FCM, 
            Pzconv,  
            FCM_3,
            FCM_2, 
            FCM_1, 
            Down,
            CSP_EIMS,
            MCS,
            CST,
            DySnakeConv,
            C3k2_DSConv,
            DySnakeRepNCSPELAN4,
            SFS_Conv,
            GSConvE, 
            GSConvE2, 
            ESD, 
            ESD2,
            DSC3k2,
            DSConv,
            torch.nn.ConvTranspose2d,
            MFAM,
            VSSBlock, 
            SimpleStem, 
            VisionClueMerge, 
            XSSBlock,
            UPA,
            MambaNeXt, 
            IRDCB,
            VajraV1MerudandaX, 
            VajraV1AttentionBhag6, 
            VajraV1MerudandaBhag15,
            C2PBA, 
            C3k2PBA,
            C2PCA, 
            C3k2PCA,
            StripBottleneck,
            C2f_Strip,
            ViT5Block,
            FdamBlock,
            C2f_FullAttnRes,
            D3Block,
            D3C2f,
            RepDown,
            C3k2_MixStructureBlock, 
            C2PSA_EMA,
            C2fMarine, 
            CoastSeaStem,
            RTDETRv4InputProj,
            RTDETRv4RepNCSPELAN4,
            RTDETRv4SCDown,
            RiOv2Conv,
            RiOv2CSP,
            
            PatchEmbed_Faster, 
            PatchMerging_Faster,
            FasterNetLayer,
            Partial_PatchEmbed, 
            Partial_Block, 
            Partial_Downsample,
            ParCDown, 
            ParCBlock,
            StripDownsample, 
            StripBlock,
            StackConvPatchEmbed, 
            MogaStage, 
            ConvPatchEmbed,
            vHeatStem, 
            vHeatStage, 
            vHeatDownsample,
            TinyViM_Stem, 
            TinyViM_Stage, 
            TinyViM_Downsample,
            SparXStem, 
            SparXStage, 
            SparXDownsample,
            MV_Stem, 
            MV_Downsample, 
            MV_Stage,
            Stem_VSSD, 
            VSSLayer, 
            PatchMerging_VSSD,
            GMStem, 
            GMBlock, 
            GMDown,
            MobileMamba_Stem, 
            MobileMamba_Block, 
            MobileMamba_Downsample,
        }
    )
    repeat_modules = frozenset(  # modules with 'repeat' arguments
        {
            BottleneckCSP, 
            BottleneckCSP2, 
            BottleneckCSPA, 
            BottleneckCSPB, 
            BottleneckCSPC, 
            C1, 
            C2, 
            C2f, 
            RTMBlock, 
            C3k2, 
            C2fAttn, 
            C3, 
            C3TR, 
            C3Ghost, 
            C3x, 
            RepC3, 
            C2fPSA, 
            C2fCIB, 
            C2PSA,
            ResCSPA, 
            ResCSPB, 
            ResCSPC, 
            ResXCSPA, 
            ResXCSPB, 
            ResXCSPC, 
            SPPCSP,
            SPPCSPC, 
            CSPStage, 
            C2f_DCNV3, 
            C2f_FLA, 
            C2f_Context, 
            C2f_Dual, 
            C2f_WT, 
            C2f_DBB,
            C2f_iRMB, 
            C2f_GhostModule_DynamicConv, 
            C2f_ODConv, 
            C2f_SAConv, 
            C2f_MSBlock, 
            C2f_MSBlockv2,
            C3_OREPA, 
            C2f_OREPA, 
            C2f_DynamicConv, 
            C2f_FasterBlock, 
            C2f_FasterBlock_EMA, 
            C3_Faster_CGLU, 
            C2f_Faster_CGLU, 
            C3k2_FasterBlock, 
            C2f_SENetV1, 
            C2f_SENetV2, 
            VoVGSCSP, 
            C2f_TripletAt, 
            C2f_DLKA, 
            C3_DLKA, 
            CSPHet, 
            CSPPC, 
            C2f_DSConv, 
            C2f_DWRSeg, 
            C3_Star, 
            C3_Star_CAA, 
            C2f_Star, 
            C2f_Star_CAA, 
            C3_EMBC, 
            C2f_EMBC, 
            C3_EMSC, 
            C2f_EMSC, 
            C3_EMSCP, 
            C2f_EMSCP, 
            C3_UniRepLKNetBlock, 
            C2f_UniRepLKNetBlock, 
            C3_DRB, 
            C2f_DRB, 
            C2f_DAttention,
            C3_RetBlock, 
            C2f_RetBlock, 
            C3_REPVGGOREPA, 
            C2f_REPVGGOREPA,
            C3_RFAConv, 
            C2f_RFAConv, 
            C3_RFCBAMConv, 
            C2f_RFCBAMConv,
            C3_RFCAConv, 
            C2f_RFCAConv,
            C3_RVB, 
            C2f_RVB, 
            C3_RVB_EMA, 
            C2f_RVB_EMA, 
            C2f_UIB, 
            C3k2_ConvNeXtV2Block, 
            C3k2_WTConv, 
            C3k2_SAConv,
            C3k2_RepVGG, 
            RCSOSA, 
            C2PSA_DAT, 
            C2PSA_MSDA, 
            C2PSA_SENetV2, 
            C3k2_OREPA_backbone, 
            C3k2_OREPA_neck,
            C2PSA_CGA, 
            C3k2_MLLABlock1, 
            C3k2_MLLABlock2, 
            C2PSAMLLA, 
            C2PSA_DiTBlock, 
            C3k2_DiTBlock, 
            C3k2_UIB,
            RepHDW, 
            MANet, 
            ALSS, 
            A2C2f, 
            LaSt_A2C2f,
            A2C2f_5,
            A2C2f_5_RoPEMixed,
            A2C2f_5_AttnRes,
            A2C2f_5_RoPEMixed_AttnRes,
            A2C2f_AttnRes,
            TTTC2f_AttnRes,
            HybridA2C2f_TTT_AttnRes,
            C3k2_AttnRes,
            HybridA2C2f_TTT, 
            TTTC2f,
            C2PSA_HV_LCA, 
            C2PSA_HV_LCA_DynamicTanh,
            C2f_MultiOGA, 
            C2PSA_Agent, 
            C2PSA_KS,
            CSP_EIMS, 
            CST, 
            C3k2_DSConv, 
            DSC3k2,
            C2fMLLABlock,
            C2fMoA,
            C2fMoT,
            MSFM,
            C2f_SCConv,
            RepBlock,
            VajraV1MerudandaX,
            VajraV1AttentionBhag6, 
            VajraV1MerudandaBhag15,
            C2PBA, 
            C3k2PBA,
            C2PCA, 
            C3k2PCA,
            C2f_Strip,
            ViT5Block,
            C2f_FullAttnRes,
            D3C2f,
            C3k2_MixStructureBlock, 
            C2PSA_EMA,
            C2fMarine, 
            CoastSeaStem,
            
            ParCBlock,
            vHeatStage,
            VSSLayer,
            SparXStage, 
            GMBlock,
        }
    )
    for i, (f, n, m, args) in enumerate(d["backbone"] + d["head"]):  # from, number, module, args
        m = (
            getattr(torch.nn, m[3:])
            if m.startswith("nn.")
            else getattr(__import__("torchvision").ops, m[16:])
            if m.startswith("torchvision.ops.")
            else globals()[m]
        )  # get module
        if restricted and not (isinstance(m, type) and issubclass(m, torch.nn.Module)):
            # Under restricted loading, only known model layers may be named here.
            raise TypeError(emojis(f"ERROR ❌️ module '{m}' is not a permitted model layer under restricted loading."))
        for j, a in enumerate(args):
            if isinstance(a, str):
                if a in {"dino_dim", "mask_dim"} and a in d:
                    args[j] = int(d[a])
                    continue
                if j == 0 and m is H2ViTBackbone and a in {"s", "m", "l", "x"}:
                    continue  # literal "m" otherwise resolves to the module type
                if j == 1 and m in {RiOv2OBB, RiOv2OBBDecoder, LoopRiOv2OBBDecoder} and a in RiOv2OBB.scale_configs:
                    continue  # literal "n"/"m" scales otherwise collide with parser locals
                with contextlib.suppress(ValueError):
                    args[j] = locals()[a] if a in locals() else ast.literal_eval(a)
        n = n_ = max(round(n * depth), 1) if n > 1 else n  # depth gain
        if m in base_modules:
            c1, c2 = ch[f], args[0]
            if c2 != nc:  # if c2 != nc (e.g., Classify() output)
                c2 = make_divisible(min(c2, max_channels) * width, 8)
            if m is C2fAttn:  # set 1) embed channels and 2) num heads
                args[1] = make_divisible(min(args[1], max_channels // 2) * width, 8)
                args[2] = int(max(round(min(args[2], max_channels // 2 // 32)) * width, 1) if args[2] > 1 else args[2])

            if m is nn.ConvTranspose2d and len(args) > 5 and args[5] == args[0]:
                args[5] = c2  # scale depthwise groups along with output channels
            args = [c1, c2, *args[1:]]
            if m in repeat_modules:
                args.insert(2, n)  # number of repeats
                n = 1
            if m in {C3k2, C3k2_ConvNeXtV2Block, C3k2_FasterBlock, C3k2_WTConv, C3k2_SAConv, C3k2_RepVGG, C3k2_OREPA_backbone, C3k2_OREPA_neck,
                     C3k2_MLLABlock1, C3k2_MLLABlock2, C3k2_DiTBlock, C3k2_UIB, C3k2_DSConv, DSC3k2, C3k2PBA, C3k2PCA, C3k2_AttnRes, C3k2_MixStructureBlock}:  # for M/L/X sizes
                legacy = False
                if scale in "mlx":
                    args[3] = True
            if m in {A2C2f, LaSt_A2C2f, A2C2f_5, A2C2f_5_RoPEMixed, A2C2f_5_AttnRes, A2C2f_5_RoPEMixed_AttnRes, A2C2f_AttnRes, TTTC2f_AttnRes, HybridA2C2f_TTT_AttnRes,
                     HybridA2C2f_TTT, TTTC2f}:
                legacy = False
                if scale in "lx":  # for L/X sizes
                    args.extend((True, 1.2))
            if m is C2fCIB:
                legacy = False
        elif m in {SegNext_Attention, DAttention, DAttentionBaseline, TripletAttention, deformable_LKA_Attention, 
                    ContextGuidedBlock_Down, MultiDilatelocalAttention, BiLevelRoutingAttention,
                    SEAM, MultiSEAM, FFA, HAT, DySample, IAT, SELayerV1, SELayerV2, LSKA, RIDNET,
                    ADNet, FocalModulation, EMA, LAE, LocalWindowAttention, DiTBlock}:   
            c2 = ch[f]
            args = [c2, *args]
        elif m in {Bi_FPN}:
            length = len([ch[x] for x in f])
            args = [length]
        elif m is PST:
            c2 = make_divisible(min(args[0], max_channels) * width, 8)
            args = [ch[f[0]], ch[f[1]], c2, n, *args[1:]]
            n = 1
        elif m in {HorBlock, EffectiveSE, MLA, RestorationStem}:
            c2 = ch[f]  # both preserve channels
            args = [c2]
        elif m is Multiin:
            c2 = 3
        elif m is MobileViTBlock:
            c2 = ch[f]
            dim, blocks, kernel, patch, ffn, dropout = args
            args = [c2, dim, ffn, blocks, dim // 4, dropout, dropout, dropout, patch, patch, kernel]
        elif m is AIFI:
            c2 = ch[f]
            args = [c2, *args]
        elif m in frozenset({HGStem, HGBlock, Light_HGBlock}):
            c1, cm, c2 = ch[f], args[0], args[1]
            args = [c1, cm, c2, *args[2:]]
            if m in {HGBlock, Light_HGBlock}:
                args.insert(4, n)  # number of repeats
                n = 1
        elif m in {HGNetv2Stem, HGNetv2Stage}:
            c1, c2 = ch[f], args[1]
            args = [c1, *args]
        elif m in {DINOInputProj, MaskDINOProjection}:
            c2 = args[0]
            args = [ch[f], *args]
        elif m in {DINOEncoderInput, DINOQuerySelect}:
            f = [f] if isinstance(f, int) else f
            if not f:
                raise ValueError(f"{m.__name__} needs at least one input feature map.")
            c2 = ch[f[0]]
            args.insert(0 if m is DINOEncoderInput else 1, [ch[x] for x in f])
        elif m in {DINOEncoderLayer, DINOEncoderOutput}:
            source = layers[f]
            if isinstance(source, nn.Sequential):
                source = source[0]
            if not isinstance(source, (DINOEncoderInput, DINOEncoderLayer)):
                raise ValueError(f"{m.__name__} expects DINOEncoderInput or DINOEncoderLayer.")
            c2 = ch[f]
            if m is DINOEncoderLayer:
                if n < 1:
                    raise ValueError("DINOEncoderLayer needs at least one repeat. Remove the row to bypass it.")
                args = [c2, source.num_levels, *args]
        elif m is DINOResizeAdd:
            if not isinstance(f, list) or len(f) != 2 or ch[f[0]] != ch[f[1]]:
                raise ValueError("DINOResizeAdd needs [lateral, coarse] with the same channel count.")
            c2 = ch[f[0]]
        elif m in {DINOQueryDecoder, MaskDINOQueryDecoder}:
            f = [f] if isinstance(f, int) else f
            if not f or not isinstance(layers[f[0]], DINOQuerySelect):
                raise ValueError(f"{m.__name__} needs DINOQuerySelect as its first input.")
            selector = layers[f[0]]
            if selector.nc != args[0]:
                raise ValueError("Use the same nc for query selection and decoding.")
            c2 = ch[f[0]]
            args = [args[0], [ch[x] for x in f], selector.num_queries, selector.num_levels, n, *args[1:]]
            n = 1  # Repeat iterative decoder layers inside one task head, preserving DN and auxiliary outputs.
        elif m is LightlyDINOv3Backbone:
            # A single graph node returns three features selected by Index. The ViT takes RGB directly.
            c2 = args[1] if len(args) > 1 else 256
        elif m is H2ViTBackbone:
            from ultralytics.nn.rtdetrv4.h2detr import H2_PRESETS

            # Index nodes select the three real levels. Do not use the legacy virtual-index path.
            c2 = (args[4] if len(args) > 4 else None) or H2_PRESETS[args[0] if args else "s"][4]
            args = [ch[f], *args]
        elif m is LoopDVRBackbone:
            # The three outputs are selected by ordinary Index nodes, with no virtual layer indices.
            c2 = (args[3] if len(args) > 3 else None) or (args[0] if args else 192)
            args = [ch[f], *args]
        elif m is GTRBackbone:
            c2 = args[0]
            args = [ch[f], *args]
        elif m is GTRProjector:
            c2 = args[0]
            args = [[ch[x] for x in f], *args]
        elif m is ResNetLayer:
            c2 = args[1] if args[3] else args[1] * 4
        elif m is torch.nn.BatchNorm2d:
            args = [ch[f]]
        elif m in {EMCAD_block, MultiOrderGatedAggregation}:
            args = [ch[f]]
        elif m is iRMB:
            args = [ch[f], ch[f]]
        elif m is LSKblock:
            c1 = ch[f]
            args = [c1, *args[0:]]
        elif m is AVG:
            c2 = ch[f]
        elif m in (Concat, SimFusion_4in, AdvPoolFusion, Concat_BiFPN, LCA_Concat, LCA_DynamicTanh_Concat, MyConcat4, MyConcat6):
            c2 = sum(ch[x] for x in f)
        elif m is BlockAttnResMerge:
            # 1. 計算該模塊的輸出通道數 (以第一個輸入分支 f[0] 的通道數為基準)
            c2 = ch[f[0]] 
            # 2. 獲取所有輸入分支的通道數列表，並將其放入 args 中，
            #    這樣 m(*args) 實例化時就會傳入給 def __init__(self, ch):
            args = [[ch[x] for x in f]]
        elif m is FreqFusion:
            # 獲取各個分支的通道數，例如 [1024, 512]
            c1 = [ch[x] for x in f]
            # 總輸出通道數等於兩者相加
            c2 = sum(c1)
            # 強制將 c1, c2 插入到 args 中，傳給 FreqFusion 的 __init__
            args = [c1, c2, *args]
        # =========== 新增這一段 ===========
        elif m is LateralConnection:
            c2 = sum(ch[x] for x in f)
            # 將上一層與橫向連接的通道數列表，作為第一個參數傳遞給模組
            args = [[ch[x] for x in f], *args]
        # ==================================
        elif m is DASI:
            # 假设DASI的from参数为[f_low, f_mid, f_high]，对应低、中、高分辨率特征
            f_high, f_low, f_mid =  f  # 解包三个索引
            c1 = [ch[f_high], ch[f_mid], ch[f_low]]
            c2 = args[3]  # DASI模块的输出通道数（由args[0]指定，如512）
            c2 = make_divisible(min(c2, max_channels) * width, 8)
            args = [ch[f_high], ch[f_mid], ch[f_low], c2]
        elif m is IEMA:
            c1, c2 = ch[f], args[0]
            if c2 != nc:  # if c2 not equal to number of classes (i.e. for Classify() output)
                c2 = make_divisible(min(c2, max_channels) * width, 8)
            args = [c1, c2, 16]
        elif m is HyperComputeModule:
            c1, c2 = ch[f], args[0]
            c2 = make_divisible(min(c2, max_channels) * width, 8)
            args = [c1, c2, threshold]
        elif m is ADD:
            c2 = sum(ch[x] for x in f)//2
        elif m is SimFusion_3in:
            c2 = args[0]
            if c2 != nc:  # if not output
                c2 = make_divisible(min(c2, max_channels) * width, 8)
            args = [[ch[f_] for f_ in f], c2]
        elif m is IFM:
            c1 = ch[f]
            c2 = sum(args[0])
            args = [c1, *args]
        elif m is InjectionMultiSum_Auto_pool:
            c1 = ch[f[0]]
            c2 = args[0]
            args = [c1, *args]
        elif m is PyramidPoolAgg:
            c2 = args[0]
            args = [sum([ch[f_] for f_ in f]), *args]
        elif m is TopBasicLayer:
            c2 = sum(args[1])
        elif m is Shortcut:
            c2 = ch[f[0]]
        elif m is ReOrg:
            c2 = ch[f] * 4
        elif m is Transpose:
            c1 = ch[f]
            c2 = args[0]
            args = [c1, c2, *args[1:]]
        elif m in (MobileOne, MobileOne_origin, MobileOneBlock_origin):
            c1, c2 = ch[f], args[0]
            c2 = make_divisible(min(c2, max_channels) * width, 8)
            args = [c1, c2, n, *args[1:]]   
        elif m is Zoom_cat:
            c2 = sum(ch[x] for x in f)
        elif m is Add:
            c2 = ch[f[-1]]
        elif m is ScalSeq:
            c1 = [ch[x] for x in f]
            c2 = make_divisible(args[0] * width, 8)
            args = [c1, c2]
        elif m is attention_model:
            args = [ch[f[-1]]]
        elif m is SelfCalibratedConv:
            c1 = ch[f]
            c2 = args[0]
            args = [c1, *args]
        elif m in {SDFM}:
            c2 = ch[f[1]]
            args = [c2, *args]
        elif m in (CrissCrossAttention, ShuffleAttention, SEAttention,
                    SKAttention, ECAAttention, MHSA, CBAM):
            c2 = ch[f]
            args = [c2, *args[1:]]
        elif m is ChannelAggregationFFN:
            args = [ch[f], c2]
        elif m in (CSPResNet_CBS, CSPResNet, ConvBNLayer, ResSPP):
            c2 = args[1]
        elif m is SNI:
            c1, c2, up_f = ch[f], make_divisible(args[0] * width, 8), args[1]
            args = [c1, c2, up_f]
        elif m in frozenset(
            {
                Detect,
                MAFDetect, 
                IDetect,
                WorldDetect,
                YOLOEDetect,
                Segment,
                MAFSegment, 
                ISegment,
                Segment26,
                YOLOESegment,
                YOLOESegment26,
                Pose,
                MAFPose, 
                IPose,
                Pose26,
                PoseNeckMoE,
                RTMOPose,
                RLEPose,
                OBB,
                MAFOBB, 
                IOBB,
                OBB26,
                AttnResDetect, 
                AttnResSegment, 
                AttnResOBB, 
                AttnResPose,
            }
        ):
            args.extend([reg_max, end2end])
            if m not in {WorldDetect, YOLOEDetect, YOLOESegment, YOLOESegment26}:
                args.extend([rtmo, rlepose])
            args.append([ch[x] for x in f])
            if m in {Segment, MAFSegment, ISegment, Segment26, YOLOESegment, YOLOESegment26}:
                args[2] = make_divisible(min(args[2], max_channels) * width, 8)
            if m in {Detect, MAFDetect, IDetect, YOLOEDetect, 
                     Segment, MAFSegment, ISegment, Segment26, YOLOESegment, YOLOESegment26, 
                     Pose, MAFPose, IPose, Pose26, RTMOPose, RLEPose,
                     OBB, MAFOBB, IOBB, OBB26,
                     AttnResDetect, AttnResSegment, AttnResOBB, AttnResPose}:
                m.legacy = legacy
        elif m is SemanticSegment:
            args.append([ch[x] for x in f])  # nc, ch tuple
        elif m in {v10Detect, Detect_ASFF}:
            args.append([ch[x] for x in f])
        elif m is ImagePoolingAttn:
            args.insert(1, [ch[x] for x in f])  # channels as second arg
        elif m is RTDETRDecoder or m in frozenset(
            {
                DINODetectDecoder,
                MaskDINOSegmentDecoder,
                RTDETRv4DetectDecoder,
                RTDETRv4EdgeDetectDecoder,
                RTDETRv4PoseDecoder,
                RTDETRv4SegmentDecoder,
                GTRSegmentDecoder,
                RiOv2OBBDecoder,
                LoopRiOv2OBBDecoder,
                LoopRTDETRv4DetectDecoder,
                LoopRTDETRv4PoseDecoder,
                LoopRTDETRv4SegmentDecoder,
            }
        ):  # special case, channels arg must be passed in index 1
            args.insert(1, [ch[x] for x in f])
        elif m is CBLinear:
            c2 = args[0]
            c1 = ch[f]
            args = [c1, c2, *args[1:]]
        elif m is CBFuse:
            c2 = ch[f[-1]]
        elif m in frozenset({TorchVision, Index}):
            c2 = args[0]
            c1 = ch[f]
            args = [*args[1:]]
        elif m is HyperACE:
            legacy = False
            c1 = ch[f[1]]
            c2 = args[0]
            c2 = make_divisible(min(c2, max_channels) * width, 8)
            he = args[1] 
            if scale in "n":
                he = int(args[1] * 0.5)
            elif scale in "x":
                he = int(args[1] * 1.5)
            args = [c1, c2, n, he, *args[2:]]
            n = 1
            if scale in "lx":  # for L/X sizes
                args.append(False)
        elif m is F2SoftHG:
            c1 = ch[f[1]]
            c2 = c1
            args = [c1, c2, *args]
            if scale in "m":  
                args.append(False)
        elif m is DownsampleConv:
            c1 = ch[f]
            c2 = c1 * 2
            args = [c1]
            if scale in "lx":  # for L/X sizes
                args.append(False)
                c2 =c1
        elif m is ShapeAlignConv:
            c2 = ch[f] * 2
            args = [ch[f]]
            if scale in "m": 
                c2 = ch[f]
                args.append(False)
        elif m is FullPAD_Tunnel:
            c2 = ch[f[0]]
        elif m is MergeConv:
            c2 = ch[f[0]]
            args = [c2]
        elif m in {HRIF}:
            c1 = [ch[x] for x in f]
            c2 = make_divisible(min(args[0], max_channels) * width, 8)
            args = [c1, c2, *args[1:]]
        elif m in {MSCAM, MSCAMv2, MSCAMv3, MSCAMv4, MSCAMv5}:
            c1 = c2 = ch[f]
            args = [c1, args[0]]
        elif m in frozenset({TorchVision, Index}):
            c2 = args[0]
            c1 = ch[f]
            args = [*args[1:]]
        elif m in {pvt_v2_b0, pvt_v2_b1, pvt_v2_b2, pvt_v2_b3, pvt_v2_b4, pvt_v2_b5,
                    MobileNetV1, MobileNetV2_n, MobileNetV2_s, MobileNetV2_m, MobileNetV3_large_n, MobileNetV3_large_s, 
                    MobileNetV3_large_m, MobileNetV3_small_n, MobileNetV3_small_s, MobileNetV3_small_m, mobile_vit_xx_small, mobile_vit_x_small, mobile_vit_small,
                    MobileNetV4ConvLarge, MobileNetV4ConvSmall, MobileNetV4ConvMedium, MobileNetV4HybridMedium, MobileNetV4HybridLarge,
                    mobile_vit2_xx_small, efficient, efficientnet_v2, Ghostnetv1, GhostNetV2, Ghostnetv2, gspn_tiny, convnext_tiny, convnext_small, convnext_base, convnext_large, convnext_xlarge,
                    convnextv2_atto, convnextv2_femto, convnext_pico, convnextv2_nano, convnextv2_tiny, convnextv2_base, convnextv2_large, convnextv2_huge, 
                    EfficientViT_M0, EfficientViT_M1, EfficientViT_M2, EfficientViT_M3, EfficientViT_M4, EfficientViT_M5, efficientvit_backbone_b0, 
                    efficientvit_backbone_b1, efficientvit_backbone_b2, efficientvit_backbone_b3, repvit_m0_6, repvit_m0_9, repvit_m1_0, 
                    repvit_m1_1, repvit_m1_5, repvit_m2_3, starnet_s050, starnet_s100, starnet_s150, starnet_s1, starnet_s2, starnet_s3, starnet_s4,
                    fasternet_t0, fasternet_t1, fasternet_t2, fasternet_s, fasternet_m, fasternet_l, unireplknet_a, unireplknet_f, unireplknet_p, unireplknet_n, unireplknet_t, 
                    unireplknet_s, unireplknet_b, unireplknet_l, unireplknet_xl, LSKNET_T, LSKNET_S, moganet_xtiny, moganet_tiny, moganet_small, moganet_base, moganet_large, moganet_xlarge,
                    mspanet50, mspanet101, vanillanet_5, vanillanet_6, vanillanet_7, vanillanet_8, vanillanet_9, vanillanet_10, vanillanet_11, vanillanet_12, 
                    vanillanet_13, vanillanet_13_x1_5, vanillanet_13_x1_5_ada_pool, mambaout_femto, mambaout_kobe, mambaout_tiny, mambaout_small, mambaout_base,
                    RMT_T, RMT_S, RMT_B, RMT_L, revcol_tiny, revcol_small, revcol_base, revcol_large, revcol_xlarge, SwinTransformer_Tiny, SwinTransformer_Tiny_c24, SwinTransformer_Small, 
                    SwinTransformer_Base, SwinTransformer_Large, SwinTransformer_mona_Tiny, SwinTransformer_mona_Small, SwinTransformer_mona_Base, SwinTransformer_mona_Large, 
                    swin_transformer_v2_t, swin_transformer_v2_s, swin_transformer_v2_b, swin_transformer_v2_l, swin_transformer_v2_h, swin_transformer_v2_g, SlabSwinTransformer_T, SlabSwinTransformer_S, 
                    SlabSwinTransformer_B, EMO_1M, EMO_2M, EMO_5M, EMO_6M, EMO2_1M_k5_hybrid, EMO2_1M_k5_hybrid_256, EMO2_1M_k5_hybrid_512, EMO2_2M_k5_hybrid, EMO2_2M_k5_hybrid_256, EMO2_2M_k5_hybrid_512, 
                    EMO2_5M_k5_hybrid, EMO2_5M_k5_hybrid_256, EMO2_5M_k5_hybrid_512, EMO2_20M_k5_hybrid, EMO2_20M_k5_hybrid_256, EMO2_50M_k5_hybrid, ShuffleNetG1, ShuffleNetG2, ShuffleNetG3, ShuffleNetG4, 
                    ShuffleNetG8, shufflenetv2_05, shufflenetv2_10, shufflenetv2_15, shufflenetv2_20, VGG11, VGG13, VGG16, VGG19, ResNet18, ResNet34, ResNet50, ResNet101, ResNet152, resnet18_moe, resnet34_moe, 
                    resnet50_moe, resnet101_moe, resnet152_moe, overlock_xt, overlock_t, overlock_s, overlock_b, rdnet_tiny, rdnet_small, rdnet_base, rdnet_large, smt_t, smt_s, smt_b, smt_l, GroupMixFormerMiny, 
                    GroupMixFormerTiny, GroupMixFormerSmall, GroupMixFormerBase, GroupMixFormerLarge, pola_pvt_tiny, pola_pvt_small, pola_pvt_medium, pola_pvt_large, nextvit_small, nextvit_base, nextvit_large, 
                    focalnet_tiny_srf, focalnet_tiny_lrf, focalnet_small_srf, focalnet_small_lrf, focalnet_base_srf, focalnet_base_lrf, focalnet_large_fl3, focalnet_large_fl4, focalnet_xlarge_fl3, focalnet_xlarge_fl4, 
                    focalnet_huge_fl3, focalnet_huge_fl4, poolformer_s12, poolformer_s24, poolformer_s36, poolformer_m48, poolformer_m36, inceptionnext_tiny, inceptionnext_small, inceptionnext_base, inceptionnext_base_384,
                    fastvit_t8, fastvit_t12, fastvit_s12, fastvit_sa12, fastvit_sa24, fastvit_sa36, fastvit_ma36, NFNetF0, NFNetF1, NFNetF2, NFNetF3, NFNetF4, NFNetF5, NFNetF6, NFNetF7,
                    DFormerv2_S, DFormerv2_B, DFormerv2_L, dfformer_s18, dfformer_s36, dfformer_m36, dfformer_b36, gfformer_s18, cdfformer_s18, cdfformer_s36, cdfformer_m36, cdfformer_b36, 
                    dfformer_s18_gelu, dfformer_s18_relu, dfformer_s18_k2, dfformer_s18_d8, dfformer_s18_afno, GhostNet_1_0, epsanet50, epsanet101, GhostNet_Reparam,
                    efficientformerv2_s0, efficientformerv2_s1, efficientformerv2_s2, efficientformerv2_l, EdgeVitXXS, EdgeVitXS, EdgeVitS, sa_resnet50, sa_resnet101, sa_resnet152, 
                    GreedyViG_S, GreedyViG_M, GreedyViG_B, mobilevigv2_ti, mobilevigv2_s, mobilevigv2_m, mobilevigv2_b, uniformer_light_xxs, uniformer_light_xs, 
                    SwiftFormer_XS, SwiftFormer_S, SwiftFormer_L1, SwiftFormer_L3, pvtv2_b0, pvtv2_b1, pvtv2_b2, pvtv2_b2_li, pvtv2_b3, pvtv2_b4, pvtv2_b5, slab_pvt_v2_b0, slab_pvt_v2_b1, 
                    slab_pvt_v2_b2, slab_pvt_v2_b2_li, slab_pvt_v2_b3, slab_pvt_v2_b4, slab_pvt_v2_b5, conv2former_n, conv2former_t, conv2former_s, conv2former_b, conv2former_b_22k, 
                    conv2former_l, LWGANet_L0_1242_e32_k11_GELU, LWGANet_L1_1242_e64_k11_GELU, LWGANet_L2_1442_e96_k11_ReLU, hornet_tiny_7x7, hornet_tiny_gf, hornet_small_7x7, hornet_small_gf, 
                    hornet_base_7x7, hornet_base_gf, hornet_base_gf_img384, hornet_large_7x7, hornet_large_gf, hornet_large_gf_img384, EfficientViM_M1, EfficientViM_M2, 
                    EfficientViM_M3, EfficientViM_M4, SHViT_S1, SHViT_S2, SHViT_S3, SHViT_S4, RCViT_XS, RCViT_S, RCViT_M, RCViT_T, gc_vit_xxtiny, gc_vit_xtiny, 
                    gc_vit_tiny, gc_vit_tiny2, gc_vit_small, gc_vit_small2, gc_vit_base, gc_vit_large, gc_vit_large_224_21k, gc_vit_large_384_21k, gc_vit_large_512_21k, 
                    convit_tiny_backbone, convit_small_backbone, convit_base_backbone, RepVGG_A0, RepVGG_A1, RepVGG_A2, RepVGG_B0, RepVGG_B1, RepVGG_B1g2, RepVGG_B1g4, RepVGG_B2, RepVGG_B2g2, 
                    RepVGG_B2g4, RepVGG_B3, RepVGG_B3g2, RepVGG_B3g4, RepVGG_D2se, orthonet34, orthonet50, orthonet101, orthonet152, decouplenet_d0, decouplenet_d1, decouplenet_d2, 
                    sbcformer_xs, sbcformer_s, sbcformer_b, sbcformer_l, fanet_tiny, fanet_small, cosnet_tiny, cosnet_small, cosnet_base, wtconvnext_tiny, wtconvnext_small, wtconvnext_base, 
                    wtconvnext_large, wtconvnext_xlarge, MLLA_Tiny, MLLA_Small, MLLA_Base, pkinet_t, pkinet_s, pkinet_b, glnet_stl, glnet_stl_paramslot, glnet_4g, glnet_9g, glnet_16g,
                    RAVLT_T, RAVLT_S, RAVLT_B, RAVLT_L, slak_tiny, slak_small, slak_base, slak_large, svt_s, svt_b, svt_l, EViT_Tiny, EViT_Small, EViT_Base, EViT_Large, uni_resnet50, 
                    uni_resnet101, sgformer_s, sgformer_m, sgformer_b, spanet_s, spanet_m, spanet_mx, spanet_b, spanet_bx, kw_resnet18, kw_resnet50, StripMLPNet_LightTiny, StripMLPNet_Tiny, 
                    StripMLPNet_Small, StripMLPNet_Base, QARepVGG_A0, QARepVGGV1_A0, QARepVGGV2_A0, QARepVGGV2_A0_d01, QARepVGGV2_A0_DW, QARepVGGV6_A0, QARepVGG_A0_ReLU6, QARepVGGV2_A0_PReLU, 
                    QARepVGGV2_A1, QARepVGGV2_A2, QARepVGGV2_B0, QARepVGGV2_B1, QARepVGGV2_B1g2, QARepVGGV2_B1g4, QARepVGGV2_D2se, identityformer_s12, identityformer_s24, identityformer_s36, 
                    identityformer_m36, identityformer_m48, randformer_s12, randformer_s24, randformer_s36, randformer_m36, randformer_m48, poolformerv2_s12, poolformerv2_s24, poolformerv2_s36, 
                    poolformerv2_m36, poolformerv2_m48, convformer_s18, convformer_s36, convformer_m36, convformer_b36, caformer_s18, caformer_s36, caformer_m36, caformer_b36, iformer_small, 
                    iformer_base, iformer_large, van_b0, van_b1, van_b2, van_b3, van_b4, van_b5, van_b6, vheat_tiny, vheat_small, vheat_base,  vHeat_MoE_t, vHeat_MoE_s, vHeat_MoE_b, 
                    RepLKNet31B, RepLKNet31L, RepLKNetXL, LSNet_T, LSNet_S, LSNet_B, StripNet_tiny, StripNet_small, transxnet_tiny, transxnet_small, transxnet_base, parcnetv2_xt, parcnetv2_tiny, 
                    parcnetv2_small, parcnetv2_base, MALA_T, MALA_S, MALA_B, MALA_L, mpvit_tiny, mpvit_xsmall, mpvit_small, mpvit_base, uninext_t, uninext_s, uninext_b, stvit_small, stvit_base, 
                    stvit_large, fat_b0, fat_b1, fat_b2, fat_b3, debi_tiny, debi_small, debi_base, maxvit_tiny, maxvit_small, maxvit_base, maxvit_large, scalable_vit_s, scalable_vit_b, scalable_vit_l, 
                    rest_lite, rest_small, rest_base, rest_large, restv2_tiny, restv2_small, restv2_base, restv2_large, medformer_tiny, medformer_small, medformer_base, tinyvim_s, tinyvim_b, tinyvim_l, 
                    mamba_vision_T, mamba_vision_T2, mamba_vision_S, mamba_vision_B, mamba_vision_L, mamba_vision_L2, flash_intern_image_t, flash_intern_image_s, flash_intern_image_b, dsan_t, dsan_s, dsan_b,
                    tiny_vit_5m, tiny_vit_11m, tiny_vit_21m, vssd_micro_e300, vssd_tiny_e300, vssd_small_e300, vssd_base_e300, transnext_micro, transnext_tiny, transnext_small, transnext_base,
                    sparx_mamba_t, sparx_mamba_s, sparx_mamba_b, groupmamba_tiny, groupmamba_small, groupmamba_base, partialnet_s, partialnet_m, partialnet_l, MobileMamba_T2, MobileMamba_T4, MobileMamba_S6, 
                    MobileMamba_B1, MobileMamba_B2, MobileMamba_B4, vcmamba_efficientformer_s, vcmamba_efficientformer_m, vcmamba_efficientformer_b, defm_tiny, defm_small, defm_base, waveformer_tiny, 
                    waveformer_small, waveformer_base, faster_vit_0, faster_vit_1, faster_vit_2, faster_vit_3, faster_vit_4, faster_vit_5, faster_vit_6, SwinTransformer_RoPE_Tiny, SwinTransformer_RoPE_Tiny_c24, 
                    SwinTransformer_RoPE_Small, SwinTransformer_RoPE_Base, SwinTransformer_RoPE_Large, SwinTransformer_ViT5_Tiny, SwinTransformer_ViT5_Small, SwinTransformer_ViT5_Base, SwinTransformer_ViT5_Large,
                    efficientMod_xxs, efficientMod_xs, efficientMod_s, efficientMod_s_Conv, repnext_m0, repnext_m1, repnext_m2, repnext_m3, repnext_m4, repnext_m5, repnext_attnres_m0, repnext_attnres_m1, 
                    repnext_attnres_m2, repnext_attnres_m3, repnext_attnres_m4, repnext_attnres_m5, h_vittt_tiny, h_vittt_small, h_vittt_base, microvit_1, microvit_2, microvit_3, microvitv2_1, microvitv2_2, 
                    microvitv2_2_mdta, microvitv2_3, cpubone_nano, cpubone_t0, cpubone_s0, cpubone_s1, cpubone_b0, cpubone_b1, cpubone_b15, cpubone_b2, cpubone_b25, cpubone_b3, cpubone_b4, cpubone_b5,
                    cpubone_nano_blockattnres, cpubone_t0_blockattnres, cpubone_s0_blockattnres, cpubone_s1_blockattnres, cpubone_b0_blockattnres, cpubone_b1_blockattnres, cpubone_b15_blockattnres, 
                    cpubone_b2_blockattnres, cpubone_b25_blockattnres, cpubone_b3_blockattnres, cpubone_b4_blockattnres, cpubone_b5_blockattnres, cpubone_nano_fullattnres, cpubone_t0_fullattnres, 
                    cpubone_s0_fullattnres, cpubone_s1_fullattnres, cpubone_b0_fullattnres, cpubone_b1_fullattnres, cpubone_b15_fullattnres, cpubone_b2_fullattnres, cpubone_b25_fullattnres, 
                    cpubone_b3_fullattnres, cpubone_b4_fullattnres, cpubone_b5_fullattnres, a2mamba_n, a2mamba_t, a2mamba_s, a2mamba_b, a2mamba_l, vit5_tiny, vit5_small, vit5_base, vit5_large, vit5_xlarge,
                    faster_vit_0_AttnRes, nextvit_small_attnres,
                    vit5_attnres_tiny, vit5_attnres_small, vit5_attnres_base, vit5_attnres_large, vit5_attnres_xlarge, pkinetv2_t, pkinetv2_s, pkinetv2_s_branchsqrt5}:
            m = m(*args, out_indices=(0, 1, 2, 3)) if m is gc_vit_xxtiny else m(*args)
            c2 = m.width_list
            backbone = True
        else:
            c2 = ch[f]
            
        if isinstance(c2, list) and m not in {CBLinear, }:
            backbone = True
            m_ = m
            m_.backbone = True
        else:
            m_ = torch.nn.Sequential(*(m(*args) for _ in range(n))) if n > 1 else m(*args)  # module

        t = str(m)[8:-2].replace("__main__.", "")  # module type
        m_.np = sum(x.numel() for x in m_.parameters())  # number params
        m_.i, m_.f, m_.type = i + 4 if backbone else i, f, t  # attach index, 'from' index, type
        if not hasattr(m_, 'np'):
            m_.np = sum(x.numel() for x in m_.parameters())
        if verbose:
            LOGGER.info(f"{i:>3}{f!s:>20}{n_:>3}{m_.np:10.0f}  {t:<45}{args!s:<30}")  # print
        save.extend(x % (i + 4 if backbone else i) for x in ([f] if isinstance(f, int) else f) if x != -1)  # append to savelist
        layers.append(m_)
        if i == 0:
            ch = []
        if isinstance(c2, list) and m not in {CBLinear, }:
            ch.extend(c2)
            for _ in range(5 - len(ch)):
                ch.insert(0, 0)
        else:
            ch.append(c2)
    return torch.nn.Sequential(*layers), sorted(save)


def yaml_model_load(path):
    """Load a YOLO model from a YAML file.

    Args:
        path (str | Path): Path to the YAML file.

    Returns:
        (dict): Model dictionary.
    """
    path = Path(path)
    if path.stem in (f"yolov{d}{x}6" for x in "nsmlx" for d in (5, 8)):
        new_stem = re.sub(r"(\d+)([ntsmblx])6(.+)?$", r"\1\2-p6\3", path.stem)
        LOGGER.warning(f"Ultralytics YOLO P6 models now use -p6 suffix. Renaming {path.stem} to {new_stem}.")
        path = path.with_name(new_stem + path.suffix)

    unified_path = re.sub(r"(\d+)([ntsmblx])(.+)?$", r"\1\3", str(path))  # i.e. yolov8x.yaml -> yolov8.yaml
    yaml_file = path if path.is_file() else check_yaml(unified_path, hard=False) or check_yaml(path)
    d = YAML.load(yaml_file)  # model dict
    d["scale"] = guess_model_scale(path) or d.get("scale", "")
    d["yaml_file"] = str(path)
    return d


def guess_model_scale(model_path):
    """Extract the size character n, s, m, l, or x of the model's scale from the model path.

    Args:
        model_path (str | Path): The path to the YOLO model's YAML file.

    Returns:
        (str): The size character of the model's scale (n, s, m, l, or x), or empty string if not found.
    """
    try:
        return re.search(r"yolo(e-)?[v]?\d+([ntsmblx])", Path(model_path).stem).group(2)
    except AttributeError:
        return ""
    
    
def is_rtdetr_head(head: str | torch.nn.Module) -> bool:
    """Identify RT-DETR decoders from model YAML names or instantiated layers."""
    head_class = globals().get(head) if isinstance(head, str) else type(head)
    return isinstance(head_class, type) and issubclass(head_class, (RTDETRDecoder, RTDETRv4TaskHead))


def guess_model_task(model):
    """Guess the task of a PyTorch model from its architecture or configuration.

    Args:
        model (torch.nn.Module | dict | str | Path): PyTorch model, model configuration dict, or model file path.

    Returns:
        (str): Task of the model ('detect', 'segment', 'classify', 'pose', 'obb', 'semantic').
    """

    def cfg2task(cfg):
        """Guess from YAML dictionary."""
        m = cfg["head"][-1][-2].lower()  # output module name
        if m in {"classify", "classifier", "cls", "fc"}:
            return "classify"
        if "detect" in m or m in {"rtdetrdecoder", "dinoquerydecoder"}:
            return "detect"
        if "semanticsegment" in m:
            return "semantic"
        if "segment" in m or m == "maskdinoquerydecoder":
            return "segment"
        if "pose" in m:
            return "pose"
        if "obb" in m:
            return "obb"

    # Guess from model cfg
    if isinstance(model, dict):
        with contextlib.suppress(Exception):
            return cfg2task(model)
    # Guess from PyTorch model
    if isinstance(model, torch.nn.Module):  # PyTorch model
        for x in "model.args", "model.model.args", "model.model.model.args":
            with contextlib.suppress(Exception):
                return eval(x)["task"]  # nosec B307: safe eval of known attribute paths
        for x in "model.yaml", "model.model.yaml", "model.model.model.yaml":
            with contextlib.suppress(Exception):
                return cfg2task(eval(x))  # nosec B307: safe eval of known attribute paths
        for m in model.modules():
            if isinstance(m, DINOQueryDecoder):
                return m.task
            if isinstance(m, SemanticSegment):
                return "semantic"
            elif isinstance(m, (Segment, MAFSegment, ISegment, YOLOESegment, AttnResSegment)):
                return "segment"
            elif isinstance(m, Classify):
                return "classify"
            elif isinstance(m, (Pose, MAFPose, IPose, RTMOPose, RLEPose, AttnResPose)):
                return "pose"
            elif isinstance(m, (OBB, MAFOBB, IOBB, AttnResOBB, RiOv2OBB)):
                return "obb"
            elif isinstance(m, (Detect, MAFDetect, IDetect, WorldDetect, YOLOEDetect, v10Detect, AttnResDetect)):
                return "detect"

    # Guess from model filename
    if isinstance(model, (str, Path)):
        model = Path(model)
        if "-sem" in model.stem or "semantic" in model.parts:
            return "semantic"
        elif "-seg" in model.stem or "segment" in model.parts:
            return "segment"
        elif "-cls" in model.stem or "classify" in model.parts:
            return "classify"
        elif "-pose" in model.stem or "pose" in model.parts:
            return "pose"
        elif "-obb" in model.stem or "obb" in model.parts:
            return "obb"
        elif "detect" in model.parts:
            return "detect"

    # Unable to determine task from model
    LOGGER.warning(
        "Unable to automatically guess model task, assuming 'task=detect'. "
        "Explicitly define task for your model, i.e. 'task=detect', 'segment', 'classify', 'pose', 'obb' or 'semantic'."
    )
    return "detect"  # assume detect

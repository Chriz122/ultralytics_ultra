"""H2-DETR backbone integration. See LICENSE-H2-DETR.md for upstream terms."""

from .backbone import H2_PRESETS, H2ViTBackbone, HierarchicalHybridVisionTransformer, load_h2_weights

__all__ = ("H2_PRESETS", "H2ViTBackbone", "HierarchicalHybridVisionTransformer", "load_h2_weights")

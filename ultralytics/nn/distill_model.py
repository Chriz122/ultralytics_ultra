# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import math
from pathlib import Path
from typing import ClassVar

import torch
import torch.nn.functional as F
from torch import nn

from ultralytics.nn.modules.head import Detect
from ultralytics.nn.modules.transformer import AIFI
from ultralytics.utils.torch_utils import copy_attr

from .rtdetrv4.dinov3_backbone import load_lightly_vit
from .rtdetrv4.h2detr.alignment import H2Alignment
from .tasks import load_checkpoint


class FeatureHook:
    """Picklable forward hook that stores layer output into a shared dict."""

    def __init__(self, feat_dict: dict, idx: int | str) -> None:
        """Initialize the hook with the shared feature dict and the layer index to store outputs under."""
        self.feat_dict = feat_dict
        self.idx = idx

    def __call__(self, module: nn.Module, inputs: tuple, output) -> None:
        """Store the layer's forward output into the shared feature dict under its index.

        The output is a tensor for neck layers but a tuple/dict for the Detect head, so it is left untyped.
        """
        self.feat_dict[self.idx] = output


class DistillationModel(nn.Module):
    """YOLO knowledge distillation model.

    This class wraps a teacher-student pair for knowledge distillation training. Features are extracted from both models
    via forward hooks for distillation.

    Attributes:
        teacher_model (nn.Module): Frozen teacher model providing features.
        student_model (nn.Module): Trainable student model being distilled.
        feats_idx (list): Layer indices for feature extraction.
        projector (nn.ModuleList): MLP projector aligning student features to teacher dimensions.
        dis (float): Distillation loss weight factor.

    Methods:
        get_distill_layers: Auto-detect distillation feature layers from the Detect head.
        forward: Run the student model, or compute the combined loss when given a training batch.
        loss: Compute combined detection and distillation loss.
        loss_sl2: Compute score-weighted L2 distillation loss for a feature pair.
        decouple_outputs: Normalize teacher/student head outputs across train/val formats.
        train: Set training mode while keeping teacher frozen.

    Examples:
        Train a student model with knowledge distillation from a larger teacher (the trainer builds the
        DistillationModel internally when the ``distill_model`` argument is set)
        >>> from ultralytics import YOLO
        >>> model = YOLO("yolo26n.pt")
        >>> model.train(data="coco8.yaml", distill_model="yolo26s.pt")
    """

    def __init__(self, teacher_model: str | Path | nn.Module, student_model: nn.Module):
        """Initialize the distillation model with teacher, student, and feature extraction hooks.

        Args:
            teacher_model (str | Path | nn.Module): Teacher model checkpoint path or module.
            student_model (nn.Module): Student model module to be trained.
        """
        super().__init__()
        self.distill_type = "feature"
        ch = student_model.yaml.get("channels", 3)
        if isinstance(teacher_model, (str, Path)):
            teacher_model = load_checkpoint(teacher_model)[0]
            if teacher_model.yaml.get("channels", 3) != ch:
                weights = teacher_model
                teacher_model = type(weights)(weights.yaml.copy(), ch=ch, nc=weights.yaml["nc"], verbose=False)
                teacher_model.load(weights)
        device = next(student_model.parameters()).device
        self.teacher_model = teacher_model.to(device)
        self._freeze_teacher()
        self.student_model = student_model
        self.feats_idx = self.get_distill_layers(student_model)

        # Hook-based feature capture: identical for teacher and student
        self._teacher_feats: dict[int | str, torch.Tensor] = {}
        self._student_feats: dict[int | str, torch.Tensor] = {}
        self._teacher_hooks: list = []
        self._student_hooks: list = []
        self._register_feature_hooks()

        # Get feature dimensions via dummy forward pass (hooks capture outputs)
        imgsz = student_model.args.imgsz
        student_model.eval()
        with torch.no_grad():
            im = torch.zeros(2, ch, imgsz, imgsz, device=device)
            teacher_model(im)
            student_model(im)
        student_model.train()
        teacher_output = [self._teacher_feats[idx] for idx in self.feats_idx]
        student_output = [self._student_feats[idx] for idx in self.feats_idx]

        copy_attr(self, student_model)
        self.dis = self.student_model.args.dis
        projectors = []
        for student_out, teacher_out in zip(student_output[:-1], teacher_output[:-1]):
            student_dim = self.decouple_outputs(student_out).shape[1]
            teacher_dim = self.decouple_outputs(teacher_out).shape[1]
            projectors.append(
                nn.Sequential(
                    nn.Conv2d(student_dim, teacher_dim, kernel_size=1, stride=1, padding=0),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(teacher_dim, teacher_dim, kernel_size=1, stride=1, padding=0),
                )
            )
        self.projector = nn.ModuleList(projectors).to(device)

    def __getstate__(self):
        """Return a copy of state for pickling without captured features or hook handles.

        Clears the feature dicts in place (rather than replacing the attributes) because the registered
        FeatureHooks share these exact dict objects; otherwise a deepcopy/pickle of a mid-training model would
        still reach the hook-held tensors (which carry grad_fn and cannot be deep-copied).
        """
        self._teacher_feats.clear()
        self._student_feats.clear()
        state = self.__dict__.copy()
        # The teacher is training-only. Omitting it also avoids a temporary full teacher copy when ModelEMA is built.
        state["_modules"] = state["_modules"].copy()
        state["_modules"]["teacher_model"] = None
        state["_teacher_hooks"] = []
        state["_student_hooks"] = []
        return state

    def __setstate__(self, state):
        """Clear stale features and hooks, and re-register forward hooks after unpickling."""
        self.__dict__.update(state)
        self._teacher_feats = {}
        self._student_feats = {}
        self._register_feature_hooks()

    def _remove_feature_hooks(self) -> None:
        """Remove any previously registered feature-capture hooks."""
        for handle in self._student_hooks:
            handle.remove()
        self._student_hooks.clear()
        if self.teacher_model is not None:
            for handle in self._teacher_hooks:
                handle.remove()
            self._teacher_hooks.clear()

    @staticmethod
    def _clear_feature_hooks(module: nn.Module) -> None:
        """Remove any FeatureHook instances from a module's forward hooks."""
        for handle_id, hook in list(module._forward_hooks.items()):
            if isinstance(hook, FeatureHook):
                del module._forward_hooks[handle_id]

    def _register_feature_hooks(self) -> None:
        """Register feature-capture hooks, removing stale FeatureHook instances first."""
        self._remove_feature_hooks()
        for idx in self.feats_idx:
            self._clear_feature_hooks(self.student_model.model[idx])
            self._student_hooks.append(
                self.student_model.model[idx].register_forward_hook(FeatureHook(self._student_feats, idx))
            )
            if self.teacher_model is not None:
                self._clear_feature_hooks(self.teacher_model.model[idx])
                self._teacher_hooks.append(
                    self.teacher_model.model[idx].register_forward_hook(FeatureHook(self._teacher_feats, idx))
                )

    @staticmethod
    def get_distill_layers(model: nn.Module) -> list[int]:
        """Auto-detect distillation feature layers from the model's Detect head.

        Returns the Detect head's input layer indices plus the head layer index itself.
        E.g. YOLO26 -> [16, 19, 22, 23], YOLOv8 -> [15, 18, 21, 22].
        """
        for m in model.model:
            if isinstance(m, Detect):
                return [*list(m.f), m.i]
        raise ValueError("No Detect head found in model")

    def _freeze_teacher(self):
        """Keep teacher fixed for distillation."""
        if self.teacher_model is None:
            return
        self.teacher_model.eval()
        for v in self.teacher_model.parameters():
            if v.requires_grad:
                v.requires_grad = False

    def train(self, mode: bool = True):
        """Set model train mode while keeping teacher frozen in eval mode."""
        super().train(mode)
        self._freeze_teacher()
        return self

    def forward(self, x, *args, **kwargs):
        """Forward pass through the student model."""
        if isinstance(x, dict):  # for cases of training and validating while training.
            return self.loss(x, *args, **kwargs)
        return self.student_model.predict(x, *args, **kwargs)

    def loss(self, batch, preds=None):
        """Compute loss.

        Args:
            batch (dict): Batch to compute loss on.
            preds (torch.Tensor | list[torch.Tensor], optional): Predictions.
        """
        loss_distill = torch.zeros(1, device=batch["img"].device)
        if not self.training:  # for loss calculation during validation while training
            if preds is None:
                preds = self.student_model(batch["img"])
            regular_loss, regular_loss_detach = self.student_model.loss(batch, preds)
            return torch.cat([regular_loss, loss_distill]), torch.cat([regular_loss_detach, loss_distill])

        # Clear feature dicts before forward passes
        self._teacher_feats.clear()
        self._student_feats.clear()

        with torch.no_grad():
            self.teacher_model(batch["img"])  # hooks capture teacher features
        preds = self.student_model(batch["img"])  # hooks capture student features

        regular_loss, regular_loss_detach = self.student_model.loss(batch, preds)
        teacher_head_feat = self._teacher_feats[self.feats_idx[-1]]
        teacher_scores = (
            self.decouple_outputs(teacher_head_feat, branch="one2many")["scores"]
            + self.decouple_outputs(teacher_head_feat, branch="one2one")["scores"]
        ) / 2
        # neck feature sizes vary per batch (e.g. multi_scale), so split scores by the live teacher feats
        neck_feats = [self._teacher_feats[idx] for idx in self.feats_idx[:-1]]
        parts = torch.split(teacher_scores, [f.shape[-2] * f.shape[-1] for f in neck_feats], dim=-1)
        teacher_scores = tuple(p.sigmoid().max(dim=1, keepdim=True).values for p in parts)
        for i, feat_idx in enumerate(self.feats_idx[:-1]):
            teacher_feat = self.decouple_outputs(self._teacher_feats[feat_idx])
            student_feat = self.projector[i](self.decouple_outputs(self._student_feats[feat_idx]))
            loss_distill += (
                self.loss_sl2(student_feat, teacher_feat, feat_idx=i, teacher_scores=teacher_scores) * self.dis
            )

        distill_loss_detach = loss_distill.detach()
        loss_distill = loss_distill * batch["img"].shape[0]
        return torch.cat([regular_loss, loss_distill]), torch.cat([regular_loss_detach, distill_loss_detach])

    def loss_sl2(
        self, student_feat: torch.Tensor, teacher_feat: torch.Tensor, feat_idx: int, teacher_scores: tuple
    ) -> torch.Tensor:
        """Compute score-weighted L2 distillation loss for a feature pair.

        Args:
            student_feat (torch.Tensor): Student feature tensor of shape (N, C, H, W).
            teacher_feat (torch.Tensor): Teacher feature tensor of shape (N, C, H, W).
            feat_idx (int): Index of the feature level for selecting teacher scores.
            teacher_scores (tuple): Tuple of score tensors for each feature level.

        Returns:
            (torch.Tensor): The computed score-weighted L2 loss.
        """
        teacher_score = teacher_scores[feat_idx]
        n, c = student_feat.shape[:2]
        student_feat = student_feat.view(n, c, -1)
        teacher_feat = teacher_feat.view(n, c, -1)
        mse = F.mse_loss(student_feat, teacher_feat, reduction="none")
        weighted_mse = (mse * teacher_score).sum() / (teacher_score.sum() * c + 1e-9)
        return weighted_mse

    @property
    def criterion(self):
        """Get the criterion from the student model."""
        return self.student_model.criterion

    @criterion.setter
    def criterion(self, value) -> None:
        """Set value for student criterion."""
        self.student_model.criterion = value

    def init_criterion(self):
        """Initialize the loss criterion via the student model."""
        return self.student_model.init_criterion()

    @property
    def end2end(self):
        """Expose student end-to-end mode for validator/predictor control."""
        return getattr(self.student_model, "end2end", False)

    @end2end.setter
    def end2end(self, value):
        """Forward end-to-end mode update to the student model."""
        self.student_model.end2end = value

    def set_head_attr(self, **kwargs):
        """Forward head-attribute updates (e.g. max_det, agnostic_nms, end2end) to the student model."""
        self.student_model.set_head_attr(**kwargs)

    def decouple_outputs(self, preds, branch: str = "one2one"):
        """Decouple outputs for teacher/student models.

        This method handles different output formats from YOLO models, including
        tuple outputs (train/val mode), dict outputs with branches (one2one/one2many),
        and direct tensor outputs.

        Args:
            preds (torch.Tensor | tuple | dict): Model predictions in various formats.
            branch (str): Which branch to extract from dict outputs ("one2one" or "one2many").

        Returns:
            (torch.Tensor | dict): The decoupled predictions.
        """
        if isinstance(preds, tuple):  # decouple for val mode
            preds = preds[1]
        if isinstance(preds, dict):
            if branch in preds:
                preds = preds[branch]
        return preds


class LightlyDINOv3Teacher(nn.Module):
    """Frozen DINOv3 dense-feature teacher loaded by LightlyTrain.

    The input is downsampled by two before the ViT-B/16 patch embedding, so its dense output has stride 32 and aligns
    with the output of the student's AIFI layer. The teacher exists only in the training wrapper and is removed from
    EMA/final inference checkpoints.
    """

    def __init__(
        self,
        model_name: str = "dinov3/vitb16",
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        weights: str | Path | None = None,
    ) -> None:
        """Load a LightlyTrain DINOv3 model and configure ImageNet normalization."""
        super().__init__()
        self.model_name = model_name
        self.model = load_lightly_vit(model_name, weights)
        self.teacher_feature_dim = int(self.model.feature_dim())
        self.patch_size = int(self.model.patch_size())
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)
        self.eval()
        self.requires_grad_(False)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return normalized dense patch tokens as a ``[B, C, H/32, W/32]`` feature map."""
        images = F.avg_pool2d((images.float() - self.mean) / self.std, kernel_size=2, stride=2)
        h, w = images.shape[-2:]
        if h % self.patch_size or w % self.patch_size:
            raise ValueError(
                f"DINOv3 input after 2x downsampling must be divisible by patch size {self.patch_size}, "
                f"but received {(h, w)}. Use an Ultralytics imgsz divisible by {self.patch_size * 2}."
            )
        with torch.no_grad():
            output = self.model.forward_features(images)
        features = output.get("features")
        if not isinstance(features, torch.Tensor) or features.ndim != 4:
            raise RuntimeError("LightlyTrain DINOv3 forward_features() did not return a 4D 'features' tensor.")
        return features.detach()


def _student_arg(model, key, default=None):
    args = getattr(model, "args", None)
    return args.get(key, default) if isinstance(args, dict) else getattr(args, key, default)


class H2DINOv3Teacher(LightlyDINOv3Teacher):
    """Frozen full-resolution ViT/16, concatenating patch grids from blocks L-1 and L."""

    def __init__(self, model_name="dinov3/vitb16", weights=None):
        super().__init__(model_name, weights=weights)
        if self.patch_size != 16:
            raise ValueError("H2-DETR requires a stride-16 DINOv3 ViT.")
        self.teacher_feature_dim *= 2

    @torch.no_grad()
    def forward(self, images):
        if images.ndim != 4 or images.shape[1] != 3 or images.shape[-2] % 16 or images.shape[-1] % 16:
            raise ValueError("H2-DETR needs RGB BCHW images with H and W divisible by 16.")
        h, w = images.shape[-2:]
        images = (images.float() - self.mean) / self.std
        # LightlyTrain 0.17.0 removes CLS/register tokens and concatenates the last n blocks in order.
        features = self.model.forward_features(images, n_blocks=2)["features"]
        expected = (images.shape[0], self.teacher_feature_dim, h // 16, w // 16)
        if features.shape != expected:
            raise RuntimeError(f"Expected DINOv3 L-1/L patch maps of shape {expected}, got {features.shape}.")
        return features.detach()


class RTDETRv4Model(DistillationModel):
    """RT-DETRv4 DSI/GAM training wrapper for an Ultralytics detector containing AIFI.

    DSI aligns only the final AIFI output with frozen DINOv3 patch features through a linear channel projector. GAM
    measures the AIFI share of the detector's L1 gradient norm and updates the DSI weight after every epoch. Inference
    delegates directly to the unchanged student detector.
    """

    # (initial DSI weight, GAM rho %, GAM delta %, zero-gradient reset weight).
    _SCALE_DEFAULTS: ClassVar[dict[str, tuple[float, float, float, float]]] = {
        "n": (5.0, 11.0, 1.0, 20.0),  # RT-DETRv4 has no Nano variant; use its Small recipe.
        "s": (5.0, 11.0, 1.0, 20.0),
        "m": (5.0, 3.5, 0.25, 15.0),
        "l": (15.0, 2.0, 0.1, 15.0),
        "x": (20.0, 2.0, 0.25, 20.0),
    }

    def __init__(self, teacher_model: str | Path | nn.Module, student_model: nn.Module):
        """Initialize DINOv3 teacher, AIFI hook, linear projector, and GAM state."""
        nn.Module.__init__(self)
        if isinstance(teacher_model, (str, Path)):
            teacher_name = str(teacher_model)
            if not teacher_name.startswith("dinov3/"):
                raise ValueError(
                    "RT-DETRv4 mode expects a LightlyTrain DINOv3 model name such as 'dinov3/vitb16', "
                    f"but received '{teacher_name}'."
                )
            teacher_model = LightlyDINOv3Teacher(teacher_name, weights=_student_arg(student_model, "dinov3_weights"))
        else:
            teacher_name = getattr(teacher_model, "model_name", teacher_model.__class__.__name__)

        device = next(student_model.parameters()).device
        self.teacher_model = teacher_model.to(device)
        self._freeze_teacher()
        self.teacher_name = teacher_name
        self.student_model = student_model
        self.feats_idx = self.get_distill_layers(student_model)

        self._teacher_feats: dict[int | str, torch.Tensor] = {}
        self._student_feats: dict[int | str, torch.Tensor] = {}
        self._teacher_hooks: list = []
        self._student_hooks: list = []
        self._register_feature_hooks()

        aifi = self._resolve_aifi(student_model, self.feats_idx[0])
        student_dim = int(aifi.ma.embed_dim)
        teacher_dim = self._teacher_feature_dim(teacher_model)
        self.projector = nn.Linear(student_dim, teacher_dim).to(device)
        copy_attr(self, student_model)

        scale = student_model.yaml.get("scale") or "n"
        initial_weight, rho, delta, reset_weight = self._SCALE_DEFAULTS.get(scale, self._SCALE_DEFAULTS["n"])
        args = student_model.args
        configured_weight = getattr(args, "dsi_weight", None)
        self.dsi_weight = float(initial_weight if configured_weight is None else configured_weight)
        self.gam_enabled = bool(getattr(args, "gam_enabled", True))
        self.gam_rho = float(rho if getattr(args, "gam_rho", None) is None else args.gam_rho)
        self.gam_delta = float(delta if getattr(args, "gam_delta", None) is None else args.gam_delta)
        configured_reset = getattr(args, "gam_default_weight", None)
        self.gam_default_weight = float(reset_weight if configured_reset is None else configured_reset)
        self.last_gam_ratio = 0.0
        self._gam_ratio_sum = 0.0
        self._gam_ratio_count = 0
        self.distill_type = "rtdetrv4"
        self._validate_gam_settings()

    @staticmethod
    def _teacher_feature_dim(teacher_model: nn.Module) -> int:
        """Resolve the teacher's dense feature dimension."""
        dim = getattr(teacher_model, "teacher_feature_dim", None)
        if dim is None and callable(getattr(teacher_model, "feature_dim", None)):
            dim = teacher_model.feature_dim()
        if dim is None:
            raise AttributeError("The DINOv3 teacher must expose 'teacher_feature_dim' or feature_dim().")
        return int(dim)

    def _validate_gam_settings(self) -> None:
        """Validate GAM target and DSI weights before training starts."""
        if self.dsi_weight < 0 or self.gam_default_weight < 0:
            raise ValueError("dsi_weight and gam_default_weight must be non-negative.")
        lower, upper = self.gam_rho - self.gam_delta, self.gam_rho + self.gam_delta
        if not (0 < lower <= upper < 100):
            raise ValueError("GAM expects percentages satisfying 0 < gam_rho - gam_delta <= gam_rho + gam_delta < 100.")

    @staticmethod
    def get_distill_layers(model: nn.Module) -> list[int | str]:
        """Return the final AIFI locator, including AIFI modules nested in a composite RT-DETRv4 head."""
        indices = [i for i, module in enumerate(model.model) if isinstance(module, AIFI)]
        if indices:
            return [indices[-1]]
        nested = [name for name, module in model.model.named_modules() if name and isinstance(module, AIFI)]
        if nested:
            return [nested[-1]]
        raise ValueError("RT-DETRv4 DSI requires an AIFI layer in the student architecture.")

    @staticmethod
    def _resolve_aifi(model: nn.Module, locator: int | str) -> AIFI:
        """Resolve a top-level index or nested named-module path to an AIFI module."""
        module = model.model[locator] if isinstance(locator, int) else dict(model.model.named_modules()).get(locator)
        if not isinstance(module, AIFI):
            raise TypeError(f"The DSI feature locator '{locator}' no longer resolves to an AIFI module.")
        return module

    def _register_feature_hooks(self) -> None:
        """Capture only the student's AIFI output; the LightlyTrain teacher returns features directly."""
        self._remove_feature_hooks()
        idx = self.feats_idx[0]
        aifi = self._resolve_aifi(self.student_model, idx)
        self._clear_feature_hooks(aifi)
        self._student_hooks.append(aifi.register_forward_hook(FeatureHook(self._student_feats, idx)))

    def loss(self, batch, preds=None):
        """Compute YOLO detection loss plus training-only RT-DETRv4 DSI cosine loss."""
        zero = torch.zeros(1, device=batch["img"].device)
        if not self.training:
            if preds is None:
                preds = self.student_model(batch["img"])
            regular_loss, regular_loss_detach = self.student_model.loss(batch, preds)
            return torch.cat([regular_loss.reshape(-1), zero]), torch.cat([regular_loss_detach.reshape(-1), zero])
        if self.teacher_model is None:
            raise RuntimeError("The DINOv3 teacher is missing. Resume training with distill_model='dinov3/vitb16'.")

        self._student_feats.clear()
        with torch.no_grad():
            teacher_feature = self.teacher_model(batch["img"])
        preds = self.student_model(batch["img"])
        regular_loss, regular_loss_detach = self.student_model.loss(batch, preds)

        student_feature = self._student_feats.get(self.feats_idx[0])
        if student_feature is None:
            raise RuntimeError("The AIFI forward hook did not capture an output for DSI.")
        if not isinstance(student_feature, torch.Tensor):
            raise TypeError(f"The AIFI forward hook must capture a tensor, but received {type(student_feature)}.")
        projected = self.projector(student_feature.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        dsi_loss = self.cosine_alignment_loss(projected, teacher_feature)
        weighted_dsi_loss = dsi_loss * self.dsi_weight
        batch_scaled_dsi_loss = weighted_dsi_loss * batch["img"].shape[0]
        return (
            torch.cat([regular_loss.reshape(-1), batch_scaled_dsi_loss.reshape(1)]),
            torch.cat([regular_loss_detach.reshape(-1), weighted_dsi_loss.detach().reshape(1)]),
        )

    @staticmethod
    def cosine_alignment_loss(student_feature: torch.Tensor, teacher_feature: torch.Tensor) -> torch.Tensor:
        """Return mean patch-wise ``1 - cosine_similarity`` after spatial alignment."""
        if student_feature.shape[-2:] != teacher_feature.shape[-2:]:
            teacher_feature = F.interpolate(
                teacher_feature,
                size=student_feature.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        if student_feature.shape[1] != teacher_feature.shape[1]:
            raise ValueError(
                f"DSI channel mismatch: projected student has {student_feature.shape[1]} channels but teacher has "
                f"{teacher_feature.shape[1]}."
            )
        student_feature = F.normalize(student_feature.float(), p=2, dim=1)
        teacher_feature = F.normalize(teacher_feature.float(), p=2, dim=1)
        return (1.0 - F.cosine_similarity(student_feature, teacher_feature, dim=1)).mean()

    def collect_gam_gradient_ratio(self) -> float | None:
        """Accumulate AIFI's percentage of the wrapper's finite L1 gradient norm for the current optimizer step."""
        if not self.gam_enabled:
            return None
        aifi_parameter_ids = {id(p) for p in self._resolve_aifi(self.student_model, self.feats_idx[0]).parameters()}
        total_l1 = 0.0
        aifi_l1 = 0.0
        for parameter in list(self.student_model.parameters()) + list(self.projector.parameters()):
            if parameter.grad is None:
                continue
            value = parameter.grad.detach().abs().sum().item()
            if not math.isfinite(value):
                continue
            total_l1 += value
            if id(parameter) in aifi_parameter_ids:
                aifi_l1 += value
        if total_l1 <= 0.0 or not math.isfinite(total_l1):
            return None
        ratio = 100.0 * aifi_l1 / total_l1
        self._gam_ratio_sum += ratio
        self._gam_ratio_count += 1
        return ratio

    def update_gam_weight(self, reset_to_default: bool = False) -> dict[str, float | str] | None:
        """Average GAM statistics (including DDP ranks) and update the next epoch's DSI weight."""
        if not self.gam_enabled:
            self._gam_ratio_sum = 0.0
            self._gam_ratio_count = 0
            return None

        device = next(self.student_model.parameters()).device
        stats = torch.tensor([self._gam_ratio_sum, self._gam_ratio_count], device=device, dtype=torch.float64)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(stats, op=torch.distributed.ReduceOp.SUM)
        self._gam_ratio_sum = 0.0
        self._gam_ratio_count = 0
        ratio_sum, ratio_count = stats.tolist()
        if ratio_count <= 0:
            return None

        average = ratio_sum / ratio_count
        current = self.dsi_weight
        updated = current
        reason = "within_target"
        lower, upper = self.gam_rho - self.gam_delta, self.gam_rho + self.gam_delta
        if average < 1e-6 or current <= 1e-6:
            updated = self.gam_default_weight
            reason = "reset_zero_gradient"
        elif reset_to_default:
            updated = self.gam_default_weight
            reason = "close_mosaic_phase_default"
        elif not lower <= average <= upper:
            target = upper if average < lower else lower
            current_probability = average / 100.0
            target_probability = target / 100.0
            denominator = current_probability * (1.0 - target_probability)
            if abs(denominator) >= 1e-9:
                factor = target_probability * (1.0 - current_probability) / denominator
                factor = max(factor, 0.1)
                updated = min(max(current * factor, current / 10.0), current * 10.0)
                reason = f"adjusted_to_{target:.2f}_pct"

        self.dsi_weight = float(updated)
        self.last_gam_ratio = float(average)
        return {
            "aifi_grad_pct": self.last_gam_ratio,
            "old_weight": float(current),
            "new_weight": self.dsi_weight,
            "reason": reason,
        }

    def restore_distillation_state(self, source: RTDETRv4Model) -> None:
        """Restore projector and dynamic GAM state from a resumable checkpoint wrapper."""
        self.projector.load_state_dict(source.projector.state_dict())
        for name in ("dsi_weight", "gam_default_weight", "last_gam_ratio"):
            if hasattr(source, name):
                setattr(self, name, getattr(source, name))


class H2DETRModel(DistillationModel):
    """Online task loss plus H2-DETR three-stage alignment. No AIFI or GAM dependency."""

    def __init__(self, teacher_model, student_model):
        nn.Module.__init__(self)
        self.student_model = student_model
        self.feats_idx, channels = self._stage_spec(student_model)
        self.h2_weight = float(_student_arg(student_model, "h2_weight", 1.0))
        if not math.isfinite(self.h2_weight) or self.h2_weight < 0:
            raise ValueError("h2_weight must be finite and non-negative.")
        if isinstance(teacher_model, (str, Path)):
            teacher_model = H2DINOv3Teacher(str(teacher_model), weights=_student_arg(student_model, "dinov3_weights"))
        self.teacher_name = getattr(teacher_model, "model_name", type(teacher_model).__name__)
        device = next(student_model.parameters()).device
        self.teacher_model = teacher_model.to(device)
        self._freeze_teacher()
        self.projector = H2Alignment(
            channels, RTDETRv4Model._teacher_feature_dim(teacher_model), _student_arg(student_model, "h2_hidden_dim")
        ).to(device)
        self._student_feats, self._teacher_feats = {}, {}
        self._student_hooks, self._teacher_hooks = [], []
        self._register_feature_hooks()
        copy_attr(self, student_model)
        self.distill_type = "h2detr"

    @staticmethod
    def _stage_spec(student):
        """Tap native H2 stages before detection projections, or the source of a visible P3/P4/P5 neck."""
        from .rtdetrv4 import H2ViTBackbone, RTDETRv4InputProj

        layers = student.model
        for i, layer in enumerate(layers):
            if isinstance(layer, H2ViTBackbone):
                return [f"{i}.backbone"], layer.backbone.out_channels
        projs = [m for m in layers if isinstance(m, RTDETRv4InputProj)][:3]
        if len(projs) == 3 and all(isinstance(m.f, int) and 0 <= m.f < m.i for m in projs):
            if len({m.f for m in projs}) == 3:
                return [str(m.f) for m in projs], [m.ch_in for m in projs]
        head = layers[-1]
        widths = getattr(head, "scale_cfg", {}).get("in_channels")
        if hasattr(head, "backbone") and widths and len(widths) == 3:
            return [f"{len(layers) - 1}.backbone"], widths
        raise ValueError("H2-DETR requires H2ViTBackbone or a three-level RT-DETRv4 backbone with P3/P4/P5.")

    def _register_feature_hooks(self):
        """A teacher-free EMA or inference copy has no reason to retain activation maps."""
        self._remove_feature_hooks()
        for path in self.feats_idx:
            module = self.student_model.model.get_submodule(path)
            self._clear_feature_hooks(module)
            if self.teacher_model is not None:
                self._student_hooks.append(module.register_forward_hook(FeatureHook(self._student_feats, path)))

    def forward(self, x, *args, **kwargs):
        if isinstance(x, dict):
            return self.loss(x, *args, **kwargs)
        try:
            return self.student_model.predict(x, *args, **kwargs)
        finally:
            self._student_feats.clear()

    def loss(self, batch, preds=None):
        self._student_feats.clear()
        try:
            if not self.training:
                if preds is None:
                    preds = self.student_model(batch["img"])
                total, items = self.student_model.loss(batch, preds)
                return torch.cat((total.reshape(-1), total.new_zeros(1))), torch.cat((items.reshape(-1), items.new_zeros(1)))
            if self.teacher_model is None:
                raise RuntimeError("The H2-DETR teacher is absent. Rebuild the wrapper to resume training.")
            with torch.no_grad():
                target = self.teacher_model(batch["img"])
            # Let the student's own loss path build targets and forward once, including denoising queries.
            total, items = self.student_model.loss(batch)
            stages = [self._student_feats[path] for path in self.feats_idx]
            if len(stages) == 1:
                stages = stages[0]
            weighted = self.projector(stages, target) * self.h2_weight
            # YOLO Detect returns batch-summed losses, native DETR returns a normalized scalar.
            factor = batch["img"].shape[0] if isinstance(self.student_model.model[-1], Detect) else 1
            return (
                torch.cat((total.reshape(-1), (weighted * factor).reshape(1))),
                torch.cat((items.reshape(-1), weighted.detach().reshape(1))),
            )
        finally:
            self._student_feats.clear()


def build_distillation_model(
    teacher_model: str | Path | nn.Module,
    student_model: nn.Module,
    distill_type: str | None = None,
) -> DistillationModel:
    """Build generic, RT-DETRv4 DSI/GAM, or H2-DETR joint feature distillation."""
    normalized_type = distill_type.lower() if isinstance(distill_type, str) else None
    if normalized_type is None and isinstance(teacher_model, (str, Path)):
        normalized_type = "rtdetrv4" if str(teacher_model).startswith("dinov3/") else "feature"
    if normalized_type in {None, "feature"}:
        return DistillationModel(teacher_model=teacher_model, student_model=student_model)
    if normalized_type == "rtdetrv4":
        return RTDETRv4Model(teacher_model=teacher_model, student_model=student_model)
    if normalized_type == "h2detr":
        return H2DETRModel(teacher_model=teacher_model, student_model=student_model)
    raise ValueError("distill_type must be 'feature', 'rtdetrv4' or 'h2detr'.")

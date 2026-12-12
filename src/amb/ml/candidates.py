"""Candidate Phase 3 ML blueprint architectures, frontier masking, and safe checkpointing.

All models avoid V1 failure modes:
1. Never pool 3D spatial state into L=1 before decoding/choosing positions.
2. Always condition directly on target specification geometry (BuildSpec/CompositionalSpec).
3. Eliminate train/inference oracle leakage (no ground-truth total steps or oracle progress).
4. Enforce frontier/bounds masking so occupied or unanchored invalid cells are never sampled.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

from .synth_data import NUM_ROLES, SPEC_COND_DIM


def count_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def make_coord_bbox_channels(
    bounds_whd: torch.Tensor,
    grid_size: int,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Create (B, 4, G, G, G) [x, y, z, inside_bbox] tensor and (B, 1, G, G, G) inside mask."""
    dev = device or bounds_whd.device
    b = bounds_whd.shape[0]
    g = int(grid_size)
    denom = float(max(1, g - 1))

    xs = torch.arange(g, device=dev, dtype=dtype)
    ys = torch.arange(g, device=dev, dtype=dtype)
    zs = torch.arange(g, device=dev, dtype=dtype)
    gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")

    coord = torch.stack([gx / denom, gy / denom, gz / denom], dim=0).unsqueeze(0).expand(b, -1, -1, -1, -1)

    bw = bounds_whd[:, 0].to(device=dev, dtype=dtype).view(b, 1, 1, 1)
    bh = bounds_whd[:, 1].to(device=dev, dtype=dtype).view(b, 1, 1, 1)
    bd = bounds_whd[:, 2].to(device=dev, dtype=dtype).view(b, 1, 1, 1)

    inside = (
        (gx.view(1, g, g, g) < bw)
        & (gy.view(1, g, g, g) < bh)
        & (gz.view(1, g, g, g) < bd)
    ).to(dtype=dtype).unsqueeze(1)  # (B, 1, G, G, G)

    return torch.cat([coord, inside], dim=1), inside


def compute_frontier_mask(
    partial_roles: torch.Tensor,
    bounds_whd: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute legal next-placement frontier: empty cells at y=0 or 6-neighbor adjacent to placed blocks."""
    if partial_roles.ndim != 4:
        raise ValueError(f"Expected partial_roles (B, W, H, D), got {partial_roles.shape}")
    b, w, h, d = partial_roles.shape
    occupied = (partial_roles > 0).to(torch.float32).unsqueeze(1)  # (B, 1, W, H, D)

    # 6-connected dilation via 3 axis-aligned 1D shifts (avoid diagonal floating cells)
    adj = torch.zeros_like(occupied)
    adj[:, :, 1:, :, :] = torch.maximum(adj[:, :, 1:, :, :], occupied[:, :, :-1, :, :])
    adj[:, :, :-1, :, :] = torch.maximum(adj[:, :, :-1, :, :], occupied[:, :, 1:, :, :])
    adj[:, :, :, 1:, :] = torch.maximum(adj[:, :, :, 1:, :], occupied[:, :, :, :-1, :])
    adj[:, :, :, :-1, :] = torch.maximum(adj[:, :, :, :-1, :], occupied[:, :, :, 1:, :])
    adj[:, :, :, :, 1:] = torch.maximum(adj[:, :, :, :, 1:], occupied[:, :, :, :, :-1])
    adj[:, :, :, :, :-1] = torch.maximum(adj[:, :, :, :, :-1], occupied[:, :, :, :, 1:])

    ground = torch.zeros_like(occupied)
    ground[:, :, :, 0, :] = 1.0

    legal = ((occupied == 0.0) & ((ground > 0.5) | (adj > 0.5))).squeeze(1)
    if bounds_whd is not None:
        _, inside = make_coord_bbox_channels(bounds_whd, grid_size=w, device=partial_roles.device)
        legal = legal & (inside.squeeze(1) > 0.5)
    return legal


def _mask_outside_bounds(logits: torch.Tensor, inside_mask: torch.Tensor) -> torch.Tensor:
    """Bias out-of-bounds voxels toward AIR (class 0) without breaking autograd inside bounds."""
    inside_f = inside_mask.to(device=logits.device, dtype=logits.dtype)
    outside = 1.0 - inside_f
    air_boost = outside * 20.0
    non_air_suppress = outside * (-20.0)
    mask_vec = torch.cat([air_boost, non_air_suppress.expand(-1, logits.shape[1] - 1, -1, -1, -1)], dim=1)
    return logits + mask_vec


class FiLMResBlock3D(nn.Module):
    """Residual 3D convolution block modulated by condition vector via FiLM + GroupNorm (B=1 safe)."""

    def __init__(
        self,
        channels: int,
        cond_dim: int,
        dilation: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        groups = min(8, channels)
        while channels % groups != 0 and groups > 1:
            groups -= 1
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.drop = nn.Dropout3d(float(dropout)) if float(dropout) > 0.0 else nn.Identity()
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.film = nn.Linear(cond_dim, channels * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma_beta = self.film(cond).view(x.shape[0], -1, 1, 1, 1)
        gamma, beta = gamma_beta.chunk(2, dim=1)
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.drop(h * (1.0 + gamma) + beta)
        h = self.norm2(self.conv2(h))
        return F.silu(x + h)


class _DecomposedArchitectureHeads(nn.Module):
    """Hierarchical coarse-shell + opening-component + fine-detail heads composing into SemanticRole logits.

    Stage 1 (``coarse_head``): learns coherent building shells, roofs, floors, and attachments.
    Stage 2a (``door_col_head``): 2D (X, Z) door-column head coupling ground y=1 and y=2 jointly.
    Stage 2b (``window_head``): 3D discrete window opening head carving pierced openings out of walls.
    Stage 3 (``detail_head``): sparse interior detail head for STAIR (8) and DECOR (11).
    """

    def __init__(self, in_channels: int, num_roles: int = NUM_ROLES) -> None:
        super().__init__()
        mid = max(8, in_channels // 2)
        self.num_roles = num_roles
        self.coarse_head = nn.Conv3d(in_channels, num_roles, kernel_size=1)
        self.door_col_head = nn.Sequential(
            nn.Conv2d(in_channels * 2, mid, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(mid, 1, kernel_size=1),
        )
        self.window_head = nn.Sequential(
            nn.Conv3d(in_channels, mid, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv3d(mid, 1, kernel_size=3, padding=1),
        )
        self.detail_head = nn.Sequential(
            nn.Conv3d(in_channels, mid, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv3d(mid, 2, kernel_size=1),
        )

    def forward(
        self,
        features: torch.Tensor,
        *,
        base_logits: Optional[torch.Tensor] = None,
        inside: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        raw_coarse = self.coarse_head(features)
        coarse_logits = base_logits + raw_coarse if base_logits is not None else raw_coarse
        if inside is not None:
            coarse_logits = _mask_outside_bounds(coarse_logits, inside)
        composed = coarse_logits.clone()

        h_dim = features.shape[3]
        y_hi = min(3, h_dim)
        if y_hi > 1:
            door_slice = features[:, :, :, 1:y_hi, :]  # (B, C, W, <=2, D)
            d_mean = door_slice.mean(dim=3)
            d_max = door_slice.amax(dim=3)
        else:
            d_mean = features[:, :, :, 0, :]
            d_max = d_mean
        door_col_logits = self.door_col_head(torch.cat([d_mean, d_max], dim=1)).squeeze(1)  # (B, W, D)

        window_logits = self.window_head(features).squeeze(1)  # (B, W, H, D)
        detail_logits = self.detail_head(features)  # (B, 2, W, H, D)

        if inside is not None:
            win_inside = inside[:, 0].to(dtype=torch.bool)
            window_logits = window_logits.masked_fill(~win_inside, -20.0)
            detail_logits = detail_logits.masked_fill(~inside.to(dtype=torch.bool), -20.0)
            if inside.shape[3] >= 2:
                door_col_logits = door_col_logits.masked_fill(~inside[:, 0, :, 1, :].to(dtype=torch.bool), -20.0)

        # Anchor carved openings to coarse WALL (3) and interior details to coarse AIR (0)
        # so sub-heads never fight negative biases learned by coarse_head on remapped labels.
        wall_base = coarse_logits[:, 3]
        air_base = coarse_logits[:, 0]

        if self.num_roles > 6:
            win_anchor = torch.maximum(wall_base, base_logits[:, 6]) if base_logits is not None else wall_base
            composed[:, 6] = win_anchor + 2.0 * window_logits
            composed[:, 3] = composed[:, 3] - 1.5 * F.relu(window_logits)

        if self.num_roles > 7:
            door_anchor = torch.maximum(wall_base, base_logits[:, 7]) if base_logits is not None else wall_base
            if y_hi > 1:
                door_boost = door_col_logits.unsqueeze(2)
                composed[:, 7, :, 1:y_hi, :] = door_anchor[:, :, 1:y_hi, :] + 2.0 * door_boost
                composed[:, 3, :, 1:y_hi, :] = composed[:, 3, :, 1:y_hi, :] - 1.5 * F.relu(door_boost)
            composed[:, 7, :, 0, :] = coarse_logits[:, 7, :, 0, :] - 6.0
            if h_dim > 3:
                composed[:, 7, :, 3:, :] = coarse_logits[:, 7, :, 3:, :] - 6.0

        if self.num_roles > 8:
            stair_anchor = torch.maximum(air_base, base_logits[:, 8]) if base_logits is not None else air_base
            composed[:, 8] = stair_anchor + 2.0 * detail_logits[:, 0]
        if self.num_roles > 11:
            decor_anchor = torch.maximum(air_base, base_logits[:, 11]) if base_logits is not None else air_base
            composed[:, 11] = decor_anchor + 2.0 * detail_logits[:, 1]
        detail_pos = F.relu(detail_logits.amax(dim=1))
        composed[:, 0] = composed[:, 0] - 1.5 * detail_pos

        if inside is not None:
            composed = _mask_outside_bounds(composed, inside)

        return {
            "logits": composed,
            "coarse_logits": coarse_logits,
            "door_col_logits": door_col_logits,
            "window_logits": window_logits,
            "detail_logits": detail_logits,
        }


class BlueprintUNet3D(nn.Module):
    """Candidate A: Conditioned 3D U-Net predicting full SemanticRole logits in one shot."""

    def __init__(
        self,
        num_roles: int = NUM_ROLES,
        cond_dim: int = SPEC_COND_DIM,
        base_channels: int = 24,
        spatial_prior_channels: int = 0,
        dropout: float = 0.0,
        decomposed: bool = False,
    ) -> None:
        super().__init__()
        self.num_roles = num_roles
        self.cond_dim = cond_dim
        self.base_channels = base_channels
        self.spatial_prior_channels = spatial_prior_channels
        self.dropout = float(dropout)
        self.decomposed = bool(decomposed)
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4

        self.cond_proj = nn.Sequential(
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )
        self.stem = nn.Conv3d(4 + spatial_prior_channels, c1, kernel_size=3, padding=1)
        self.enc1 = FiLMResBlock3D(c1, cond_dim, dropout=self.dropout)
        self.down1 = nn.Conv3d(c1, c2, kernel_size=3, stride=2, padding=1)
        self.enc2 = FiLMResBlock3D(c2, cond_dim, dropout=self.dropout)
        self.down2 = nn.Conv3d(c2, c3, kernel_size=3, stride=2, padding=1)
        self.bottleneck = FiLMResBlock3D(c3, cond_dim, dropout=self.dropout)

        self.dec2_proj = nn.Conv3d(c3 + c2, c2, kernel_size=1)
        self.dec2 = FiLMResBlock3D(c2, cond_dim, dropout=self.dropout)
        self.dec1_proj = nn.Conv3d(c2 + c1, c1, kernel_size=1)
        self.dec1 = FiLMResBlock3D(c1, cond_dim, dropout=self.dropout)
        if self.decomposed:
            self.decomp_heads = _DecomposedArchitectureHeads(c1, num_roles=num_roles)
        else:
            self.head = nn.Conv3d(c1, num_roles, kernel_size=1)

    def _encode_decode(
        self,
        cond: torch.Tensor,
        bounds_whd: torch.Tensor,
        grid_size: int = 24,
        spatial_priors: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        coord_bbox, inside = make_coord_bbox_channels(
            bounds_whd, grid_size=grid_size, device=cond.device, dtype=cond.dtype
        )
        if self.spatial_prior_channels > 0:
            if spatial_priors is None:
                raise ValueError("spatial_priors tensor required when spatial_prior_channels > 0")
            x_in = torch.cat([coord_bbox, spatial_priors.to(device=cond.device, dtype=cond.dtype)], dim=1)
        else:
            x_in = coord_bbox
        c = self.cond_proj(cond)

        h1 = self.enc1(self.stem(x_in), c)
        h2 = self.enc2(self.down1(h1), c)
        hb = self.bottleneck(self.down2(h2), c)

        u2 = F.interpolate(hb, size=h2.shape[2:], mode="trilinear", align_corners=False)
        d2 = self.dec2(self.dec2_proj(torch.cat([u2, h2], dim=1)), c)

        u1 = F.interpolate(d2, size=h1.shape[2:], mode="trilinear", align_corners=False)
        d1 = self.dec1(self.dec1_proj(torch.cat([u1, h1], dim=1)), c)
        return d1, inside

    def forward_decomposed(
        self,
        cond: torch.Tensor,
        bounds_whd: torch.Tensor,
        grid_size: int = 24,
        spatial_priors: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Return composed logits and intermediate coarse/door/window/detail heads when decomposed=True."""
        d1, inside = self._encode_decode(
            cond, bounds_whd, grid_size=grid_size, spatial_priors=spatial_priors
        )
        if not self.decomposed:
            logits = _mask_outside_bounds(self.head(d1), inside)
            return {"logits": logits}
        out = self.decomp_heads(d1, inside=inside)
        return out

    def forward(
        self,
        cond: torch.Tensor,
        bounds_whd: torch.Tensor,
        grid_size: int = 24,
        spatial_priors: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        d1, inside = self._encode_decode(
            cond, bounds_whd, grid_size=grid_size, spatial_priors=spatial_priors
        )
        if self.decomposed:
            return self.decomp_heads(d1, inside=inside)["logits"]
        return _mask_outside_bounds(self.head(d1), inside)


class RetrievalResidualRefiner(nn.Module):
    """Candidate B: Residual 3D U-Net adapting a retrieved SemanticRole blueprint toward target specs."""

    def __init__(
        self,
        num_roles: int = NUM_ROLES,
        cond_dim: int = SPEC_COND_DIM,
        base_channels: int = 24,
        prior_strength: float = 2.0,
        spatial_prior_channels: int = 0,
        dropout: float = 0.0,
        decomposed: bool = False,
    ) -> None:
        super().__init__()
        self.num_roles = num_roles
        self.cond_dim = cond_dim
        self.base_channels = base_channels
        self.prior_strength = prior_strength
        self.spatial_prior_channels = spatial_prior_channels
        self.dropout = float(dropout)
        self.decomposed = bool(decomposed)
        c1 = base_channels
        c2 = base_channels * 2

        self.stem = nn.Conv3d(num_roles + 4 + spatial_prior_channels, c1, kernel_size=3, padding=1)
        self.enc1 = FiLMResBlock3D(c1, cond_dim, dropout=self.dropout)
        self.down1 = nn.Conv3d(c1, c2, kernel_size=3, stride=2, padding=1)
        self.mid = FiLMResBlock3D(c2, cond_dim, dropout=self.dropout)
        self.dec1_proj = nn.Conv3d(c2 + c1, c1, kernel_size=1)
        self.dec1 = FiLMResBlock3D(c1, cond_dim, dropout=self.dropout)
        if self.decomposed:
            self.decomp_heads = _DecomposedArchitectureHeads(c1, num_roles=num_roles)
        else:
            self.head = nn.Conv3d(c1, num_roles, kernel_size=1)

    def _encode_decode(
        self,
        retrieved_roles: torch.Tensor,
        cond: torch.Tensor,
        bounds_whd: torch.Tensor,
        spatial_priors: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g = retrieved_roles.shape[1]
        coord_bbox, inside = make_coord_bbox_channels(
            bounds_whd, grid_size=g, device=cond.device, dtype=cond.dtype
        )
        one_hot = F.one_hot(retrieved_roles.long(), num_classes=self.num_roles).permute(0, 4, 1, 2, 3).to(cond.dtype)
        parts = [one_hot, coord_bbox]
        if self.spatial_prior_channels > 0:
            if spatial_priors is None:
                raise ValueError("spatial_priors tensor required when spatial_prior_channels > 0")
            parts.append(spatial_priors.to(device=cond.device, dtype=cond.dtype))
        x = torch.cat(parts, dim=1)

        h1 = self.enc1(self.stem(x), cond)
        h2 = self.mid(self.down1(h1), cond)
        u1 = F.interpolate(h2, size=h1.shape[2:], mode="trilinear", align_corners=False)
        d1 = self.dec1(self.dec1_proj(torch.cat([u1, h1], dim=1)), cond)
        return d1, one_hot, inside

    def forward_decomposed(
        self,
        retrieved_roles: torch.Tensor,
        cond: torch.Tensor,
        bounds_whd: torch.Tensor,
        spatial_priors: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Return composed logits and intermediate coarse/door/window/detail heads when decomposed=True."""
        d1, one_hot, inside = self._encode_decode(
            retrieved_roles, cond, bounds_whd, spatial_priors=spatial_priors
        )
        base_logits = self.prior_strength * one_hot
        if not self.decomposed:
            logits = _mask_outside_bounds(base_logits + self.head(d1), inside)
            return {"logits": logits}
        out = self.decomp_heads(d1, base_logits=base_logits, inside=inside)
        return out

    def forward(
        self,
        retrieved_roles: torch.Tensor,
        cond: torch.Tensor,
        bounds_whd: torch.Tensor,
        spatial_priors: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        d1, one_hot, inside = self._encode_decode(
            retrieved_roles, cond, bounds_whd, spatial_priors=spatial_priors
        )
        if self.decomposed:
            return self.decomp_heads(d1, base_logits=self.prior_strength * one_hot, inside=inside)["logits"]
        logits = self.prior_strength * one_hot + self.head(d1)
        return _mask_outside_bounds(logits, inside)


class FrontierSpatialPolicy(nn.Module):
    """Candidate C: Full-volume spatial autoregressive placement policy with legal frontier masking."""

    def __init__(
        self,
        num_roles: int = NUM_ROLES,
        cond_dim: int = SPEC_COND_DIM,
        channels: int = 24,
    ) -> None:
        super().__init__()
        self.num_roles = num_roles
        self.cond_dim = cond_dim
        self.channels = channels

        self.stem = nn.Conv3d(num_roles + 4, channels, kernel_size=3, padding=1)
        self.block1 = FiLMResBlock3D(channels, cond_dim, dilation=1)
        self.block2 = FiLMResBlock3D(channels, cond_dim, dilation=2)
        self.block3 = FiLMResBlock3D(channels, cond_dim, dilation=1)

        self.place_head = nn.Conv3d(channels, 1, kernel_size=1)
        self.role_head = nn.Conv3d(channels, num_roles, kernel_size=1)
        self.stop_head = nn.Sequential(
            nn.Linear(channels * 2 + cond_dim, channels),
            nn.SiLU(),
            nn.Linear(channels, 1),
        )

    def forward(
        self,
        partial_roles: torch.Tensor,
        cond: torch.Tensor,
        bounds_whd: torch.Tensor,
        frontier_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        g = partial_roles.shape[1]
        coord_bbox, inside = make_coord_bbox_channels(
            bounds_whd, grid_size=g, device=cond.device, dtype=cond.dtype
        )
        one_hot = F.one_hot(partial_roles.long(), num_classes=self.num_roles).permute(0, 4, 1, 2, 3).to(cond.dtype)
        h = self.stem(torch.cat([one_hot, coord_bbox], dim=1))
        h = self.block1(h, cond)
        h = self.block2(h, cond)
        h = self.block3(h, cond)

        raw_place = self.place_head(h).squeeze(1)  # (B, G, G, G)
        legal = frontier_mask if frontier_mask is not None else compute_frontier_mask(partial_roles, bounds_whd)
        place_logits = raw_place.masked_fill(~legal, -1e4)

        role_logits = _mask_outside_bounds(self.role_head(h), inside)

        pooled_mean = h.mean(dim=(2, 3, 4))
        pooled_max = h.amax(dim=(2, 3, 4))
        stop_logit = self.stop_head(torch.cat([pooled_mean, pooled_max, cond], dim=1))

        return {
            "place_logits": place_logits,
            "role_logits": role_logits,
            "stop_logit": stop_logit,
            "frontier_mask": legal,
        }


def compute_blueprint_loss(
    logits: torch.Tensor,
    target_roles: torch.Tensor,
    air_weight: float = 0.25,
    scarce_role_weight: float = 2.0,
) -> Dict[str, torch.Tensor]:
    """Compute class-weighted cross-entropy plus foreground metrics over 3D SemanticRole grids."""
    logits_f = logits.float()
    num_classes = logits_f.shape[1]
    weights = torch.ones(num_classes, device=logits_f.device, dtype=torch.float32)
    weights[0] = float(air_weight)
    # Emphasize scarce architectural openings/details (WINDOW=6, DOOR=7, STAIR=8, DECOR=11)
    for idx in (6, 7, 8, 11):
        if idx < num_classes:
            weights[idx] = float(scarce_role_weight)

    ce = F.cross_entropy(logits_f, target_roles.long(), weight=weights)

    with torch.no_grad():
        pred = logits_f.argmax(dim=1)
        fg_target = target_roles > 0
        fg_pred = pred > 0
        inter = (fg_target & fg_pred).sum().to(torch.float32)
        union = (fg_target | fg_pred).sum().to(torch.float32).clamp_min(1.0)
        fg_iou = inter / union
        if fg_target.any():
            fg_role_acc = (pred[fg_target] == target_roles[fg_target]).to(torch.float32).mean()
        else:
            fg_role_acc = torch.tensor(1.0, device=logits_f.device)

    return {
        "total": ce,
        "ce_weighted": ce,
        "fg_occ_iou": fg_iou,
        "fg_role_acc": fg_role_acc,
    }


def compute_blueprint_loss_v2(
    logits: torch.Tensor,
    target_roles: torch.Tensor,
    *,
    use_balanced_dice: bool = True,
    use_door_pair_loss: bool = True,
) -> Dict[str, torch.Tensor]:
    """Class-balanced CE + foreground/rare-role Soft Dice + coherent paired-door loss (fp32-safe under AMP)."""
    logits_f = logits.float()
    num_classes = logits_f.shape[1]
    weights = torch.ones(num_classes, device=logits_f.device, dtype=torch.float32)
    role_weights = {
        0: 0.12,   # AIR
        1: 1.5,    # FOUNDATION
        2: 1.0,    # FLOOR
        3: 1.0,    # WALL
        4: 1.8,    # PILLAR
        5: 2.5,    # ROOF
        6: 4.5,    # WINDOW
        7: 12.0,   # DOOR
        8: 4.0,    # STAIR
        11: 4.5,   # DECOR
    }
    for idx, w_val in role_weights.items():
        if idx < num_classes:
            weights[idx] = float(w_val)

    ce = F.cross_entropy(logits_f, target_roles.long(), weight=weights)
    total = ce
    probs = F.softmax(logits_f, dim=1)

    dice_loss = torch.tensor(0.0, device=logits_f.device, dtype=torch.float32)
    if use_balanced_dice:
        # 1. Foreground binary Dice (all non-air vs air)
        p_fg = 1.0 - probs[:, 0]
        t_fg = (target_roles > 0).to(torch.float32)
        inter_fg = (p_fg * t_fg).sum()
        fg_dice = 1.0 - ((2.0 * inter_fg + 1.0) / (p_fg.sum() + t_fg.sum() + 1.0))

        # 2. Rare & structural role Soft Dice averaged over roles present in target
        role_dices: List[torch.Tensor] = []
        for r_idx in (1, 2, 3, 4, 5, 6, 7, 8, 11):
            if r_idx >= num_classes:
                continue
            t_r = (target_roles == r_idx).to(torch.float32)
            if t_r.sum().item() < 0.5:
                continue
            p_r = probs[:, r_idx]
            inter_r = (p_r * t_r).sum()
            r_dice = 1.0 - ((2.0 * inter_r + 1.0) / (p_r.sum() + t_r.sum() + 1.0))
            role_dices.append(r_dice)
        rare_dice = torch.stack(role_dices).mean() if role_dices else fg_dice
        dice_loss = 0.35 * fg_dice + 0.65 * rare_dice
        total = total + 0.85 * dice_loss

    door_pair_loss = torch.tensor(0.0, device=logits_f.device, dtype=torch.float32)
    if use_door_pair_loss and num_classes > 7 and logits_f.shape[3] >= 3:
        p_door = probs[:, 7]  # (B, W, H, D)
        p_y1 = p_door[:, :, 1, :]
        p_y2 = p_door[:, :, 2, :]
        t_y1 = (target_roles[:, :, 1, :] == 7).to(torch.float32)
        t_y2 = (target_roles[:, :, 2, :] == 7).to(torch.float32)
        t_pair = t_y1 * t_y2

        # Coupled geometric-mean probability forces lower+upper doorway cells to activate together
        p_pair = torch.sqrt((p_y1 * p_y2).clamp_min(1e-6))
        pair_dice = 1.0 - ((2.0 * (p_pair * t_pair).sum() + 0.5) / (p_pair.sum() + t_pair.sum() + 0.5))
        vert_consistency = F.l1_loss(p_y1, p_y2)
        door_pair_loss = 0.5 * pair_dice + 2.0 * vert_consistency
        total = total + door_pair_loss

    with torch.no_grad():
        pred = logits_f.argmax(dim=1)
        fg_target = target_roles > 0
        fg_pred = pred > 0
        inter = (fg_target & fg_pred).sum().to(torch.float32)
        union = (fg_target | fg_pred).sum().to(torch.float32).clamp_min(1.0)
        fg_iou = inter / union
        if fg_target.any():
            fg_role_acc = (pred[fg_target] == target_roles[fg_target]).to(torch.float32).mean()
        else:
            fg_role_acc = torch.tensor(1.0, device=logits_f.device)

    return {
        "total": total,
        "ce_weighted": ce,
        "dice_loss": dice_loss,
        "door_pair_loss": door_pair_loss,
        "fg_occ_iou": fg_iou,
        "fg_role_acc": fg_role_acc,
    }


def _binary_focal_dice_loss(
    logits: torch.Tensor,
    target_mask: torch.Tensor,
    *,
    pos_weight: float = 12.0,
    gamma: float = 1.5,
) -> torch.Tensor:
    logits_f = logits.float()
    t_f = target_mask.to(torch.float32)
    bce_raw = F.binary_cross_entropy_with_logits(
        logits_f,
        t_f,
        pos_weight=torch.tensor(float(pos_weight), device=logits_f.device, dtype=torch.float32),
        reduction="none",
    )
    probs = torch.sigmoid(logits_f)
    pt = t_f * probs + (1.0 - t_f) * (1.0 - probs)
    focal = ((1.0 - pt).clamp_min(0.0) ** gamma) * bce_raw
    pos_cnt = t_f.sum()
    if pos_cnt.item() > 0.5:
        inter = (probs * t_f).sum()
        dice = 1.0 - ((2.0 * inter + 0.5) / (probs.sum() + pos_cnt + 0.5))
    else:
        dice = probs.sum() / (probs.sum() + 8.0)
    return 2.0 * focal.mean() + 0.75 * dice


def compute_blueprint_loss_v3(
    logits: torch.Tensor,
    target_roles: torch.Tensor,
    *,
    decomp_outputs: Optional[Dict[str, torch.Tensor]] = None,
    anti_ribbon_weight: float = 2.5,
) -> Dict[str, torch.Tensor]:
    """Coarse-to-fine decomposed loss: unified v2 + coarse shell + 2D door column + anti-ribbon windows."""
    v2 = compute_blueprint_loss_v2(
        logits,
        target_roles,
        use_balanced_dice=True,
        use_door_pair_loss=True,
    )
    total = v2["total"]
    logits_f = logits.float()
    probs = F.softmax(logits_f, dim=1)
    num_classes = logits_f.shape[1]

    # Reinforce foreground occupancy IoU directly so heavy rare-role weights don't bleed halo voxels
    p_fg = 1.0 - probs[:, 0]
    t_fg = (target_roles > 0).to(torch.float32)
    inter_fg = (p_fg * t_fg).sum()
    fg_dice_extra = 1.0 - ((2.0 * inter_fg + 1.0) / (p_fg.sum() + t_fg.sum() + 1.0))
    total = total + 0.45 * fg_dice_extra

    anti_ribbon_loss = torch.tensor(0.0, device=logits_f.device, dtype=torch.float32)
    coarse_loss = torch.tensor(0.0, device=logits_f.device, dtype=torch.float32)
    door_col_loss = torch.tensor(0.0, device=logits_f.device, dtype=torch.float32)
    window_head_loss = torch.tensor(0.0, device=logits_f.device, dtype=torch.float32)
    detail_loss = torch.tensor(0.0, device=logits_f.device, dtype=torch.float32)

    if num_classes > 6:
        t_win = (target_roles == 6).to(torch.float32)
        gt_adj_x = t_win[:, 1:, :, :] * t_win[:, :-1, :, :]
        gt_adj_z = t_win[:, :, :, 1:] * t_win[:, :, :, :-1]
        p_win = probs[:, 6]
        adj_err = (
            (p_win[:, 1:, :, :] * p_win[:, :-1, :, :] * (1.0 - gt_adj_x)).sum()
            + (p_win[:, :, :, 1:] * p_win[:, :, :, :-1] * (1.0 - gt_adj_z)).sum()
        )
        anti_ribbon_loss = adj_err / (p_win.sum().detach() + t_win.sum() + 8.0)
        total = total + 0.25 * float(anti_ribbon_weight) * anti_ribbon_loss

    if decomp_outputs is not None and "coarse_logits" in decomp_outputs:
        # Stage 1: Unambiguous coarse structural shell (DOOR/WINDOW mapped to WALL; STAIR/DECOR to AIR)
        coarse_tgt = target_roles.clone()
        coarse_tgt[(target_roles == 6) | (target_roles == 7)] = 3
        coarse_tgt[(target_roles == 8) | (target_roles == 11)] = 0
        c_weights = torch.ones(num_classes, device=logits_f.device, dtype=torch.float32)
        for idx, w_val in ((0, 0.30), (1, 1.2), (2, 1.0), (3, 1.0), (4, 1.4), (5, 1.5)):
            if idx < num_classes:
                c_weights[idx] = float(w_val)
        coarse_loss = F.cross_entropy(decomp_outputs["coarse_logits"].float(), coarse_tgt.long(), weight=c_weights)
        total = total + 0.15 * coarse_loss

        # Stage 2a: Explicit 2D (X, Z) door-column head coupled over y=1..2 + anti-width penalty
        if "door_col_logits" in decomp_outputs and target_roles.shape[2] >= 3 and num_classes > 7:
            t_door_col = (target_roles[:, :, 1, :] == 7) & (target_roles[:, :, 2, :] == 7)
            d_log = decomp_outputs["door_col_logits"]
            d_fd = _binary_focal_dice_loss(d_log, t_door_col, pos_weight=16.0, gamma=1.5)
            pd = torch.sigmoid(d_log.float())
            t_df = t_door_col.to(torch.float32)
            gt_dx = t_df[:, 1:, :] * t_df[:, :-1, :]
            gt_dz = t_df[:, :, 1:] * t_df[:, :, :-1]
            d_adj = (
                (pd[:, 1:, :] * pd[:, :-1, :] * (1.0 - gt_dx)).sum()
                + (pd[:, :, 1:] * pd[:, :, :-1] * (1.0 - gt_dz)).sum()
            ) / (pd.sum().detach() + t_df.sum() + 4.0)
            door_col_loss = d_fd + 0.5 * d_adj
            total = total + 0.25 * door_col_loss

        # Stage 2b: Explicit discrete window head + gentle direct sigmoid anti-ribbon penalty
        if "window_logits" in decomp_outputs and num_classes > 6:
            w_log = decomp_outputs["window_logits"]
            t_win = target_roles == 6
            w_fd = _binary_focal_dice_loss(w_log, t_win, pos_weight=24.0, gamma=1.5)
            pw = torch.sigmoid(w_log.float())
            t_wf = t_win.to(torch.float32)
            gt_ax = t_wf[:, 1:, :, :] * t_wf[:, :-1, :, :]
            gt_az = t_wf[:, :, :, 1:] * t_wf[:, :, :, :-1]
            w_rib = (
                (pw[:, 1:, :, :] * pw[:, :-1, :, :] * (1.0 - gt_ax)).sum()
                + (pw[:, :, :, 1:] * pw[:, :, :, :-1] * (1.0 - gt_az)).sum()
            ) / (pw.sum().detach() + t_wf.sum() + 8.0)
            window_head_loss = w_fd + 0.15 * float(anti_ribbon_weight) * w_rib
            total = total + 0.25 * window_head_loss

        # Stage 3: Sparse interior fine details (STAIR=8, DECOR=11)
        if "detail_logits" in decomp_outputs and num_classes > 11:
            d_log = decomp_outputs["detail_logits"]
            stair_l = _binary_focal_dice_loss(d_log[:, 0], target_roles == 8, pos_weight=24.0, gamma=1.5)
            decor_l = _binary_focal_dice_loss(d_log[:, 1], target_roles == 11, pos_weight=24.0, gamma=1.5)
            detail_loss = 0.5 * (stair_l + decor_l)
            total = total + 0.20 * detail_loss

    return {
        "total": total,
        "ce_weighted": v2["ce_weighted"],
        "dice_loss": v2["dice_loss"],
        "door_pair_loss": v2["door_pair_loss"],
        "anti_ribbon_loss": anti_ribbon_loss,
        "coarse_loss": coarse_loss,
        "door_col_loss": door_col_loss,
        "window_head_loss": window_head_loss,
        "detail_loss": detail_loss,
        "fg_occ_iou": v2["fg_occ_iou"],
        "fg_role_acc": v2["fg_role_acc"],
    }


def extract_model_config(model: nn.Module) -> Dict[str, Any]:
    """Capture constructor kwargs so SafeTensors checkpoints reconstruct identically."""
    cfg: Dict[str, Any] = {
        "model_class": model.__class__.__name__,
        "num_roles": int(getattr(model, "num_roles", NUM_ROLES)),
        "cond_dim": int(getattr(model, "cond_dim", SPEC_COND_DIM)),
        "base_channels": int(getattr(model, "base_channels", 24)),
        "spatial_prior_channels": int(getattr(model, "spatial_prior_channels", 0)),
        "dropout": float(getattr(model, "dropout", 0.0)),
        "decomposed": bool(getattr(model, "decomposed", False)),
    }
    if hasattr(model, "prior_strength"):
        cfg["prior_strength"] = float(getattr(model, "prior_strength", 2.0))
    return cfg


def save_safe_checkpoint(
    model: nn.Module,
    path: str | Path,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save weights using SafeTensors (zero pickle code-execution surface) + JSON metadata."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    safetensors_save_file(tensors, str(out))
    meta_path = out.with_suffix(".meta.json")
    payload = {
        "schema_version": "amb_ml_v2",
        "model_class": model.__class__.__name__,
        "model_config": extract_model_config(model),
        "num_parameters": count_parameters(model),
        "metadata": metadata or {},
    }
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def load_safe_checkpoint(
    model: nn.Module,
    path: str | Path,
    *,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Load SafeTensors checkpoint safely into ``model`` and return JSON metadata."""
    ckpt = Path(path)
    tensors = safetensors_load_file(str(ckpt), device=device)
    model.load_state_dict(tensors, strict=True)
    meta_path = ckpt.with_suffix(".meta.json")
    if meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    return {}


def load_model_from_checkpoint(
    path: str | Path,
    *,
    device: str = "cpu",
    fallback_config: Optional[Dict[str, Any]] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Reconstruct model from SafeTensors metadata config and load weights cleanly."""
    ckpt = Path(path)
    meta_path = ckpt.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    cfg = dict(meta.get("model_config") or fallback_config or {})
    cls_name = str(cfg.get("model_class") or meta.get("model_class") or "BlueprintUNet3D")

    if cls_name == "BlueprintUNet3D":
        model: nn.Module = BlueprintUNet3D(
            num_roles=int(cfg.get("num_roles", NUM_ROLES)),
            cond_dim=int(cfg.get("cond_dim", SPEC_COND_DIM)),
            base_channels=int(cfg.get("base_channels", 24)),
            spatial_prior_channels=int(cfg.get("spatial_prior_channels", 0)),
            dropout=float(cfg.get("dropout", 0.0)),
            decomposed=bool(cfg.get("decomposed", False)),
        )
    elif cls_name == "RetrievalResidualRefiner":
        model = RetrievalResidualRefiner(
            num_roles=int(cfg.get("num_roles", NUM_ROLES)),
            cond_dim=int(cfg.get("cond_dim", SPEC_COND_DIM)),
            base_channels=int(cfg.get("base_channels", 24)),
            prior_strength=float(cfg.get("prior_strength", 2.0)),
            spatial_prior_channels=int(cfg.get("spatial_prior_channels", 0)),
            dropout=float(cfg.get("dropout", 0.0)),
            decomposed=bool(cfg.get("decomposed", False)),
        )
    else:
        raise ValueError(f"Unsupported model_class in checkpoint: {cls_name!r}")

    model.to(device)
    load_safe_checkpoint(model, ckpt, device=device)
    model.eval()
    return model, meta

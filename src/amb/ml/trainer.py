"""Phase 3 training, synthetic retrieval matching, overfit sanity gates, and autonomous rollout."""

from __future__ import annotations

import contextlib
import json
import os
import random
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import psutil
import torch
import torch.nn.functional as F

from ..schema import SemanticRole
from ..validate import validate_structure
from .candidates import (
    BlueprintUNet3D,
    FrontierSpatialPolicy,
    RetrievalResidualRefiner,
    compute_blueprint_loss,
    compute_blueprint_loss_v2,
    compute_blueprint_loss_v3,
    compute_frontier_mask,
    count_parameters,
    save_safe_checkpoint,
)
from .diagnostics import (
    _trim_role_bbox,
    check_conditioning_adherence,
    compute_opening_component_metrics,
    compute_per_role_metrics,
    evaluate_ml_blueprints,
)
from .realizer import realize_semantic_blueprint
from .synth_data import (
    PRIOR_CHANNELS_BY_MODE,
    SPEC_COND_DIM,
    SPEC_COND_VAR_DIM,
    CompositionalSample,
    CompositionalSpec,
    encode_compositional_spec,
    make_spec_spatial_priors,
)


def _peak_rss_mb() -> float:
    proc = psutil.Process(os.getpid())
    mem = proc.memory_info()
    # Prefer peak working set on Windows when exposed cleanly
    peak = getattr(mem, "peak_wset", mem.rss)
    return round(float(peak) / (1024.0 * 1024.0), 2)


def _rotate_roof_for_k(roof_style: str, rot_k: int) -> str:
    if rot_k % 2 == 1:
        if roof_style == "gable_x":
            return "gable_z"
        if roof_style == "gable_z":
            return "gable_x"
    return roof_style


def _place_rotated_draft(
    item_roles: np.ndarray,
    rot_k: int,
    grid_size: int,
) -> np.ndarray:
    """Trim non-air region of exemplar, rotate horizontally by rot_k*90deg, and place at (0,0,0)."""
    trimmed = _trim_role_bbox(item_roles)
    rot = np.rot90(trimmed, k=rot_k, axes=(0, 2))
    out = np.zeros((grid_size, grid_size, grid_size), dtype=np.uint8)
    cw = min(grid_size, rot.shape[0])
    ch = min(grid_size, rot.shape[1])
    cd = min(grid_size, rot.shape[2])
    out[:cw, :ch, :cd] = rot[:cw, :ch, :cd]
    return out


def retrieve_from_synthetic_bank(
    target_spec: CompositionalSpec,
    bank_samples: Sequence[CompositionalSample],
    *,
    exclude_sample_id: Optional[str] = None,
    strict_non_destructive: bool = True,
) -> Tuple[Optional[CompositionalSample], int, Optional[np.ndarray], Dict[str, Any]]:
    """Retrieve best D4-aligned match from ``bank_samples`` under Phase 2/3 rules.

    When ``strict_non_destructive=True``, rotated exemplar bounds must fit inside
    ``(target_spec.width, target_spec.height, target_spec.depth)`` without cropping.
    """
    best_tuple: Optional[Tuple[Tuple[float, ...], CompositionalSample, int]] = None

    for item in bank_samples:
        if exclude_sample_id is not None and item.sample_id == exclude_sample_id:
            continue
        if target_spec.profile != "unspecified" and item.spec.profile != target_spec.profile:
            continue

        sw, sh, sd = _trim_role_bbox(item.roles).shape
        for rot_k in range(4):
            rw, rd = (sw, sd) if (rot_k % 2 == 0) else (sd, sw)
            if strict_non_destructive and (
                rw > target_spec.width or sh > target_spec.height or rd > target_spec.depth
            ):
                continue

            rot_roof = _rotate_roof_for_k(item.spec.roof_style, rot_k)
            fp_match = 1.0 if item.spec.footprint_type == target_spec.footprint_type else 0.0
            roof_match = 1.0 if rot_roof == target_spec.roof_style else 0.0
            floor_diff = abs(item.spec.floors - target_spec.floors)
            att_match = 1.0 if item.spec.attachment == target_spec.attachment else 0.0
            dim_err = (
                abs(rw - target_spec.width) + abs(sh - target_spec.height) + abs(rd - target_spec.depth)
            )
            fill_bonus = (rw * sh * rd) / max(1, target_spec.width * target_spec.height * target_spec.depth)

            score = (
                4.0 * fp_match
                + 3.0 * roof_match
                - 1.5 * floor_diff
                + 0.5 * att_match
                - 0.12 * dim_err
                + 0.4 * min(1.5, fill_bonus)
            )
            key = (score, fp_match, roof_match, -dim_err)
            if best_tuple is None or key > best_tuple[0]:
                best_tuple = (key, item, rot_k)

    if best_tuple is None:
        return None, 0, None, {"matched": False}

    _, chosen, best_rot = best_tuple
    draft_grid = _place_rotated_draft(chosen.roles, best_rot, target_spec.grid_size)
    return chosen, best_rot, draft_grid, {
        "matched": True,
        "source_id": chosen.sample_id,
        "rot_k": best_rot,
        "score": round(best_tuple[0][0], 4),
    }


def evaluate_synthetic_retrieval_baseline(
    eval_samples: Sequence[CompositionalSample],
    train_bank: Sequence[CompositionalSample],
    *,
    strict_non_destructive: bool = True,
) -> Dict[str, Any]:
    """Evaluate retrieval over the exact same synthetic training bank used by ML models."""
    t0 = time.perf_counter()
    matched_pairs: List[Tuple[CompositionalSpec, np.ndarray]] = []
    matched_gts: List[np.ndarray] = []
    all_pairs_with_empty_miss: List[Tuple[CompositionalSpec, np.ndarray]] = []
    all_gts: List[np.ndarray] = []
    hits = 0

    for smp in eval_samples:
        chosen, _, grid, _ = retrieve_from_synthetic_bank(
            smp.spec,
            train_bank,
            strict_non_destructive=strict_non_destructive,
        )
        all_gts.append(smp.roles)
        if grid is not None:
            hits += 1
            matched_pairs.append((smp.spec, grid))
            matched_gts.append(smp.roles)
            all_pairs_with_empty_miss.append((smp.spec, grid))
        else:
            empty = np.zeros_like(smp.roles)
            all_pairs_with_empty_miss.append((smp.spec, empty))

    train_roles = [s.roles for s in train_bank]
    matched_report = (
        evaluate_ml_blueprints(matched_pairs, train_roles, ground_truth_roles=matched_gts)
        if matched_pairs
        else {"count": 0}
    )
    overall_report = evaluate_ml_blueprints(
        all_pairs_with_empty_miss, train_roles, ground_truth_roles=all_gts
    )
    elapsed_s = round(time.perf_counter() - t0, 3)

    return {
        "mode": "synthetic_retrieval_baseline",
        "strict_non_destructive": strict_non_destructive,
        "bank_size": len(train_bank),
        "eval_count": len(eval_samples),
        "coverage_count": hits,
        "coverage_rate": round(hits / max(1, len(eval_samples)), 4),
        "eval_seconds": elapsed_s,
        "matched_only_metrics": {
            "semantic_metrics": matched_report.get("semantic_metrics", {}),
            "conditioning_accuracy": matched_report.get("conditioning_accuracy", {}),
            "opening_metrics": matched_report.get("opening_metrics", {}),
            "raw_metrics": matched_report.get("raw_metrics", {}),
            "raw_counts": matched_report.get("raw_counts", {}),
            "nn_d4_role_iou": matched_report.get("generalization_diagnostics", {}).get("mean_nn_d4_role_iou", 0.0),
        },
        "overall_including_misses": {
            "semantic_metrics": overall_report.get("semantic_metrics", {}),
            "conditioning_accuracy": overall_report.get("conditioning_accuracy", {}),
            "conditioning_counts": overall_report.get("conditioning_counts", {}),
            "opening_metrics": overall_report.get("opening_metrics", {}),
            "raw_metrics": overall_report.get("raw_metrics", {}),
            "raw_counts": overall_report.get("raw_counts", {}),
            "post_repair_metrics": overall_report.get("post_repair_metrics", {}),
            "post_repair_counts": overall_report.get("post_repair_counts", {}),
            "per_combo": overall_report.get("per_combo", {}),
            "nn_d4_role_iou": overall_report.get("generalization_diagnostics", {}).get("mean_nn_d4_role_iou", 0.0),
            "memorization_copy_rate": overall_report.get("generalization_diagnostics", {}).get("memorization_copy_rate", 0.0),
        },
    }


def _pack_samples(
    samples: Sequence[CompositionalSample],
    *,
    use_spatial_priors: bool = False,
    prior_mode: str = "v1",
    include_variation: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    conds = torch.from_numpy(
        np.stack([encode_compositional_spec(s.spec, include_variation=include_variation) for s in samples], axis=0)
    )
    bounds = torch.tensor([[s.spec.width, s.spec.height, s.spec.depth] for s in samples], dtype=torch.float32)
    targets = torch.from_numpy(np.stack([s.roles for s in samples], axis=0)).long()
    priors = (
        torch.from_numpy(np.stack([make_spec_spatial_priors(s.spec, prior_mode=prior_mode) for s in samples], axis=0))
        if use_spatial_priors
        else None
    )
    return conds, bounds, targets, priors


def _grounded_bfs_trajectory(roles: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Build deterministic bottom-up 6-connected trajectory where every step is frontier-legal."""
    occ = roles != int(SemanticRole.AIR)
    w, h, d = occ.shape
    visited = np.zeros_like(occ)
    order: List[Tuple[int, int, int, int]] = []
    q: deque[Tuple[int, int, int]] = deque()

    # Seed with all y == 0 occupied voxels in row-major order
    for x in range(w):
        for z in range(d):
            if occ[x, 0, z]:
                visited[x, 0, z] = True
                q.append((x, 0, z))

    while q:
        x, y, z = q.popleft()
        order.append((x, y, z, int(roles[x, y, z])))
        # Prioritize horizontal neighbors at same/lower y first, then +y so slabs grow naturally
        for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1), (0, 1, 0), (0, -1, 0)):
            nx, ny, nz = x + dx, y + dy, z + dz
            if 0 <= nx < w and 0 <= ny < h and 0 <= nz < d and occ[nx, ny, nz] and not visited[nx, ny, nz]:
                visited[nx, ny, nz] = True
                q.append((nx, ny, nz))

    # Append any unvisited remnants (rare/none on clean data) cleanly
    if len(order) < int(np.sum(occ)):
        rem = np.argwhere(occ & (~visited))
        for rx, ry, rz in rem:
            order.append((int(rx), int(ry), int(rz), int(roles[rx, ry, rz])))
    return order


def _infer_model_input_modes(model: torch.nn.Module) -> Tuple[bool, str, bool]:
    sp_ch = int(getattr(model, "spatial_prior_channels", 0))
    use_priors = sp_ch > 0
    prior_mode = "arch_v2" if sp_ch >= 4 else "v1"
    include_variation = int(getattr(model, "cond_dim", SPEC_COND_DIM)) >= SPEC_COND_VAR_DIM
    return use_priors, prior_mode, include_variation


@torch.no_grad()
def predict_unet_batch(model: BlueprintUNet3D, samples: Sequence[CompositionalSample]) -> List[np.ndarray]:
    model.eval()
    dev = next(model.parameters()).device
    use_priors, prior_mode, include_variation = _infer_model_input_modes(model)
    conds, bounds, _, priors = _pack_samples(
        samples, use_spatial_priors=use_priors, prior_mode=prior_mode, include_variation=include_variation
    )
    g = samples[0].spec.grid_size
    out: List[np.ndarray] = []
    for i0 in range(0, len(samples), 8):
        p_slice = priors[i0 : i0 + 8].to(dev) if priors is not None else None
        logits = model(
            conds[i0 : i0 + 8].to(dev),
            bounds[i0 : i0 + 8].to(dev),
            grid_size=g,
            spatial_priors=p_slice,
        )
        preds = logits.argmax(dim=1).cpu().numpy().astype(np.uint8)
        out.extend([preds[k] for k in range(preds.shape[0])])
    return out


@torch.no_grad()
def predict_refiner_batch(
    model: RetrievalResidualRefiner,
    samples: Sequence[CompositionalSample],
    train_bank: Sequence[CompositionalSample],
    *,
    exclude_self: bool = False,
) -> List[np.ndarray]:
    model.eval()
    dev = next(model.parameters()).device
    use_priors, prior_mode, include_variation = _infer_model_input_modes(model)
    conds, bounds, _, priors = _pack_samples(
        samples, use_spatial_priors=use_priors, prior_mode=prior_mode, include_variation=include_variation
    )
    drafts: List[np.ndarray] = []
    for smp in samples:
        _, _, draft, _ = retrieve_from_synthetic_bank(
            smp.spec,
            train_bank,
            exclude_sample_id=smp.sample_id if exclude_self else None,
            strict_non_destructive=False,
        )
        drafts.append(draft if draft is not None else np.zeros_like(smp.roles))
    draft_tensor = torch.from_numpy(np.stack(drafts, axis=0)).long()

    out: List[np.ndarray] = []
    for i0 in range(0, len(samples), 8):
        p_slice = priors[i0 : i0 + 8].to(dev) if priors is not None else None
        logits = model(
            draft_tensor[i0 : i0 + 8].to(dev),
            conds[i0 : i0 + 8].to(dev),
            bounds[i0 : i0 + 8].to(dev),
            spatial_priors=p_slice,
        )
        preds = logits.argmax(dim=1).cpu().numpy().astype(np.uint8)
        out.extend([preds[k] for k in range(preds.shape[0])])
    return out


@torch.no_grad()
def rollout_frontier_policy(
    model: FrontierSpatialPolicy,
    samples: Sequence[CompositionalSample],
    *,
    max_steps: int = 750,
    stop_threshold: float = 0.55,
    min_steps: int = 12,
    batch_size: int = 8,
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    """Run TRUE autonomous sequential rollouts from empty grids using only FrontierSpatialPolicy."""
    model.eval()
    t0 = time.perf_counter()
    preds_all: List[np.ndarray] = []
    stop_reasons: List[str] = []
    steps_taken: List[int] = []

    for i0 in range(0, len(samples), batch_size):
        chunk = samples[i0 : i0 + batch_size]
        b = len(chunk)
        g = chunk[0].spec.grid_size
        conds, bounds, _, _ = _pack_samples(chunk)
        state = torch.zeros((b, g, g, g), dtype=torch.long)
        active = torch.ones(b, dtype=torch.bool)
        chunk_steps = [0] * b
        chunk_reasons = ["max_steps"] * b

        for step in range(max_steps):
            if not active.any():
                break
            frontier = compute_frontier_mask(state, bounds)
            out = model(state, conds, bounds, frontier_mask=frontier)
            stop_probs = torch.sigmoid(out["stop_logit"]).squeeze(-1)
            flat_place = out["place_logits"].view(b, -1)
            has_frontier = frontier.view(b, -1).any(dim=1)

            for bi in range(b):
                if not active[bi]:
                    continue
                if not has_frontier[bi]:
                    active[bi] = False
                    chunk_reasons[bi] = "frontier_exhausted"
                    continue
                if step >= min_steps and float(stop_probs[bi].item()) >= stop_threshold:
                    active[bi] = False
                    chunk_reasons[bi] = "natural_stop"
                    continue

                pos_idx = int(flat_place[bi].argmax().item())
                x = pos_idx // (g * g)
                y = (pos_idx // g) % g
                z = pos_idx % g
                # Never allow predicting AIR onto frontier slot (argmax over non-air roles 1..num_roles-1)
                role_id = int(out["role_logits"][bi, 1:, x, y, z].argmax().item()) + 1
                state[bi, x, y, z] = role_id
                chunk_steps[bi] += 1

        arr = state.cpu().numpy().astype(np.uint8)
        preds_all.extend([arr[bi] for bi in range(b)])
        steps_taken.extend(chunk_steps)
        stop_reasons.extend(chunk_reasons)

    elapsed = round(time.perf_counter() - t0, 3)
    return preds_all, {
        "eval_count": len(samples),
        "rollout_seconds": elapsed,
        "mean_steps": round(sum(steps_taken) / max(1, len(steps_taken)), 1),
        "natural_stop_rate": round(
            sum(1 for r in stop_reasons if r in ("natural_stop", "frontier_exhausted")) / max(1, len(stop_reasons)),
            4,
        ),
        "stop_reasons": stop_reasons,
    }


def _evaluate_candidate_on_splits(
    model_name: str,
    predict_fn: Callable[[Sequence[CompositionalSample]], List[np.ndarray]],
    train_samples: Sequence[CompositionalSample],
    val_id_samples: Sequence[CompositionalSample],
    val_ood_samples: Sequence[CompositionalSample],
) -> Dict[str, Any]:
    train_roles = [s.roles for s in train_samples]

    t_id0 = time.perf_counter()
    preds_id = predict_fn(val_id_samples)
    id_sec = round(time.perf_counter() - t_id0, 3)
    rep_id = evaluate_ml_blueprints(
        [(s.spec, p) for s, p in zip(val_id_samples, preds_id)],
        train_roles,
        ground_truth_roles=[s.roles for s in val_id_samples],
    )

    t_ood0 = time.perf_counter()
    preds_ood = predict_fn(val_ood_samples)
    ood_sec = round(time.perf_counter() - t_ood0, 3)
    rep_ood = evaluate_ml_blueprints(
        [(s.spec, p) for s, p in zip(val_ood_samples, preds_ood)],
        train_roles,
        ground_truth_roles=[s.roles for s in val_ood_samples],
    )

    return {
        "model": model_name,
        "val_id": {
            "inference_seconds": id_sec,
            "semantic_metrics": rep_id["semantic_metrics"],
            "opening_metrics": rep_id["opening_metrics"],
            "conditioning_accuracy": rep_id["conditioning_accuracy"],
            "conditioning_counts": rep_id["conditioning_counts"],
            "raw_metrics": rep_id["raw_metrics"],
            "raw_counts": rep_id["raw_counts"],
            "post_repair_metrics": rep_id["post_repair_metrics"],
            "post_repair_counts": rep_id["post_repair_counts"],
            "per_combo": rep_id["per_combo"],
        },
        "val_comp_ood": {
            "inference_seconds": ood_sec,
            "semantic_metrics": rep_ood["semantic_metrics"],
            "opening_metrics": rep_ood["opening_metrics"],
            "conditioning_accuracy": rep_ood["conditioning_accuracy"],
            "conditioning_counts": rep_ood["conditioning_counts"],
            "raw_metrics": rep_ood["raw_metrics"],
            "raw_counts": rep_ood["raw_counts"],
            "post_repair_metrics": rep_ood["post_repair_metrics"],
            "post_repair_counts": rep_ood["post_repair_counts"],
            "per_combo": rep_ood["per_combo"],
            "nn_d4_role_iou": rep_ood["generalization_diagnostics"]["mean_nn_d4_role_iou"],
            "memorization_copy_rate": rep_ood["generalization_diagnostics"]["memorization_copy_rate"],
            "inter_sample_diversity": rep_ood["generalization_diagnostics"]["inter_sample_diversity"],
        },
        "preds_ood": preds_ood,
    }


def _active_device(device: Optional[str] = None, *, require_gpu: bool = False) -> torch.device:
    if require_gpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required (require_gpu=True), but torch.cuda.is_available() is False.")
    if device is not None:
        dev = torch.device(device)
        if require_gpu and dev.type != "cuda":
            raise RuntimeError(f"CUDA GPU required, got explicit device={device!r}.")
        return dev
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _cuda_peak_vram_mb(dev: torch.device) -> float:
    if dev.type != "cuda" or not torch.cuda.is_available():
        return 0.0
    try:
        return round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0), 2)
    except Exception:
        return 0.0


def _autocast_ctx(dev: torch.device, amp_enabled: bool) -> Any:
    if amp_enabled and dev.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def _make_grad_scaler(dev: torch.device, amp_enabled: bool) -> Any:
    use_scaler = bool(amp_enabled and dev.type == "cuda")
    try:
        return torch.amp.GradScaler("cuda", enabled=use_scaler)
    except (TypeError, AttributeError):
        return torch.cuda.amp.GradScaler(enabled=use_scaler)


def _evaluate_val_checkpoint_metrics(
    val_samples: Sequence[CompositionalSample],
    val_logits: torch.Tensor,
    val_targets: torch.Tensor,
    loss_mode: str,
    *,
    anti_ribbon_weight: float = 2.5,
) -> Dict[str, float]:
    """Compute validation metrics prioritizing conditioned structural validity & spec adherence."""
    v_res = _loss_dispatch(val_logits, val_targets, loss_mode, anti_ribbon_weight=anti_ribbon_weight)
    preds = val_logits.argmax(dim=1).cpu().numpy().astype(np.uint8)
    n_val = max(1, len(val_samples))

    t1_hits = 0
    t2_hits = 0
    cond_t2_hits = 0
    all_core_hits = 0
    fp_hits = 0
    roof_hits = 0
    floors_hits = 0
    att_hits = 0

    for i, smp in enumerate(val_samples):
        pred_grid = preds[i]
        st = realize_semantic_blueprint(
            pred_grid,
            theme_name="oak_cobble",
            archetype=smp.spec.footprint_type,
            profile=smp.spec.profile,
        )
        rep = validate_structure(st, profile=smp.spec.profile, strict_modern_export=True)
        cond = check_conditioning_adherence(pred_grid, smp.spec)
        t1_hits += int(rep.tier1_passed)
        t2_hits += int(rep.tier2_passed)
        all_core_hits += int(cond["all_core_factors_match"])
        fp_hits += int(cond["footprint_match"])
        roof_hits += int(cond["roof_match"])
        floors_hits += int(cond["floors_match"])
        att_hits += int(cond["attachment_match"])
        cond_t2_hits += int(rep.tier2_passed and cond["all_core_factors_match"])

    pred_list = [preds[i] for i in range(len(val_samples))]
    gt_list = [s.roles for s in val_samples]
    per_role = compute_per_role_metrics(pred_list, gt_list)
    opening_m = compute_opening_component_metrics(pred_list, [s.spec for s in val_samples], targets=gt_list)

    cur_viou = float(v_res["fg_occ_iou"].item())
    t1_rate = t1_hits / n_val
    t2_rate = t2_hits / n_val
    cond_t2_rate = cond_t2_hits / n_val
    all_core_rate = all_core_hits / n_val
    fp_rate = fp_hits / n_val
    roof_rate = roof_hits / n_val
    floors_rate = floors_hits / n_val
    att_rate = att_hits / n_val

    # Prioritizes conditioned Tier-2 validity and spec adherence over raw occupancy IoU alone.
    selection_score = 0.50 * cond_t2_rate + 0.25 * all_core_rate + 0.15 * t2_rate + 0.10 * cur_viou

    return {
        "val_loss": round(float(v_res["total"].item()), 4),
        "val_fg_occ_iou": round(cur_viou, 4),
        "val_fg_role_acc": round(float(v_res["fg_role_acc"].item()), 4),
        "val_tier1": round(t1_rate, 4),
        "val_tier2": round(t2_rate, 4),
        "val_conditioned_tier2": round(cond_t2_rate, 4),
        "val_all_core_factors_acc": round(all_core_rate, 4),
        "val_footprint_acc": round(fp_rate, 4),
        "val_roof_acc": round(roof_rate, 4),
        "val_floors_acc": round(floors_rate, 4),
        "val_attachment_acc": round(att_rate, 4),
        "val_door_iou": round(float(per_role.get("DOOR", {}).get("iou", 0.0)), 4),
        "val_roof_iou": round(float(per_role.get("ROOF", {}).get("iou", 0.0)), 4),
        "val_window_iou": round(float(per_role.get("WINDOW", {}).get("iou", 0.0)), 4),
        "val_door_exact_rate": float(opening_m["door"]["exact_1x2x1_door_building_rate"]),
        "val_door_accessible_rate": float(opening_m["door"]["accessible_door_building_rate"]),
        "val_win_ribbon_rate": float(opening_m["window"]["window_ribbon_voxel_rate"]),
        "val_win_legit_rate": float(opening_m["window"]["window_legitimate_arrangement_rate"]),
        "selection_score": round(selection_score, 4),
    }


def _resume_bundle_path(checkpoint_path: Path) -> Path:
    return checkpoint_path.with_suffix(".resume.pt")


def _save_resume_bundle(
    resume_path: Path,
    *,
    step: int,
    elapsed_seconds: float,
    total_examples: int,
    best_score: float,
    best_val_iou: float,
    best_step: int,
    best_metrics: Optional[Dict[str, float]],
    best_state: Optional[Dict[str, torch.Tensor]],
    no_improve_evals: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    history: List[Dict[str, float]],
    val_history: List[Dict[str, float]],
    rng: random.Random,
) -> Path:
    resume_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "amb_ml_resume_v1",
        "step": int(step),
        "elapsed_seconds": float(elapsed_seconds),
        "total_examples": int(total_examples),
        "best_score": float(best_score),
        "best_val_iou": float(best_val_iou),
        "best_step": int(best_step),
        "best_metrics": dict(best_metrics or {}),
        "best_state": best_state,
        "no_improve_evals": int(no_improve_evals),
        "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "scaler_state": scaler.state_dict() if scaler is not None else {},
        "history": list(history),
        "val_history": list(val_history),
        "py_rng_state": rng.getstate(),
        "torch_rng_state": torch.get_rng_state(),
    }
    tmp_path = resume_path.with_suffix(".resume.pt.tmp")
    torch.save(payload, str(tmp_path))
    tmp_path.replace(resume_path)
    return resume_path


def _run_blueprint_training_loop(
    *,
    model: torch.nn.Module,
    model_label: str,
    forward_batch_fn: Callable[[torch.Tensor, torch.device], Any],
    forward_val_fn: Optional[Callable[[int, int, torch.device], Any]],
    train_samples: Sequence[CompositionalSample],
    targets: torch.Tensor,
    val_samples: Optional[Sequence[CompositionalSample]],
    val_targets: Optional[torch.Tensor],
    max_steps: int,
    max_seconds: float,
    batch_size: int,
    grad_accum_steps: int,
    lr: float,
    seed: int,
    use_spatial_priors: bool,
    loss_mode: str,
    val_eval_every: int,
    patience_evals: int,
    early_stop_fg_iou: Optional[float],
    checkpoint_path: Optional[Path],
    checkpoint_every: int,
    resume_from: Optional[Path | str],
    device: Optional[str],
    require_gpu: bool,
    use_amp: bool,
    weight_decay: float = 1e-4,
    anti_ribbon_weight: float = 2.5,
    extra_telemetry: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Shared AMP/grad-accum/resumable training loop for UNet and Refiner candidates."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    dev = _active_device(device, require_gpu=require_gpu)
    amp_enabled = bool(use_amp and dev.type == "cuda")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, max_steps))
    scaler = _make_grad_scaler(dev, amp_enabled)

    n = len(train_samples)
    bs = min(batch_size, n)
    accum = max(1, int(grad_accum_steps))

    history: List[Dict[str, float]] = []
    val_history: List[Dict[str, float]] = []
    best_score = -1.0
    best_val_iou = -1.0
    best_step = 0
    best_metrics: Optional[Dict[str, float]] = None
    best_state: Optional[Dict[str, torch.Tensor]] = None
    no_improve_evals = 0
    early_stopped_unproductive = False

    start_step = 1
    resumed_from_step = 0
    elapsed_offset = 0.0
    steps_done = 0
    total_examples = 0

    if resume_from is not None:
        r_path = Path(resume_from)
        if r_path.exists():
            ckpt = torch.load(str(r_path), map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model_state"])
            opt.load_state_dict(ckpt["optimizer_state"])
            sched.load_state_dict(ckpt["scheduler_state"])
            if ckpt.get("scaler_state"):
                scaler.load_state_dict(ckpt["scaler_state"])
            resumed_from_step = int(ckpt.get("step", 0))
            steps_done = resumed_from_step
            start_step = resumed_from_step + 1
            elapsed_offset = float(ckpt.get("elapsed_seconds", 0.0))
            total_examples = int(ckpt.get("total_examples", 0))
            best_score = float(ckpt.get("best_score", -1.0))
            best_val_iou = float(ckpt.get("best_val_iou", -1.0))
            best_step = int(ckpt.get("best_step", 0))
            best_metrics = ckpt.get("best_metrics") or None
            best_state = ckpt.get("best_state")
            no_improve_evals = int(ckpt.get("no_improve_evals", 0))
            history = list(ckpt.get("history", []))
            val_history = list(ckpt.get("val_history", []))
            if "py_rng_state" in ckpt:
                rng.setstate(ckpt["py_rng_state"])
            if "torch_rng_state" in ckpt:
                torch.set_rng_state(ckpt["torch_rng_state"])

    t0 = time.perf_counter()

    for step in range(start_step, max_steps + 1):
        if step > start_step and (time.perf_counter() - t0 + elapsed_offset) >= max_seconds:
            break

        model.train()
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        iou_acc = 0.0
        role_acc = 0.0

        for _ in range(accum):
            idx = [rng.randrange(n) for _ in range(bs)] if n > bs else list(range(n))
            idx_t = torch.tensor(idx, dtype=torch.long)
            with _autocast_ctx(dev, amp_enabled):
                pred_out = forward_batch_fn(idx_t, dev)
                losses = _loss_dispatch(
                    pred_out,
                    targets[idx_t].to(dev),
                    loss_mode,
                    anti_ribbon_weight=anti_ribbon_weight,
                )
                scaled_loss = losses["total"] / float(accum)
            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            loss_acc += float(losses["total"].item()) / float(accum)
            iou_acc += float(losses["fg_occ_iou"].item()) / float(accum)
            role_acc += float(losses["fg_role_acc"].item()) / float(accum)
            total_examples += bs

        if scaler.is_enabled():
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        steps_done = step

        log_every = max(1, min(100, max_steps // 10))
        if step == 1 or step % log_every == 0 or step == max_steps:
            history.append(
                {
                    "step": float(step),
                    "loss": round(loss_acc, 4),
                    "fg_occ_iou": round(iou_acc, 4),
                    "fg_role_acc": round(role_acc, 4),
                }
            )

        if (
            val_samples is not None
            and val_targets is not None
            and forward_val_fn is not None
            and (step % max(1, val_eval_every) == 0 or step == max_steps)
        ):
            with torch.no_grad():
                model.eval()
                vl_list = []
                for vi in range(0, len(val_samples), 8):
                    with _autocast_ctx(dev, amp_enabled):
                        vl_raw = forward_val_fn(vi, min(vi + 8, len(val_samples)), dev)
                        vl_logits = vl_raw["logits"] if isinstance(vl_raw, dict) else vl_raw
                        vl_list.append(vl_logits.float())
                v_logits = torch.cat(vl_list, dim=0)
                v_row = _evaluate_val_checkpoint_metrics(
                    val_samples,
                    v_logits,
                    val_targets.to(dev),
                    loss_mode,
                    anti_ribbon_weight=anti_ribbon_weight,
                )
                v_row["step"] = float(step)
                val_history.append(v_row)

                cur_score = float(v_row["selection_score"])
                if cur_score > best_score + 0.002:
                    best_score = cur_score
                    best_val_iou = float(v_row["val_fg_occ_iou"])
                    best_step = step
                    best_metrics = dict(v_row)
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    no_improve_evals = 0
                    if checkpoint_path is not None:
                        save_safe_checkpoint(
                            model,
                            checkpoint_path,
                            metadata={"step": step, "selection": best_metrics, "best": True},
                        )
                else:
                    no_improve_evals += 1
                    if patience_evals > 0 and no_improve_evals >= patience_evals and step >= val_eval_every * 3:
                        early_stopped_unproductive = True
                        break

        if checkpoint_path is not None and checkpoint_every > 0 and (step % checkpoint_every == 0):
            cur_elapsed = time.perf_counter() - t0 + elapsed_offset
            _save_resume_bundle(
                _resume_bundle_path(checkpoint_path),
                step=step,
                elapsed_seconds=cur_elapsed,
                total_examples=total_examples,
                best_score=best_score,
                best_val_iou=best_val_iou,
                best_step=best_step,
                best_metrics=best_metrics,
                best_state=best_state,
                no_improve_evals=no_improve_evals,
                model=model,
                optimizer=opt,
                scheduler=sched,
                scaler=scaler,
                history=history,
                val_history=val_history,
                rng=rng,
            )

        if early_stop_fg_iou is not None and iou_acc >= early_stop_fg_iou and step >= 20:
            with torch.no_grad():
                model.eval()
                full_chunks = []
                for ti in range(0, n, 16):
                    t_idx = torch.arange(ti, min(ti + 16, n), dtype=torch.long)
                    with _autocast_ctx(dev, amp_enabled):
                        f_raw = forward_batch_fn(t_idx, dev)
                        f_log = f_raw["logits"] if isinstance(f_raw, dict) else f_raw
                        full_chunks.append(f_log.float())
                full_logits = torch.cat(full_chunks, dim=0)
                full_l = _loss_dispatch(full_logits, targets.to(dev), loss_mode, anti_ribbon_weight=anti_ribbon_weight)
                if float(full_l["fg_occ_iou"].item()) >= early_stop_fg_iou:
                    history.append(
                        {
                            "step": float(step),
                            "loss": round(float(full_l["total"].item()), 4),
                            "fg_occ_iou": round(float(full_l["fg_occ_iou"].item()), 4),
                            "fg_role_acc": round(float(full_l["fg_role_acc"].item()), 4),
                        }
                    )
                    break

    total_elapsed = max(1e-4, time.perf_counter() - t0 + elapsed_offset)
    peak_vram_mb = _cuda_peak_vram_mb(dev)
    gpu_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else None

    if checkpoint_path is not None:
        # Always persist resumable final state + last SafeTensors snapshot before restoring best weights
        _save_resume_bundle(
            _resume_bundle_path(checkpoint_path),
            step=steps_done,
            elapsed_seconds=total_elapsed,
            total_examples=total_examples,
            best_score=best_score,
            best_val_iou=best_val_iou,
            best_step=best_step,
            best_metrics=best_metrics,
            best_state=best_state,
            no_improve_evals=no_improve_evals,
            model=model,
            optimizer=opt,
            scheduler=sched,
            scaler=scaler,
            history=history,
            val_history=val_history,
            rng=rng,
        )
        save_safe_checkpoint(
            model,
            checkpoint_path.with_name(f"{checkpoint_path.stem}.last.safetensors"),
            metadata={"step": steps_done, "final_last_weights": True},
        )

    model.cpu()
    if best_state is not None:
        model.load_state_dict(best_state)

    with torch.no_grad():
        model.eval()
        t_slice = torch.arange(min(32, n), dtype=torch.long)
        tr_out = forward_batch_fn(t_slice, torch.device("cpu"))
        train_eval = _loss_dispatch(tr_out, targets[: min(32, n)], loss_mode, anti_ribbon_weight=anti_ribbon_weight)

    telemetry = {
        "model": model_label,
        "device": str(dev),
        "gpu_name": gpu_name,
        "amp_enabled": amp_enabled,
        "seed": seed,
        "parameters": count_parameters(model),
        "use_spatial_priors": use_spatial_priors,
        "loss_mode": loss_mode,
        "weight_decay": float(weight_decay),
        "anti_ribbon_weight": float(anti_ribbon_weight),
        "train_samples": n,
        "batch_size": bs,
        "grad_accum_steps": accum,
        "effective_batch_size": bs * accum,
        "max_steps": max_steps,
        "steps_done": steps_done,
        "resumed_from_step": resumed_from_step,
        "checkpoint_selection_criterion": "conditioned_tier2_plus_spec_adherence",
        "best_val_step": best_step,
        "best_val_selection_score": round(best_score, 4) if best_state is not None else None,
        "best_val_fg_occ_iou": round(best_val_iou, 4) if best_state is not None else None,
        "best_val_conditioned_tier2": best_metrics.get("val_conditioned_tier2") if best_metrics else None,
        "best_val_all_core_factors_acc": best_metrics.get("val_all_core_factors_acc") if best_metrics else None,
        "early_stopped_unproductive": early_stopped_unproductive,
        "wall_seconds": round(total_elapsed, 2),
        "steps_per_sec": round(steps_done / total_elapsed, 2),
        "samples_per_sec": round(total_examples / total_elapsed, 2),
        "peak_rss_mb": _peak_rss_mb(),
        "peak_vram_mb": peak_vram_mb,
        "final_train_loss": round(float(train_eval["total"].item()), 4),
        "final_train_fg_occ_iou": round(float(train_eval["fg_occ_iou"].item()), 4),
        "final_train_fg_role_acc": round(float(train_eval["fg_role_acc"].item()), 4),
        "history": history,
        "val_history": val_history,
    }
    if extra_telemetry:
        telemetry.update(extra_telemetry)
    if checkpoint_path is not None:
        save_safe_checkpoint(model, checkpoint_path, metadata=telemetry)
    return model, telemetry


def _loss_dispatch(
    pred_out: Any,
    targets: torch.Tensor,
    loss_mode: str,
    *,
    anti_ribbon_weight: float = 2.5,
) -> Dict[str, torch.Tensor]:
    if isinstance(pred_out, dict):
        logits = pred_out["logits"]
        decomp = pred_out
    else:
        logits = pred_out
        decomp = None
    if loss_mode == "v3":
        return compute_blueprint_loss_v3(
            logits,
            targets,
            decomp_outputs=decomp,
            anti_ribbon_weight=anti_ribbon_weight,
        )
    if loss_mode == "v2":
        return compute_blueprint_loss_v2(logits, targets, use_balanced_dice=True, use_door_pair_loss=True)
    if loss_mode == "v2_no_door":
        return compute_blueprint_loss_v2(logits, targets, use_balanced_dice=True, use_door_pair_loss=False)
    return compute_blueprint_loss(logits, targets)


def run_unet_experiment(
    train_samples: Sequence[CompositionalSample],
    *,
    max_steps: int = 200,
    max_seconds: float = 120.0,
    batch_size: int = 4,
    grad_accum_steps: int = 1,
    lr: float = 2e-3,
    seed: int = 42,
    use_spatial_priors: bool = False,
    prior_mode: str = "v1",
    include_variation: bool = False,
    decomposed: bool = False,
    dropout: float = 0.0,
    weight_decay: float = 1e-4,
    anti_ribbon_weight: float = 2.5,
    loss_mode: str = "v1",
    val_samples: Optional[Sequence[CompositionalSample]] = None,
    val_eval_every: int = 80,
    patience_evals: int = 4,
    early_stop_fg_iou: Optional[float] = None,
    checkpoint_path: Optional[Path] = None,
    checkpoint_every: int = 0,
    resume_from: Optional[Path | str] = None,
    device: Optional[str] = None,
    require_gpu: bool = False,
    use_amp: bool = True,
) -> Tuple[BlueprintUNet3D, Dict[str, Any]]:
    """Train BlueprintUNet3D under bounded compute budget with optional val checkpointing & resume."""
    sp_ch = PRIOR_CHANNELS_BY_MODE[prior_mode] if use_spatial_priors else 0
    cond_dim = SPEC_COND_VAR_DIM if include_variation else SPEC_COND_DIM
    model = BlueprintUNet3D(
        cond_dim=cond_dim,
        spatial_prior_channels=sp_ch,
        dropout=dropout,
        decomposed=decomposed,
    )
    conds, bounds, targets, priors = _pack_samples(
        train_samples,
        use_spatial_priors=use_spatial_priors,
        prior_mode=prior_mode,
        include_variation=include_variation,
    )
    g = train_samples[0].spec.grid_size

    v_slice = list(val_samples) if val_samples else None
    v_cond = v_bounds = v_targets = v_priors = None
    if v_slice:
        v_cond, v_bounds, v_targets, v_priors = _pack_samples(
            v_slice,
            use_spatial_priors=use_spatial_priors,
            prior_mode=prior_mode,
            include_variation=include_variation,
        )

    use_decomp_fwd = bool(decomposed and loss_mode == "v3")

    def _fwd_train(idx_t: torch.Tensor, dev: torch.device) -> Any:
        p_in = priors[idx_t].to(dev) if priors is not None else None
        if use_decomp_fwd:
            return model.forward_decomposed(
                conds[idx_t].to(dev), bounds[idx_t].to(dev), grid_size=g, spatial_priors=p_in
            )
        return model(conds[idx_t].to(dev), bounds[idx_t].to(dev), grid_size=g, spatial_priors=p_in)

    def _fwd_val(i0: int, i1: int, dev: torch.device) -> torch.Tensor:
        assert v_cond is not None and v_bounds is not None
        vp = v_priors[i0:i1].to(dev) if v_priors is not None else None
        return model(v_cond[i0:i1].to(dev), v_bounds[i0:i1].to(dev), grid_size=g, spatial_priors=vp)

    return _run_blueprint_training_loop(
        model=model,
        model_label="BlueprintUNet3D",
        forward_batch_fn=_fwd_train,
        forward_val_fn=_fwd_val if v_slice else None,
        train_samples=train_samples,
        targets=targets,
        val_samples=v_slice,
        val_targets=v_targets,
        max_steps=max_steps,
        max_seconds=max_seconds,
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        lr=lr,
        seed=seed,
        use_spatial_priors=use_spatial_priors,
        loss_mode=loss_mode,
        val_eval_every=val_eval_every,
        patience_evals=patience_evals,
        early_stop_fg_iou=early_stop_fg_iou,
        checkpoint_path=Path(checkpoint_path) if checkpoint_path is not None else None,
        checkpoint_every=checkpoint_every,
        resume_from=resume_from,
        device=device,
        require_gpu=require_gpu,
        use_amp=use_amp,
        weight_decay=weight_decay,
        anti_ribbon_weight=anti_ribbon_weight,
        extra_telemetry={
            "prior_mode": prior_mode if use_spatial_priors else "none",
            "include_variation": include_variation,
            "decomposed": decomposed,
            "dropout": float(dropout),
            "val_samples_count": len(v_slice) if v_slice else 0,
        },
    )


def run_refiner_experiment(
    train_samples: Sequence[CompositionalSample],
    train_bank: Sequence[CompositionalSample],
    *,
    max_steps: int = 200,
    max_seconds: float = 120.0,
    batch_size: int = 4,
    grad_accum_steps: int = 1,
    lr: float = 2e-3,
    seed: int = 42,
    use_spatial_priors: bool = False,
    prior_mode: str = "v1",
    include_variation: bool = False,
    decomposed: bool = False,
    dropout: float = 0.0,
    weight_decay: float = 1e-4,
    anti_ribbon_weight: float = 2.5,
    loss_mode: str = "v1",
    val_samples: Optional[Sequence[CompositionalSample]] = None,
    val_eval_every: int = 80,
    patience_evals: int = 4,
    early_stop_fg_iou: Optional[float] = None,
    checkpoint_path: Optional[Path] = None,
    checkpoint_every: int = 0,
    resume_from: Optional[Path | str] = None,
    device: Optional[str] = None,
    require_gpu: bool = False,
    use_amp: bool = True,
) -> Tuple[RetrievalResidualRefiner, Dict[str, Any]]:
    """Train RetrievalResidualRefiner paired with non-self retrieval drafts & val checkpointing."""
    sp_ch = PRIOR_CHANNELS_BY_MODE[prior_mode] if use_spatial_priors else 0
    cond_dim = SPEC_COND_VAR_DIM if include_variation else SPEC_COND_DIM
    model = RetrievalResidualRefiner(
        cond_dim=cond_dim,
        spatial_prior_channels=sp_ch,
        dropout=dropout,
        decomposed=decomposed,
    )
    conds, bounds, targets, priors = _pack_samples(
        train_samples,
        use_spatial_priors=use_spatial_priors,
        prior_mode=prior_mode,
        include_variation=include_variation,
    )
    drafts: List[np.ndarray] = []
    for smp in train_samples:
        _, _, draft, _ = retrieve_from_synthetic_bank(
            smp.spec,
            train_bank,
            exclude_sample_id=smp.sample_id,
            strict_non_destructive=False,
        )
        drafts.append(draft if draft is not None else np.zeros_like(smp.roles))
    draft_t = torch.from_numpy(np.stack(drafts, axis=0)).long()

    v_slice = list(val_samples) if val_samples else None
    v_cond = v_bounds = v_targets = v_priors = v_draft = None
    if v_slice:
        v_cond, v_bounds, v_targets, v_priors = _pack_samples(
            v_slice,
            use_spatial_priors=use_spatial_priors,
            prior_mode=prior_mode,
            include_variation=include_variation,
        )
        vd_list: List[np.ndarray] = []
        for smp in v_slice:
            _, _, dr, _ = retrieve_from_synthetic_bank(smp.spec, train_bank, strict_non_destructive=False)
            vd_list.append(dr if dr is not None else np.zeros_like(smp.roles))
        v_draft = torch.from_numpy(np.stack(vd_list, axis=0)).long()

    use_decomp_fwd = bool(decomposed and loss_mode == "v3")

    def _fwd_train(idx_t: torch.Tensor, dev: torch.device) -> Any:
        p_in = priors[idx_t].to(dev) if priors is not None else None
        if use_decomp_fwd:
            return model.forward_decomposed(
                draft_t[idx_t].to(dev), conds[idx_t].to(dev), bounds[idx_t].to(dev), spatial_priors=p_in
            )
        return model(draft_t[idx_t].to(dev), conds[idx_t].to(dev), bounds[idx_t].to(dev), spatial_priors=p_in)

    def _fwd_val(i0: int, i1: int, dev: torch.device) -> torch.Tensor:
        assert v_draft is not None and v_cond is not None and v_bounds is not None
        vp = v_priors[i0:i1].to(dev) if v_priors is not None else None
        return model(
            v_draft[i0:i1].to(dev),
            v_cond[i0:i1].to(dev),
            v_bounds[i0:i1].to(dev),
            spatial_priors=vp,
        )

    return _run_blueprint_training_loop(
        model=model,
        model_label="RetrievalResidualRefiner",
        forward_batch_fn=_fwd_train,
        forward_val_fn=_fwd_val if v_slice else None,
        train_samples=train_samples,
        targets=targets,
        val_samples=v_slice,
        val_targets=v_targets,
        max_steps=max_steps,
        max_seconds=max_seconds,
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        lr=lr,
        seed=seed,
        use_spatial_priors=use_spatial_priors,
        loss_mode=loss_mode,
        val_eval_every=val_eval_every,
        patience_evals=patience_evals,
        early_stop_fg_iou=early_stop_fg_iou,
        checkpoint_path=Path(checkpoint_path) if checkpoint_path is not None else None,
        checkpoint_every=checkpoint_every,
        resume_from=resume_from,
        device=device,
        require_gpu=require_gpu,
        use_amp=use_amp,
        weight_decay=weight_decay,
        anti_ribbon_weight=anti_ribbon_weight,
        extra_telemetry={
            "prior_mode": prior_mode if use_spatial_priors else "none",
            "include_variation": include_variation,
            "decomposed": decomposed,
            "dropout": float(dropout),
            "val_samples_count": len(v_slice) if v_slice else 0,
        },
    )


def run_frontier_experiment(
    train_samples: Sequence[CompositionalSample],
    *,
    max_steps: int = 240,
    max_seconds: float = 120.0,
    batch_size: int = 4,
    lr: float = 2e-3,
    seed: int = 42,
    checkpoint_path: Optional[Path] = None,
) -> Tuple[FrontierSpatialPolicy, Dict[str, Any]]:
    """Train FrontierSpatialPolicy via multi-target frontier trajectory supervision."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = FrontierSpatialPolicy()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, max_steps))

    conds, bounds, targets, _ = _pack_samples(train_samples)
    trajectories = [_grounded_bfs_trajectory(s.roles) for s in train_samples]
    n = len(train_samples)
    g = train_samples[0].spec.grid_size
    bs = min(batch_size, n)

    history: List[Dict[str, float]] = []
    t0 = time.perf_counter()
    steps_done = 0
    total_states = 0

    for step in range(1, max_steps + 1):
        if step > 1 and (time.perf_counter() - t0) >= max_seconds:
            break
        model.train()
        idx = [rng.randrange(n) for _ in range(bs)]
        partial_batch = torch.zeros((bs, g, g, g), dtype=torch.long)
        stop_targets = torch.zeros((bs, 1), dtype=torch.float32)

        for bi, si in enumerate(idx):
            traj = trajectories[si]
            # 12% terminal stop states + 88% random intermediate grounded states
            if rng.random() < 0.12 or len(traj) == 0:
                t_pos = len(traj)
                stop_targets[bi, 0] = 1.0
            else:
                t_pos = rng.randrange(len(traj))
                stop_targets[bi, 0] = 0.0
            for x, y, z, role in traj[:t_pos]:
                partial_batch[bi, x, y, z] = role

        idx_t = torch.tensor(idx, dtype=torch.long)
        b_cond = conds[idx_t]
        b_bounds = bounds[idx_t]
        b_target = targets[idx_t]

        frontier = compute_frontier_mask(partial_batch, b_bounds)
        out = model(partial_batch, b_cond, b_bounds, frontier_mask=frontier)

        # Multi-target frontier placement distribution loss on active (non-stopped) states
        remaining = (b_target > 0) & (partial_batch == 0)
        valid_next = remaining & frontier
        place_losses: List[torch.Tensor] = []
        role_losses: List[torch.Tensor] = []
        place_accs: List[float] = []

        for bi in range(bs):
            if stop_targets[bi, 0].item() > 0.5:
                continue
            v_mask = valid_next[bi]
            cnt = int(v_mask.sum().item())
            if cnt == 0:
                continue
            log_probs = F.log_softmax(out["place_logits"][bi].view(-1), dim=0)
            target_dist = v_mask.view(-1).to(torch.float32) / float(cnt)
            place_losses.append(-(target_dist * log_probs).sum())

            # Role prediction loss on remaining valid frontier coordinates
            pts = v_mask.nonzero(as_tuple=False)
            logits_at_pts = out["role_logits"][bi, :, pts[:, 0], pts[:, 1], pts[:, 2]].T  # (K, R)
            roles_at_pts = b_target[bi, pts[:, 0], pts[:, 1], pts[:, 2]]
            role_losses.append(F.cross_entropy(logits_at_pts, roles_at_pts))

            pred_pos = int(out["place_logits"][bi].view(-1).argmax().item())
            place_accs.append(1.0 if bool(v_mask.view(-1)[pred_pos].item()) else 0.0)

        stop_loss = F.binary_cross_entropy_with_logits(out["stop_logit"], stop_targets)
        p_loss = torch.stack(place_losses).mean() if place_losses else torch.tensor(0.0)
        r_loss = torch.stack(role_losses).mean() if role_losses else torch.tensor(0.0)
        total_loss = p_loss + r_loss + 0.5 * stop_loss

        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        steps_done = step
        total_states += bs

        if step == 1 or step % max(1, max_steps // 10) == 0 or step == max_steps:
            history.append(
                {
                    "step": float(step),
                    "loss": round(float(total_loss.item()), 4),
                    "place_loss": round(float(p_loss.item()), 4),
                    "role_loss": round(float(r_loss.item()), 4),
                    "frontier_hit_rate": round(sum(place_accs) / max(1, len(place_accs)), 4),
                }
            )

    elapsed = max(1e-4, time.perf_counter() - t0)
    telemetry = {
        "model": "FrontierSpatialPolicy",
        "parameters": count_parameters(model),
        "train_samples": n,
        "steps_done": steps_done,
        "wall_seconds": round(elapsed, 2),
        "steps_per_sec": round(steps_done / elapsed, 2),
        "states_per_sec": round(total_states / elapsed, 2),
        "peak_rss_mb": _peak_rss_mb(),
        "final_loss": history[-1]["loss"] if history else 0.0,
        "final_frontier_hit_rate": history[-1]["frontier_hit_rate"] if history else 0.0,
        "history": history,
    }
    if checkpoint_path is not None:
        save_safe_checkpoint(model, checkpoint_path, metadata=telemetry)
    return model, telemetry

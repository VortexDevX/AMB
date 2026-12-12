"""Phase 3 incremental experiment runner: overfit sanity gates, controlled ablations, and side-by-side visuals.

Strictly isolates ``test_comp_ood`` (never accessed during sanity, ablation, pilot, or tuning runs).
Preserves FrontierSpatialPolicy as permanently paused for Phase 3 while evaluating BlueprintUNet3D
and RetrievalResidualRefiner under matched baselines (synthetic retrieval + deterministic spatial priors).
"""

from __future__ import annotations

import hashlib
import json
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..export import ROLE_RGB, _orthographic_projection_rgb, render_structure_views
from ..palette import project_semantic_view
from ..schema import SemanticRole
from ..validate import validate_structure
from .diagnostics import (
    check_conditioning_adherence,
    evaluate_ml_blueprints,
    evaluate_spatial_prior_baseline,
)
from .realizer import realize_semantic_blueprint
from .synth_data import (
    CompositionalSample,
    build_compositional_dataset,
    build_expanded_val_comp_ood,
    make_overfit_subset,
    measure_seed_variation_stats,
    verify_compositional_splits,
)
from .trainer import (
    evaluate_synthetic_retrieval_baseline,
    predict_refiner_batch,
    predict_unet_batch,
    retrieve_from_synthetic_bank,
    rollout_frontier_policy,
    run_frontier_experiment,
    run_refiner_experiment,
    run_unet_experiment,
)


def _save_sample_renders(
    samples: Sequence[CompositionalSample],
    preds: Sequence[np.ndarray],
    out_dir: Path,
    prefix: str,
    max_renders: int = 3,
) -> List[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []
    for idx in range(min(max_renders, len(samples), len(preds))):
        smp = samples[idx]
        pred = preds[idx]
        st = realize_semantic_blueprint(
            pred,
            theme_name="oak_cobble",
            archetype=smp.spec.footprint_type,
            profile=smp.spec.profile,
        )
        p = out_dir / f"{prefix}_{idx}_{smp.spec.footprint_type}_{smp.spec.roof_style}.png"
        render_structure_views(
            st,
            p,
            title=f"{prefix} | req={smp.spec.footprint_type}/{smp.spec.roof_style}/{smp.spec.floors}F",
        )
        saved.append(str(p))
    return saved


def render_4panel_comparison(
    sample: CompositionalSample,
    retrieved_roles: np.ndarray,
    pred_roles: np.ndarray,
    out_path: str | Path,
    model_label: str,
) -> Path:
    """Render side-by-side 4-panel comparison: Ground Truth | Retrieved | Raw ML | Repaired Output."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    gt_st = realize_semantic_blueprint(
        sample.roles, theme_name="oak_cobble", archetype=sample.spec.footprint_type, profile=sample.spec.profile
    )
    ret_st = realize_semantic_blueprint(
        retrieved_roles, theme_name="oak_cobble", archetype=sample.spec.footprint_type, profile=sample.spec.profile
    )
    raw_st = realize_semantic_blueprint(
        pred_roles, theme_name="oak_cobble", archetype=sample.spec.footprint_type, profile=sample.spec.profile
    )
    raw_rep = validate_structure(raw_st, profile=sample.spec.profile, strict_modern_export=True)
    repaired_st = (
        raw_rep.repair_proposal.apply(raw_st)
        if not raw_rep.repair_proposal.is_empty()
        else raw_st
    )
    rep_rep = validate_structure(repaired_st, profile=sample.spec.profile, strict_modern_export=True)

    cond = check_conditioning_adherence(pred_roles, sample.spec)
    ret_cond = check_conditioning_adherence(retrieved_roles, sample.spec)

    panels = [
        ("1. Ground Truth", gt_st, f"{sample.spec.footprint_type}/{sample.spec.roof_style}/{sample.spec.floors}F"),
        (
            "2. Retrieved Draft",
            ret_st,
            f"fp={ret_cond['predicted']['footprint_type']} roof={ret_cond['predicted']['roof_style']}",
        ),
        (
            f"3. Raw {model_label}",
            raw_st,
            f"T1={raw_rep.tier1_passed} T2={raw_rep.tier2_passed} | fp={cond['predicted']['footprint_type']} roof={cond['predicted']['roof_style']}",
        ),
        (
            "4. Repaired Output",
            repaired_st,
            f"T1={rep_rep.tier1_passed} T2={rep_rep.tier2_passed} | edits={len(raw_rep.repair_proposal.edits)}",
        ),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.6), dpi=140)
    fig.suptitle(
        f"{model_label} Side-by-Side | Target: {sample.spec.footprint_type} / {sample.spec.roof_style} / {sample.spec.floors}F / {sample.spec.width}x{sample.spec.height}x{sample.spec.depth}",
        fontsize=11.5,
        fontweight="bold",
    )

    for col, (header, st, sub) in enumerate(panels):
        roles = project_semantic_view(st).role
        axes[0, col].imshow(_orthographic_projection_rgb(roles, "front"), interpolation="nearest")
        axes[0, col].set_title(f"{header}\n(Front X-Y | {sub})", fontsize=8.8)
        axes[0, col].set_xticks([])
        axes[0, col].set_yticks([])

        axes[1, col].imshow(_orthographic_projection_rgb(roles, "top"), interpolation="nearest")
        axes[1, col].set_title("Top Plan (X-Z)", fontsize=8.5)
        axes[1, col].set_xticks([])
        axes[1, col].set_yticks([])

    legend_roles = [
        ("Foundation", SemanticRole.FOUNDATION),
        ("Floor", SemanticRole.FLOOR),
        ("Wall", SemanticRole.WALL),
        ("Pillar", SemanticRole.PILLAR),
        ("Roof", SemanticRole.ROOF),
        ("Window", SemanticRole.WINDOW),
        ("Door", SemanticRole.DOOR),
        ("Stair", SemanticRole.STAIR),
        ("Decor", SemanticRole.DECOR),
    ]
    patches = [mpatches.Patch(color=ROLE_RGB[int(r)], label=lbl) for lbl, r in legend_roles]
    fig.legend(
        handles=patches,
        loc="lower center",
        ncol=5,
        fontsize=8.5,
        frameon=False,
        bbox_to_anchor=(0.5, 0.01),
    )
    plt.tight_layout(rect=(0.0, 0.08, 1.0, 0.92))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_training_curves(
    telemetry: Dict[str, Any],
    out_path: str | Path,
    title: str,
) -> Path:
    """Plot 2x2 training/validation convergence curves and conditioned structural metrics."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hist = telemetry.get("history") or []
    vhist = telemetry.get("val_history") or []
    best_step = telemetry.get("best_val_step") or 0

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2), dpi=135)
    fig.suptitle(title, fontsize=11.5, fontweight="bold")

    # 1. Loss curves
    ax = axes[0, 0]
    if hist:
        ax.plot([h["step"] for h in hist], [h["loss"] for h in hist], label="Train Loss", linewidth=1.8)
    if vhist:
        ax.plot([v["step"] for v in vhist], [v["val_loss"] for v in vhist], "-o", markersize=3.5, label="Val Loss")
    if best_step:
        ax.axvline(best_step, color="green", linestyle="--", alpha=0.7, label=f"Best Ckpt ({best_step})")
    ax.set_title("Loss vs Step")
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    # 2. Foreground IoU & Role Acc
    ax = axes[0, 1]
    if hist:
        ax.plot([h["step"] for h in hist], [h["fg_occ_iou"] for h in hist], label="Train FG Occ IoU", linewidth=1.6)
    if vhist:
        ax.plot([v["step"] for v in vhist], [v["val_fg_occ_iou"] for v in vhist], "-o", markersize=3.5, label="Val FG Occ IoU")
        ax.plot([v["step"] for v in vhist], [v["val_fg_role_acc"] for v in vhist], "--s", markersize=3.0, label="Val FG Role Acc")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Semantic Occupancy & Role Accuracy")
    ax.set_xlabel("Optimizer Step")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    # 3. Structural Validity & Spec Adherence
    ax = axes[1, 0]
    if vhist and "val_conditioned_tier2" in vhist[0]:
        vs = [v["step"] for v in vhist]
        ax.plot(vs, [v["val_conditioned_tier2"] for v in vhist], "-o", markersize=3.8, linewidth=2.0, label="Conditioned Tier-2")
        ax.plot(vs, [v["val_tier2"] for v in vhist], "--", label="Raw Tier-2")
        ax.plot(vs, [v["val_all_core_factors_acc"] for v in vhist], "-^", markersize=3.2, label="All Core Factors")
        ax.plot(vs, [v["val_roof_acc"] for v in vhist], ":", linewidth=1.6, label="Roof Style Acc")
    if best_step:
        ax.axvline(best_step, color="green", linestyle="--", alpha=0.7)
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Validation Conditioned Validity & Adherence")
    ax.set_xlabel("Optimizer Step")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    # 4. Scarce Architectural Role IoUs
    ax = axes[1, 1]
    if vhist and "val_door_iou" in vhist[0]:
        vs = [v["step"] for v in vhist]
        ax.plot(vs, [v["val_door_iou"] for v in vhist], "-o", markersize=3.2, label="Val DOOR IoU")
        ax.plot(vs, [v["val_roof_iou"] for v in vhist], "-s", markersize=3.2, label="Val ROOF IoU")
        ax.plot(vs, [v["val_window_iou"] for v in vhist], "-^", markersize=3.2, label="Val WINDOW IoU")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Validation Rare Architectural Role IoU")
    ax.set_xlabel("Optimizer Step")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=135)
    plt.close(fig)
    return out


def build_portable_training_zip(
    repo_root: str | Path,
    output_zip: str | Path,
) -> Dict[str, Any]:
    """Package canonical src/amb package cleanly (no data_v2, Scrapper, archive, checkpoints, or secrets)."""
    root = Path(repo_root).resolve()
    out_zip = Path(output_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    include_files: List[Tuple[Path, str]] = []
    for top_name in ("pyproject.toml", "requirements.txt"):
        top_file = root / top_name
        if top_file.is_file():
            include_files.append((top_file, top_name))

    amb_src = root / "src" / "amb"
    if not amb_src.is_dir():
        raise FileNotFoundError(f"Canonical package directory missing: {amb_src}")

    for src_file in sorted(amb_src.rglob("*")):
        if not src_file.is_file():
            continue
        rel = src_file.relative_to(root)
        rel_posix = rel.as_posix()
        if "__pycache__" in rel.parts or src_file.suffix in (".pyc", ".pyo", ".pt", ".safetensors"):
            continue
        include_files.append((src_file, rel_posix))

    # Deterministic zip creation so identical code yields identical SHA-256
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for src_file, arcname in include_files:
            info = zipfile.ZipInfo(arcname, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, src_file.read_bytes())

    digest = hashlib.sha256(out_zip.read_bytes()).hexdigest()
    return {
        "zip_path": str(out_zip),
        "sha256": digest,
        "size_bytes": out_zip.stat().st_size,
        "file_count": len(include_files),
        "files": [arc for _, arc in include_files],
    }


def run_sanity_gates(
    output_dir: str | Path,
    *,
    grid_size: int = 24,
    max_seconds_per_gate: float = 120.0,
    max_steps_1: int = 140,
    max_steps_10: int = 380,
    batch_size_10: int = 4,
    lr_10: float = 2.5e-3,
    use_spatial_priors: bool = False,
    loss_mode: str = "v1",
    include_frontier: bool = False,
    require_gpu: bool = False,
    use_amp: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run 1-struct (target >= 0.95) and 10-struct (target >= 0.90) overfit sanity gates."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    ds_full = build_compositional_dataset(grid_size=grid_size, seeds_per_combo=1, seed=42)
    sub1 = make_overfit_subset(n=1, grid_size=grid_size, seed=42)
    sub10 = make_overfit_subset(n=10, grid_size=grid_size, seed=42)
    train_bank = ds_full["train"]
    tag = f"{'sp_' if use_spatial_priors else ''}{loss_mode}"

    results: Dict[str, Any] = {
        "grid_size": grid_size,
        "use_spatial_priors": use_spatial_priors,
        "loss_mode": loss_mode,
        "require_gpu": require_gpu,
        "use_amp": use_amp,
        "thresholds": {"overfit_1_fg_iou": 0.95, "overfit_10_fg_iou": 0.90},
        "test_comp_ood_touched": False,
        "frontier_spatial_policy_status": "PAUSED_FOR_PHASE_3" if not include_frontier else "ACTIVE",
        "gates": {},
    }

    # 1. BlueprintUNet3D
    unet1, tel_u1 = run_unet_experiment(
        sub1,
        max_steps=max_steps_1,
        max_seconds=max_seconds_per_gate,
        batch_size=1,
        lr=3e-3,
        seed=seed,
        use_spatial_priors=use_spatial_priors,
        loss_mode=loss_mode,
        early_stop_fg_iou=0.96,
        checkpoint_path=out / f"unet_{tag}_overfit1.safetensors",
        require_gpu=require_gpu,
        use_amp=use_amp,
    )
    pred_u1 = predict_unet_batch(unet1, sub1)
    eval_u1 = evaluate_ml_blueprints(
        [(s.spec, p) for s, p in zip(sub1, pred_u1)],
        [s.roles for s in sub1],
        ground_truth_roles=[s.roles for s in sub1],
    )

    unet10, tel_u10 = run_unet_experiment(
        sub10,
        max_steps=max_steps_10,
        max_seconds=max_seconds_per_gate,
        batch_size=batch_size_10,
        lr=lr_10,
        seed=seed,
        use_spatial_priors=use_spatial_priors,
        loss_mode=loss_mode,
        early_stop_fg_iou=0.92,
        checkpoint_path=out / f"unet_{tag}_overfit10.safetensors",
        require_gpu=require_gpu,
        use_amp=use_amp,
    )
    pred_u10 = predict_unet_batch(unet10, sub10)
    eval_u10 = evaluate_ml_blueprints(
        [(s.spec, p) for s, p in zip(sub10, pred_u10)],
        [s.roles for s in sub10],
        ground_truth_roles=[s.roles for s in sub10],
    )

    results["gates"]["BlueprintUNet3D"] = {
        "overfit_1": {
            "telemetry": tel_u1,
            "semantic_metrics": eval_u1["semantic_metrics"],
            "conditioning_accuracy": eval_u1["conditioning_accuracy"],
            "raw_validation": eval_u1["raw_metrics"],
            "passed": float(eval_u1["semantic_metrics"].get("mean_fg_occ_iou", 0.0)) >= 0.95,
        },
        "overfit_10": {
            "telemetry": tel_u10,
            "semantic_metrics": eval_u10["semantic_metrics"],
            "conditioning_accuracy": eval_u10["conditioning_accuracy"],
            "raw_validation": eval_u10["raw_metrics"],
            "passed": float(eval_u10["semantic_metrics"].get("mean_fg_occ_iou", 0.0)) >= 0.90,
        },
    }

    # 2. RetrievalResidualRefiner
    ref1_bank = sub10[1:4]
    ref1, tel_r1 = run_refiner_experiment(
        sub1,
        ref1_bank,
        max_steps=max_steps_1,
        max_seconds=max_seconds_per_gate,
        batch_size=1,
        lr=3e-3,
        seed=seed,
        use_spatial_priors=use_spatial_priors,
        loss_mode=loss_mode,
        early_stop_fg_iou=0.96,
        checkpoint_path=out / f"refiner_{tag}_overfit1.safetensors",
        require_gpu=require_gpu,
        use_amp=use_amp,
    )
    pred_r1 = predict_refiner_batch(ref1, sub1, ref1_bank)
    eval_r1 = evaluate_ml_blueprints(
        [(s.spec, p) for s, p in zip(sub1, pred_r1)],
        [s.roles for s in sub1],
        ground_truth_roles=[s.roles for s in sub1],
    )

    ref10, tel_r10 = run_refiner_experiment(
        sub10,
        train_bank,
        max_steps=max_steps_10,
        max_seconds=max_seconds_per_gate,
        batch_size=batch_size_10,
        lr=lr_10,
        seed=seed,
        use_spatial_priors=use_spatial_priors,
        loss_mode=loss_mode,
        early_stop_fg_iou=0.92,
        checkpoint_path=out / f"refiner_{tag}_overfit10.safetensors",
        require_gpu=require_gpu,
        use_amp=use_amp,
    )
    pred_r10 = predict_refiner_batch(ref10, sub10, train_bank, exclude_self=True)
    eval_r10 = evaluate_ml_blueprints(
        [(s.spec, p) for s, p in zip(sub10, pred_r10)],
        [s.roles for s in sub10],
        ground_truth_roles=[s.roles for s in sub10],
    )

    results["gates"]["RetrievalResidualRefiner"] = {
        "overfit_1": {
            "telemetry": tel_r1,
            "semantic_metrics": eval_r1["semantic_metrics"],
            "conditioning_accuracy": eval_r1["conditioning_accuracy"],
            "raw_validation": eval_r1["raw_metrics"],
            "passed": float(eval_r1["semantic_metrics"].get("mean_fg_occ_iou", 0.0)) >= 0.95,
        },
        "overfit_10": {
            "telemetry": tel_r10,
            "semantic_metrics": eval_r10["semantic_metrics"],
            "conditioning_accuracy": eval_r10["conditioning_accuracy"],
            "raw_validation": eval_r10["raw_metrics"],
            "passed": float(eval_r10["semantic_metrics"].get("mean_fg_occ_iou", 0.0)) >= 0.90,
        },
    }

    if include_frontier:
        pol1, tel_p1 = run_frontier_experiment(
            sub1,
            max_steps=160,
            max_seconds=max_seconds_per_gate,
            batch_size=1,
            lr=3e-3,
            checkpoint_path=out / "frontier_overfit1.safetensors",
        )
        target_blocks_1 = int(np.sum(sub1[0].roles != 0))
        pred_p1, roll_p1 = rollout_frontier_policy(
            pol1, sub1, max_steps=target_blocks_1 + 80, min_steps=max(8, target_blocks_1 // 2), batch_size=1
        )
        eval_p1 = evaluate_ml_blueprints(
            [(s.spec, p) for s, p in zip(sub1, pred_p1)],
            [s.roles for s in sub1],
            ground_truth_roles=[s.roles for s in sub1],
        )
        results["gates"]["FrontierSpatialPolicy"] = {
            "overfit_1": {
                "telemetry": tel_p1,
                "rollout": roll_p1,
                "semantic_metrics": eval_p1["semantic_metrics"],
                "raw_validation": eval_p1["raw_metrics"],
                "passed": float(eval_p1["semantic_metrics"].get("mean_fg_occ_iou", 0.0)) >= 0.95,
            }
        }

    (out / f"sanity_{tag}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def _compact_eval_summary(rep: Dict[str, Any]) -> Dict[str, Any]:
    return {
        k: rep[k]
        for k in (
            "count",
            "semantic_metrics",
            "opening_metrics",
            "conditioning_accuracy",
            "conditioning_counts",
            "raw_metrics",
            "raw_counts",
            "post_repair_metrics",
            "post_repair_counts",
            "per_combo",
            "generalization_diagnostics",
        )
        if k in rep
    }


def _select_and_render_cases(
    samples: Sequence[CompositionalSample],
    preds: Sequence[np.ndarray],
    train_bank: Sequence[CompositionalSample],
    out_dir: Path,
    prefix: str,
) -> Dict[str, str]:
    """Render 4-panel side-by-side comparison for best success and clearest failure on OOD val."""
    scored: List[Tuple[bool, float, int]] = []
    for idx, (smp, pred) in enumerate(zip(samples, preds)):
        st = realize_semantic_blueprint(pred, archetype=smp.spec.footprint_type, profile=smp.spec.profile)
        val = validate_structure(st, profile=smp.spec.profile, strict_modern_export=True)
        cond = check_conditioning_adherence(pred, smp.spec)
        inter = int(np.sum((pred > 0) & (smp.roles > 0)))
        union = max(1, int(np.sum((pred > 0) | (smp.roles > 0))))
        iou = inter / union
        good = bool(val.tier2_passed and cond["all_core_factors_match"])
        scored.append((good, iou, idx))

    scored_sorted = sorted(scored, key=lambda t: (t[0], t[1]))
    fail_idx = scored_sorted[0][2]
    succ_idx = scored_sorted[-1][2]

    paths: Dict[str, str] = {}
    for label, s_idx in (("failure", fail_idx), ("success", succ_idx)):
        smp = samples[s_idx]
        _, _, ret_grid, _ = retrieve_from_synthetic_bank(smp.spec, train_bank, strict_non_destructive=False)
        if ret_grid is None:
            ret_grid = np.zeros_like(smp.roles)
        p = out_dir / f"{prefix}_{label}_{smp.spec.footprint_type}_{smp.spec.roof_style}.png"
        render_4panel_comparison(smp, ret_grid, preds[s_idx], p, f"{prefix} ({label})")
        paths[label] = str(p)
    return paths


def run_single_ablation_arm(
    arm_name: str,
    model_kind: str,
    *,
    seeds_per_combo: int,
    use_spatial_priors: bool,
    loss_mode: str,
    time_budget_s: float,
    max_steps: int,
    output_dir: str | Path,
    grid_size: int = 24,
    batch_size: int = 4,
    grad_accum_steps: int = 1,
    lr: float = 2e-3,
    seed: int = 42,
    val_eval_every: int = 80,
    patience_evals: int = 4,
    checkpoint_every: int = 0,
    resume_from: Optional[str | Path] = None,
    require_gpu: bool = False,
    use_amp: bool = True,
    prior_mode: str = "v1",
    include_variation: bool = False,
    explicit_variation_data: bool = False,
    extended_dims: bool = False,
    decomposed: bool = False,
    dropout: float = 0.0,
    weight_decay: float = 1e-4,
    anti_ribbon_weight: float = 2.5,
) -> Dict[str, Any]:
    """Run one controlled ablation arm on val_id, val_comp_ood (12), and val_comp_ood_expanded (48)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    ds = build_compositional_dataset(
        grid_size=grid_size,
        seeds_per_combo=seeds_per_combo,
        seed=42,
        explicit_variation=explicit_variation_data,
        extended_dims=extended_dims,
    )
    train_s = ds["train"]
    val_id_s = ds["val_id"]
    val_ood_12 = ds["val_comp_ood"]
    test_frozen = ds["test_comp_ood"]  # Used ONLY inside build_expanded_val_comp_ood hash exclusion check!

    val_ood_48 = build_expanded_val_comp_ood(
        train_s, test_frozen, seeds_per_combo=4, grid_size=grid_size, seed=142,
        explicit_variation=explicit_variation_data,
    )
    eval_orig_var = None
    if explicit_variation_data:
        ds_orig = build_compositional_dataset(
            grid_size=grid_size, seeds_per_combo=min(10, seeds_per_combo), seed=42, explicit_variation=False
        )
        eval_orig_var = {
            "val_id": ds_orig["val_id"],
            "val_comp_ood_12": ds_orig["val_comp_ood"],
            "val_comp_ood_expanded_48": build_expanded_val_comp_ood(
                ds_orig["train"], ds_orig["test_comp_ood"], seeds_per_combo=4, grid_size=grid_size, seed=142, explicit_variation=False
            ),
            "train_roles": [s.roles for s in ds_orig["train"]],
        }
    train_roles = [s.roles for s in train_s]
    ckpt_path = out / f"{arm_name}_{model_kind}.safetensors"

    if model_kind == "BlueprintUNet3D":
        model, tel = run_unet_experiment(
            train_s,
            max_steps=max_steps,
            max_seconds=time_budget_s,
            batch_size=batch_size,
            grad_accum_steps=grad_accum_steps,
            lr=lr,
            seed=seed,
            use_spatial_priors=use_spatial_priors,
            prior_mode=prior_mode,
            include_variation=include_variation,
            decomposed=decomposed,
            dropout=dropout,
            weight_decay=weight_decay,
            loss_mode=loss_mode,
            anti_ribbon_weight=anti_ribbon_weight,
            val_samples=val_id_s,
            val_eval_every=val_eval_every,
            patience_evals=patience_evals,
            checkpoint_path=ckpt_path,
            checkpoint_every=checkpoint_every,
            resume_from=resume_from,
            require_gpu=require_gpu,
            use_amp=use_amp,
        )
        preds_id = predict_unet_batch(model, val_id_s)
        preds_12 = predict_unet_batch(model, val_ood_12)
        preds_48 = predict_unet_batch(model, val_ood_48)
    elif model_kind == "RetrievalResidualRefiner":
        model, tel = run_refiner_experiment(
            train_s,
            train_s,
            max_steps=max_steps,
            max_seconds=time_budget_s,
            batch_size=batch_size,
            grad_accum_steps=grad_accum_steps,
            lr=lr,
            seed=seed,
            use_spatial_priors=use_spatial_priors,
            prior_mode=prior_mode,
            include_variation=include_variation,
            decomposed=decomposed,
            dropout=dropout,
            weight_decay=weight_decay,
            loss_mode=loss_mode,
            anti_ribbon_weight=anti_ribbon_weight,
            val_samples=val_id_s,
            val_eval_every=val_eval_every,
            patience_evals=patience_evals,
            checkpoint_path=ckpt_path,
            checkpoint_every=checkpoint_every,
            resume_from=resume_from,
            require_gpu=require_gpu,
            use_amp=use_amp,
        )
        preds_id = predict_refiner_batch(model, val_id_s, train_s)
        preds_12 = predict_refiner_batch(model, val_ood_12, train_s)
        preds_48 = predict_refiner_batch(model, val_ood_48, train_s)
    else:
        raise ValueError(f"Unsupported model_kind={model_kind!r}")

    rep_id = evaluate_ml_blueprints(
        [(s.spec, p) for s, p in zip(val_id_s, preds_id)],
        train_roles,
        ground_truth_roles=[s.roles for s in val_id_s],
    )
    rep_12 = evaluate_ml_blueprints(
        [(s.spec, p) for s, p in zip(val_ood_12, preds_12)],
        train_roles,
        ground_truth_roles=[s.roles for s in val_ood_12],
    )
    rep_48 = evaluate_ml_blueprints(
        [(s.spec, p) for s, p in zip(val_ood_48, preds_48)],
        train_roles,
        ground_truth_roles=[s.roles for s in val_ood_48],
    )

    extra_orig_summary: Dict[str, Any] = {}
    if eval_orig_var is not None:
        if model_kind == "BlueprintUNet3D":
            p_orig_id = predict_unet_batch(model, eval_orig_var["val_id"])
            p_orig_48 = predict_unet_batch(model, eval_orig_var["val_comp_ood_expanded_48"])
        else:
            p_orig_id = predict_refiner_batch(model, eval_orig_var["val_id"], train_s)
            p_orig_48 = predict_refiner_batch(model, eval_orig_var["val_comp_ood_expanded_48"], train_s)
        rep_orig_id = evaluate_ml_blueprints(
            [(s.spec, p) for s, p in zip(eval_orig_var["val_id"], p_orig_id)],
            train_roles,
            ground_truth_roles=[s.roles for s in eval_orig_var["val_id"]],
        )
        rep_orig_48 = evaluate_ml_blueprints(
            [(s.spec, p) for s, p in zip(eval_orig_var["val_comp_ood_expanded_48"], p_orig_48)],
            train_roles,
            ground_truth_roles=[s.roles for s in eval_orig_var["val_comp_ood_expanded_48"]],
        )
        extra_orig_summary = {
            "canonical_orig_val_id": _compact_eval_summary(rep_orig_id),
            "canonical_orig_val_48": _compact_eval_summary(rep_orig_48),
        }

    rendered = _select_and_render_cases(
        val_ood_48, preds_48, train_s, out / "renders", f"{arm_name}_{model_kind}"
    )
    curve_path = plot_training_curves(
        tel,
        out / "curves" / f"{arm_name}_{model_kind}_curves.png",
        f"{arm_name} | {model_kind} (seed={seed}, steps={tel['steps_done']})",
    )

    arm_res: Dict[str, Any] = {
        "arm": arm_name,
        "model": model_kind,
        "config": {
            "seeds_per_combo": seeds_per_combo,
            "train_samples": len(train_s),
            "use_spatial_priors": use_spatial_priors,
            "prior_mode": prior_mode,
            "include_variation": include_variation,
            "explicit_variation_data": explicit_variation_data,
            "extended_dims": extended_dims,
            "decomposed": decomposed,
            "dropout": dropout,
            "weight_decay": weight_decay,
            "loss_mode": loss_mode,
            "anti_ribbon_weight": anti_ribbon_weight,
            "time_budget_s": time_budget_s,
            "max_steps": max_steps,
            "batch_size": batch_size,
            "grad_accum_steps": grad_accum_steps,
            "lr": lr,
            "seed": seed,
            "val_eval_every": val_eval_every,
            "patience_evals": patience_evals,
            "use_amp": use_amp,
            "test_comp_ood_touched": False,
        },
        "telemetry": tel,
        "val_id": _compact_eval_summary(rep_id),
        "val_comp_ood_12": _compact_eval_summary(rep_12),
        "val_comp_ood_expanded_48": _compact_eval_summary(rep_48),
        "rendered_4panel_cases": rendered,
        "learning_curve_png": str(curve_path),
    }
    arm_res.update(extra_orig_summary)
    (out / f"{arm_name}_{model_kind}.json").write_text(json.dumps(arm_res, indent=2), encoding="utf-8")
    return arm_res


def run_ablation_suite(
    output_dir: str | Path,
    *,
    arms: Optional[Sequence[str]] = None,
    grid_size: int = 24,
) -> Dict[str, Any]:
    """Run controlled single-variable ablations + deterministic baselines on expanded OOD validation."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    ds2 = build_compositional_dataset(grid_size=grid_size, seeds_per_combo=2, seed=42)
    ds10 = build_compositional_dataset(grid_size=grid_size, seeds_per_combo=10, seed=42)
    val_ood_48_s2 = build_expanded_val_comp_ood(ds2["train"], ds2["test_comp_ood"], seeds_per_combo=4, grid_size=grid_size, seed=142)
    val_ood_48_s10 = build_expanded_val_comp_ood(ds10["train"], ds10["test_comp_ood"], seeds_per_combo=4, grid_size=grid_size, seed=142)

    # Confirm zero D4 overlap between expanded 48-sample val_comp_ood and both train sets / frozen test
    train10_hashes = {s.d4_hash for s in ds10["train"]}
    test_hashes = {s.d4_hash for s in ds10["test_comp_ood"]}
    exp_hashes = {s.d4_hash for s in val_ood_48_s10}
    assert len(exp_hashes & train10_hashes) == 0
    assert len(exp_hashes & test_hashes) == 0

    existing_arms: Dict[str, Any] = {}
    summary_path = out / "ablation_summary.json"
    if summary_path.exists():
        try:
            existing_arms = json.loads(summary_path.read_text(encoding="utf-8")).get("arms", {})
        except Exception:
            existing_arms = {}

    report: Dict[str, Any] = {
        "test_comp_ood_touched": False,
        "expanded_val_count": len(val_ood_48_s10),
        "expanded_val_leakage_free": True,
        "baselines": {
            "spatial_prior_box_val_ood_12": evaluate_spatial_prior_baseline(ds2["val_comp_ood"], [s.roles for s in ds2["train"]]),
            "spatial_prior_box_val_ood_48": evaluate_spatial_prior_baseline(val_ood_48_s10, [s.roles for s in ds10["train"]]),
            "retrieval_s2_val_ood_48": evaluate_synthetic_retrieval_baseline(val_ood_48_s2, ds2["train"]),
            "retrieval_s10_val_ood_48": evaluate_synthetic_retrieval_baseline(val_ood_48_s10, ds10["train"]),
        },
        "arms": existing_arms,
    }

    arm_specs: Dict[str, Dict[str, Any]] = {
        # A1: Isolate Loss v2 alone (s=2, 150s, no spatial priors)
        "A1_loss_v2": {"seeds": 2, "priors": False, "loss": "v2", "budget": 150.0, "steps": 500},
        # A2: Isolate Spatial Priors (s=2, 150s, loss v2 + priors)
        "A2_loss_v2_priors": {"seeds": 2, "priors": True, "loss": "v2", "budget": 150.0, "steps": 500},
        # A3: Isolate Training Duration (s=2, up to 600s, loss v2 + priors)
        "A3_duration_600s": {"seeds": 2, "priors": True, "loss": "v2", "budget": 600.0, "steps": 1800},
        # A4: Isolate Dataset Diversity 106 -> 530 at matched 600s (s=10, up to 600s, loss v2 + priors)
        "A4_diversity_s10_600s": {"seeds": 10, "priors": True, "loss": "v2", "budget": 600.0, "steps": 1800},
    }
    selected = list(arms) if arms else list(arm_specs.keys())

    for arm_name in selected:
        cfg = arm_specs[arm_name]
        report["arms"][arm_name] = {}
        for model_kind in ("BlueprintUNet3D", "RetrievalResidualRefiner"):
            res = run_single_ablation_arm(
                arm_name,
                model_kind,
                seeds_per_combo=cfg["seeds"],
                use_spatial_priors=cfg["priors"],
                loss_mode=cfg["loss"],
                time_budget_s=cfg["budget"],
                max_steps=cfg["steps"],
                output_dir=out,
                grid_size=grid_size,
            )
            report["arms"][arm_name][model_kind] = res
            # Persist incremental progress cleanly after every run
            (out / "ablation_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def run_pilot_comparison(
    output_dir: str | Path,
    *,
    seeds_per_combo: int = 2,
    grid_size: int = 24,
    time_budget_s: float = 135.0,
    max_steps: int = 500,
    frontier_rollout_steps: int = 450,
    run_frontier: bool = False,
) -> Dict[str, Any]:
    """Compare Retrieval + UNet -> Refiner under matched CPU budget (Frontier paused by default)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    ds = build_compositional_dataset(grid_size=grid_size, seeds_per_combo=seeds_per_combo, seed=42)
    split_audit = verify_compositional_splits(ds)
    seed_var = measure_seed_variation_stats(ds["train"])

    train_s = ds["train"]
    val_id_s = ds["val_id"]
    val_ood_s = ds["val_comp_ood"]

    report: Dict[str, Any] = {
        "grid_size": grid_size,
        "seeds_per_combo": seeds_per_combo,
        "cpu_time_budget_per_candidate_s": time_budget_s,
        "test_comp_ood_touched": False,
        "split_audit": split_audit,
        "seed_variation_stats": seed_var,
        "baselines": {},
        "candidates": {},
    }

    ret_id = evaluate_synthetic_retrieval_baseline(val_id_s, train_s, strict_non_destructive=True)
    ret_ood = evaluate_synthetic_retrieval_baseline(val_ood_s, train_s, strict_non_destructive=True)
    report["baselines"]["synthetic_retrieval_strict"] = {"val_id": ret_id, "val_comp_ood": ret_ood}

    t_all = time.perf_counter()
    unet, tel_u = run_unet_experiment(
        train_s,
        max_steps=max_steps,
        max_seconds=time_budget_s,
        batch_size=4,
        lr=2e-3,
        checkpoint_path=out / f"unet_s{seeds_per_combo}.safetensors",
    )
    preds_u_id = predict_unet_batch(unet, val_id_s)
    preds_u_ood = predict_unet_batch(unet, val_ood_s)
    eval_u_id = evaluate_ml_blueprints([(s.spec, p) for s, p in zip(val_id_s, preds_u_id)], [s.roles for s in train_s], ground_truth_roles=[s.roles for s in val_id_s])
    eval_u_ood = evaluate_ml_blueprints([(s.spec, p) for s, p in zip(val_ood_s, preds_u_ood)], [s.roles for s in train_s], ground_truth_roles=[s.roles for s in val_ood_s])
    _save_sample_renders(val_ood_s, preds_u_ood, out / "renders", f"unet_s{seeds_per_combo}")
    report["candidates"]["BlueprintUNet3D"] = {
        "telemetry": tel_u,
        "val_id": _compact_eval_summary(eval_u_id),
        "val_comp_ood": _compact_eval_summary(eval_u_ood),
    }

    refiner, tel_r = run_refiner_experiment(
        train_s,
        train_s,
        max_steps=max_steps,
        max_seconds=time_budget_s,
        batch_size=4,
        lr=2e-3,
        checkpoint_path=out / f"refiner_s{seeds_per_combo}.safetensors",
    )
    preds_r_id = predict_refiner_batch(refiner, val_id_s, train_s)
    preds_r_ood = predict_refiner_batch(refiner, val_ood_s, train_s)
    eval_r_id = evaluate_ml_blueprints([(s.spec, p) for s, p in zip(val_id_s, preds_r_id)], [s.roles for s in train_s], ground_truth_roles=[s.roles for s in val_id_s])
    eval_r_ood = evaluate_ml_blueprints([(s.spec, p) for s, p in zip(val_ood_s, preds_r_ood)], [s.roles for s in train_s], ground_truth_roles=[s.roles for s in val_ood_s])
    _save_sample_renders(val_ood_s, preds_r_ood, out / "renders", f"refiner_s{seeds_per_combo}")
    report["candidates"]["RetrievalResidualRefiner"] = {
        "telemetry": tel_r,
        "val_id": _compact_eval_summary(eval_r_id),
        "val_comp_ood": _compact_eval_summary(eval_r_ood),
    }

    report["total_pilot_seconds"] = round(time.perf_counter() - t_all, 2)
    (out / f"pilot_s{seeds_per_combo}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _summarize_multiseed(runs: Sequence[Dict[str, Any]], *, canonical_key: str = "val_comp_ood_expanded_48") -> Dict[str, Any]:
    """Aggregate mean/std/min/max across independent random seeds on frozen acceptance & opening metrics."""
    if not runs:
        return {}
    buckets: Dict[str, List[float]] = {
        "raw_tier1": [],
        "raw_tier2": [],
        "conditioned_tier2": [],
        "footprint_acc": [],
        "roof_acc": [],
        "floors_acc": [],
        "attachment_acc": [],
        "all_core_factors_acc": [],
        "fg_role_iou": [],
        "door_exact_1x2x1_rate": [],
        "door_accessible_rate": [],
        "window_ribbon_voxel_rate": [],
        "window_legitimate_arrangement_rate": [],
    }
    seeds: List[int] = []
    for r in runs:
        seeds.append(int(r.get("config", {}).get("seed", 0)))
        ev = r.get(canonical_key) or r.get("val_comp_ood_expanded_48") or {}
        rm = ev.get("raw_metrics", {})
        ca = ev.get("conditioning_accuracy", {})
        sm = ev.get("semantic_metrics", {})
        om = ev.get("opening_metrics", {})
        buckets["raw_tier1"].append(float(rm.get("tier1_pass_rate", 0.0)))
        buckets["raw_tier2"].append(float(rm.get("tier2_pass_rate", 0.0)))
        buckets["conditioned_tier2"].append(float(rm.get("conditioned_tier2_pass_rate", 0.0)))
        buckets["footprint_acc"].append(float(ca.get("footprint_acc", 0.0)))
        buckets["roof_acc"].append(float(ca.get("roof_acc", 0.0)))
        buckets["floors_acc"].append(float(ca.get("floors_acc", 0.0)))
        buckets["attachment_acc"].append(float(ca.get("attachment_acc", 0.0)))
        buckets["all_core_factors_acc"].append(float(ca.get("all_core_factors_acc", 0.0)))
        buckets["fg_role_iou"].append(float(sm.get("mean_fg_role_iou", 0.0)))
        buckets["door_exact_1x2x1_rate"].append(float(om.get("door", {}).get("exact_1x2x1_door_building_rate", 0.0)))
        buckets["door_accessible_rate"].append(float(om.get("door", {}).get("accessible_door_building_rate", 0.0)))
        buckets["window_ribbon_voxel_rate"].append(float(om.get("window", {}).get("window_ribbon_voxel_rate", 0.0)))
        buckets["window_legitimate_arrangement_rate"].append(
            float(om.get("window", {}).get("window_legitimate_arrangement_rate", 0.0))
        )

    stats: Dict[str, Any] = {}
    for k, vals in buckets.items():
        arr = np.asarray(vals, dtype=np.float64)
        stats[k] = {
            "mean": round(float(arr.mean()), 4),
            "std": round(float(arr.std(ddof=0)), 4),
            "min": round(float(arr.min()), 4),
            "max": round(float(arr.max()), 4),
            "values": [round(float(x), 4) for x in vals],
        }
    return {"seeds": seeds, "canonical_eval_key": canonical_key, "metrics": stats}


def run_refinement_ablation_suite(
    output_dir: str | Path,
    *,
    arms: Optional[Sequence[str]] = None,
    grid_size: int = 24,
    max_steps: int = 4500,
    time_budget_s: float = 480.0,
    batch_size: int = 8,
    lr: float = 2e-3,
    val_eval_every: int = 250,
    patience_evals: int = 6,
    checkpoint_every: int = 1000,
    require_gpu: bool = False,
    use_amp: bool = True,
    run_multiseed: bool = True,
) -> Dict[str, Any]:
    """Execute Option-A Phase 3 single-variable refinement ablations, baselines, and multi-seed checks.

    Frozen acceptance criteria (measured on canonical val_comp_ood_expanded_48; test_comp_ood untouched):
        - raw_tier1_pass_rate >= 0.90
        - raw_tier2_pass_rate >= 0.80
        - raw_conditioned_tier2_pass_rate >= 0.80
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "refinement_ablation_summary.json"

    ds10 = build_compositional_dataset(grid_size=grid_size, seeds_per_combo=10, seed=42)
    ds20 = build_compositional_dataset(
        grid_size=grid_size, seeds_per_combo=20, seed=42, explicit_variation=True, extended_dims=True
    )
    val_ood_48 = build_expanded_val_comp_ood(
        ds10["train"], ds10["test_comp_ood"], seeds_per_combo=4, grid_size=grid_size, seed=142
    )
    # Leakage checks across all splits against frozen test_comp_ood
    assert verify_compositional_splits(ds10)["leakage_free"]
    assert verify_compositional_splits(ds20)["leakage_free"]
    assert len({s.d4_hash for s in val_ood_48} & {s.d4_hash for s in ds10["test_comp_ood"]}) == 0
    assert len({s.d4_hash for s in val_ood_48} & {s.d4_hash for s in ds20["train"]}) == 0

    existing_arms: Dict[str, Any] = {}
    existing_multiseed: Dict[str, Any] = {}
    if summary_path.exists():
        try:
            prev = json.loads(summary_path.read_text(encoding="utf-8"))
            existing_arms = dict(prev.get("arms", {}))
            existing_multiseed = dict(prev.get("multiseed", {}))
        except Exception:
            existing_arms = {}

    train10_roles = [s.roles for s in ds10["train"]]
    oracle_id = evaluate_ml_blueprints(
        [(s.spec, s.roles) for s in ds10["val_id"]], train10_roles, apply_repairs=False, ground_truth_roles=[s.roles for s in ds10["val_id"]]
    )
    oracle_12 = evaluate_ml_blueprints(
        [(s.spec, s.roles) for s in ds10["val_comp_ood"]], train10_roles, apply_repairs=False, ground_truth_roles=[s.roles for s in ds10["val_comp_ood"]]
    )
    oracle_48 = evaluate_ml_blueprints(
        [(s.spec, s.roles) for s in val_ood_48], train10_roles, apply_repairs=False, ground_truth_roles=[s.roles for s in val_ood_48]
    )

    report: Dict[str, Any] = {
        "suite": "option_a_refinement_v2",
        "test_comp_ood_touched": False,
        "frontier_spatial_policy_status": "PAUSED_FOR_PHASE_3",
        "frozen_acceptance_targets": {
            "raw_tier1_pass_rate": 0.90,
            "raw_tier2_pass_rate": 0.80,
            "raw_conditioned_tier2_pass_rate": 0.80,
        },
        "dataset_diversity_stats": {
            "s10_default": measure_seed_variation_stats(ds10["train"]),
            "s20_extended_explicit_var": measure_seed_variation_stats(ds20["train"]),
        },
        "baselines": {
            "oracle_synthetic_val_id_53": _compact_eval_summary(oracle_id),
            "oracle_synthetic_val_ood_12": _compact_eval_summary(oracle_12),
            "oracle_synthetic_val_ood_48": _compact_eval_summary(oracle_48),
            "spatial_prior_v1_val_ood_48": evaluate_spatial_prior_baseline(val_ood_48, train10_roles, prior_mode="v1"),
            "spatial_prior_arch_v2_val_ood_48": evaluate_spatial_prior_baseline(val_ood_48, train10_roles, prior_mode="arch_v2"),
            "retrieval_s10_val_ood_48": evaluate_synthetic_retrieval_baseline(val_ood_48, ds10["train"], strict_non_destructive=True),
            "retrieval_s20_val_ood_48": evaluate_synthetic_retrieval_baseline(val_ood_48, ds20["train"], strict_non_destructive=True),
        },
        "arms": existing_arms,
        "multiseed": existing_multiseed,
        "acceptance_gates": {},
    }

    arm_specs: Dict[str, Dict[str, Any]] = {
        # Primary BlueprintUNet3D controlled single-variable ladder
        "B0_v1_priors_baseline": {
            "model": "BlueprintUNet3D", "seeds": 10, "priors": True, "prior_mode": "v1",
            "loss": "v2", "decomposed": False, "dropout": 0.0, "wd": 1e-4,
            "include_var": False, "explicit_var": False, "ext_dims": False,
        },
        "B1_arch_v2_priors": {
            "model": "BlueprintUNet3D", "seeds": 10, "priors": True, "prior_mode": "arch_v2",
            "loss": "v2", "decomposed": False, "dropout": 0.0, "wd": 1e-4,
            "include_var": False, "explicit_var": False, "ext_dims": False,
        },
        "B2_decomp_v3_reg": {
            "model": "BlueprintUNet3D", "seeds": 10, "priors": True, "prior_mode": "arch_v2",
            "loss": "v3", "decomposed": True, "dropout": 0.10, "wd": 1e-3,
            "include_var": False, "explicit_var": False, "ext_dims": False,
        },
        "B3_explicit_var_s10": {
            "model": "BlueprintUNet3D", "seeds": 10, "priors": True, "prior_mode": "arch_v2",
            "loss": "v3", "decomposed": True, "dropout": 0.10, "wd": 1e-3,
            "include_var": True, "explicit_var": True, "ext_dims": False,
        },
        "B4_scale_diversity_s20": {
            "model": "BlueprintUNet3D", "seeds": 20, "priors": True, "prior_mode": "arch_v2",
            "loss": "v3", "decomposed": True, "dropout": 0.10, "wd": 1e-3,
            "include_var": True, "explicit_var": True, "ext_dims": True,
        },
        # Secondary RetrievalResidualRefiner controlled comparisons
        "R2_refiner_decomp_v3_reg": {
            "model": "RetrievalResidualRefiner", "seeds": 10, "priors": True, "prior_mode": "arch_v2",
            "loss": "v3", "decomposed": True, "dropout": 0.10, "wd": 1e-3,
            "include_var": False, "explicit_var": False, "ext_dims": False,
        },
        "R4_refiner_scale_s20": {
            "model": "RetrievalResidualRefiner", "seeds": 20, "priors": True, "prior_mode": "arch_v2",
            "loss": "v3", "decomposed": True, "dropout": 0.10, "wd": 1e-3,
            "include_var": True, "explicit_var": True, "ext_dims": True,
        },
    }

    selected = list(arms) if arms else list(arm_specs.keys())
    for arm_name in selected:
        if arm_name not in arm_specs:
            raise ValueError(f"Unknown ablation arm {arm_name!r}; expected {tuple(arm_specs)}")
        cfg = arm_specs[arm_name]
        res = run_single_ablation_arm(
            arm_name,
            cfg["model"],
            seeds_per_combo=cfg["seeds"],
            use_spatial_priors=cfg["priors"],
            prior_mode=cfg["prior_mode"],
            loss_mode=cfg["loss"],
            decomposed=cfg["decomposed"],
            dropout=cfg["dropout"],
            weight_decay=cfg["wd"],
            include_variation=cfg["include_var"],
            explicit_variation_data=cfg["explicit_var"],
            extended_dims=cfg["ext_dims"],
            time_budget_s=time_budget_s,
            max_steps=max_steps,
            output_dir=out,
            grid_size=grid_size,
            batch_size=batch_size,
            lr=lr,
            seed=42,
            val_eval_every=val_eval_every,
            patience_evals=patience_evals,
            checkpoint_every=checkpoint_every,
            require_gpu=require_gpu,
            use_amp=use_amp,
        )
        report["arms"][arm_name] = res

        ev = res.get("canonical_orig_val_48") or res["val_comp_ood_expanded_48"]
        rm = ev["raw_metrics"]
        report["acceptance_gates"][arm_name] = {
            "raw_tier1_pass_rate": rm["tier1_pass_rate"],
            "raw_tier2_pass_rate": rm["tier2_pass_rate"],
            "raw_conditioned_tier2_pass_rate": rm["conditioned_tier2_pass_rate"],
            "passed_all_targets": bool(
                rm["tier1_pass_rate"] >= 0.90
                and rm["tier2_pass_rate"] >= 0.80
                and rm["conditioned_tier2_pass_rate"] >= 0.80
            ),
        }
        summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Multi-seed reproducibility on best UNet arm among completed primary arms
    if run_multiseed:
        unet_candidates = [k for k in ("B4_scale_diversity_s20", "B3_explicit_var_s10", "B2_decomp_v3_reg", "B1_arch_v2_priors") if k in report["arms"]]
        if unet_candidates:
            def _canon_ct2(arm_k: str) -> float:
                ar = report["arms"][arm_k]
                ev = ar.get("canonical_orig_val_48") or ar["val_comp_ood_expanded_48"]
                return float(ev["raw_metrics"]["conditioned_tier2_pass_rate"])

            best_arm = max(unet_candidates, key=_canon_ct2)
            bcfg = arm_specs[best_arm]
            seed_runs: List[Dict[str, Any]] = [report["arms"][best_arm]]
            for extra_seed in (123, 7):
                s_name = f"{best_arm}_s{extra_seed}"
                s_res = run_single_ablation_arm(
                    s_name,
                    bcfg["model"],
                    seeds_per_combo=bcfg["seeds"],
                    use_spatial_priors=bcfg["priors"],
                    prior_mode=bcfg["prior_mode"],
                    loss_mode=bcfg["loss"],
                    decomposed=bcfg["decomposed"],
                    dropout=bcfg["dropout"],
                    weight_decay=bcfg["wd"],
                    include_variation=bcfg["include_var"],
                    explicit_variation_data=bcfg["explicit_var"],
                    extended_dims=bcfg["ext_dims"],
                    time_budget_s=time_budget_s,
                    max_steps=max_steps,
                    output_dir=out,
                    grid_size=grid_size,
                    batch_size=batch_size,
                    lr=lr,
                    seed=extra_seed,
                    val_eval_every=val_eval_every,
                    patience_evals=patience_evals,
                    checkpoint_every=checkpoint_every,
                    require_gpu=require_gpu,
                    use_amp=use_amp,
                )
                seed_runs.append(s_res)
                report["arms"][s_name] = s_res
                summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

            canon_key = "canonical_orig_val_48" if bcfg["explicit_var"] else "val_comp_ood_expanded_48"
            report["multiseed"] = {
                "base_arm": best_arm,
                "summary": _summarize_multiseed(seed_runs, canonical_key=canon_key),
            }
            if bcfg["explicit_var"]:
                report["multiseed"]["explicit_variation_eval"] = _summarize_multiseed(
                    seed_runs, canonical_key="val_comp_ood_expanded_48"
                )

    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

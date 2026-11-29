"""Reproducible Phase 2 evaluation harness comparing independent generation modes."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .baselines import (
    AuthorizedFixtureBank,
    THEMES,
    build_authorized_fixture_bank,
    generate_procedural,
    generate_retrieval,
)
from .curate import _best_d4_role_iou, render_contact_sheet
from .ingest import ingest_file
from .palette import project_semantic_view
from .planner import plan_construction, verify_build_plan
from .schema import BuildSpec, CanonicalStructure, SemanticView
from .validate import validate_structure
from .export import (
    export_mcfunction,
    export_sponge_schem,
    parse_mcfunction_to_structure,
)

DEFAULT_EVAL_SPECS: List[BuildSpec] = [
    BuildSpec("house", 11, 9, 11, "enclosed_building", "oak_cobble", 1, "gable", 101, "survival"),
    BuildSpec("house", 13, 10, 11, "enclosed_building", "birch_brick", 1, "gable", 102, "survival"),
    BuildSpec("house", 15, 13, 13, "enclosed_building", "spruce_stonebrick", 2, "pyramid", 103, "survival"),
    BuildSpec("house", 12, 9, 12, "enclosed_building", "sandstone_terracotta", 1, "flat", 104, "survival"),
    BuildSpec("tower", 9, 13, 9, "enclosed_building", "dark_oak_stone", 2, "crenellated", 201, "survival"),
    BuildSpec("tower", 11, 16, 11, "enclosed_building", "quartz_prismarine", 3, "pyramid", 202, "survival"),
    BuildSpec("pavilion", 9, 8, 9, "open_pavilion", "oak_cobble", 1, "pyramid", 301, "survival"),
    BuildSpec("pavilion", 13, 9, 11, "open_pavilion", "sandstone_terracotta", 1, "gable", 302, "survival"),
    BuildSpec("bridge", 13, 7, 5, "span_structure", "spruce_stonebrick", 1, "flat", 401, "survival"),
    BuildSpec("bridge", 17, 7, 7, "span_structure", "quartz_prismarine", 1, "flat", 402, "survival"),
]


def _structures_identical(a: CanonicalStructure, b: CanonicalStructure) -> bool:
    if a.shape != b.shape:
        return False
    w, h, d = a.shape
    for x in range(w):
        for y in range(h):
            for z in range(d):
                if a.block_state_at(x, y, z) != b.block_state_at(x, y, z):
                    return False
    return True


def evaluate_mode(
    mode: str,
    specs: Optional[List[BuildSpec]] = None,
    output_dir: Optional[str | Path] = None,
    apply_repairs: bool = True,
    bank: Optional[AuthorizedFixtureBank] = None,
) -> Dict[str, Any]:
    """Evaluate procedural or retrieval mode under matched BuildSpecs with raw vs post-repair logs."""
    if mode not in ("procedural", "retrieval"):
        raise ValueError(f"evaluate_mode supports 'procedural' or 'retrieval', got {mode!r}")

    task_specs = list(specs) if specs is not None else list(DEFAULT_EVAL_SPECS)
    auth_bank = bank if (bank is not None or mode != "retrieval") else build_authorized_fixture_bank()

    t0 = time.perf_counter()
    rows: List[Dict[str, Any]] = []
    roles_for_diversity: List[np.ndarray] = []
    visual_items: List[tuple[Dict[str, Any], CanonicalStructure, SemanticView]] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for idx, spec in enumerate(task_specs):
            if mode == "procedural":
                raw_struct = generate_procedural(spec)
            else:
                raw_struct = generate_retrieval(spec, bank=auth_bank)

            gen_id = str(raw_struct.provenance.get("generator_id", mode))
            raw_val = validate_structure(
                raw_struct, profile=spec.profile, strict_modern_export=True
            )
            raw_plan = plan_construction(
                raw_struct,
                feasibility_mode=spec.feasibility_mode,
                generator_mode=mode,
                generator_id=gen_id,
                repair_applied=False,
            )
            raw_replay = verify_build_plan(raw_plan, raw_struct)

            # Optional explicit reversible repair pass
            repair_applied = False
            post_struct = raw_struct
            if apply_repairs and not raw_val.repair_proposal.is_empty():
                post_struct = raw_val.repair_proposal.apply(raw_struct)
                repair_applied = True
            post_val = (
                validate_structure(post_struct, profile=spec.profile, strict_modern_export=True)
                if repair_applied
                else raw_val
            )
            post_plan = (
                plan_construction(
                    post_struct,
                    feasibility_mode=spec.feasibility_mode,
                    generator_mode=mode,
                    generator_id=gen_id,
                    repair_applied=True,
                )
                if repair_applied
                else raw_plan
            )
            post_replay = (
                verify_build_plan(post_plan, post_struct) if repair_applied else raw_replay
            )

            # Export round-trip checks (.schem and .mcfunction)
            schem_file = export_sponge_schem(post_struct, tmp_path / f"{mode}_{idx}.schem")
            schem_back = ingest_file(schem_file, trim_air=False)
            schem_roundtrip_ok = _structures_identical(post_struct, schem_back)

            mcf_file = export_mcfunction(post_plan, tmp_path / f"{mode}_{idx}.mcfunction")
            mcf_back = parse_mcfunction_to_structure(mcf_file, post_struct.shape)
            mcfunc_roundtrip_ok = _structures_identical(post_struct, mcf_back)

            sv_post = project_semantic_view(post_struct)
            roles_for_diversity.append(sv_post.role)

            row = {
                "index": idx,
                "spec": spec.to_dict(),
                "generator_mode": mode,
                "generator_id": gen_id,
                "shape": list(post_struct.shape),
                "non_air": post_struct.non_air_count,
                "raw": {
                    "tier1_passed": raw_val.tier1_passed,
                    "tier2_passed": raw_val.tier2_passed,
                    "tier2_errors": raw_val.tier2_errors,
                    "creative_feasible": raw_val.creative_feasible,
                    "survival_feasible": raw_val.survival_feasible,
                    "survival_issues": raw_val.survival_issues,
                    "overall_quality": raw_val.tier3_scores["overall_quality"],
                    "repair_edits": len(raw_val.repair_proposal.edits),
                    "replay_exact_match": raw_replay["exact_state_match"],
                    "survival_replay_feasible": raw_replay["survival_replay_feasible"],
                },
                "post_repair": {
                    "repair_applied": repair_applied,
                    "tier1_passed": post_val.tier1_passed,
                    "tier2_passed": post_val.tier2_passed,
                    "creative_feasible": post_val.creative_feasible,
                    "survival_feasible": post_val.survival_feasible,
                    "overall_quality": post_val.tier3_scores["overall_quality"],
                    "replay_exact_match": post_replay["exact_state_match"],
                    "survival_replay_feasible": post_replay["survival_replay_feasible"],
                },
                "roundtrip": {
                    "schem_ok": schem_roundtrip_ok,
                    "mcfunction_ok": mcfunc_roundtrip_ok,
                },
            }
            rows.append(row)

            if output_dir is not None and len(visual_items) < 6:
                nz = max(1, post_struct.non_air_count)
                arch_cnt = int(
                    np.count_nonzero((sv_post.role >= 1) & (sv_post.role <= 9))
                )
                vis_meta = {
                    "filename": f"{mode}:{spec.archetype}({spec.theme})",
                    "source_format": gen_id,
                    "stripped_arch_frac": arch_cnt / nz,
                    "stripped_terrain_frac": 0.0,
                }
                visual_items.append((vis_meta, post_struct, sv_post))

    # Pairwise D4 structural diversity (1 - mean nearest-neighbor occupancy IoU)
    nn_ious: List[float] = []
    if len(roles_for_diversity) >= 2:
        for i in range(len(roles_for_diversity)):
            best_other = 0.0
            for j in range(len(roles_for_diversity)):
                if i == j:
                    continue
                occ_iou, _ = _best_d4_role_iou(roles_for_diversity[i], roles_for_diversity[j])
                if occ_iou > best_other:
                    best_other = occ_iou
            nn_ious.append(best_other)

    n = max(1, len(rows))
    summary = {
        "mode": mode,
        "num_specs": len(rows),
        "duration_seconds": round(time.perf_counter() - t0, 3),
        "raw_metrics": {
            "tier1_pass_rate": round(sum(1 for r in rows if r["raw"]["tier1_passed"]) / n, 4),
            "tier2_pass_rate": round(sum(1 for r in rows if r["raw"]["tier2_passed"]) / n, 4),
            "creative_feasible_rate": round(sum(1 for r in rows if r["raw"]["creative_feasible"]) / n, 4),
            "survival_feasible_rate": round(sum(1 for r in rows if r["raw"]["survival_feasible"]) / n, 4),
            "replay_exact_rate": round(sum(1 for r in rows if r["raw"]["replay_exact_match"]) / n, 4),
            "survival_replay_rate": round(sum(1 for r in rows if r["raw"]["survival_replay_feasible"]) / n, 4),
            "mean_quality_score": round(sum(r["raw"]["overall_quality"] for r in rows) / n, 4),
        },
        "post_repair_metrics": {
            "repairs_applied_count": sum(1 for r in rows if r["post_repair"]["repair_applied"]),
            "tier1_pass_rate": round(sum(1 for r in rows if r["post_repair"]["tier1_passed"]) / n, 4),
            "tier2_pass_rate": round(sum(1 for r in rows if r["post_repair"]["tier2_passed"]) / n, 4),
            "creative_feasible_rate": round(sum(1 for r in rows if r["post_repair"]["creative_feasible"]) / n, 4),
            "survival_feasible_rate": round(sum(1 for r in rows if r["post_repair"]["survival_feasible"]) / n, 4),
            "replay_exact_rate": round(sum(1 for r in rows if r["post_repair"]["replay_exact_match"]) / n, 4),
            "survival_replay_rate": round(sum(1 for r in rows if r["post_repair"]["survival_replay_feasible"]) / n, 4),
            "mean_quality_score": round(sum(r["post_repair"]["overall_quality"] for r in rows) / n, 4),
        },
        "roundtrip_rates": {
            "scope": "internal_exporter_parser_roundtrip_only_not_ingame_verified",
            "schem_roundtrip_rate": round(sum(1 for r in rows if r["roundtrip"]["schem_ok"]) / n, 4),
            "mcfunction_roundtrip_rate": round(sum(1 for r in rows if r["roundtrip"]["mcfunction_ok"]) / n, 4),
        },
        "diversity": {
            "mean_nn_d4_occ_iou": round(sum(nn_ious) / len(nn_ious), 4) if nn_ious else 0.0,
            "inter_sample_diversity": round(1.0 - (sum(nn_ious) / len(nn_ious)), 4) if nn_ious else 1.0,
        },
        "per_spec": rows,
    }

    if output_dir is not None and visual_items:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        render_contact_sheet(
            visual_items,
            out / f"{mode}_benchmark_samples.png",
            f"AMB V2 Phase 2 Benchmark Samples — {mode.upper()} Mode",
        )
    return summary


def run_phase2_benchmark(
    output_dir: str | Path,
    specs: Optional[List[BuildSpec]] = None,
) -> Dict[str, Any]:
    """Execute matched-condition Phase 2 benchmark across procedural and retrieval modes."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    auth_bank = build_authorized_fixture_bank()
    auth_dir = auth_bank.save_to_directory(out / "authorized_fixtures")

    proc_res = evaluate_mode("procedural", specs=specs, output_dir=out)
    retr_res = evaluate_mode("retrieval", specs=specs, output_dir=out, bank=auth_bank)

    report = {
        "benchmark_scope": "Phase 2 Matched-Condition Baseline Evaluation (Authorized Fixtures)",
        "authorized_fixture_dir": str(auth_dir),
        "authorized_fixture_count": len(auth_bank.items),
        "procedural": proc_res,
        "retrieval": retr_res,
    }
    report_path = out / "phase2_benchmark.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

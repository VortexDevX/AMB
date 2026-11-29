"""Command-line entrypoint for AMB V2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

from .baselines import (
    AuthorizedFixtureBank,
    THEMES,
    generate_procedural,
    generate_retrieval,
)
from .curate import AuditConfig, run_audit
from .eval import run_phase2_benchmark
from .export import (
    export_build_json,
    export_mcfunction,
    export_sponge_schem,
    render_construction_sequence,
    render_structure_views,
)
from .ingest import ResourceLimits, ingest_file
from .planner import plan_construction, verify_build_plan
from .schema import BuildSpec, CanonicalStructure
from .validate import VALID_PROFILES, validate_structure


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="amb.cli", description="AMB V2 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    # Phase 1: audit
    audit_p = sub.add_parser(
        "audit",
        help="Run non-destructive Phase 1 corpus ingestion, deduplication, splitting, and visual sampling.",
    )
    audit_p.add_argument("--input", type=Path, required=True, help="Directory of raw schematics")
    audit_p.add_argument("--output", type=Path, required=True, help="Output directory for manifests & samples")
    audit_p.add_argument("--seed", type=int, default=42, help="Deterministic split seed")
    audit_p.add_argument("--ml-max-axis", type=int, default=64, help="Max axis threshold reported as technically eligible")
    audit_p.add_argument("--max-axis", type=int, default=512, help="Hard ResourceLimits axis cap")
    audit_p.add_argument("--max-voxels", type=int, default=16_777_216, help="Hard ResourceLimits voxel volume cap")
    audit_p.add_argument("--no-save-npz", action="store_true", help="Do not cache trimmed CanonicalStructure .npz files")
    audit_p.add_argument("--no-renders", action="store_true", help="Skip matplotlib contact-sheet rendering")

    # Phase 2: generate (strictly independent modes)
    gen_p = sub.add_parser(
        "generate",
        help="Generate, validate, plan, replay, visualize, and export a structure cleanly in one mode.",
    )
    gen_p.add_argument("--mode", choices=("procedural", "retrieval"), required=True)
    gen_p.add_argument("--archetype", choices=("house", "tower", "pavilion", "bridge", "any"), default="house")
    gen_p.add_argument("--profile", choices=sorted(VALID_PROFILES), default=None)
    gen_p.add_argument("--theme", choices=sorted(THEMES), default="oak_cobble")
    gen_p.add_argument("--width", type=int, default=11)
    gen_p.add_argument("--height", type=int, default=9)
    gen_p.add_argument("--depth", type=int, default=11)
    gen_p.add_argument("--floors", type=int, default=1)
    gen_p.add_argument("--roof-style", choices=("gable", "pyramid", "flat", "crenellated"), default="gable")
    gen_p.add_argument("--seed", type=int, default=42)
    gen_p.add_argument("--feasibility", choices=("creative", "survival"), default="survival")
    gen_p.add_argument("--repair", action="store_true", help="Apply opt-in reversible RepairProposal edits")
    gen_p.add_argument("--fixture-dir", type=Path, default=None, help="Authorized retrieval fixture directory")
    gen_p.add_argument("--output", type=Path, required=True, help="Output directory for generated build artifacts")

    # Phase 2: validate
    val_p = sub.add_parser(
        "validate",
        help="Validate any schematic (.schem/.schematic/.litematic/.nbt/.npz) across Tier 1/2/3.",
    )
    val_p.add_argument("--input", type=Path, required=True)
    val_p.add_argument("--profile", choices=sorted(VALID_PROFILES), default="enclosed_building")
    val_p.add_argument("--repair", action="store_true", help="Apply reversible repairs and log post-repair metrics")
    val_p.add_argument("--output", type=Path, default=None, help="Optional directory to write validation JSON & repaired exports")

    # Phase 2: benchmark
    bench_p = sub.add_parser(
        "benchmark",
        help="Run reproducible matched-condition Phase 2 benchmark across procedural and retrieval modes.",
    )
    bench_p.add_argument("--output", type=Path, required=True, help="Directory for benchmark report & renders")

    return parser


def _default_profile_for_archetype(archetype: str) -> str:
    return {
        "pavilion": "open_pavilion",
        "bridge": "span_structure",
        "house": "enclosed_building",
        "tower": "enclosed_building",
    }.get(archetype, "enclosed_building")


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "audit":
        limits = ResourceLimits(
            max_axis_size=args.max_axis,
            max_voxels=args.max_voxels,
        )
        cfg = AuditConfig(
            input_dir=args.input,
            output_dir=args.output,
            limits=limits,
            seed=args.seed,
            ml_max_axis=args.ml_max_axis,
            save_npz=not args.no_save_npz,
            render_samples=not args.no_renders,
        )
        summary = run_audit(cfg)
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "generate":
        profile = args.profile or _default_profile_for_archetype(args.archetype)
        spec = BuildSpec(
            archetype=args.archetype,
            width=args.width,
            height=args.height,
            depth=args.depth,
            profile=profile,
            theme=args.theme,
            floors=args.floors,
            roof_style=args.roof_style,
            seed=args.seed,
            feasibility_mode=args.feasibility,
        )
        if args.mode == "procedural":
            raw_struct = generate_procedural(spec)
        else:
            bank = (
                AuthorizedFixtureBank.from_directory(args.fixture_dir)
                if args.fixture_dir is not None
                else None
            )
            raw_struct = generate_retrieval(spec, bank=bank)

        gen_id = str(raw_struct.provenance.get("generator_id", args.mode))
        raw_report = validate_structure(raw_struct, profile=profile, strict_modern_export=True)

        active_struct = raw_struct
        active_report = raw_report
        repair_applied = False
        if args.repair and not raw_report.repair_proposal.is_empty():
            active_struct = raw_report.repair_proposal.apply(raw_struct)
            active_report = validate_structure(active_struct, profile=profile, strict_modern_export=True)
            repair_applied = True

        plan = plan_construction(
            active_struct,
            feasibility_mode=args.feasibility,
            generator_mode=args.mode,
            generator_id=gen_id,
            repair_applied=repair_applied,
        )
        replay = verify_build_plan(plan, active_struct)

        out_dir = Path(args.output)
        out_dir.mkdir(parents=True, exist_ok=True)
        active_struct.save_npz(out_dir / "structure.npz")
        schem_p = export_sponge_schem(active_struct, out_dir / "structure.schem")
        mcf_p = export_mcfunction(plan, out_dir / "plan.mcfunction")
        json_p = export_build_json(active_struct, plan, active_report, out_dir / "bundle.json")
        views_p = render_structure_views(
            active_struct,
            out_dir / "views.png",
            title=f"{args.mode} | {gen_id} | {list(active_struct.shape)}",
        )
        seq_p = render_construction_sequence(
            active_struct,
            plan,
            out_dir / "sequence.png",
            title=f"Construction Sequence — {gen_id} ({len(plan.actions)} actions)",
        )

        result = {
            "spec": spec.to_dict(),
            "generator_mode": args.mode,
            "generator_id": gen_id,
            "repair_applied": repair_applied,
            "raw_validation": raw_report.to_dict(),
            "active_validation": active_report.to_dict(),
            "replay": replay,
            "artifacts": {
                "npz": str(out_dir / "structure.npz"),
                "schem": str(schem_p),
                "mcfunction": str(mcf_p),
                "bundle_json": str(json_p),
                "views_png": str(views_p),
                "sequence_png": str(seq_p),
            },
        }
        print(json.dumps(result, indent=2))
        return 0

    if args.command == "validate":
        inp = Path(args.input)
        raw_struct = (
            CanonicalStructure.load_npz(inp)
            if inp.suffix.lower() == ".npz"
            else ingest_file(inp)
        )
        raw_report = validate_structure(raw_struct, profile=args.profile)
        out: dict = {"input": str(inp), "raw_validation": raw_report.to_dict()}

        if args.repair and not raw_report.repair_proposal.is_empty():
            repaired = raw_report.repair_proposal.apply(raw_struct)
            post_report = validate_structure(repaired, profile=args.profile)
            out["post_repair_validation"] = post_report.to_dict()
            if args.output:
                od = Path(args.output)
                od.mkdir(parents=True, exist_ok=True)
                export_sponge_schem(repaired, od / "repaired.schem")
                out["repaired_schem"] = str(od / "repaired.schem")
        if args.output:
            od = Path(args.output)
            od.mkdir(parents=True, exist_ok=True)
            (od / "validation_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))
        return 0

    if args.command == "benchmark":
        report = run_phase2_benchmark(args.output)
        print(json.dumps(report, indent=2))
        return 0

    parser.error(f"Unknown command {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

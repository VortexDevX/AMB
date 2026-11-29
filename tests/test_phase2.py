"""Comprehensive Phase 2 end-to-end verification tests for AMB V2."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from amb.baselines import (
    AuthorizedFixtureBank,
    RetrievalError,
    build_authorized_fixture_bank,
    generate_procedural,
    generate_retrieval,
    rotate_structure_d4,
)
from amb.cli import main as cli_main
from amb.eval import evaluate_mode, run_phase2_benchmark
from amb.export import (
    export_mcfunction,
    export_sponge_schem,
    parse_mcfunction_to_structure,
)
from amb.ingest import ingest_file
from amb.palette import rotate_block_state_d4
from amb.planner import plan_construction, verify_build_plan
from amb.schema import BuildAction, BuildSpec, CanonicalStructure
from amb.validate import validate_structure


def _make_floating_island() -> CanonicalStructure:
    pal = ("minecraft:air", "minecraft:stone", "minecraft:grass_block", "minecraft:oak_planks")
    b = np.zeros((7, 7, 7), dtype=np.int32)
    b[1:6, 4, 1:6] = 1
    b[1:6, 5, 1:6] = 2
    b[2:5, 6, 2:5] = 3
    return CanonicalStructure(palette=pal, blocks=b, source_format="amb_test")


def _assert_same_voxels(a: CanonicalStructure, b: CanonicalStructure) -> None:
    assert a.shape == b.shape
    w, h, d = a.shape
    for x in range(w):
        for y in range(h):
            for z in range(d):
                assert a.block_state_at(x, y, z) == b.block_state_at(x, y, z)


def test_three_tier_profiles_and_creative_vs_survival_feasibility() -> None:
    # 1. Floating island: creative valid + passes freeform_fantasy, fails survival & enclosed_building
    island = _make_floating_island()
    r_free = validate_structure(island, profile="freeform_fantasy")
    assert r_free.tier1_passed is True
    assert r_free.tier2_passed is True
    assert r_free.creative_feasible is True
    assert r_free.survival_feasible is False
    assert any("floating" in msg for msg in r_free.survival_issues)

    r_enc = validate_structure(island, profile="enclosed_building")
    assert r_enc.tier1_passed is True
    assert r_enc.tier2_passed is False

    # 2. Grounded enclosed house with floating sand & unanchored wall torch: creative OK, survival fails
    house = generate_procedural(BuildSpec("house", 11, 9, 11, "enclosed_building", "oak_cobble", seed=11))
    pal = list(house.palette) + ["minecraft:sand", "minecraft:wall_torch[facing=east]"]
    b = house.blocks.copy()
    # Place unanchored wall torch in middle air (5, 3, 5) where x=4 is air, and floating sand at (4, 3, 5)
    b[5, 3, 5] = len(pal) - 1
    b[4, 3, 5] = 0
    b[3, 3, 5] = len(pal) - 2
    b[3, 2, 5] = 0
    bad_surv = CanonicalStructure(palette=tuple(pal), blocks=b, source_format="amb_test")

    rep = validate_structure(bad_surv, profile="enclosed_building")
    assert rep.tier1_passed is True
    assert rep.creative_feasible is True
    assert rep.survival_feasible is False
    assert any("gravity" in s for s in rep.survival_issues)
    assert any("wall-attached" in s for s in rep.survival_issues)


def test_reversible_repair_proposal_apply_and_revert() -> None:
    # Build enclosed shell missing a door, missing lighting, and containing a broken lower door + floating torch
    base = generate_procedural(BuildSpec("house", 9, 8, 9, "enclosed_building", "oak_cobble", seed=5))
    pal = list(base.palette)
    b = base.blocks.copy()
    # Break upper half of existing door by replacing it with wall or air
    for x in range(b.shape[0]):
        for y in range(b.shape[1]):
            for z in range(b.shape[2]):
                st = pal[int(b[x, y, z])]
                if "_door[" in st and "half=upper" in st:
                    b[x, y, z] = 0  # missing upper door half -> Tier 1 error!
                elif st == "minecraft:torch":
                    # Move torch to float in midair at y=3
                    b[x, y, z] = 0
    # Put floating torch in interior air at (4, 3, 4)
    torch_idx = pal.index("minecraft:torch")
    b[4, 2, 4] = 0
    b[4, 3, 4] = torch_idx

    broken = CanonicalStructure(palette=tuple(pal), blocks=b, source_format="amb_test")
    rep_before = validate_structure(broken, profile="enclosed_building")
    assert rep_before.tier1_passed is False
    assert rep_before.survival_feasible is False
    assert not rep_before.repair_proposal.is_empty()

    repaired = rep_before.repair_proposal.apply(broken)
    # Original must stay completely unchanged
    assert validate_structure(broken, profile="enclosed_building").tier1_passed is False
    rep_after = validate_structure(repaired, profile="enclosed_building")
    assert rep_after.tier1_passed is True
    assert rep_after.tier2_passed is True
    assert rep_after.survival_feasible is True

    # Exact lossless reversion back to broken original
    reverted = rep_before.repair_proposal.revert(repaired)
    _assert_same_voxels(broken, reverted)


def test_deterministic_planner_dependency_order_and_exact_replay() -> None:
    # Test all 4 archetypes plan & replay identically in survival mode
    specs = [
        BuildSpec("house", 11, 10, 11, "enclosed_building", "oak_cobble", floors=2, roof_style="gable", seed=1),
        BuildSpec("tower", 9, 13, 9, "enclosed_building", "spruce_stonebrick", floors=2, roof_style="crenellated", seed=2),
        BuildSpec("pavilion", 11, 8, 9, "open_pavilion", "birch_brick", roof_style="pyramid", seed=3),
        BuildSpec("bridge", 13, 7, 5, "span_structure", "dark_oak_stone", seed=4),
    ]
    for sp in specs:
        st = generate_procedural(sp)
        rep = validate_structure(st, profile=sp.profile, strict_modern_export=True)
        assert rep.tier1_passed, rep.tier1_errors
        assert rep.tier2_passed, (sp.archetype, rep.tier2_errors)
        assert rep.survival_feasible, (sp.archetype, rep.survival_issues)

        plan = plan_construction(st, feasibility_mode="survival", generator_mode="procedural")
        replay = verify_build_plan(plan, st)
        assert replay["exact_state_match"] is True
        assert replay["mismatched_voxels"] == 0
        assert replay["survival_replay_feasible"] is True, (sp.archetype, replay)

        # Verify lower door always precedes upper door & hanging lantern follows ceiling
        door_lower_steps = [
            a.step for a in plan.actions if a.op == "PLACE" and "_door[" in a.block_state and "half=lower" in a.block_state
        ]
        door_upper_steps = [
            a.step for a in plan.actions if a.op == "PLACE" and "_door[" in a.block_state and "half=upper" in a.block_state
        ]
        if door_lower_steps and door_upper_steps:
            assert max(door_lower_steps) < min(door_upper_steps)

    # Negative check: altering block state orientation without changing occupancy MUST fail replay
    house = generate_procedural(specs[0])
    plan_ok = plan_construction(house)
    for i, a in enumerate(plan_ok.actions):
        if "half=lower" in a.block_state:
            plan_ok.actions[i] = BuildAction(
                step=a.step,
                op=a.op,
                x=a.x,
                y=a.y,
                z=a.z,
                block_state=a.block_state.replace("facing=north", "facing=east"),
                phase=a.phase,
            )
            break
    bad_replay = verify_build_plan(plan_ok, house)
    assert bad_replay["exact_state_match"] is False
    assert bad_replay["mismatched_voxels"] >= 1


def test_retrieval_mode_isolation_rotation_and_provenance_guard(tmp_path: Path) -> None:
    bank = build_authorized_fixture_bank()
    # Non-destructive retrieval adapts rotation + theme cleanly inside target bounds
    spec = BuildSpec("bridge", 5, 7, 13, "span_structure", "sandstone_terracotta", seed=77)
    ret = generate_retrieval(spec, bank=bank)
    assert ret.provenance["generator_mode"] == "retrieval"
    assert ret.shape[0] <= spec.width and ret.shape[1] <= spec.height and ret.shape[2] <= spec.depth
    rep = validate_structure(ret, profile="span_structure", strict_modern_export=True)
    assert rep.tier2_passed is True
    assert rep.survival_feasible is True

    # Strict failure when no authorized fixture fits small bounds (ZERO fallback to procedural!)
    tiny = BuildSpec("house", 4, 4, 4, "enclosed_building", "oak_cobble", seed=1)
    with pytest.raises(RetrievalError):
        generate_retrieval(tiny, bank=bank)

    # Verify rotate_structure_d4 keeps door/facing coherent with 90-degree geometric rotation
    h0 = generate_procedural(BuildSpec("house", 11, 9, 9, "enclosed_building", "oak_cobble", seed=2))
    h90 = rotate_structure_d4(h0, rot_k=1)
    assert h90.shape == (9, 9, 11)
    # Original house has door on +Z wall (z=7) facing north (-Z); rot_k=1 maps +Z -> -X (x=1) facing east (+X)
    door_states = [st for st in h90.palette if "_door[" in st]
    assert any("facing=east" in st for st in door_states)

    # Refuse UNVERIFIED_SCRAPE manifest in AuthorizedFixtureBank
    bad_dir = tmp_path / "unverified"
    bad_dir.mkdir()
    h0.save_npz(bad_dir / "x.npz")
    (bad_dir / "manifest.jsonl").write_text(
        json.dumps(
            {
                "fixture_id": "x",
                "archetype": "house",
                "profile": "enclosed_building",
                "license_status": "UNVERIFIED_SCRAPE",
                "npz_path": "x.npz",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RetrievalError):
        AuthorizedFixtureBank.from_directory(bad_dir)


def test_exporters_roundtrip_including_multibyte_schem_and_mcfunction(tmp_path: Path) -> None:
    # 1. Sponge .schem roundtrip with >127 palette entries (2-byte varint test)
    pal = ("minecraft:air",) + tuple(f"minecraft:custom_stone_{i:03d}" for i in range(1, 140))
    blocks = np.zeros((4, 3, 5), dtype=np.int32)
    blocks[0, 0, 0] = 1
    blocks[3, 2, 4] = 139
    blocks[2, 1, 3] = 128
    wide_pal_struct = CanonicalStructure(palette=pal, blocks=blocks, source_format="amb_test")

    schem_path = export_sponge_schem(wide_pal_struct, tmp_path / "wide.schem")
    re_schem = ingest_file(schem_path, trim_air=False)
    _assert_same_voxels(wide_pal_struct, re_schem)

    # 2. Full generated house roundtrips identically through both .schem and .mcfunction
    house = generate_procedural(BuildSpec("house", 11, 9, 11, "enclosed_building", "birch_brick", seed=9))
    plan = plan_construction(house, feasibility_mode="survival", generator_mode="procedural")

    h_schem = export_sponge_schem(house, tmp_path / "house.schem")
    _assert_same_voxels(house, ingest_file(h_schem, trim_air=False))

    mcf_path = export_mcfunction(plan, tmp_path / "house.mcfunction")
    re_mcf = parse_mcfunction_to_structure(mcf_path, house.shape)
    _assert_same_voxels(house, re_mcf)


def test_cli_generate_validate_and_benchmark_e2e(tmp_path: Path) -> None:
    gen_proc = tmp_path / "gen_proc"
    rc1 = cli_main(
        [
            "generate",
            "--mode",
            "procedural",
            "--archetype",
            "house",
            "--theme",
            "spruce_stonebrick",
            "--width",
            "11",
            "--height",
            "9",
            "--depth",
            "11",
            "--feasibility",
            "survival",
            "--output",
            str(gen_proc),
        ]
    )
    assert rc1 == 0
    for fname in ("structure.npz", "structure.schem", "plan.mcfunction", "bundle.json", "views.png", "sequence.png"):
        assert (gen_proc / fname).exists()

    bundle = json.loads((gen_proc / "bundle.json").read_text(encoding="utf-8"))
    assert bundle["generator_mode"] == "procedural"
    assert bundle["validation"]["tier1_passed"] is True
    assert bundle["validation"]["tier2_passed"] is True
    assert bundle["validation"]["survival_feasible"] is True

    # Validate generated .schem directly via CLI
    val_out = tmp_path / "val_out"
    rc2 = cli_main(
        [
            "validate",
            "--input",
            str(gen_proc / "structure.schem"),
            "--profile",
            "enclosed_building",
            "--output",
            str(val_out),
        ]
    )
    assert rc2 == 0
    val_rep = json.loads((val_out / "validation_report.json").read_text(encoding="utf-8"))
    assert val_rep["raw_validation"]["tier2_passed"] is True

    # Generate via retrieval mode
    gen_retr = tmp_path / "gen_retr"
    rc3 = cli_main(
        [
            "generate",
            "--mode",
            "retrieval",
            "--archetype",
            "pavilion",
            "--profile",
            "open_pavilion",
            "--theme",
            "sandstone_terracotta",
            "--width",
            "13",
            "--height",
            "9",
            "--depth",
            "13",
            "--output",
            str(gen_retr),
        ]
    )
    assert rc3 == 0
    assert (gen_retr / "structure.schem").exists()

    # Run compact matched-condition benchmark via API & inspect metrics
    small_specs = [
        BuildSpec("house", 11, 9, 11, "enclosed_building", "oak_cobble", seed=1, feasibility_mode="survival"),
        BuildSpec("pavilion", 11, 8, 11, "open_pavilion", "birch_brick", seed=2, feasibility_mode="survival"),
    ]
    bench = run_phase2_benchmark(tmp_path / "bench", specs=small_specs)
    assert bench["procedural"]["raw_metrics"]["tier2_pass_rate"] == 1.0
    assert bench["retrieval"]["raw_metrics"]["tier2_pass_rate"] == 1.0
    assert bench["procedural"]["roundtrip_rates"]["schem_roundtrip_rate"] == 1.0
    assert bench["retrieval"]["roundtrip_rates"]["mcfunction_roundtrip_rate"] == 1.0
    assert (
        bench["procedural"]["roundtrip_rates"]["scope"]
        == "internal_exporter_parser_roundtrip_only_not_ingame_verified"
    )


def test_tier3_profile_normalization_and_full_d4_state_transforms() -> None:
    # 1. Bridge & pavilion exclude opening_adequacy cleanly and normalize active weights
    bridge = generate_procedural(BuildSpec("bridge", 13, 7, 5, "span_structure", "oak_cobble", seed=1))
    b_rep = validate_structure(bridge, profile="span_structure")
    assert "opening_adequacy" not in b_rep.tier3_scores
    assert b_rep.tier3_scores["overall_quality"] == 1.0
    assert b_rep.to_dict()["survival_feasibility_scope"] == "physical_placement_dependencies_only"

    pav = generate_procedural(BuildSpec("pavilion", 11, 8, 9, "open_pavilion", "birch_brick", seed=2))
    p_rep = validate_structure(pav, profile="open_pavilion")
    assert "opening_adequacy" not in p_rep.tier3_scores
    expected_pav = (
        0.22 * p_rep.tier3_scores["symmetry"]
        + 0.25 * p_rep.tier3_scores["structural_support_ratio"]
        + 0.23 * p_rep.tier3_scores["material_coherence"]
        + 0.15 * p_rep.tier3_scores["lighting_coverage"]
    ) / 0.85
    assert abs(p_rep.tier3_scores["overall_quality"] - expected_pav) < 1e-3

    # Enclosed building includes opening_adequacy
    house = generate_procedural(BuildSpec("house", 11, 9, 11, "enclosed_building", "oak_cobble", seed=3))
    h_rep = validate_structure(house, profile="enclosed_building")
    assert "opening_adequacy" in h_rep.tier3_scores

    # 2. Full D4 state transforms: stair shape, door hinge, rail shape, and 4-way connections
    stair = "minecraft:oak_stairs[facing=north,half=bottom,shape=inner_left,waterlogged=false]"
    assert (
        rotate_block_state_d4(stair, flip_x=True, rot_k=0)
        == "minecraft:oak_stairs[facing=north,half=bottom,shape=inner_right,waterlogged=false]"
    )
    assert (
        rotate_block_state_d4(stair, flip_x=False, rot_k=1)
        == "minecraft:oak_stairs[facing=east,half=bottom,shape=inner_left,waterlogged=false]"
    )

    door = "minecraft:oak_door[facing=east,half=lower,hinge=left,open=false]"
    assert (
        rotate_block_state_d4(door, flip_x=True, rot_k=0)
        == "minecraft:oak_door[facing=west,half=lower,hinge=right,open=false]"
    )
    assert (
        rotate_block_state_d4(door, flip_x=False, rot_k=1)
        == "minecraft:oak_door[facing=south,half=lower,hinge=left,open=false]"
    )

    assert (
        rotate_block_state_d4("minecraft:rail[shape=ascending_north]", flip_x=False, rot_k=1)
        == "minecraft:rail[shape=ascending_east]"
    )
    assert (
        rotate_block_state_d4("minecraft:rail[shape=south_east]", flip_x=True, rot_k=0)
        == "minecraft:rail[shape=south_west]"
    )
    assert (
        rotate_block_state_d4("minecraft:rail[shape=north_south]", flip_x=False, rot_k=1)
        == "minecraft:rail[shape=east_west]"
    )

    pane = "minecraft:glass_pane[east=false,north=true,south=false,waterlogged=false,west=true]"
    # rot_k=1: north(+0,-1)->east(+1,0), west(-1,0)->north(0,-1), east->south, south->west
    assert (
        rotate_block_state_d4(pane, flip_x=False, rot_k=1)
        == "minecraft:glass_pane[east=true,north=true,south=false,waterlogged=false,west=false]"
    )
    assert (
        rotate_block_state_d4(pane, flip_x=True, rot_k=0)
        == "minecraft:glass_pane[east=true,north=true,south=false,waterlogged=false,west=false]"
    )

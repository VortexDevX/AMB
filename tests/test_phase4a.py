"""Comprehensive Phase 4A tests: deterministic realization, localized repairs, ML CLI, and independent export roundtrips."""

from __future__ import annotations

from pathlib import Path

import litemapy
import nbtlib
import numpy as np
import pytest

from amb import cli
from amb.baselines import GenerationError, THEMES, ThemePalette
from amb.eval import _structures_identical
from amb.export import (
    export_litematic,
    export_mcfunction,
    export_sponge_schem,
    parse_mcfunction_to_structure,
    render_multi_style_comparison,
)
from amb.ingest import ingest_file
from amb.ml import (
    DEFAULT_B4_CHECKPOINT,
    MATERIAL_VARIANTS,
    CompositionalSpec,
    realize_ml_structure,
    realize_semantic_blueprint,
    render_compositional_roles,
    validate_semantic_blueprint,
)
from amb.palette import format_block_state, parse_block_state, rotate_block_state_d4
from amb.planner import plan_construction, verify_build_plan
from amb.schema import BuildSpec, SemanticRole
from amb.validate import analyze_disconnected_fragments, validate_structure


def _make_rich_blueprint() -> np.ndarray:
    """Construct a multi-role blueprint exercising stairs, corner roofs, panes, doors, pillars, and lights."""
    F = int(SemanticRole.FOUNDATION)
    FL = int(SemanticRole.FLOOR)
    W = int(SemanticRole.WALL)
    P = int(SemanticRole.PILLAR)
    R = int(SemanticRole.ROOF)
    WN = int(SemanticRole.WINDOW)
    D = int(SemanticRole.DOOR)
    S = int(SemanticRole.STAIR)
    DC = int(SemanticRole.DECOR)

    g = np.zeros((11, 10, 11), dtype=np.uint8)
    # Ground floor y=0
    g[1:10, 0, 1:10] = FL
    g[1:10, 0, 1] = F
    g[1:10, 0, 9] = F
    g[1, 0, 1:10] = F
    g[9, 0, 1:10] = F

    # Walls y=1..4 + corner pillars
    for y in range(1, 5):
        g[1:10, y, 1] = W
        g[1:10, y, 9] = W
        g[1, y, 1:10] = W
        g[9, y, 1:10] = W
        for px in (1, 9):
            for pz in (1, 9):
                g[px, y, pz] = P

    # Double entrance doors on south wall (z=9) and single door on east wall (x=9)
    g[4:6, 1:3, 9] = D
    g[9, 1:3, 5] = D

    # Paired horizontal windows (pane connectivity test) and single window
    g[3, 2, 1] = WN
    g[4, 2, 1] = WN
    g[7, 2, 1] = WN

    # Floor & hanging lights
    g[3, 1, 7] = DC
    g[7, 4, 7] = DC  # below roof y=5

    # Horizontal beam pillar at top y=4 interior anchored to east wall (x=9)
    g[4:9, 4, 3] = P

    # Interior staircase running east -> west on masonry support then turning south at landing
    g[4, 1, 5] = W
    g[5, 1:3, 5] = W
    g[3, 1, 5] = S
    g[4, 2, 5] = S
    g[5, 3, 5] = S
    g[5, 3, 6] = S

    # Pyramid stepped roof y=5..8 (exercises straight stairs, outer corners, and ridge slab/solid cap)
    for step in range(4):
        ry = 5 + step
        x0, x1 = 1 + step, 9 - step
        z0, z1 = 1 + step, 9 - step
        g[x0 : x1 + 1, ry, z0 : z1 + 1] = R
    return g


def test_realizer_corner_roofs_doors_panes_pillars_and_d4_equivariance() -> None:
    roles = _make_rich_blueprint()
    st = realize_semantic_blueprint(roles, theme_name="oak_cobble", crop_air=False)
    rep = validate_structure(st, profile="enclosed_building", strict_modern_export=True)
    assert rep.tier1_passed is True, rep.tier1_errors
    assert rep.tier2_passed is True, rep.tier2_errors
    assert rep.survival_feasible is True, rep.survival_issues

    # Exact geometry preservation
    assert np.array_equal(st.blocks > 0, roles > 0)

    # Outer pyramid corners at y=5 should emit outer_* stair shape
    b_nw, p_nw = parse_block_state(st.block_state_at(1, 5, 1))
    assert b_nw.endswith("_stairs")
    assert p_nw.get("shape", "").startswith("outer_")

    # Double doors should receive opposite left/right hinges with identical facing
    _, p_dl = parse_block_state(st.block_state_at(4, 1, 9))
    _, p_dr = parse_block_state(st.block_state_at(5, 1, 9))
    _, p_du = parse_block_state(st.block_state_at(4, 2, 9))
    assert p_dl["half"] == "lower" and p_du["half"] == "upper"
    assert p_dl["facing"] == p_du["facing"]
    assert p_dl["hinge"] == p_du["hinge"]
    assert {p_dl["hinge"], p_dr["hinge"]} == {"left", "right"}

    # Connected glass pane between two adjacent windows + wall
    b_win, p_win = parse_block_state(st.block_state_at(3, 2, 1))
    assert b_win == "minecraft:glass_pane"
    assert p_win["west"] == "true" and p_win["east"] == "true"
    assert p_win["north"] == "false" and p_win["south"] == "false"

    # Horizontal pillar beam should get axis=x while corner post keeps axis=y
    assert st.block_state_at(5, 4, 3) == "minecraft:oak_log[axis=x]"
    assert st.block_state_at(1, 2, 1) == "minecraft:oak_log[axis=y]"

    # Floor torch vs ceiling-hung lantern
    assert st.block_state_at(3, 1, 7) == "minecraft:torch"
    assert st.block_state_at(7, 4, 7) == "minecraft:lantern[hanging=true]"

    # Proper D4 rotation equivariance check (np.rot90(k=1, axes=(0,2)) maps (x,y,z) -> (D-1-z, y, x))
    rot_roles = np.rot90(roles, k=1, axes=(0, 2)).copy()
    st_rot = realize_semantic_blueprint(rot_roles, theme_name="oak_cobble", crop_air=False)
    d_dim = roles.shape[2]
    for x in range(roles.shape[0]):
        for y in range(roles.shape[1]):
            for z in range(roles.shape[2]):
                rx, rz = d_dim - 1 - z, x
                expected_rot = rotate_block_state_d4(st.block_state_at(x, y, z), flip_x=False, rot_k=1)
                assert st_rot.block_state_at(rx, y, rz) == expected_rot, (
                    f"D4 mismatch at {(x,y,z)} -> {(rx,y,rz)}: "
                    f"{st_rot.block_state_at(rx, y, rz)} != {expected_rot}"
                )


def test_unknown_and_invalid_roles_are_not_coerced() -> None:
    roles = _make_rich_blueprint()
    roles[5, 2, 5] = int(SemanticRole.UNKNOWN)
    roles[6, 2, 5] = 99

    sem_val = validate_semantic_blueprint(roles, profile="enclosed_building")
    assert sem_val["unknown_role_voxels"] == 2
    assert sem_val["semantic_tier2_passed"] is False

    st = realize_semantic_blueprint(roles, theme_name="oak_cobble", crop_air=False)
    assert "unknown:semantic_role" in st.palette
    assert "unknown:semantic_role_99" in st.palette
    assert "minecraft:stone" not in st.palette
    assert st.conversion_warnings.get("unknown_semantic_voxels") == 2

    rep_strict = validate_structure(st, profile="enclosed_building", strict_modern_export=True)
    assert rep_strict.tier1_passed is False
    assert any("unknown:" in err for err in rep_strict.tier1_errors)

    with pytest.raises(ValueError, match="unmapped"):
        export_litematic(st, Path("unused_never_written.litematic"))


def test_semantic_and_realized_tier2_alignment() -> None:
    """Semantic validation matches validate_structure Tier-2 across open entrances & sealed boxes."""
    roles_open = _make_rich_blueprint()
    # Replace DOOR voxels with 2-high open ground doorway + single upper wall above
    roles_open[roles_open == int(SemanticRole.DOOR)] = int(SemanticRole.AIR)
    sem_open = validate_semantic_blueprint(roles_open, profile="enclosed_building")
    real_open = validate_structure(
        realize_semantic_blueprint(roles_open, crop_air=True),
        profile="enclosed_building",
        strict_modern_export=True,
    )
    assert sem_open["paired_door_columns"] == 0
    assert sem_open["has_open_entrance"] is True
    assert sem_open["semantic_tier2_passed"] is True
    assert real_open.tier2_passed is True

    # Seal every perimeter entrance with solid wall -> BOTH must fail consistently
    roles_sealed = roles_open.copy()
    roles_sealed[4:6, 1:3, 9] = int(SemanticRole.WALL)
    roles_sealed[9, 1:3, 5] = int(SemanticRole.WALL)
    sem_sealed = validate_semantic_blueprint(roles_sealed, profile="enclosed_building")
    real_sealed = validate_structure(
        realize_semantic_blueprint(roles_sealed, crop_air=True),
        profile="enclosed_building",
        strict_modern_export=True,
    )
    assert sem_sealed["semantic_tier2_passed"] is False
    assert real_sealed.tier2_passed is False

    # Broken 1x1 door voxel -> BOTH must fail cleanly
    roles_broken = roles_sealed.copy()
    roles_broken[9, 1, 5] = int(SemanticRole.DOOR)
    sem_broken = validate_semantic_blueprint(roles_broken, profile="enclosed_building")
    real_broken = validate_structure(
        realize_semantic_blueprint(roles_broken, crop_air=True),
        profile="enclosed_building",
        strict_modern_export=True,
    )
    assert sem_broken["broken_door_voxels"] == 1
    assert sem_broken["semantic_tier2_passed"] is False
    assert real_broken.tier1_passed is False
    assert real_broken.tier2_passed is False


def test_themes_variants_custom_palette_and_determinism(tmp_path: Path) -> None:
    sp = CompositionalSpec(
        "l_shape", "gable_z", 2, "porch", 13, 12, 13, "enclosed_building",
        seed=5, door_offset=0, window_stride=2, window_phase=0,
    )
    roles = render_compositional_roles(sp)

    realized_styles: dict[str, object] = {}
    for tname in THEMES:
        s1 = realize_semantic_blueprint(roles, theme_name=tname, seed=77, material_variant="canonical")
        s2 = realize_semantic_blueprint(roles, theme_name=tname, seed=77, material_variant="canonical")
        assert s1.palette == s2.palette
        assert np.array_equal(s1.blocks, s2.blocks)
        assert np.array_equal(s1.blocks > 0, _structures_identical_crop(roles))

        rep = validate_structure(s1, profile="enclosed_building", strict_modern_export=True)
        assert rep.tier1_passed is True, rep.tier1_errors
        assert rep.tier2_passed is True, rep.tier2_errors
        realized_styles[tname] = s1

    # Distinct materials across themes while maintaining identical occupancy
    shapes = {s.shape for s in realized_styles.values()}  # type: ignore[attr-defined]
    assert len(shapes) == 1
    palettes = {tuple(sorted(s.palette)) for s in realized_styles.values()}  # type: ignore[attr-defined]
    assert len(palettes) == len(THEMES)

    # Material variants within the same theme remain deterministic & preserve geometry
    var_pals = set()
    for var in MATERIAL_VARIANTS:
        sv1 = realize_semantic_blueprint(roles, theme_name="spruce_stonebrick", seed=19, material_variant=var)
        sv2 = realize_semantic_blueprint(roles, theme_name="spruce_stonebrick", seed=19, material_variant=var)
        assert np.array_equal(sv1.blocks, sv2.blocks)
        assert np.array_equal(sv1.blocks > 0, realized_styles["spruce_stonebrick"].blocks > 0)  # type: ignore[attr-defined]
        assert validate_structure(sv1, profile="enclosed_building", strict_modern_export=True).tier2_passed is True
        var_pals.add(sv1.palette)
    assert len(var_pals) >= 3

    # Custom ThemePalette dictionary override works deterministically
    custom_st = realize_semantic_blueprint(
        roles,
        theme_name="oak_cobble",
        palette={"wall": "minecraft:deepslate_bricks", "window": "minecraft:cyan_stained_glass_pane"},
    )
    assert "minecraft:deepslate_bricks" in custom_st.palette
    assert any(st.startswith("minecraft:cyan_stained_glass_pane[") for st in custom_st.palette)

    # Render multi-style comparison works cleanly
    cmp_png = render_multi_style_comparison(
        roles,
        {k: realized_styles[k] for k in ("oak_cobble", "sandstone_terracotta", "quartz_prismarine", "dark_oak_stone")},  # type: ignore[misc]
        tmp_path / "styles.png",
    )
    assert cmp_png.exists() and cmp_png.stat().st_size > 1000


def _structures_identical_crop(roles: np.ndarray) -> np.ndarray:
    coords = np.argwhere(roles != int(SemanticRole.AIR))
    mins, maxs = coords.min(axis=0), coords.max(axis=0)
    return roles[mins[0] : maxs[0] + 1, mins[1] : maxs[1] + 1, mins[2] : maxs[2] + 1] > 0


def test_localized_floating_fragment_repairs_and_safety_bounds() -> None:
    roles = _make_rich_blueprint()
    # Add 1-voxel diagonal eave speck AND 2-voxel floating stray artifact
    g_tiny = np.pad(roles, ((1, 1), (0, 2), (1, 1)), mode="constant")
    g_tiny[1, 8, 1] = int(SemanticRole.PILLAR)   # diagonally floating outer speck
    g_tiny[0, 5, 0] = int(SemanticRole.STAIR)    # completely isolated 2-voxel artifact
    g_tiny[0, 6, 0] = int(SemanticRole.STAIR)

    st_raw = realize_semantic_blueprint(g_tiny, theme_name="oak_cobble", crop_air=False)
    rep_raw = validate_structure(st_raw, profile="enclosed_building", strict_modern_export=True)
    assert rep_raw.tier1_passed is True
    assert rep_raw.tier2_passed is False
    assert rep_raw.survival_feasible is False

    prop = rep_raw.repair_proposal
    assert not prop.is_empty()
    assert all(e.rule_id == "FLOATING_FRAGMENT_PRUNE" for e in prop.edits)
    assert len(prop.edits) == 3

    st_rep = prop.apply(st_raw)
    rep_post = validate_structure(st_rep, profile="enclosed_building", strict_modern_export=True)
    assert rep_post.tier1_passed is True
    assert rep_post.tier2_passed is True
    assert rep_post.survival_feasible is True

    # Exact lossless reversibility
    st_rev = prop.revert(st_rep)
    assert st_rev.palette == st_raw.palette
    assert np.array_equal(st_rev.blocks, st_raw.blocks)

    # Large floating roof detachment (> 4 voxels / > 2% mass) MUST NOT be silently repaired
    g_collapse = np.pad(roles, ((1, 1), (0, 4), (1, 1)), mode="constant")
    g_collapse[3:8, 12, 3:8] = int(SemanticRole.ROOF)  # 25-block floating platform
    st_col = realize_semantic_blueprint(g_collapse, theme_name="oak_cobble", crop_air=False)
    rep_col = validate_structure(st_col, profile="enclosed_building")
    assert rep_col.tier2_passed is False
    assert not any(e.rule_id == "FLOATING_FRAGMENT_PRUNE" for e in rep_col.repair_proposal.edits)


def test_independent_export_roundtrips_and_ml_cli(tmp_path: Path) -> None:
    if not DEFAULT_B4_CHECKPOINT.exists():
        pytest.skip("Frozen B4 checkpoint not present in workspace")

    # Isolated ML mode must reject unsupported span/bridge archetype without fallback
    with pytest.raises(GenerationError, match="does not support archetype"):
        realize_ml_structure(
            BuildSpec(archetype="bridge", width=11, height=7, depth=7, profile="span_structure")
        )

    out_dir = tmp_path / "cli_ml_out"
    rc = cli.main(
        [
            "generate",
            "--mode",
            "ml",
            "--archetype",
            "l_shape",
            "--roof-style",
            "gable_z",
            "--floors",
            "2",
            "--theme",
            "quartz_prismarine",
            "--material-variant",
            "accented",
            "--repair",
            "--output",
            str(out_dir),
        ]
    )
    assert rc == 0
    for fname in (
        "structure.npz",
        "structure.schem",
        "structure.litematic",
        "plan.mcfunction",
        "bundle.json",
        "views.png",
        "sequence.png",
    ):
        assert (out_dir / fname).exists(), f"Missing artifact {fname}"

    struct = ingest_file(out_dir / "structure.schem")
    # Independent litemapy readers verify both .schem and .litematic bit-for-bit
    schem_nbt = nbtlib.load(str(out_dir / "structure.schem"), gzipped=True)
    sp_reg, _ = litemapy.Region.from_sponge_nbt(schem_nbt)
    lt_schem = litemapy.Schematic.load(str(out_dir / "structure.litematic"))
    lt_reg = next(iter(lt_schem.regions.values()))

    w, h, d = struct.shape
    assert (sp_reg.width, sp_reg.height, sp_reg.length) == (w, h, d)
    assert (lt_reg.width, lt_reg.height, lt_reg.length) == (w, h, d)
    for x in range(w):
        for y in range(h):
            for z in range(d):
                exp_b, exp_p = parse_block_state(struct.block_state_at(x, y, z))
                sb = sp_reg[x, y, z]
                lb = lt_reg[x, y, z]
                assert sb.id == exp_b and dict(sb.properties()) == exp_p
                assert lb.id == exp_b and dict(lb.properties()) == exp_p

    # Exact replay and mcfunction state parity
    plan = plan_construction(struct, feasibility_mode="survival", generator_mode="ml")
    assert verify_build_plan(plan, struct)["exact_state_match"] is True
    mcf_struct = parse_mcfunction_to_structure(out_dir / "plan.mcfunction", struct.shape)
    assert _structures_identical(struct, mcf_struct)

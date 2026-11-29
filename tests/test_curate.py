"""Unit and integration tests for AMB V2 Phase 1 curation, deduplication, and splits."""

from __future__ import annotations

import gzip
import io
import json
from pathlib import Path

import litemapy
import nbtlib
import numpy as np
from nbtlib.tag import ByteArray, Compound, Int, List, Short, String

from amb.cli import main as cli_main
from amb.curate import (
    AuditConfig,
    assign_family_clusters,
    assign_leak_free_splits,
    compute_dihedral_hashes,
    run_audit,
    strip_terrain_base,
)
from amb.palette import project_semantic_view
from amb.schema import CanonicalStructure


def _make_asymmetric_house_arrays(
    seed_offset: int = 0,
    with_dirt_pedestal: int = 0,
) -> tuple[tuple[str, ...], np.ndarray]:
    """Create a recognizable asymmetric L-shaped cottage (X=7, Y=5+pad, Z=6)."""
    palette = (
        "minecraft:air",
        "minecraft:cobblestone",
        "minecraft:oak_planks" if seed_offset == 0 else "minecraft:spruce_planks",
        "minecraft:oak_log[axis=y]",
        "minecraft:glass",
        "minecraft:bricks",
        "minecraft:oak_door[facing=south,half=lower]",
        "minecraft:oak_door[facing=south,half=upper]",
        "minecraft:grass_block",
        "minecraft:dirt",
    )
    w, h, d = 7, 5 + with_dirt_pedestal, 6
    b = np.zeros((w, h, d), dtype=np.int32)
    if with_dirt_pedestal > 0:
        for y in range(with_dirt_pedestal - 1):
            b[:, y, :] = 9  # dirt
        b[:, with_dirt_pedestal - 1, :] = 8  # grass_block

    y0 = with_dirt_pedestal
    # Foundation cobblestone floor
    b[0:6, y0, 0:5] = 1
    b[4:7, y0, 3:6] = 1
    # Walls + corner pillars (asymmetric wing)
    for y in (y0 + 1, y0 + 2, y0 + 3):
        b[0:6, y, 0] = 2
        b[0, y, 0:5] = 2
        b[5, y, 0:4] = 2
        b[0:5, y, 4] = 2
        b[4:7, y, 5] = 2
        b[6, y, 3:6] = 2
        b[0, y, 0] = 3
        b[5, y, 0] = 3
        b[6, y, 5] = 3
    # Windows & door
    b[2, y0 + 2, 0] = 4
    b[0, y0 + 2, 2] = 4
    b[2, y0 + 1, 4] = 6
    b[2, y0 + 2, 4] = 7
    # Pitched roof
    b[0:6, y0 + 4, 0:5] = 5
    b[1:5, y0 + 4, 1:4] = 5
    return palette, b


def _transform_struct(struct: CanonicalStructure, flip_x: bool, rot_k: int) -> CanonicalStructure:
    blocks = struct.blocks.copy()
    if flip_x:
        blocks = np.flip(blocks, axis=0)
    blocks = np.rot90(blocks, k=rot_k, axes=(0, 2)).copy()
    return CanonicalStructure(
        palette=struct.palette,
        blocks=blocks,
        source_format=struct.source_format,
    )


def test_dihedral_hashes_invariant_across_all_8_symmetries() -> None:
    pal, arr = _make_asymmetric_house_arrays()
    base = CanonicalStructure(palette=pal, blocks=arr, source_format="mcedit")
    sv_base = project_semantic_view(base)
    e0, rm0 = compute_dihedral_hashes(base, sv_base)

    for flip in (False, True):
        for k in range(4):
            tr = _transform_struct(base, flip_x=flip, rot_k=k)
            e_t, rm_t = compute_dihedral_hashes(tr, project_semantic_view(tr))
            assert e_t == e0
            assert rm_t == rm0

    # Shuffled palette order should still yield identical exact D4 hash
    shuffled_pal = (pal[0], pal[5], pal[1], pal[4], pal[2], pal[7], pal[6], pal[3], pal[8], pal[9])
    idx_map = np.array([shuffled_pal.index(st) for st in pal], dtype=np.int32)
    reindexed = CanonicalStructure(
        palette=shuffled_pal, blocks=idx_map[arr], source_format="sponge_v2"
    )
    e_re, rm_re = compute_dihedral_hashes(reindexed, project_semantic_view(reindexed))
    assert e_re == e0
    assert rm_re == rm0

    # Structurally different shape/wood swap changes exact hash (spruce vs oak), keeps role+mat hash!
    pal2, arr2 = _make_asymmetric_house_arrays(seed_offset=1)
    variant = CanonicalStructure(palette=pal2, blocks=arr2, source_format="sponge_v2")
    e_var, rm_var = compute_dihedral_hashes(variant, project_semantic_view(variant))
    assert e_var != e0
    assert rm_var == rm0


def test_dihedral_hashes_uint16_boundary_and_uint32_path() -> None:
    """Verify sorted-palette rank mapping never overflows uint16 and switches cleanly to uint32."""
    # Exact uint16 threshold (65,535 entries -> ranks 0..65534)
    pal_u16 = ("minecraft:air",) + tuple(f"minecraft:b_{i:05d}" for i in range(1, 65535))
    assert len(pal_u16) == 65535
    blocks = np.array([[[0, 65534], [1, 32768]]], dtype=np.int32)
    s_u16 = CanonicalStructure(palette=pal_u16, blocks=blocks, source_format="sponge_v2")
    e_u16, rm_u16 = compute_dihedral_hashes(s_u16, project_semantic_view(s_u16))

    # Above threshold (65,540 entries -> uses uint32 ranks without truncation)
    pal_u32 = pal_u16 + tuple(f"minecraft:b_{i:05d}" for i in range(65535, 65540))
    blocks_hi = np.array([[[0, 65539], [1, 32768]]], dtype=np.int32)
    s_u32 = CanonicalStructure(palette=pal_u32, blocks=blocks_hi, source_format="sponge_v2")
    e_u32, _ = compute_dihedral_hashes(s_u32, project_semantic_view(s_u32))

    # Compare 65539 vs (65539 & 0xFFFF = 3) -> must differ cleanly!
    blocks_mod = np.array([[[0, 3], [1, 32768]]], dtype=np.int32)
    s_mod = CanonicalStructure(palette=pal_u32, blocks=blocks_mod, source_format="sponge_v2")
    e_mod, _ = compute_dihedral_hashes(s_mod, project_semantic_view(s_mod))
    assert e_u32 != e_mod
    assert e_u16 != e_u32
    assert len(rm_u16) == 20


def test_strip_terrain_base_preserves_building() -> None:
    pal_pad, arr_pad = _make_asymmetric_house_arrays(with_dirt_pedestal=3)
    padded = CanonicalStructure(palette=pal_pad, blocks=arr_pad, source_format="mcedit")
    stripped, sv_s, layers = strip_terrain_base(padded, project_semantic_view(padded))
    assert layers == 3
    assert stripped.shape == (7, 5, 6)
    assert stripped.conversion_warnings.get("terrain_base_layers_stripped") == 3
    # Ground cobblestone foundation & door still intact
    assert stripped.block_state_at(0, 0, 0) == "minecraft:cobblestone"
    assert "oak_door" in stripped.block_state_at(2, 1, 4)


def test_family_clustering_and_leak_free_splits() -> None:
    records = []
    # Create 12 unique houses + duplicate/rotated members inside families 0 and 1
    for i in range(12):
        fam_ed4 = f"exact_{i // 1}" if i >= 2 else f"exact_{i}"
        # Put items 12, 13 inside family of item 0 via shared D4 hash / md5
        records.append(
            {
                "relpath": f"house_{i:02d}.schematic",
                "raw_md5": f"md5_{i:02d}",
                "exact_d4_hash": fam_ed4,
                "role_mat_d4_hash": f"rm_{i:02d}",
                "stripped_non_air": 120,
                "stripped_arch_count": 100 + i,
                "stripped_unknown_frac": 0.0,
                "tier1_valid": True,
                "is_clean_architectural": True,
                "source_format": "mcedit" if i % 2 == 0 else "sponge_v2",
                "max_dim": 16 + i * 2,
                "fits_32": (16 + i * 2) <= 32,
                "fits_48": (16 + i * 2) <= 48,
                "fits_64": (16 + i * 2) <= 64,
            }
        )
    # Add rotated clone of house_00 (different md5, same role_mat_d4_hash) and exact clone of house_01
    records.append(
        {
            "relpath": "house_00_rot90.schem",
            "raw_md5": "md5_rot",
            "exact_d4_hash": "exact_other",
            "role_mat_d4_hash": "rm_00",
            "stripped_non_air": 120,
            "stripped_arch_count": 90,
            "stripped_unknown_frac": 0.0,
            "tier1_valid": True,
            "is_clean_architectural": True,
            "source_format": "sponge_v2",
            "max_dim": 16,
            "fits_32": True,
            "fits_48": True,
            "fits_64": True,
        }
    )
    records.append(
        {
            "relpath": "house_01_dup.schematic",
            "raw_md5": "md5_01",
            "exact_d4_hash": "exact_1",
            "role_mat_d4_hash": "rm_01",
            "stripped_non_air": 120,
            "stripped_arch_count": 101,
            "stripped_unknown_frac": 0.0,
            "tier1_valid": True,
            "is_clean_architectural": True,
            "source_format": "mcedit",
            "max_dim": 18,
            "fits_32": True,
            "fits_48": True,
            "fits_64": True,
        }
    )

    dedup = assign_family_clusters(records)
    assert dedup["unique_families"] == 12
    assert records[0]["structure_family_id"] == records[12]["structure_family_id"]
    assert records[1]["structure_family_id"] == records[13]["structure_family_id"]
    assert records[0]["is_family_primary"] is True
    assert records[12]["is_family_primary"] is False

    rep1 = assign_leak_free_splits(records, seed=42)
    splits1 = [r["split"] for r in records]
    assert set(splits1) == {"train", "val", "test"}
    # Rotated & exact clones MUST share the exact same split as their family primary
    assert records[12]["split"] == records[0]["split"]
    assert records[13]["split"] == records[1]["split"]
    assert rep1["eligible_families"] == 12

    # Determinism check across repeated runs
    assign_leak_free_splits(records, seed=42)
    assert [r["split"] for r in records] == splits1


def _write_sponge_v2(path: Path, blocks_xyz: np.ndarray, palette: tuple[str, ...]) -> None:
    w, h, d = blocks_xyz.shape
    pal_comp = Compound({st: Int(i) for i, st in enumerate(palette)})
    yzx = np.transpose(blocks_xyz, (1, 2, 0)).reshape(-1)
    # All indices < 128 in this small fixture
    bdata = yzx.astype(np.int8)
    comp = Compound(
        {
            "Version": Int(2),
            "DataVersion": Int(2975),
            "Width": Short(w),
            "Height": Short(h),
            "Length": Short(d),
            "PaletteMax": Int(len(palette)),
            "Palette": pal_comp,
            "BlockData": ByteArray(bdata),
            "BlockEntities": List([]),
        }
    )
    buf = io.BytesIO()
    nbtlib.File(comp, root_name="Schematic").write(buf)
    path.write_bytes(gzip.compress(buf.getvalue()))


def test_cli_audit_end_to_end(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "out"
    raw_dir.mkdir()

    # 1. Clean cottage A + 90-degree rotated clone + another clean tower + pixel art noise + terrain mound + corrupt HTML
    pal_a, arr_a = _make_asymmetric_house_arrays(with_dirt_pedestal=2)
    _write_sponge_v2(raw_dir / "cottage_a.schem", arr_a, pal_a)

    arr_rot = np.rot90(arr_a, k=1, axes=(0, 2)).copy()
    _write_sponge_v2(raw_dir / "cottage_a_rot90.schem", arr_rot, pal_a)

    # Distinct clean builds C..F across litematic and sponge so train/val/test all populate
    for idx in range(4):
        reg = litemapy.Region(0, 0, 0, 5 + idx, 5, 5)
        for x in range(5 + idx):
            for z in range(5):
                reg[x, 0, z] = litemapy.BlockState("minecraft:stone_bricks")
                for y in range(1, 4):
                    if x in (0, 4 + idx) or z in (0, 4):
                        reg[x, y, z] = litemapy.BlockState("minecraft:oak_planks")
                reg[x, 4, z] = litemapy.BlockState("minecraft:bricks")
        reg[2, 1, 0] = litemapy.BlockState("minecraft:oak_door", half="lower", facing="north")
        reg[2, 2, 0] = litemapy.BlockState("minecraft:oak_door", half="upper", facing="north")
        litemapy.Schematic(name=f"Villa_{idx}", regions={"main": reg}).save(
            str(raw_dir / f"villa_{idx}.litematic")
        )

    # Pixel art filename noise & pure dirt mound noise & small near-duplicate edit of cottage A
    _write_sponge_v2(raw_dir / "hero_pixel_art.schem", arr_a, pal_a)
    arr_near = arr_rot.copy()
    arr_near[1, 3, 1] = 1  # modify 1 rooftop block so hashes differ while D4 role IoU remains > 0.95
    _write_sponge_v2(raw_dir / "cottage_a_edited.schem", arr_near, pal_a)
    dirt_only = np.full((6, 4, 6), 1, dtype=np.int32)
    _write_sponge_v2(
        raw_dir / "pure_grass_hill.schem",
        dirt_only,
        ("minecraft:air", "minecraft:grass_block"),
    )

    # Corrupt file
    (raw_dir / "broken.schematic").write_bytes(b"<html>bad</html>")

    rc = cli_main(["audit", "--input", str(raw_dir), "--output", str(out_dir), "--seed", "7"])
    assert rc == 0

    summary = json.loads((out_dir / "audit_summary.json").read_text(encoding="utf-8"))
    dedup = json.loads((out_dir / "dedup_report.json").read_text(encoding="utf-8"))
    manifest_rows = [
        json.loads(line)
        for line in (out_dir / "corpus_manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    assert summary["total_files"] == 10
    assert summary["status_funnel"]["ok"] == 9
    assert summary["status_funnel"]["corrupt_or_unsupported"] == 1
    assert summary["quarantine_summary"]["quarantined_structures"] == 2
    assert summary["clean_architectural_unique_families"] >= 5
    assert summary["clean_technically_eligible_64"] >= 5
    # Rotated & slightly edited clones must share family & split with cottage_a
    by_name = {r["filename"]: r for r in manifest_rows}
    assert by_name["cottage_a.schem"]["terrain_layers_stripped"] == 2
    assert (
        by_name["cottage_a.schem"]["structure_family_id"]
        == by_name["cottage_a_rot90.schem"]["structure_family_id"]
        == by_name["cottage_a_edited.schem"]["structure_family_id"]
    )
    assert (
        by_name["cottage_a.schem"]["split"]
        == by_name["cottage_a_rot90.schem"]["split"]
        == by_name["cottage_a_edited.schem"]["split"]
    )
    assert by_name["hero_pixel_art.schem"]["split"] == "excluded"
    assert "pixel_art" in by_name["hero_pixel_art.schem"]["noise_flags"]
    assert by_name["pure_grass_hill.schem"]["split"] == "excluded"
    assert dedup["near_duplicate_d4_merges"] >= 1
    assert dedup["duplicate_members_removed"] >= 3
    assert len(list((out_dir / "visual_samples").glob("*.png"))) >= 2
    assert all(
        "npz_path" in r and (out_dir / r["npz_path"]).exists()
        for r in manifest_rows
        if r["status"] == "ok"
    )
    assert len(list((out_dir / "structures").glob("*.npz"))) == 8


def test_near_duplicate_family_grouping_prevents_split_leakage() -> None:
    """Houses with small edits or material reskins merge into one family & split."""
    pal1, arr1 = _make_asymmetric_house_arrays(seed_offset=0)
    s1 = CanonicalStructure(palette=pal1, blocks=arr1, source_format="mcedit")
    # Small modification: rotate 90 degrees and add 2 roof/chimney blocks
    arr2 = np.rot90(arr1, k=1, axes=(0, 2)).copy()
    arr2[2, 4, 2] = 1
    arr2[2, 3, 2] = 2
    s2 = CanonicalStructure(palette=pal1, blocks=arr2, source_format="sponge_v2")

    sv1 = project_semantic_view(s1)
    sv2 = project_semantic_view(s2)

    records = []
    role_arrays = {}
    for idx, (name, st, sv) in enumerate([("base_house.schem", s1, sv1), ("edited_rot_house.schem", s2, sv2)]):
        ed4, rmd4 = compute_dihedral_hashes(st, sv)
        records.append(
            {
                "filename": name,
                "relpath": name,
                "raw_md5": f"md5_{idx}",
                "exact_d4_hash": ed4,
                "role_mat_d4_hash": rmd4,
                "stripped_shape": list(st.shape),
                "stripped_non_air": st.non_air_count,
                "stripped_arch_count": st.non_air_count,
                "stripped_unknown_frac": 0.0,
                "tier1_valid": True,
                "is_clean_architectural": True,
                "source_format": st.source_format,
                "max_dim": max(st.shape),
                "fits_32": True,
                "fits_48": True,
                "fits_64": True,
            }
        )
        role_arrays[idx] = sv.role

    # Verify hashes differ before near-dup pass
    assert records[0]["exact_d4_hash"] != records[1]["exact_d4_hash"]
    assert records[0]["role_mat_d4_hash"] != records[1]["role_mat_d4_hash"]

    rep = assign_family_clusters(records, role_arrays=role_arrays)
    assert rep["near_duplicate_d4_merges"] == 1
    assert rep["unique_families"] == 1
    assert records[0]["structure_family_id"] == records[1]["structure_family_id"]

    assign_leak_free_splits(records, seed=1)
    assert records[0]["split"] == records[1]["split"]

"""Independently constructed binary/NBT fixture tests for AMB V2 schematic ingestion."""

from __future__ import annotations

import gzip
import io
import struct
from pathlib import Path

import litemapy
import nbtlib
import numpy as np
import pytest
from nbtlib.tag import ByteArray, Compound, Int, IntArray, List, Short, String

from amb.ingest import (
    FormatError,
    ResourceLimitError,
    ResourceLimits,
    ingest_bytes,
    ingest_file,
    validate_tier1,
)
from amb.palette import project_semantic_view
from amb.schema import CanonicalStructure, SemanticRole


def _encode_varints(values: list[int]) -> bytes:
    buf = bytearray()
    for val in values:
        v = int(val)
        while True:
            b = v & 0x7F
            v >>= 7
            if v:
                buf.append(b | 0x80)
            else:
                buf.append(b)
                break
    return bytes(buf)


def _write_nbt_gz(path: Path, compound: Compound, root_name: str = "") -> Path:
    buf = io.BytesIO()
    nbtlib.File(compound, root_name=root_name).write(buf)
    path.write_bytes(gzip.compress(buf.getvalue()))
    return path


def _nbt_bytes(compound: Compound, root_name: str = "") -> bytes:
    buf = io.BytesIO()
    nbtlib.File(compound, root_name=root_name).write(buf)
    return buf.getvalue()


def test_mcedit_nibble_addblocks_and_air_trim(tmp_path: Path) -> None:
    # Asymmetric dimensions: Width=4 (X), Height=3 (Y), Length=5 (Z) -> shifted inside air padding
    w, h, d = 4, 3, 5
    blocks = np.zeros(w * h * d, dtype=np.uint8)
    data = np.zeros(w * h * d, dtype=np.uint8)
    add_blocks = np.zeros((w * h * d + 1) // 2, dtype=np.uint8)

    def idx(x: int, y: int, z: int) -> int:
        return (y * d + z) * w + x

    # Place distinct blocks away from (0, 0, 0) to verify air-trim offset and TE shift
    # Note: y=1..2, x=1..3, z=1..4 -> trimmed origin should be (1, 1, 1)
    # 1. Oak stairs (id=53, data=2 -> south/bottom) at (1, 1, 1)
    i0 = idx(1, 1, 1)
    blocks[i0] = 53
    data[i0] = 2

    # 2. Red wool (id=35, data=14) at (3, 1, 4)
    i1 = idx(3, 1, 4)
    blocks[i1] = 35
    data[i1] = 14

    # 3. Double stone brick slab (id=43, data=5) at (2, 2, 2)
    i2 = idx(2, 2, 2)
    blocks[i2] = 43
    data[i2] = 5

    # 4. High ID via AddBlocks at EVEN flat index: x=2, y=1, z=1 -> (1*5 + 1)*4 + 2 = 26 (even!)
    # Target legacy id 300 = (1 << 8) | 44 -> AddBlocks low nibble = 1
    i_even = idx(2, 1, 1)
    assert i_even % 2 == 0
    blocks[i_even] = 44
    add_blocks[i_even >> 1] |= 0x01

    # 5. High ID via AddBlocks at ODD flat index: x=3, y=1, z=1 -> 27 (odd!)
    # Target legacy id 556 = (2 << 8) | 44 -> AddBlocks high nibble = 2
    i_odd = idx(3, 1, 1)
    assert i_odd % 2 == 1
    blocks[i_odd] = 44
    add_blocks[i_odd >> 1] |= 0x20

    # Save with intentionally misleading .txt extension to test header sniffing
    f = _write_nbt_gz(
        tmp_path / "misnamed_house.txt",
        Compound(
            {
                "Width": Short(w),
                "Height": Short(h),
                "Length": Short(d),
                "Materials": String("Alpha"),
                "Blocks": ByteArray(blocks.view(np.int8)),
                "Data": ByteArray(data.view(np.int8)),
                "AddBlocks": ByteArray(add_blocks.view(np.int8)),
                "Entities": List([]),
                "TileEntities": List[Compound](
                    [
                        Compound(
                            {
                                "id": String("minecraft:chest"),
                                "x": Int(3),
                                "y": Int(1),
                                "z": Int(4),
                            }
                        )
                    ]
                ),
            }
        ),
        root_name="Schematic",
    )

    s = ingest_file(f, root_dir=tmp_path)
    assert s.source_format == "mcedit"
    assert validate_tier1(s) == []
    # Air trimmed: x in 1..3 (3), y in 1..2 (2), z in 1..4 (4)
    assert s.shape == (3, 2, 4)
    assert s.conversion_warnings.get("air_trimmed_offset") == [1, 1, 1]
    assert s.conversion_warnings.get("used_add_blocks") is True
    assert s.block_state_at(0, 0, 0) == "minecraft:oak_stairs[facing=south,half=bottom]"
    assert s.block_state_at(2, 0, 3) == "minecraft:red_wool"
    assert s.block_state_at(1, 1, 1) == "minecraft:stone_brick_slab[type=double]"
    assert s.block_state_at(1, 0, 0) == "legacy:300:0"
    assert s.block_state_at(2, 0, 0) == "legacy:556:0"
    assert "legacy:300:0" in s.conversion_warnings["unmapped_legacy_ids"]
    assert "legacy:556:0" in s.conversion_warnings["unmapped_legacy_ids"]
    assert s.block_entities == [{"x": 2, "y": 0, "z": 3, "id": "minecraft:chest"}]


def test_sponge_v2_and_v3_multibyte_varints(tmp_path: Path) -> None:
    # Sponge v2 with 140 palette entries (>127 triggers 2-byte LEB128 varints)
    w, h, d = 4, 3, 2
    pal = Compound({"minecraft:air": Int(0)})
    for i in range(1, 140):
        pal[f"minecraft:stone_var_{i}"] = Int(i)
    # Give entries 128 and 139 recognizable vanilla states
    del pal["minecraft:stone_var_128"]
    del pal["minecraft:stone_var_139"]
    pal["minecraft:oak_stairs[waterlogged=true,facing=east,half=top]"] = Int(128)
    pal["minecraft:bricks"] = Int(139)

    yzx = [0] * (w * h * d)
    # (x=3, y=2, z=1) -> (2*2 + 1)*4 + 3 = 23
    yzx[(2 * d + 1) * w + 3] = 139
    # (x=0, y=0, z=0) -> 0
    yzx[0] = 128
    # (x=1, y=0, z=0) -> 1 (non-unknown normal block for contrast)
    yzx[1] = 139

    v2_path = _write_nbt_gz(
        tmp_path / "test_v2.schem",
        Compound(
            {
                "Version": Int(2),
                "DataVersion": Int(2975),
                "Width": Short(w),
                "Height": Short(h),
                "Length": Short(d),
                "PaletteMax": Int(140),
                "Palette": pal,
                "BlockData": ByteArray(np.frombuffer(_encode_varints(yzx), dtype=np.int8)),
                "BlockEntities": List[Compound](
                    [Compound({"Id": String("minecraft:sign"), "Pos": IntArray([0, 0, 0])})]
                ),
            }
        ),
        root_name="Schematic",
    )

    s2 = ingest_file(v2_path)
    assert s2.source_format == "sponge_v2"
    assert s2.shape == (4, 3, 2)
    assert validate_tier1(s2) == []
    # Check normalized property sorting on varint 128
    assert s2.block_state_at(0, 0, 0) == "minecraft:oak_stairs[facing=east,half=top,waterlogged=true]"
    assert s2.block_state_at(1, 0, 0) == "minecraft:bricks"
    assert s2.block_state_at(3, 2, 1) == "minecraft:bricks"
    assert s2.block_entities == [{"x": 0, "y": 0, "z": 0, "id": "minecraft:sign"}]

    # Sponge v3 wrapped under root "" -> "Schematic" -> "Blocks"
    v3_path = _write_nbt_gz(
        tmp_path / "test_v3.schem",
        Compound(
            {
                "Schematic": Compound(
                    {
                        "Version": Int(3),
                        "DataVersion": Int(3465),
                        "Width": Short(3),
                        "Height": Short(2),
                        "Length": Short(2),
                        "Blocks": Compound(
                            {
                                "Palette": Compound(
                                    {
                                        "minecraft:air": Int(0),
                                        "minecraft:spruce_planks": Int(1),
                                        "minecraft:glass": Int(2),
                                    }
                                ),
                                "Data": ByteArray(
                                    np.frombuffer(
                                        _encode_varints(
                                            [
                                                1, 2, 0,
                                                0, 0, 1,
                                                0, 0, 0,
                                                1, 0, 2,
                                            ]
                                        ),
                                        dtype=np.int8,
                                    )
                                ),
                                "BlockEntities": List([]),
                            }
                        ),
                    }
                )
            }
        ),
        root_name="",
    )

    s3 = ingest_file(v3_path)
    assert s3.source_format == "sponge_v3"
    assert s3.shape == (3, 2, 2)
    assert s3.block_state_at(0, 0, 0) == "minecraft:spruce_planks"
    assert s3.block_state_at(1, 0, 0) == "minecraft:glass"
    assert s3.block_state_at(2, 0, 1) == "minecraft:spruce_planks"
    assert s3.block_state_at(2, 1, 1) == "minecraft:glass"


def test_litematica_negative_size_multiregion_and_signed_long_bits(tmp_path: Path) -> None:
    # Region A with negative Width & Length and >16 palette entries (5-bit packing crosses signed long MSB)
    reg_a = litemapy.Region(x=2, y=1, z=3, width=-4, height=3, length=-3)
    block_names = [
        "minecraft:stone",
        "minecraft:oak_planks",
        "minecraft:spruce_planks",
        "minecraft:birch_planks",
        "minecraft:bricks",
        "minecraft:cobblestone",
        "minecraft:glass",
        "minecraft:white_wool",
        "minecraft:red_wool",
        "minecraft:blue_wool",
        "minecraft:gold_block",
        "minecraft:iron_block",
        "minecraft:diamond_block",
        "minecraft:emerald_block",
        "minecraft:quartz_block",
        "minecraft:obsidian",
        "minecraft:bookshelf",
        "minecraft:prismarine",
        "minecraft:terracotta",
        "minecraft:sea_lantern",
    ]
    # Populate in region local coordinates (negative along X and Z because width=-4, length=-3)
    placed_world: dict[tuple[int, int, int], str] = {}
    i = 0
    for lx in reg_a.range_x():
        for ly in reg_a.range_y():
            for lz in reg_a.range_z():
                bname = block_names[i % len(block_names)]
                reg_a[lx, ly, lz] = litemapy.BlockState(bname)
                placed_world[(reg_a.x + lx, reg_a.y + ly, reg_a.z + lz)] = bname
                i += 1

    # Region B offset cleanly to (0, 0, 0) expanding global bounding box
    reg_b = litemapy.Region(x=0, y=0, z=0, width=2, height=1, length=2)
    reg_b[0, 0, 0] = litemapy.BlockState("minecraft:cobblestone")
    reg_b[1, 0, 1] = litemapy.BlockState("minecraft:oak_log", axis="x")
    placed_world[(0, 0, 0)] = "minecraft:cobblestone"
    placed_world[(1, 0, 1)] = "minecraft:oak_log[axis=x]"

    schem = litemapy.Schematic(
        name="MultiNeg",
        regions={"neg_a": reg_a, "pos_b": reg_b},
    )
    out = tmp_path / "multi.litematic"
    schem.save(str(out))

    s = ingest_file(out, trim_air=False)
    assert s.source_format == "litematic"
    assert s.conversion_warnings.get("multiregion_merged") == 2
    assert validate_tier1(s) == []

    # Global bounds: reg_a spans x=-1..2, y=1..3, z=1..3; reg_b spans x=0..1, y=0..0, z=0..1
    # Combined global mins = (-1, 0, 0), maxs = (2, 3, 3) -> shape = (4, 4, 4)
    assert s.shape == (4, 4, 4)
    gmin = (-1, 0, 0)
    for (wx, wy, wz), expected_state in placed_world.items():
        assert s.block_state_at(wx - gmin[0], wy - gmin[1], wz - gmin[2]) == expected_state

    # Exhaustive reference parity check vs litemapy.Schematic.from_nbt across every voxel
    ref_schem = litemapy.Schematic.from_nbt(nbtlib.load(out))
    for rname, reg in ref_schem.regions.items():
        for lx, ly, lz in reg.allblockpos():
            bs = reg[lx, ly, lz]
            ref_str = "minecraft:air" if str(bs) == "minecraft:air" else str(bs)
            if ref_str in ("minecraft:cave_air", "minecraft:void_air"):
                ref_str = "minecraft:air"
            if ref_str != "minecraft:air":
                assert s.block_state_at(reg.x + lx - gmin[0], reg.y + ly - gmin[1], reg.z + lz - gmin[2]) == ref_str


def test_litematica_exact_parity_across_bit_widths(tmp_path: Path) -> None:
    """Verify vectorized 64-bit bit-unpacking matches litemapy at 5, 6, and 7 bits/block."""
    from amb.palette import normalize_modern_block_state

    for pal_size in (18, 40, 70):  # forces 5-bit, 6-bit, and 7-bit cross-long boundaries
        reg = litemapy.Region(x=1, y=-2, z=3, width=-5, height=4, length=7)
        i = 0
        for lx in reg.range_x():
            for ly in reg.range_y():
                for lz in reg.range_z():
                    state_id = i % pal_size
                    if state_id == 0:
                        reg[lx, ly, lz] = litemapy.BlockState("minecraft:air")
                    else:
                        reg[lx, ly, lz] = litemapy.BlockState(f"minecraft:custom_block_{state_id}")
                    i += 1
        out = tmp_path / f"bits_{pal_size}.litematic"
        litemapy.Schematic(name=f"Bits{pal_size}", regions={"main": reg}).save(str(out))

        decoded = ingest_file(out, trim_air=False)
        ref = litemapy.Schematic.from_nbt(nbtlib.load(out))
        r_ref = ref.regions["main"]
        rx0, ry0, rz0 = r_ref.minschemx(), r_ref.minschemy(), r_ref.minschemz()
        for lx, ly, lz in r_ref.allblockpos():
            exp = normalize_modern_block_state(str(r_ref[lx, ly, lz]))
            got = decoded.block_state_at(r_ref.x + lx - rx0, r_ref.y + ly - ry0, r_ref.z + lz - rz0)
            assert got == exp


def test_vanilla_nbt_and_extension_agnostic_dispatch(tmp_path: Path) -> None:
    raw = Compound(
        {
            "DataVersion": Int(3120),
            "size": List[Int]([4, 2, 3]),
            "palette": List[Compound](
                [
                    Compound({"Name": String("minecraft:air")}),
                    Compound(
                        {
                            "Name": String("minecraft:oak_door"),
                            "Properties": Compound({"half": String("lower"), "facing": String("north")}),
                        }
                    ),
                    Compound(
                        {
                            "Name": String("minecraft:oak_door"),
                            "Properties": Compound({"half": String("upper"), "facing": String("north")}),
                        }
                    ),
                ]
            ),
            "blocks": List[Compound](
                [
                    Compound({"pos": List[Int]([1, 0, 2]), "state": Int(1)}),
                    Compound({"pos": List[Int]([1, 1, 2]), "state": Int(2)}),
                    Compound(
                        {
                            "pos": List[Int]([3, 0, 2]),
                            "state": Int(1),
                            "nbt": Compound({"id": String("minecraft:barrel")}),
                        }
                    ),
                ]
            ),
            "entities": List([]),
        }
    )
    p = _write_nbt_gz(tmp_path / "structure.bin", raw)
    s = ingest_file(p)
    assert s.source_format == "vanilla_nbt"
    assert s.shape == (3, 2, 1)
    assert len(s.multi_block_groups) == 1
    assert s.multi_block_groups[0]["kind"] == "door"
    assert s.multi_block_groups[0]["cells"] == [[0, 0, 0], [0, 1, 0]]
    assert s.block_entities == [{"x": 2, "y": 0, "z": 0, "id": "minecraft:barrel"}]


def test_corrupt_and_resource_limit_guards(tmp_path: Path) -> None:
    # 1. HTML disguised as schematic
    html_p = tmp_path / "fake.schematic"
    html_p.write_bytes(b"<!DOCTYPE html><html>not a schematic</html>")
    with pytest.raises(FormatError):
        ingest_file(html_p)

    # 2. Truncated gzip
    gz_bad = tmp_path / "trunc.schematic"
    gz_bad.write_bytes(gzip.compress(b"1234567890")[:10])
    with pytest.raises(FormatError):
        ingest_file(gz_bad)

    # 3. Gzip bomb exceeding max_decompressed_bytes
    bomb = tmp_path / "bomb.schematic"
    bomb.write_bytes(gzip.compress(b"\x00" * 65536))
    with pytest.raises(ResourceLimitError):
        ingest_file(bomb, limits=ResourceLimits(max_decompressed_bytes=4096))

    # 4. Oversized MCEdit dims rejected at preflight before allocation
    oversized_mcedit = _nbt_bytes(
        Compound(
            {
                "Width": Short(2000),
                "Height": Short(2000),
                "Length": Short(2000),
                "Blocks": ByteArray([]),
                "Data": ByteArray([]),
            }
        ),
        root_name="Schematic",
    )
    with pytest.raises(ResourceLimitError):
        ingest_bytes(oversized_mcedit, limits=ResourceLimits(max_axis_size=512))

    # 5. Oversized negative-Size Litematica rejected at preflight
    oversized_lit = _nbt_bytes(
        Compound(
            {
                "Regions": Compound(
                    {
                        "Main": Compound(
                            {
                                "Position": Compound({"x": Int(0), "y": Int(0), "z": Int(0)}),
                                "Size": Compound({"x": Int(-900), "y": Int(10), "z": Int(10)}),
                            }
                        )
                    }
                )
            }
        )
    )
    with pytest.raises(ResourceLimitError):
        ingest_bytes(oversized_lit, limits=ResourceLimits(max_axis_size=512))

    # 6. Truncated varint & gap palette index in Sponge
    bad_varint = _nbt_bytes(
        Compound(
            {
                "Version": Int(2),
                "Width": Short(1),
                "Height": Short(1),
                "Length": Short(1),
                "Palette": Compound({"minecraft:air": Int(0), "minecraft:stone": Int(2)}),
                "BlockData": ByteArray(np.frombuffer(b"\x80", dtype=np.int8)),
            }
        )
    )
    with pytest.raises(FormatError):
        ingest_bytes(bad_varint)

    gap_palette = _nbt_bytes(
        Compound(
            {
                "Version": Int(2),
                "Width": Short(1),
                "Height": Short(1),
                "Length": Short(1),
                "Palette": Compound({"minecraft:air": Int(0), "minecraft:stone": Int(2)}),
                "BlockData": ByteArray(np.frombuffer(b"\x01", dtype=np.int8)),
            }
        )
    )
    with pytest.raises(FormatError):
        ingest_bytes(gap_palette)

    # 7. Deep NBT nesting guard (avoid Python RecursionError)
    nested = bytearray()
    for _ in range(80):
        nested.extend(b"\x0a\x00\x01a")  # TAG_Compound named "a"
    nested.extend(b"\x00" * 80)
    deep_nbt = bytes(b"\x0a\x00\x00" + bytes(nested) + b"\x00")
    with pytest.raises(ResourceLimitError):
        ingest_bytes(deep_nbt, limits=ResourceLimits(max_nbt_depth=32))


def test_npz_roundtrip_and_semantic_view(tmp_path: Path) -> None:
    palette = (
        "minecraft:air",
        "minecraft:stone_bricks",
        "minecraft:oak_stairs[facing=north,half=bottom]",
        "minecraft:grass_block",
        "minecraft:water",
        "minecraft:oak_stairs[facing=east,half=bottom,waterlogged=true]",
        "legacy:300:0",
    )
    blocks = np.zeros((2, 3, 2), dtype=np.int32)
    blocks[0, 0, 0] = 1  # y=0 stone_bricks -> FOUNDATION
    blocks[1, 0, 0] = 3  # y=0 grass_block -> TERRAIN
    blocks[0, 1, 0] = 2  # y=1 lower stair with roof block above -> stays STAIR
    blocks[0, 2, 0] = 2  # y=2 top sky-exposed stair -> ROOF
    blocks[1, 1, 0] = 4  # water -> FLUID
    blocks[1, 1, 1] = 5  # waterlogged stair -> WATERLOGGED_STRUCT
    blocks[0, 0, 1] = 6  # unmapped legacy -> UNKNOWN

    struct_obj = CanonicalStructure(
        palette=palette,
        blocks=blocks,
        source_format="sponge_v2",
        data_version=2975,
        block_entities=[{"x": 0, "y": 0, "z": 0, "id": "minecraft:chest"}],
        conversion_warnings={"unmapped_legacy_ids": {"legacy:300:0": 1}},
        provenance={"filename": "unit.schem", "license_status": "UNVERIFIED_SCRAPE"},
    )
    out = tmp_path / "unit.npz"
    struct_obj.save_npz(out)
    loaded = CanonicalStructure.load_npz(out)
    assert loaded.palette == struct_obj.palette
    assert np.array_equal(loaded.blocks, struct_obj.blocks)
    assert loaded.conversion_warnings == struct_obj.conversion_warnings
    assert loaded.provenance == struct_obj.provenance

    sv = project_semantic_view(loaded)
    assert sv.role[0, 0, 0] == SemanticRole.FOUNDATION
    assert sv.role[1, 0, 0] == SemanticRole.TERRAIN
    assert sv.role[0, 1, 0] == SemanticRole.STAIR
    assert sv.role[0, 2, 0] == SemanticRole.ROOF
    assert sv.role[1, 1, 0] == SemanticRole.FLUID
    assert sv.role[1, 1, 1] == SemanticRole.WATERLOGGED_STRUCT
    assert bool(sv.is_waterlogged[1, 1, 1]) is True
    assert sv.role[0, 0, 1] == SemanticRole.UNKNOWN
    assert bool(sv.is_uncertain_role[0, 0, 1]) is True

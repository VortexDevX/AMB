"""Bounded, header-sniffed schematic ingestion into CanonicalStructure.

Never trusts filename extensions and never fabricates fallback block grids.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nbtlib
import numpy as np

from .palette import (
    format_block_state,
    legacy_id_to_block_state,
    normalize_modern_block_state,
    parse_block_state,
)
from .schema import CanonicalStructure
from .validate import validate_tier1


class IngestError(Exception):
    """Base error for rejected or unreadable schematics."""


class ResourceLimitError(IngestError):
    """Raised when a file exceeds configured safety bounds."""


class FormatError(IngestError):
    """Raised when an input is not a recognized valid schematic format."""


@dataclass(frozen=True)
class ResourceLimits:
    """Hard caps preventing gzip bombs, OOM allocations, and malformed loops."""

    max_compressed_bytes: int = 32 * 1024 * 1024
    max_decompressed_bytes: int = 128 * 1024 * 1024
    max_axis_size: int = 512
    max_voxels: int = 16_777_216  # 256^3 dense int32 (~64 MB)
    max_palette_size: int = 65_536
    max_nbt_depth: int = 64
    max_list_len: int = 5_000_000
    max_tile_entities: int = 100_000


def read_bounded_bytes(path: Path, limits: ResourceLimits) -> Tuple[bytes, bytes, str, str]:
    """Read raw file (bounded) and return (raw_file_bytes, decompressed_nbt_bytes, md5, sha256)."""
    size = path.stat().st_size
    if size > limits.max_compressed_bytes:
        raise ResourceLimitError(
            f"compressed file size {size} exceeds limit {limits.max_compressed_bytes}"
        )
    raw = path.read_bytes()
    md5 = hashlib.md5(raw).hexdigest()
    sha256 = hashlib.sha256(raw).hexdigest()

    if len(raw) >= 2 and raw[:2] == b"\x1f\x8b":
        chunks: List[bytes] = []
        total = 0
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as gz:
                while True:
                    chunk = gz.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > limits.max_decompressed_bytes:
                        raise ResourceLimitError(
                            f"decompressed payload exceeds {limits.max_decompressed_bytes} bytes"
                        )
                    chunks.append(chunk)
        except ResourceLimitError:
            raise
        except Exception as exc:
            raise FormatError(f"corrupt gzip stream: {exc}") from exc
        nbt_bytes = b"".join(chunks)
    else:
        if len(raw) > limits.max_decompressed_bytes:
            raise ResourceLimitError(
                f"uncompressed payload exceeds {limits.max_decompressed_bytes} bytes"
            )
        nbt_bytes = raw

    stripped = nbt_bytes[:64].lstrip()
    if stripped.startswith((b"<", b"{")):
        raise FormatError("non-NBT HTML/JSON payload")
    if len(nbt_bytes) < 4 or nbt_bytes[0] != 10:
        tag = nbt_bytes[0] if nbt_bytes else None
        raise FormatError(f"invalid NBT root tag: {tag}")

    return raw, nbt_bytes, md5, sha256


def _preflight_nbt(nbt_bytes: bytes, limits: ResourceLimits) -> Dict[str, Any]:
    """Iteratively validate NBT structure, depth, list sizes, and extract header dims.

    Avoids deep Python recursion and catches corrupt/oversized schematics before
    nbtlib or litemapy allocates large arrays.
    """
    n = len(nbt_bytes)
    if n < 3 or nbt_bytes[0] != 10:
        raise FormatError("root is not TAG_Compound")

    rname_len = struct.unpack_from(">H", nbt_bytes, 1)[0]
    pos = 3 + rname_len
    if pos > n:
        raise FormatError("truncated NBT root header")
    root_name = nbt_bytes[3:pos].decode("utf-8", errors="replace")

    # Stack entries: (kind, remaining_or_none, elem_type_or_none, compound_path)
    # Use iterative cursor over NBT stream.
    stack: List[Tuple[str, Any, Any, Tuple[str, ...]]] = [("compound", None, None, ())]
    top_keys: Dict[str, int] = {}
    scalars: Dict[Tuple[str, ...], int] = {}

    def read_u16(p: int) -> Tuple[int, int]:
        if p + 2 > n:
            raise FormatError("unexpected EOF reading u16")
        return struct.unpack_from(">H", nbt_bytes, p)[0], p + 2

    def read_i32(p: int) -> Tuple[int, int]:
        if p + 4 > n:
            raise FormatError("unexpected EOF reading i32")
        return struct.unpack_from(">i", nbt_bytes, p)[0], p + 4

    def skip_scalar_or_array(p: int, tt: int, full_path: Tuple[str, ...]) -> int:
        if tt == 1:
            if p + 1 > n:
                raise FormatError("EOF in byte")
            return p + 1
        if tt == 2:
            if p + 2 > n:
                raise FormatError("EOF in short")
            val = struct.unpack_from(">h", nbt_bytes, p)[0]
            if len(full_path) <= 4:
                scalars[full_path] = int(val)
            return p + 2
        if tt == 3:
            val, np_ = read_i32(p)
            if len(full_path) <= 4:
                scalars[full_path] = int(val)
            return np_
        if tt == 5:
            if p + 4 > n:
                raise FormatError("EOF in float")
            return p + 4
        if tt in (4, 6):
            if p + 8 > n:
                raise FormatError("EOF in long/double")
            return p + 8
        if tt == 7:
            cnt, p = read_i32(p)
            if cnt < 0 or p + cnt > n:
                raise FormatError(f"invalid byte array len {cnt}")
            return p + cnt
        if tt == 8:
            cnt, p = read_u16(p)
            if p + cnt > n:
                raise FormatError(f"invalid string len {cnt}")
            return p + cnt
        if tt == 11:
            cnt, p = read_i32(p)
            if cnt < 0 or cnt > limits.max_list_len or p + cnt * 4 > n:
                raise FormatError(f"invalid int array len {cnt}")
            if full_path == ("size",) and cnt == 3:
                sx, sy, sz = struct.unpack_from(">3i", nbt_bytes, p)
                scalars[("size", "x")] = int(sx)
                scalars[("size", "y")] = int(sy)
                scalars[("size", "z")] = int(sz)
            return p + cnt * 4
        if tt == 12:
            cnt, p = read_i32(p)
            if cnt < 0 or cnt > limits.max_list_len or p + cnt * 8 > n:
                raise FormatError(f"invalid long array len {cnt}")
            return p + cnt * 8
        raise FormatError(f"unknown NBT tag type {tt}")

    while stack:
        if len(stack) > limits.max_nbt_depth:
            raise ResourceLimitError(f"NBT nesting exceeds {limits.max_nbt_depth}")
        kind, rem, elem_t, cpath = stack[-1]
        if kind == "compound":
            if pos >= n:
                raise FormatError("unterminated TAG_Compound")
            tt = nbt_bytes[pos]
            pos += 1
            if tt == 0:
                stack.pop()
                continue
            nlen, pos = read_u16(pos)
            if pos + nlen > n:
                raise FormatError("truncated tag name")
            name = nbt_bytes[pos : pos + nlen].decode("utf-8", errors="replace")
            pos += nlen
            if cpath == ():
                top_keys[name] = tt
            child_path = cpath + (name,)
            if tt == 10:
                stack.append(("compound", None, None, child_path))
            elif tt == 9:
                if pos + 5 > n:
                    raise FormatError("truncated TAG_List header")
                et = nbt_bytes[pos]
                cnt = struct.unpack_from(">i", nbt_bytes, pos + 1)[0]
                pos += 5
                if cnt < 0 or cnt > limits.max_list_len:
                    raise ResourceLimitError(f"invalid TAG_List len {cnt}")
                if et in (1, 2, 3, 4, 5, 6):
                    stride = {1: 1, 2: 2, 3: 4, 4: 8, 5: 4, 6: 8}[et]
                    if pos + cnt * stride > n:
                        raise FormatError("truncated primitive TAG_List")
                    if child_path == ("size",) and et == 3 and cnt == 3:
                        sx, sy, sz = struct.unpack_from(">3i", nbt_bytes, pos)
                        scalars[("size", "x")] = int(sx)
                        scalars[("size", "y")] = int(sy)
                        scalars[("size", "z")] = int(sz)
                    pos += cnt * stride
                elif cnt > 0:
                    stack.append(("list", cnt, et, child_path))
            else:
                pos = skip_scalar_or_array(pos, tt, child_path)
        else:
            # list frame
            if rem <= 0:
                stack.pop()
                continue
            stack[-1] = ("list", rem - 1, elem_t, cpath)
            if elem_t == 10:
                stack.append(("compound", None, None, cpath + ("[]",)))
            elif elem_t == 9:
                if pos + 5 > n:
                    raise FormatError("truncated nested TAG_List")
                et = nbt_bytes[pos]
                cnt = struct.unpack_from(">i", nbt_bytes, pos + 1)[0]
                pos += 5
                if cnt < 0 or cnt > limits.max_list_len:
                    raise ResourceLimitError(f"invalid nested TAG_List len {cnt}")
                if et in (1, 2, 3, 4, 5, 6):
                    stride = {1: 1, 2: 2, 3: 4, 4: 8, 5: 4, 6: 8}[et]
                    if pos + cnt * stride > n:
                        raise FormatError("truncated nested primitive list")
                    pos += cnt * stride
                elif cnt > 0:
                    stack.append(("list", cnt, et, cpath + ("[]",)))
            else:
                pos = skip_scalar_or_array(pos, elem_t, cpath + ("[]",))

    # Check dimension bounds before full decoding
    _check_preflight_dims(top_keys, scalars, limits)
    return {"root_name": root_name, "top_keys": top_keys, "scalars": scalars}


def _validate_dims(w: int, h: int, d: int, limits: ResourceLimits) -> None:
    if w <= 0 or h <= 0 or d <= 0:
        raise FormatError(f"non-positive dimensions ({w}, {h}, {d})")
    if max(w, h, d) > limits.max_axis_size or (w * h * d) > limits.max_voxels:
        raise ResourceLimitError(
            f"dimensions ({w}, {h}, {d}) exceed limits "
            f"(max_axis={limits.max_axis_size}, max_voxels={limits.max_voxels})"
        )


def _check_preflight_dims(
    top_keys: Dict[str, int], scalars: Dict[Tuple[str, ...], int], limits: ResourceLimits
) -> None:
    # MCEdit or Sponge v1/v2 at top level
    if {"Width", "Height", "Length"} <= top_keys.keys():
        w = scalars.get(("Width",), 0)
        h = scalars.get(("Height",), 0)
        d = scalars.get(("Length",), 0)
        _validate_dims(w, h, d, limits)
        return
    # Wrapped Schematic (Sponge v3 or wrapped MCEdit/v2)
    if "Schematic" in top_keys and ("Schematic", "Width") in scalars:
        w = scalars.get(("Schematic", "Width"), 0)
        h = scalars.get(("Schematic", "Height"), 0)
        d = scalars.get(("Schematic", "Length"), 0)
        _validate_dims(w, h, d, limits)
        return
    # Vanilla structure .nbt
    if {"size", "palette", "blocks"} <= top_keys.keys() and ("size", "x") in scalars:
        w = scalars.get(("size", "x"), 0)
        h = scalars.get(("size", "y"), 0)
        d = scalars.get(("size", "z"), 0)
        _validate_dims(w, h, d, limits)
        return
    # Litematica regions
    if "Regions" in top_keys:
        xs = [k[1] for k in scalars if len(k) == 4 and k[0] == "Regions" and k[2] == "Size"]
        min_x = min_y = min_z = None
        max_x = max_y = max_z = None
        regions_seen = set(xs)
        for rname in regions_seen:
            sx = abs(scalars.get(("Regions", rname, "Size", "x"), 0))
            sy = abs(scalars.get(("Regions", rname, "Size", "y"), 0))
            sz = abs(scalars.get(("Regions", rname, "Size", "z"), 0))
            _validate_dims(sx, sy, sz, limits)
            px = scalars.get(("Regions", rname, "Position", "x"), 0)
            py = scalars.get(("Regions", rname, "Position", "y"), 0)
            pz = scalars.get(("Regions", rname, "Position", "z"), 0)
            rx = scalars.get(("Regions", rname, "Size", "x"), 0)
            ry = scalars.get(("Regions", rname, "Size", "y"), 0)
            rz = scalars.get(("Regions", rname, "Size", "z"), 0)
            x0, x1 = (px, px + rx - 1) if rx > 0 else (px + rx + 1, px)
            y0, y1 = (py, py + ry - 1) if ry > 0 else (py + ry + 1, py)
            z0, z1 = (pz, pz + rz - 1) if rz > 0 else (pz + rz + 1, pz)
            min_x = x0 if min_x is None else min(min_x, x0)
            min_y = y0 if min_y is None else min(min_y, y0)
            min_z = z0 if min_z is None else min(min_z, z0)
            max_x = x1 if max_x is None else max(max_x, x1)
            max_y = y1 if max_y is None else max(max_y, y1)
            max_z = z1 if max_z is None else max(max_z, z1)
        if min_x is not None:
            _validate_dims(max_x - min_x + 1, max_y - min_y + 1, max_z - min_z + 1, limits)


def _nbt_bytes_to_u8(arr: Any) -> np.ndarray:
    """Convert an NBT ByteArray or byte buffer into a uint8 ndarray at C speed."""
    if isinstance(arr, (bytes, bytearray, memoryview)):
        return np.frombuffer(arr, dtype=np.uint8)
    np_arr = np.asarray(arr)
    if np_arr.dtype == np.uint8:
        return np_arr
    if str(np_arr.dtype) in ("int8", "|i1", ">i1", "<i1"):
        return np_arr.astype(np.int8, copy=False).view(np.uint8)
    return (np_arr.astype(np.int32) & 0xFF).astype(np.uint8)


def _decode_varints(buf: bytes | np.ndarray, expected_count: int, max_index: int) -> np.ndarray:
    """Decode unsigned LEB128 varint stream into int32 array."""
    raw_u8 = _nbt_bytes_to_u8(buf) if isinstance(buf, np.ndarray) else np.frombuffer(buf, dtype=np.uint8)
    if raw_u8.size == expected_count and expected_count > 0 and int(raw_u8.max()) < 0x80:
        arr = raw_u8.astype(np.int32)
        if int(arr.max()) > max_index:
            raise FormatError(f"palette index {int(arr.max())} out of bounds [0, {max_index}]")
        return arr

    out = np.empty(expected_count, dtype=np.int32)
    idx = 0
    val = 0
    shift = 0
    for b in raw_u8.tobytes():
        val |= (b & 0x7F) << shift
        if b < 0x80:
            if idx >= expected_count:
                raise FormatError(
                    f"varint stream exceeds expected voxel count {expected_count}"
                )
            if val < 0 or val > max_index:
                raise FormatError(f"palette index {val} out of bounds [0, {max_index}]")
            out[idx] = val
            idx += 1
            val = 0
            shift = 0
        else:
            shift += 7
            if shift > 35:
                raise FormatError("varint overflow (>35 bits)")
    if shift != 0:
        raise FormatError("truncated trailing varint")
    if idx != expected_count:
        raise FormatError(f"varint count {idx} != expected {expected_count}")
    return out


def _detect_multi_blocks(blocks: np.ndarray, palette: tuple[str, ...]) -> List[Dict[str, Any]]:
    """Find paired multi-block doors for integrity tracking."""
    door_indices = [
        i for i, p in enumerate(palette) if "_door[" in p or p.endswith("_door")
    ]
    if not door_indices:
        return []
    groups: List[Dict[str, Any]] = []
    door_mask = np.isin(blocks, door_indices)
    xs, ys, zs = np.where(door_mask)
    visited = set()
    for x, y, z in zip(xs.tolist(), ys.tolist(), zs.tolist()):
        if (x, y, z) in visited:
            continue
        state = palette[int(blocks[x, y, z])]
        base, props = parse_block_state(state)
        if props.get("half") == "lower" and y + 1 < blocks.shape[1]:
            up_state = palette[int(blocks[x, y + 1, z])]
            up_base, up_props = parse_block_state(up_state)
            if up_base == base and up_props.get("half") == "upper":
                visited.add((x, y, z))
                visited.add((x, y + 1, z))
                groups.append(
                    {
                        "kind": "door",
                        "block": base,
                        "cells": [[x, y, z], [x, y + 1, z]],
                    }
                )
    return groups


def _extract_block_entities(raw_list: Any, limit: int) -> Tuple[List[Dict[str, Any]], int]:
    """Summarize NBT block entities without embedding unbounded nested payloads."""
    out: List[Dict[str, Any]] = []
    if not raw_list:
        return out, 0
    truncated = 0
    for i, item in enumerate(raw_list):
        if i >= limit:
            truncated = len(raw_list) - limit
            break
        if not isinstance(item, dict):
            continue
        ent_id = str(item.get("Id", item.get("id", "unknown")))
        if "Pos" in item and len(item["Pos"]) == 3:
            px, py, pz = [int(v) for v in item["Pos"]]
        else:
            px = int(item.get("x", 0))
            py = int(item.get("y", 0))
            pz = int(item.get("z", 0))
        out.append({"x": px, "y": py, "z": pz, "id": ent_id})
    return out, truncated


def _decode_mcedit(
    root: nbtlib.Compound, limits: ResourceLimits, provenance: Dict[str, Any]
) -> CanonicalStructure:
    w, h, d = int(root["Width"]), int(root["Height"]), int(root["Length"])
    _validate_dims(w, h, d, limits)
    expected = w * h * d

    raw_blocks = _nbt_bytes_to_u8(root["Blocks"])
    if raw_blocks.size != expected:
        raise FormatError(f"MCEdit Blocks size {raw_blocks.size} != {expected}")
    block_ids = raw_blocks.astype(np.int32)

    warnings: Dict[str, Any] = {}
    if "AddBlocks" in root and len(root["AddBlocks"]) > 0:
        warnings["used_add_blocks"] = True
        add_bytes = _nbt_bytes_to_u8(root["AddBlocks"])
        needed_bytes = (expected + 1) // 2
        if add_bytes.size < needed_bytes:
            warnings["truncated_add_blocks"] = True
        usable = min(add_bytes.size, needed_bytes)
        even_cnt = min(usable, (expected + 1) // 2)
        odd_cnt = min(usable, expected // 2)
        block_ids[0 : even_cnt * 2 : 2] |= (add_bytes[:even_cnt].astype(np.int32) & 0x0F) << 8
        block_ids[1 : odd_cnt * 2 + 1 : 2] |= ((add_bytes[:odd_cnt].astype(np.int32) >> 4) & 0x0F) << 8

    if "Data" in root and len(root["Data"]) == expected:
        raw_data = _nbt_bytes_to_u8(root["Data"]) & 0x0F
    else:
        raw_data = np.zeros(expected, dtype=np.uint8)
        warnings["missing_data_byte"] = True

    # Build deduplicated canonical palette indexed via unique (id, data) pairs
    pairs = (block_ids << 4) | raw_data.astype(np.int32)
    unique_pairs, inverse, pair_counts = np.unique(
        pairs, return_inverse=True, return_counts=True
    )

    palette_list = ["minecraft:air"]
    state_to_idx: Dict[str, int] = {"minecraft:air": 0}
    pair_to_idx = np.zeros(len(unique_pairs), dtype=np.int32)
    unmapped_counts: Dict[str, int] = {}

    for u_i, pair in enumerate(unique_pairs.tolist()):
        bid = pair >> 4
        bdata = pair & 0x0F
        state_str, is_mapped = legacy_id_to_block_state(bid, bdata)
        if not is_mapped:
            unmapped_counts[state_str] = unmapped_counts.get(state_str, 0) + int(
                pair_counts[u_i]
            )
        if state_str not in state_to_idx:
            if len(palette_list) >= limits.max_palette_size:
                raise ResourceLimitError("palette exceeds max_palette_size")
            state_to_idx[state_str] = len(palette_list)
            palette_list.append(state_str)
        pair_to_idx[u_i] = state_to_idx[state_str]

    if unmapped_counts:
        warnings["unmapped_legacy_ids"] = unmapped_counts

    flat_indices = pair_to_idx[inverse]
    # MCEdit order is (Y, Z, X) -> transpose to (X, Y, Z)
    blocks_3d = flat_indices.reshape((h, d, w)).transpose((2, 0, 1)).copy()

    tile_ents, trunc_te = _extract_block_entities(
        root.get("TileEntities", []), limits.max_tile_entities
    )
    if trunc_te:
        warnings["truncated_tile_entities"] = trunc_te

    palette = tuple(palette_list)
    return CanonicalStructure(
        palette=palette,
        blocks=blocks_3d,
        source_format="mcedit",
        data_version=int(root["DataVersion"]) if "DataVersion" in root else None,
        block_entities=tile_ents,
        entities_count=len(root.get("Entities", [])),
        multi_block_groups=_detect_multi_blocks(blocks_3d, palette),
        conversion_warnings=warnings,
        provenance=provenance,
    )


def _decode_sponge(
    root: nbtlib.Compound, limits: ResourceLimits, provenance: Dict[str, Any]
) -> CanonicalStructure:
    if "Schematic" in root and isinstance(root["Schematic"], dict):
        container = root["Schematic"]
        version = int(container.get("Version", 3))
        source_fmt = f"sponge_v{version}"
    else:
        container = root
        version = int(container.get("Version", 2))
        source_fmt = f"sponge_v{version}"

    w, h, d = int(container["Width"]), int(container["Height"]), int(container["Length"])
    _validate_dims(w, h, d, limits)

    if "Blocks" in container and isinstance(container["Blocks"], dict):
        blocks_comp = container["Blocks"]
        raw_pal = blocks_comp.get("Palette", blocks_comp.get("BlockPalette", {}))
        raw_data = blocks_comp.get("Data", b"")
        raw_be = blocks_comp.get("BlockEntities", [])
    else:
        raw_pal = container.get("Palette", container.get("BlockPalette", {}))
        raw_data = container.get("BlockData", b"")
        raw_be = container.get("BlockEntities", [])

    if not raw_pal:
        raise FormatError("Sponge schematic missing Palette")
    if len(raw_pal) > limits.max_palette_size:
        raise ResourceLimitError("Sponge palette exceeds limit")

    # Map raw sponge palette indices -> canonical deduplicated palette (0 = air)
    min_raw_idx = min(int(v) for v in raw_pal.values())
    max_raw_idx = max(int(v) for v in raw_pal.values())
    if min_raw_idx < 0 or max_raw_idx >= limits.max_palette_size:
        raise FormatError(f"invalid Sponge palette index range [{min_raw_idx}, {max_raw_idx}]")

    palette_list = ["minecraft:air"]
    state_to_idx: Dict[str, int] = {"minecraft:air": 0}
    raw_to_canon = np.full(max_raw_idx + 1, -1, dtype=np.int32)

    for state_name, raw_idx_tag in raw_pal.items():
        raw_idx = int(raw_idx_tag)
        canon = normalize_modern_block_state(str(state_name))
        if canon not in state_to_idx:
            state_to_idx[canon] = len(palette_list)
            palette_list.append(canon)
        raw_to_canon[raw_idx] = state_to_idx[canon]

    data_u8 = _nbt_bytes_to_u8(raw_data)
    decoded_raw = _decode_varints(data_u8, w * h * d, max_raw_idx)
    canon_flat = raw_to_canon[decoded_raw]
    if int(canon_flat.min()) < 0:
        raise FormatError("Sponge BlockData references palette index absent from Palette")
    blocks_3d = canon_flat.reshape((h, d, w)).transpose((2, 0, 1)).copy()

    tile_ents, trunc_te = _extract_block_entities(raw_be, limits.max_tile_entities)
    warnings: Dict[str, Any] = {}
    if trunc_te:
        warnings["truncated_tile_entities"] = trunc_te

    palette = tuple(palette_list)
    return CanonicalStructure(
        palette=palette,
        blocks=blocks_3d,
        source_format=source_fmt,
        data_version=int(container["DataVersion"]) if "DataVersion" in container else None,
        block_entities=tile_ents,
        entities_count=len(container.get("Entities", [])),
        multi_block_groups=_detect_multi_blocks(blocks_3d, palette),
        conversion_warnings=warnings,
        provenance=provenance,
    )


def _decode_litematic(
    root: nbtlib.Compound, limits: ResourceLimits, provenance: Dict[str, Any]
) -> CanonicalStructure:
    regions_tag = root.get("Regions")
    if not regions_tag or not isinstance(regions_tag, dict):
        raise FormatError("litematic has no Regions")

    reg_bounds = []
    for rname, reg in regions_tag.items():
        pos = reg["Position"]
        size = reg["Size"]
        px, py, pz = int(pos["x"]), int(pos["y"]), int(pos["z"])
        sx, sy, sz = int(size["x"]), int(size["y"]), int(size["z"])
        aw, ah, al = abs(sx), abs(sy), abs(sz)
        _validate_dims(aw, ah, al, limits)
        minx = px if sx >= 0 else px + sx + 1
        miny = py if sy >= 0 else py + sy + 1
        minz = pz if sz >= 0 else pz + sz + 1
        maxx = minx + aw - 1
        maxy = miny + ah - 1
        maxz = minz + al - 1
        reg_bounds.append((rname, reg, px, py, pz, aw, ah, al, minx, miny, minz, maxx, maxy, maxz))

    g_min_x = min(b[8] for b in reg_bounds)
    g_min_y = min(b[9] for b in reg_bounds)
    g_min_z = min(b[10] for b in reg_bounds)
    g_max_x = max(b[11] for b in reg_bounds)
    g_max_y = max(b[12] for b in reg_bounds)
    g_max_z = max(b[13] for b in reg_bounds)

    w = g_max_x - g_min_x + 1
    h = g_max_y - g_min_y + 1
    d = g_max_z - g_min_z + 1
    _validate_dims(w, h, d, limits)

    blocks_3d = np.zeros((w, h, d), dtype=np.int32)
    palette_list = ["minecraft:air"]
    state_to_idx: Dict[str, int] = {"minecraft:air": 0}
    tile_ents: List[Dict[str, Any]] = []
    ent_count = 0

    for _, reg, px, py, pz, aw, ah, al, minx, miny, minz, _, _, _ in reg_bounds:
        raw_pal = reg.get("BlockStatePalette")
        if not raw_pal:
            raise FormatError("litematic region missing BlockStatePalette")
        if len(raw_pal) > limits.max_palette_size:
            raise ResourceLimitError("litematic palette exceeds limit")

        remap = np.zeros(len(raw_pal), dtype=np.int32)
        for idx, entry in enumerate(raw_pal):
            bname = str(entry.get("Name", "minecraft:air"))
            props = {str(k): str(v) for k, v in entry.get("Properties", {}).items()}
            canon = normalize_modern_block_state(format_block_state(bname, props))
            if canon not in state_to_idx:
                if len(palette_list) >= limits.max_palette_size:
                    raise ResourceLimitError("litematic palette exceeds limit")
                state_to_idx[canon] = len(palette_list)
                palette_list.append(canon)
            remap[idx] = state_to_idx[canon]

        vol = aw * ah * al
        nbits = max(2, (len(raw_pal) - 1).bit_length())
        expected_longs = (vol * nbits + 63) // 64
        raw_states = reg.get("BlockStates")
        if raw_states is None or len(raw_states) != expected_longs:
            raise FormatError(
                f"litematic BlockStates length {0 if raw_states is None else len(raw_states)} != {expected_longs}"
            )
        arr_u64 = np.asarray(raw_states, dtype=np.int64).view(np.uint64)
        lin = np.arange(vol, dtype=np.uint64)
        start_off = lin * np.uint64(nbits)
        start_arr = start_off >> np.uint64(6)
        end_arr = ((lin + np.uint64(1)) * np.uint64(nbits) - np.uint64(1)) >> np.uint64(6)
        bit_off = start_off & np.uint64(63)
        mask = np.uint64((1 << nbits) - 1)
        vals = arr_u64[start_arr] >> bit_off
        cross = end_arr != start_arr
        if np.any(cross):
            vals[cross] |= arr_u64[end_arr[cross]] << (np.uint64(64) - bit_off[cross])
        local_idx = (vals & mask).astype(np.int32)
        if local_idx.size > 0 and int(local_idx.max()) >= len(remap):
            raise FormatError("litematic packed block index out of palette range")
        reg_arr = local_idx.reshape((ah, al, aw)).transpose((2, 0, 1))
        mapped = remap[reg_arr]

        ox, oy, oz = minx - g_min_x, miny - g_min_y, minz - g_min_z
        nz = mapped > 0
        dst = blocks_3d[ox : ox + aw, oy : oy + ah, oz : oz + al]
        dst[nz] = mapped[nz]

        ent_count += len(reg.get("Entities", []))
        for te in reg.get("TileEntities", []):
            if len(tile_ents) < limits.max_tile_entities and isinstance(te, dict):
                tx = int(te.get("x", 0))
                ty = int(te.get("y", 0))
                tz = int(te.get("z", 0))
                tile_ents.append(
                    {
                        "x": px + tx - g_min_x,
                        "y": py + ty - g_min_y,
                        "z": pz + tz - g_min_z,
                        "id": str(te.get("id", "unknown")),
                    }
                )

    warnings: Dict[str, Any] = {}
    if len(reg_bounds) > 1:
        warnings["multiregion_merged"] = len(reg_bounds)

    palette = tuple(palette_list)
    mc_ver = root.get("MinecraftDataVersion")
    return CanonicalStructure(
        palette=palette,
        blocks=blocks_3d,
        source_format="litematic",
        data_version=int(mc_ver) if mc_ver is not None else None,
        block_entities=tile_ents,
        entities_count=ent_count,
        multi_block_groups=_detect_multi_blocks(blocks_3d, palette),
        conversion_warnings=warnings,
        provenance=provenance,
    )


def _decode_vanilla_nbt(
    root: nbtlib.Compound, limits: ResourceLimits, provenance: Dict[str, Any]
) -> CanonicalStructure:
    size = root["size"]
    w, h, d = int(size[0]), int(size[1]), int(size[2])
    _validate_dims(w, h, d, limits)

    raw_pal = root["palette"]
    if len(raw_pal) > limits.max_palette_size:
        raise ResourceLimitError("vanilla structure palette exceeds limit")

    palette_list = ["minecraft:air"]
    state_to_idx: Dict[str, int] = {"minecraft:air": 0}
    pal_map: List[int] = []

    for entry in raw_pal:
        name = str(entry.get("Name", "minecraft:air"))
        props = {str(k): str(v) for k, v in entry.get("Properties", {}).items()}
        canon = normalize_modern_block_state(format_block_state(name, props))
        if canon not in state_to_idx:
            state_to_idx[canon] = len(palette_list)
            palette_list.append(canon)
        pal_map.append(state_to_idx[canon])

    blocks_3d = np.zeros((w, h, d), dtype=np.int32)
    tile_ents: List[Dict[str, Any]] = []
    for blk in root["blocks"]:
        px, py, pz = [int(v) for v in blk["pos"]]
        st = int(blk["state"])
        if not (0 <= px < w and 0 <= py < h and 0 <= pz < d):
            raise FormatError(f"vanilla block position out of bounds: {(px, py, pz)}")
        if not (0 <= st < len(pal_map)):
            raise FormatError(f"vanilla block state index out of bounds: {st}")
        blocks_3d[px, py, pz] = pal_map[st]
        if "nbt" in blk and len(tile_ents) < limits.max_tile_entities:
            tile_ents.append(
                {
                    "x": px,
                    "y": py,
                    "z": pz,
                    "id": str(blk["nbt"].get("id", "unknown")),
                }
            )

    palette = tuple(palette_list)
    return CanonicalStructure(
        palette=palette,
        blocks=blocks_3d,
        source_format="vanilla_nbt",
        data_version=int(root["DataVersion"]) if "DataVersion" in root else None,
        block_entities=tile_ents,
        entities_count=len(root.get("entities", [])),
        multi_block_groups=_detect_multi_blocks(blocks_3d, palette),
        conversion_warnings={},
        provenance=provenance,
    )


def trim_air_bounds(struct: CanonicalStructure) -> CanonicalStructure:
    """Strip outer air bounding boxes while adjusting block_entities and multi-block coords."""
    nz = np.argwhere(struct.blocks > 0)
    if len(nz) == 0:
        raise FormatError("structure contains zero non-air blocks")
    mn = nz.min(axis=0)
    mx = nz.max(axis=0)
    ox, oy, oz = int(mn[0]), int(mn[1]), int(mn[2])
    ex, ey, ez = int(mx[0]) + 1, int(mx[1]) + 1, int(mx[2]) + 1
    trimmed = struct.blocks[ox:ex, oy:ey, oz:ez].copy()

    if (ox, oy, oz) == (0, 0, 0) and trimmed.shape == struct.blocks.shape:
        return struct

    shifted_be = []
    for be in struct.block_entities:
        nx, ny, nz_c = be["x"] - ox, be["y"] - oy, be["z"] - oz
        if 0 <= nx < trimmed.shape[0] and 0 <= ny < trimmed.shape[1] and 0 <= nz_c < trimmed.shape[2]:
            shifted_be.append({**be, "x": nx, "y": ny, "z": nz_c})

    shifted_groups = []
    for g in struct.multi_block_groups:
        cells = [[c[0] - ox, c[1] - oy, c[2] - oz] for c in g["cells"]]
        shifted_groups.append({**g, "cells": cells})

    warnings = dict(struct.conversion_warnings)
    warnings["air_trimmed_offset"] = [ox, oy, oz]

    return CanonicalStructure(
        palette=struct.palette,
        blocks=trimmed,
        source_format=struct.source_format,
        data_version=struct.data_version,
        block_entities=shifted_be,
        entities_count=struct.entities_count,
        multi_block_groups=shifted_groups,
        conversion_warnings=warnings,
        provenance=struct.provenance,
    )


def ingest_bytes(
    nbt_bytes: bytes,
    limits: Optional[ResourceLimits] = None,
    provenance: Optional[Dict[str, Any]] = None,
    trim_air: bool = True,
) -> CanonicalStructure:
    """Decode uncompressed NBT bytes into a CanonicalStructure by header schema."""
    lim = limits or ResourceLimits()
    prov = provenance or {}
    pre = _preflight_nbt(nbt_bytes, lim)
    top_keys = pre["top_keys"]

    try:
        nbt_file = nbtlib.File.parse(io.BytesIO(nbt_bytes))
    except Exception as exc:
        raise FormatError(f"nbtlib parse failed: {exc}") from exc

    # Unwrap empty-named root if nbtlib stores inner compound directly
    root = nbt_file

    if {"Width", "Height", "Length", "Blocks"} <= top_keys.keys():
        struct_obj = _decode_mcedit(root, lim, prov)
    elif "Schematic" in top_keys and isinstance(root.get("Schematic"), dict):
        sch = root["Schematic"]
        if {"Width", "Height", "Length", "Blocks"} <= sch.keys() and isinstance(sch["Blocks"], dict):
            struct_obj = _decode_sponge(root, lim, prov)
        elif {"Width", "Height", "Length", "BlockData"} <= sch.keys():
            struct_obj = _decode_sponge(root, lim, prov)
        elif {"Width", "Height", "Length", "Blocks"} <= sch.keys():
            struct_obj = _decode_mcedit(sch, lim, prov)
        else:
            raise FormatError("unrecognized Schematic compound schema")
    elif "BlockData" in top_keys and ("Palette" in top_keys or "BlockPalette" in top_keys):
        struct_obj = _decode_sponge(root, lim, prov)
    elif "Regions" in top_keys:
        struct_obj = _decode_litematic(root, lim, prov)
    elif {"size", "palette", "blocks"} <= top_keys.keys():
        struct_obj = _decode_vanilla_nbt(root, lim, prov)
    else:
        raise FormatError(f"unsupported NBT schema keys: {sorted(top_keys.keys())}")

    if trim_air:
        struct_obj = trim_air_bounds(struct_obj)
    return struct_obj


def ingest_file(
    filepath: str | Path,
    limits: Optional[ResourceLimits] = None,
    trim_air: bool = True,
    root_dir: Optional[Path] = None,
) -> CanonicalStructure:
    """Safely ingest any supported schematic file regardless of filename extension."""
    lim = limits or ResourceLimits()
    path = Path(filepath)
    _, nbt_bytes, md5, sha256 = read_bounded_bytes(path, lim)
    rel = path.relative_to(root_dir).as_posix() if root_dir else path.name
    provenance = {
        "filename": path.name,
        "relpath": rel,
        "md5": md5,
        "sha256": sha256,
        "file_size": path.stat().st_size,
        "license_status": "UNVERIFIED_SCRAPE",
    }
    return ingest_bytes(nbt_bytes, limits=lim, provenance=provenance, trim_air=trim_air)

"""Non-destructive Phase 1 corpus audit, deduplication, leak-free splitting, and visualization."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import random
import re
import struct
import time
import tracemalloc
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from .ingest import (
    FormatError,
    IngestError,
    ResourceLimitError,
    ResourceLimits,
    ingest_file,
    trim_air_bounds,
    validate_tier1,
)
from .palette import project_semantic_view
from .schema import CanonicalStructure, SemanticRole, SemanticView

# Role RGBA table (0..13) used for fast orthographic visual verification
ROLE_RGB: Dict[int, Tuple[float, float, float]] = {
    int(SemanticRole.AIR): (1.0, 1.0, 1.0),
    int(SemanticRole.FOUNDATION): (0.32, 0.34, 0.38),
    int(SemanticRole.FLOOR): (0.62, 0.56, 0.45),
    int(SemanticRole.WALL): (0.76, 0.68, 0.55),
    int(SemanticRole.PILLAR): (0.48, 0.31, 0.18),
    int(SemanticRole.ROOF): (0.76, 0.27, 0.22),
    int(SemanticRole.WINDOW): (0.35, 0.78, 0.92),
    int(SemanticRole.DOOR): (0.90, 0.52, 0.14),
    int(SemanticRole.STAIR): (0.88, 0.74, 0.25),
    int(SemanticRole.WATERLOGGED_STRUCT): (0.16, 0.62, 0.65),
    int(SemanticRole.FLUID): (0.14, 0.44, 0.88),
    int(SemanticRole.DECOR): (0.86, 0.42, 0.70),
    int(SemanticRole.TERRAIN): (0.28, 0.64, 0.28),
    int(SemanticRole.UNKNOWN): (0.85, 0.10, 0.85),
}

NOISE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "pixel_art",
        re.compile(r"(?<![a-zA-Z0-9])(pixel[\s_]*art|pixelart|map[\s_]*art|nsfw)(?![a-zA-Z0-9])", re.IGNORECASE),
    ),
    (
        "redstone_contraption",
        re.compile(
            r"(?<![a-zA-Z0-9])(redstone|auto[-_\s]?sorter|super[\s_]*smelter|smelter|piston[\s_]*door|"
            r"door[\s_]*trap|mob[\s_]*spawner|spawner[\s_]*farm|24[\s_]*hour[\s_]*clock|"
            r"flying[\s_]*machine|tnt[\s_]*cannon|xp[\s_]*farm|mob[\s_]*farm|iron[\s_]*farm|"
            r"gold[\s_]*farm|cactus[\s_]*farm|sugar[\s_]*cane[\s_]*farm)(?![a-zA-Z0-9])",
            re.IGNORECASE,
        ),
    ),
    (
        "vehicle_craft",
        re.compile(
            r"(?<![a-zA-Z0-9])(airbus|boeing|747|airplane|battleship|warship|pirate[\s_]*ship|"
            r"spaceship|starship|helicopter|submarine|locomotive|freight[\s_]*train|"
            r"(?:\d+[-_\s]?wheeler[\s_]*)?truck|flatbed[\s_]*trailer)(?![a-zA-Z0-9])",
            re.IGNORECASE,
        ),
    ),
    (
        "statue_organics",
        re.compile(
            r"(?<![a-zA-Z0-9])(statue|iron[\s_]*golem|skyrim[\s_]*dragon|rayquaza|charizard|"
            r"pikachu|2b2t[\s_]*jesus|jesus[\s_]*donut)(?![a-zA-Z0-9])",
            re.IGNORECASE,
        ),
    ),
    (
        "arena_map",
        re.compile(
            r"(?<![a-zA-Z0-9])(pvp[\s_]*arena|1[\s_]*vs[\s_]*1|1[\s_]*v[\s_]*1|1v1|bedwars|skywars|"
            r"parkour[\s_]*map|survival[\s_]*games|golf[\s_]*course|tnt[\s_]*run|death[\s_]*star)(?![a-zA-Z0-9])",
            re.IGNORECASE,
        ),
    ),
)

DELIBERATE_ARCH_ROLES = {
    int(SemanticRole.FOUNDATION),
    int(SemanticRole.FLOOR),
    int(SemanticRole.PILLAR),
    int(SemanticRole.ROOF),
    int(SemanticRole.WINDOW),
    int(SemanticRole.DOOR),
    int(SemanticRole.STAIR),
    int(SemanticRole.WATERLOGGED_STRUCT),
}


@dataclass(frozen=True)
class AuditConfig:
    """Configuration for reproducible non-destructive Phase 1 curation."""

    input_dir: Path
    output_dir: Path
    limits: ResourceLimits = ResourceLimits()
    seed: int = 42
    split_ratios: Tuple[float, float, float] = (0.75, 0.15, 0.10)
    ml_max_axis: int = 64
    max_save_voxels: int = 2_000_000
    save_npz: bool = True
    render_samples: bool = True


def _dihedral_min_hash(arr: np.ndarray, prefix_bytes: bytes = b"") -> str:
    """Return 20-hex SHA-256 minimum across all 8 horizontal dihedral symmetries (D4)."""
    best: Optional[bytes] = None
    elem_bytes = int(arr.dtype.itemsize)
    for flip_x in (False, True):
        base = np.flip(arr, axis=0) if flip_x else arr
        for k in range(4):
            t = np.rot90(base, k=k, axes=(0, 2))
            header = struct.pack(
                ">3IB", int(t.shape[0]), int(t.shape[1]), int(t.shape[2]), elem_bytes
            )
            digest = hashlib.sha256(
                prefix_bytes + header + np.ascontiguousarray(t).tobytes()
            ).digest()
            if best is None or digest < best:
                best = digest
    assert best is not None
    return best.hex()[:20]


def compute_dihedral_hashes(
    struct: CanonicalStructure, sv: SemanticView
) -> Tuple[str, str]:
    """Compute palette-order-independent exact and role+material D4 geometry hashes."""
    # Remap palette to lexicographically sorted order -> 4x smaller uint16 exact grid
    sorted_states = sorted((st, i) for i, st in enumerate(struct.palette))
    rank_dtype = np.uint16 if len(sorted_states) <= 65535 else np.uint32
    old_to_sorted = np.zeros(len(struct.palette), dtype=rank_dtype)
    for new_rank, (_, old_idx) in enumerate(sorted_states):
        old_to_sorted[old_idx] = new_rank
    sorted_grid = old_to_sorted[struct.blocks]
    pal_digest = hashlib.sha256(
        "\n".join(st for st, _ in sorted_states).encode("utf-8")
    ).digest()
    exact_hash = _dihedral_min_hash(sorted_grid, prefix_bytes=pal_digest)

    role_mat = ((sv.role.astype(np.uint8) & 0x0F) << 4) | (
        sv.material_group.astype(np.uint8) & 0x0F
    )
    role_mat_hash = _dihedral_min_hash(role_mat)
    return exact_hash, role_mat_hash


CATEGORY_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("castle_fortress", re.compile(r"\b(castle|fortress|fort|citadel|keep|bastion|palace)\b", re.IGNORECASE)),
    ("tower_spire", re.compile(r"\b(tower|lighthouse|spire|windmill|watchtower|clocktower|pagoda|skyscraper|scyscraper)\b", re.IGNORECASE)),
    ("temple_church", re.compile(r"\b(church|cathedral|temple|chapel|abbey|monastery|shrine|mosque)\b", re.IGNORECASE)),
    ("modern_villa", re.compile(r"\b(modern|villa|skyscraper|office|apartment|hotel|hospital|school|mall|station)\b", re.IGNORECASE)),
    ("house_cottage", re.compile(r"\b(house|home|cottage|cabin|mansion|chalet|hut|lodge|tavern|inn|manor|bungalow|shop|bakery|blacksmith|library)\b", re.IGNORECASE)),
    ("barn_mill_farm", re.compile(r"\b(barn|stable|windmill|greenhouse|shed|silo)\b", re.IGNORECASE)),
    ("bridge_gate", re.compile(r"\b(bridge|gate|aqueduct|arch|gazebo|pavilion|fountain|dock|pier)\b", re.IGNORECASE)),
)


def _infer_category_hint(filename: str, noise_flags: List[str]) -> str:
    if noise_flags:
        return f"quarantined:{noise_flags[0]}"
    for cat, pat in CATEGORY_PATTERNS:
        if pat.search(filename):
            return cat
    return "other_building"


def _get_peak_rss_mb() -> Optional[float]:
    """Return peak process working set in MiB across Windows/POSIX if available."""
    if os.name == "nt":
        try:
            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_uint32),
                    ("PageFaultCount", ctypes.c_uint32),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PMC()
            pmc.cb = ctypes.sizeof(_PMC)
            k32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi.GetProcessMemoryInfo.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_PMC),
                ctypes.c_uint32,
            ]
            handle = k32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return round(pmc.PeakWorkingSetSize / (1024 * 1024), 2)
        except Exception:
            return None
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(rss / 1024.0, 2)
    except Exception:
        return None


def _percentile_stats(values: List[float | int]) -> Dict[str, float]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": round(float(np.min(arr)), 4),
        "p25": round(float(np.percentile(arr, 25)), 4),
        "median": round(float(np.median(arr)), 4),
        "p75": round(float(np.percentile(arr, 75)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return int(path.stat().st_size)
    return sum(int(p.stat().st_size) for p in path.rglob("*") if p.is_file())


def strip_terrain_base(
    struct: CanonicalStructure, sv: SemanticView
) -> Tuple[CanonicalStructure, SemanticView, int]:
    """Conservatively strip pure base terrain layers from derived working copy.

    Never mutates raw files on disk; stops immediately if any slice contains
    deliberate architectural blocks or <85% terrain/fluid blocks.
    """
    _, h, _ = struct.shape
    if h <= 2:
        return struct, sv, 0

    max_strip = min(h - 2, max(1, h // 2))
    y_cut = 0
    for y in range(max_strip):
        r_slice = sv.role[:, y, :]
        nz_mask = r_slice > 0
        nz = int(np.count_nonzero(nz_mask))
        if nz == 0:
            y_cut = y + 1
            continue
        # Any doors/windows/stairs/roofs/pillars/floors/waterlogged blocks stop stripping immediately
        has_delib = bool(
            np.isin(r_slice, [
                int(SemanticRole.FLOOR),
                int(SemanticRole.PILLAR),
                int(SemanticRole.ROOF),
                int(SemanticRole.WINDOW),
                int(SemanticRole.DOOR),
                int(SemanticRole.STAIR),
                int(SemanticRole.WATERLOGGED_STRUCT),
            ]).any()
        )
        if has_delib:
            break
        terr_fluid = int(
            np.count_nonzero(
                (r_slice == int(SemanticRole.TERRAIN))
                | (r_slice == int(SemanticRole.FLUID))
            )
        )
        # Allow pure bedrock/dirt/grass/sand/water base slices
        if (terr_fluid / nz) < 0.85:
            break
        y_cut = y + 1

    if y_cut <= 0 or y_cut >= h:
        return struct, sv, 0

    # Ensure there are still non-air blocks above y_cut
    if int(np.count_nonzero(struct.blocks[:, y_cut:, :])) == 0:
        return struct, sv, 0

    shifted_be = []
    for be in struct.block_entities:
        ny = int(be["y"]) - y_cut
        if ny >= 0:
            shifted_be.append({**be, "y": ny})

    shifted_groups = []
    for g in struct.multi_block_groups:
        cells = [[c[0], c[1] - y_cut, c[2]] for c in g["cells"]]
        if all(c[1] >= 0 for c in cells):
            shifted_groups.append({**g, "cells": cells})

    warnings = dict(struct.conversion_warnings)
    warnings["terrain_base_layers_stripped"] = y_cut

    sliced = CanonicalStructure(
        palette=struct.palette,
        blocks=struct.blocks[:, y_cut:, :].copy(),
        source_format=struct.source_format,
        data_version=struct.data_version,
        block_entities=shifted_be,
        entities_count=struct.entities_count,
        multi_block_groups=shifted_groups,
        conversion_warnings=warnings,
        provenance=struct.provenance,
    )
    trimmed = trim_air_bounds(sliced)
    return trimmed, project_semantic_view(trimmed), y_cut


def _semantic_metrics(struct: CanonicalStructure, sv: SemanticView) -> Dict[str, Any]:
    r = sv.role
    nz = int(np.count_nonzero(r > 0))
    if nz == 0:
        return {
            "non_air": 0,
            "arch_count": 0,
            "arch_frac": 0.0,
            "terrain_frac": 0.0,
            "fluid_frac": 0.0,
            "decor_frac": 0.0,
            "unknown_frac": 0.0,
        }
    terrain_cnt = int(np.count_nonzero(r == int(SemanticRole.TERRAIN)))
    fluid_cnt = int(np.count_nonzero(r == int(SemanticRole.FLUID)))
    decor_cnt = int(np.count_nonzero(r == int(SemanticRole.DECOR)))
    unk_cnt = int(np.count_nonzero(sv.is_uncertain_role))
    # Architectural blocks: foundation, floor, wall, pillar, roof, window, door, stair, waterlogged_struct
    arch_cnt = int(
        np.count_nonzero(
            (r >= int(SemanticRole.FOUNDATION))
            & (r <= int(SemanticRole.WATERLOGGED_STRUCT))
        )
    )
    return {
        "non_air": nz,
        "arch_count": arch_cnt,
        "arch_frac": round(arch_cnt / nz, 4),
        "terrain_frac": round(terrain_cnt / nz, 4),
        "fluid_frac": round(fluid_cnt / nz, 4),
        "decor_frac": round(decor_cnt / nz, 4),
        "unknown_frac": round(unk_cnt / nz, 4),
    }


def classify_noise_and_category(
    filename: str,
    struct: CanonicalStructure,
    sv: SemanticView,
    metrics: Dict[str, Any],
    ml_max_axis: int = 64,
) -> Dict[str, Any]:
    """Evaluate noise/quarantine flags and category hints transparently."""
    keyword_flags: List[str] = []
    for label, pat in NOISE_PATTERNS:
        if pat.search(filename):
            keyword_flags.append(label)

    # Check leaf fraction explicitly (vegetation trees vs built structures)
    leaf_idx = [
        i for i, st in enumerate(struct.palette) if "_leaves" in st.split("[", 1)[0]
    ]
    nz = max(1, int(metrics["non_air"]))
    leaf_cnt = int(np.count_nonzero(np.isin(struct.blocks, leaf_idx))) if leaf_idx else 0
    leaf_frac = round(leaf_cnt / nz, 4)

    noise_flags: List[str] = list(keyword_flags)
    if min(struct.shape) == 1 and max(struct.shape) >= 8:
        noise_flags.append("flat_2d_billboard")
    if (metrics["terrain_frac"] + metrics["fluid_frac"]) > 0.65:
        noise_flags.append("terrain_or_fluid_dominated")
    if leaf_frac > 0.60:
        noise_flags.append("foliage_dominated")
    if metrics["arch_count"] < 20 or metrics["arch_frac"] < 0.15:
        noise_flags.append("low_architectural_signal")
    if metrics["unknown_frac"] > 0.25:
        noise_flags.append("high_uncertain_role_ratio")

    max_dim = max(struct.shape)
    is_clean_architectural = len(noise_flags) == 0
    is_technically_eligible = is_clean_architectural and (max_dim <= ml_max_axis)

    return {
        "keyword_flags": keyword_flags,
        "leaf_frac": leaf_frac,
        "noise_flags": noise_flags,
        "max_dim": max_dim,
        "fits_32": max_dim <= 32,
        "fits_48": max_dim <= 48,
        "fits_64": max_dim <= 64,
        "fits_128": max_dim <= 128,
        "is_clean_architectural": is_clean_architectural,
        "is_technically_eligible": is_technically_eligible,
    }


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _normalized_stem(filename: str) -> str:
    s = re.sub(r"\s*-\s*\(mcbuild_org\)\.[^.]+$", "", filename, flags=re.IGNORECASE)
    s = re.sub(r"\.[^.]+$", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    s = re.sub(r"\b(v?\d+|ii|iii|iv|schematic|copy|new|final|updated|fixed|version)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _best_d4_role_iou(v1: np.ndarray, v2: np.ndarray) -> Tuple[float, float]:
    """Return best (occ_iou, role_iou) between two SemanticRole grids over all 8 D4 symmetries."""
    nz1 = int(np.count_nonzero(v1 > 0))
    nz2 = int(np.count_nonzero(v2 > 0))
    if nz1 == 0 or nz2 == 0:
        return 0.0, 0.0
    best_occ = 0.0
    best_role = 0.0
    for fx in (False, True):
        base = np.flip(v2, axis=0) if fx else v2
        for k in range(4):
            t = np.rot90(base, k=k, axes=(0, 2))
            cw = min(v1.shape[0], t.shape[0])
            ch = min(v1.shape[1], t.shape[1])
            cd = min(v1.shape[2], t.shape[2])
            a = v1[:cw, :ch, :cd]
            bt = t[:cw, :ch, :cd]
            ao = a > 0
            bo = bt > 0
            inter_occ = int(np.count_nonzero(ao & bo))
            uni = nz1 + nz2 - inter_occ
            if uni <= 0:
                continue
            occ_iou = inter_occ / uni
            inter_role = int(np.count_nonzero(ao & (a == bt)))
            role_iou = inter_role / uni
            if occ_iou > best_occ:
                best_occ = occ_iou
            if role_iou > best_role:
                best_role = role_iou
    return best_occ, best_role


def assign_family_clusters(
    records: List[Dict[str, Any]],
    npz_root: Optional[Path] = None,
    role_arrays: Optional[Dict[int, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Cluster exact MD5, D4 transform, and geometric near-duplicate builds into structure_family_id."""
    valid_idxs = [i for i, r in enumerate(records) if r.get("tier1_valid")]
    uf = _UnionFind(len(records))

    by_md5: Dict[str, int] = {}
    by_exact_d4: Dict[str, int] = {}
    by_role_mat_d4: Dict[str, int] = {}

    exact_md5_dups = 0
    exact_d4_dups = 0
    role_mat_dups = 0
    near_dup_merges = 0

    for idx in valid_idxs:
        rec = records[idx]
        md5 = rec.get("raw_md5")
        if md5:
            if md5 in by_md5:
                uf.union(by_md5[md5], idx)
                exact_md5_dups += 1
            else:
                by_md5[md5] = idx

        ed4 = rec.get("exact_d4_hash")
        if ed4 and rec.get("stripped_non_air", 0) >= 8:
            if ed4 in by_exact_d4:
                uf.union(by_exact_d4[ed4], idx)
                exact_d4_dups += 1
            else:
                by_exact_d4[ed4] = idx

        rmd4 = rec.get("role_mat_d4_hash")
        if rmd4 and rec.get("stripped_non_air", 0) >= 16:
            if rmd4 in by_role_mat_d4:
                uf.union(by_role_mat_d4[rmd4], idx)
                role_mat_dups += 1
            else:
                by_role_mat_d4[rmd4] = idx

    # Pass 2: Geometric D4 near-duplicate clustering across compatible 3D footprints
    near_candidates: List[Tuple[int, int, int, int, int, str]] = []
    for idx in valid_idxs:
        rec = records[idx]
        shape = rec.get("stripped_shape")
        nz = int(rec.get("stripped_non_air", 0))
        if not shape or min(shape) < 2 or nz < 20:
            continue
        has_array = (role_arrays is not None and idx in role_arrays) or (
            npz_root is not None and bool(rec.get("npz_path"))
        )
        if not has_array:
            continue
        w, h, d = int(shape[0]), int(shape[1]), int(shape[2])
        stem = _normalized_stem(str(rec.get("filename") or rec.get("relpath") or ""))
        near_candidates.append((idx, min(w, d), h, max(w, d), nz, stem))

    role_cache: Dict[int, np.ndarray] = {}

    def _get_role(i_rec: int) -> np.ndarray:
        if i_rec in role_cache:
            return role_cache[i_rec]
        if role_arrays is not None and i_rec in role_arrays:
            arr = role_arrays[i_rec]
        else:
            assert npz_root is not None
            st = CanonicalStructure.load_npz(npz_root / str(records[i_rec]["npz_path"]))
            arr = project_semantic_view(st).role
        role_cache[i_rec] = arr
        return arr

    near_pairs_log: List[Dict[str, Any]] = []
    for pos_a in range(len(near_candidates)):
        ia, mna, ha, mxa, nza, stema = near_candidates[pos_a]
        for pos_b in range(pos_a + 1, len(near_candidates)):
            ib, mnb, hb, mxb, nzb, stemb = near_candidates[pos_b]
            if uf.find(ia) == uf.find(ib):
                continue
            if abs(mna - mnb) > 2 or abs(ha - hb) > 2 or abs(mxa - mxb) > 2:
                continue
            if min(nza, nzb) / max(nza, nzb) < 0.78:
                continue
            occ_iou, role_iou = _best_d4_role_iou(_get_role(ia), _get_role(ib))
            if role_iou >= 0.85 and occ_iou >= 0.85:
                uf.union(ia, ib)
                near_dup_merges += 1
                if len(near_pairs_log) < 25:
                    near_pairs_log.append(
                        {
                            "a": records[ia]["relpath"],
                            "b": records[ib]["relpath"],
                            "occ_iou": round(occ_iou, 4),
                            "role_iou": round(role_iou, 4),
                        }
                    )

    groups: Dict[int, List[int]] = defaultdict(list)
    for idx in valid_idxs:
        groups[uf.find(idx)].append(idx)

    sample_clusters: List[Dict[str, Any]] = []
    for _, member_idxs in sorted(groups.items()):
        # Deterministic family id derived from sorted member exact hashes / relpaths
        member_keys = sorted(
            records[i].get("role_mat_d4_hash") or records[i]["relpath"] for i in member_idxs
        )
        fam_hash = hashlib.sha256("|".join(member_keys).encode("utf-8")).hexdigest()[:12]
        fam_id = f"fam_{fam_hash}"

        # Pick canonical primary exemplar: highest arch_count, lowest unknown_frac, lexicographical relpath
        best_idx = max(
            member_idxs,
            key=lambda i: (
                1 if records[i].get("is_clean_architectural") else 0,
                records[i].get("stripped_arch_count", 0),
                -records[i].get("stripped_unknown_frac", 1.0),
                "" if records[i].get("relpath") is None else records[i]["relpath"],
            ),
        )
        # Re-tiebreak lexicographically ascending on relpath when primary scores tie
        best_score = (
            1 if records[best_idx].get("is_clean_architectural") else 0,
            records[best_idx].get("stripped_arch_count", 0),
            -records[best_idx].get("stripped_unknown_frac", 1.0),
        )
        tied = [
            i
            for i in member_idxs
            if (
                1 if records[i].get("is_clean_architectural") else 0,
                records[i].get("stripped_arch_count", 0),
                -records[i].get("stripped_unknown_frac", 1.0),
            )
            == best_score
        ]
        primary_idx = min(tied, key=lambda i: records[i]["relpath"])
        primary_rel = records[primary_idx]["relpath"]

        for i in member_idxs:
            records[i]["structure_family_id"] = fam_id
            records[i]["family_size"] = len(member_idxs)
            records[i]["is_family_primary"] = i == primary_idx
            records[i]["duplicate_of"] = None if i == primary_idx else primary_rel

        if len(member_idxs) > 1 and len(sample_clusters) < 25:
            sample_clusters.append(
                {
                    "structure_family_id": fam_id,
                    "size": len(member_idxs),
                    "primary": primary_rel,
                    "members": [records[i]["relpath"] for i in member_idxs],
                }
            )

    return {
        "valid_structures": len(valid_idxs),
        "unique_families": len(groups),
        "duplicate_members_removed": len(valid_idxs) - len(groups),
        "exact_md5_collisions": exact_md5_dups,
        "exact_d4_collisions": exact_d4_dups,
        "role_mat_d4_collisions": role_mat_dups,
        "near_duplicate_d4_merges": near_dup_merges,
        "multi_member_family_count": sum(1 for m in groups.values() if len(m) > 1),
        "near_duplicate_examples": near_pairs_log,
        "sample_duplicate_clusters": sample_clusters,
    }


def _size_bucket(max_dim: int) -> str:
    if max_dim <= 32:
        return "le_32"
    if max_dim <= 48:
        return "33_48"
    if max_dim <= 64:
        return "49_64"
    if max_dim <= 128:
        return "65_128"
    return "gt_128"


def assign_leak_free_splits(
    records: List[Dict[str, Any]],
    ratios: Tuple[float, float, float] = (0.75, 0.15, 0.10),
    seed: int = 42,
) -> Dict[str, Any]:
    """Deterministically assign train/val/test splits grouped strictly by structure_family_id."""
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"split_ratios must sum to 1.0, got {ratios}")

    # Default everyone to excluded first
    for rec in records:
        rec["split"] = "excluded"

    # Gather eligible clean architectural families
    fam_members: Dict[str, List[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        if rec.get("tier1_valid") and rec.get("is_clean_architectural") and rec.get("structure_family_id"):
            fam_members[rec["structure_family_id"]].append(idx)

    # Represent each family by its primary clean member (or first clean member if primary wasn't clean)
    strata: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for fam_id, idxs in sorted(fam_members.items()):
        prim = next((i for i in idxs if records[i].get("is_family_primary")), idxs[0])
        bucket = _size_bucket(int(records[prim]["max_dim"]))
        fmt = str(records[prim].get("source_format", "unknown"))
        strata[(bucket, fmt)].append(fam_id)

    rng = random.Random(seed)
    fam_to_split: Dict[str, str] = {}

    # Track fractional quotas globally across strata for smooth 75/15/10 proportions
    ordered_fams: List[str] = []
    for stratum_key in sorted(strata.keys()):
        fams = sorted(strata[stratum_key])
        rng.shuffle(fams)
        ordered_fams.extend(fams)

    # Interleave deterministic allocation per stratum using Largest-Remainder / running target
    r_train, r_val, r_test = ratios
    counts = {"train": 0, "val": 0, "test": 0}
    total_assigned = 0
    for fam_id in ordered_fams:
        total_assigned += 1
        targets = {
            "train": total_assigned * r_train,
            "val": total_assigned * r_val,
            "test": total_assigned * r_test,
        }
        chosen = max(
            ("train", "val", "test"),
            key=lambda k: (targets[k] - counts[k], 1 if k == "train" else 0),
        )
        fam_to_split[fam_id] = chosen
        counts[chosen] += 1

    for fam_id, idxs in fam_members.items():
        sp = fam_to_split[fam_id]
        for idx in idxs:
            records[idx]["split"] = sp

    # Hard leak verification across train / val / test
    _verify_no_split_leakage(records)

    split_counts_all = Counter(r["split"] for r in records if r["split"] != "excluded")
    split_counts_primary = Counter(
        r["split"] for r in records if r["split"] != "excluded" and r.get("is_family_primary")
    )
    split_counts_le48 = Counter(
        r["split"]
        for r in records
        if r["split"] != "excluded" and r.get("is_family_primary") and r.get("fits_48")
    )
    split_counts_le64 = Counter(
        r["split"]
        for r in records
        if r["split"] != "excluded" and r.get("is_family_primary") and r.get("fits_64")
    )
    return {
        "eligible_families": len(fam_members),
        "eligible_records": sum(len(v) for v in fam_members.values()),
        "family_split_counts": dict(split_counts_primary),
        "record_split_counts": dict(split_counts_all),
        "family_split_counts_le48": dict(split_counts_le48),
        "family_split_counts_le64": dict(split_counts_le64),
    }


def _verify_no_split_leakage(records: List[Dict[str, Any]]) -> None:
    seen_fams: Dict[str, str] = {}
    seen_md5: Dict[str, str] = {}
    seen_ed4: Dict[str, str] = {}
    seen_rmd4: Dict[str, str] = {}

    for rec in records:
        sp = rec.get("split")
        if sp not in ("train", "val", "test"):
            continue
        fam = rec.get("structure_family_id")
        if fam:
            if fam in seen_fams and seen_fams[fam] != sp:
                raise RuntimeError(f"structure_family_id leak: {fam}")
            seen_fams[fam] = sp
        md5 = rec.get("raw_md5")
        if md5:
            if md5 in seen_md5 and seen_md5[md5] != sp:
                raise RuntimeError(f"raw_md5 leak: {md5}")
            seen_md5[md5] = sp
        ed4 = rec.get("exact_d4_hash")
        if ed4 and rec.get("stripped_non_air", 0) >= 8:
            if ed4 in seen_ed4 and seen_ed4[ed4] != sp:
                raise RuntimeError(f"exact_d4_hash leak: {ed4}")
            seen_ed4[ed4] = sp
        rmd4 = rec.get("role_mat_d4_hash")
        if rmd4 and rec.get("stripped_non_air", 0) >= 16:
            if rmd4 in seen_rmd4 and seen_rmd4[rmd4] != sp:
                raise RuntimeError(f"role_mat_d4_hash leak: {rmd4}")
            seen_rmd4[rmd4] = sp


def _orthographic_projection_rgb(
    roles: np.ndarray, view: str
) -> np.ndarray:
    """Render vectorized orthographic RGB image (height, width, 3) with depth shading.

    Uses SemanticRole colors and nearest-surface depth attenuation.
    """
    # Input roles has shape (X, Y, Z)
    if view == "front":
        # View along +Z from z=0 -> project onto (Y vertical, X horizontal)
        # Transpose to (X, Z, Y) then search along Z (axis=1)
        vol = np.transpose(roles, (1, 0, 2))[::-1, :, :]  # (Y_inv, X, Z)
        depth_len = vol.shape[2]
        occ = vol > 0
        any_occ = occ.any(axis=2)
        first_idx = np.argmax(occ, axis=2)
        r_img = np.take_along_axis(vol, first_idx[:, :, None], axis=2)[:, :, 0]
    elif view == "side":
        # View along +X -> project onto (Y vertical, Z horizontal)
        vol = np.transpose(roles, (1, 2, 0))[::-1, :, :]  # (Y_inv, Z, X)
        depth_len = vol.shape[2]
        occ = vol > 0
        any_occ = occ.any(axis=2)
        first_idx = np.argmax(occ, axis=2)
        r_img = np.take_along_axis(vol, first_idx[:, :, None], axis=2)[:, :, 0]
    elif view == "top":
        # Top-down view along -Y -> highest Y for each (Z, X)
        vol = np.transpose(roles, (2, 0, 1))[:, :, ::-1]  # (Z, X, Y_top_first)
        depth_len = vol.shape[2]
        occ = vol > 0
        any_occ = occ.any(axis=2)
        first_idx = np.argmax(occ, axis=2)
        r_img = np.take_along_axis(vol, first_idx[:, :, None], axis=2)[:, :, 0]
    else:
        raise ValueError(f"unknown view {view}")

    lut = np.zeros((16, 3), dtype=np.float32)
    for k, rgb in ROLE_RGB.items():
        lut[k] = rgb

    rgb_img = np.ones((r_img.shape[0], r_img.shape[1], 3), dtype=np.float32) * 0.96
    safe_roles = np.clip(r_img, 0, 13)
    fg = lut[safe_roles]
    shade = 1.0 - 0.35 * (first_idx.astype(np.float32) / max(1, depth_len - 1))
    shaded = np.clip(fg * shade[:, :, None], 0.0, 1.0)
    rgb_img[any_occ] = shaded[any_occ]
    return rgb_img


def render_contact_sheet(
    items: List[Tuple[Dict[str, Any], CanonicalStructure, SemanticView]],
    out_path: Path,
    title: str,
) -> None:
    """Render a multi-structure, multi-view (Front / Side / Top) PNG contact sheet."""
    if not items:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    n = len(items)
    fig, axes = plt.subplots(
        n,
        3,
        figsize=(12.5, max(2.6 * n + 0.9, 3.6)),
        squeeze=False,
        dpi=130,
    )
    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.995)

    view_titles = ("Front (X-Y)", "Side (Z-Y)", "Top Plan (X-Z)")
    for row_idx, (rec, struct, sv) in enumerate(items):
        roles = sv.role
        short_name = str(rec["filename"])[:38]
        meta = (
            f"{short_name}\n"
            f"{rec['source_format']} | {list(struct.shape)} | nz={struct.non_air_count:,} | "
            f"arch={rec.get('stripped_arch_frac', 0):.0%} terr={rec.get('stripped_terrain_frac', 0):.0%}"
        )
        for col_idx, view in enumerate(("front", "side", "top")):
            ax = axes[row_idx][col_idx]
            img = _orthographic_projection_rgb(roles, view)
            ax.imshow(img, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(view_titles[col_idx], fontsize=10)
            if col_idx == 1:
                ax.set_xlabel(meta, fontsize=7.5)

    legend_roles = [
        ("Foundation", SemanticRole.FOUNDATION),
        ("Wall", SemanticRole.WALL),
        ("Pillar", SemanticRole.PILLAR),
        ("Roof", SemanticRole.ROOF),
        ("Window", SemanticRole.WINDOW),
        ("Door", SemanticRole.DOOR),
        ("Stair", SemanticRole.STAIR),
        ("Decor", SemanticRole.DECOR),
        ("Fluid", SemanticRole.FLUID),
        ("Terrain", SemanticRole.TERRAIN),
        ("Unknown", SemanticRole.UNKNOWN),
    ]
    patches = [
        mpatches.Patch(color=ROLE_RGB[int(role)], label=label)
        for label, role in legend_roles
    ]
    fig.legend(
        handles=patches,
        loc="lower center",
        ncol=6,
        fontsize=7.5,
        frameon=False,
        bbox_to_anchor=(0.5, 0.005),
    )
    plt.tight_layout(rect=(0.0, 0.06, 1.0, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def run_audit(config: AuditConfig) -> Dict[str, Any]:
    """Execute full Phase 1 non-destructive corpus audit and manifest generation."""
    t_start = time.perf_counter()

    in_dir = Path(config.input_dir)
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_dir = out_dir / "structures"
    vis_dir = out_dir / "visual_samples"
    if config.save_npz:
        npz_dir.mkdir(parents=True, exist_ok=True)
    if config.render_samples:
        vis_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in in_dir.rglob("*") if p.is_file())
    records: List[Dict[str, Any]] = []

    warning_file_counts: Counter[str] = Counter()
    unmapped_legacy_voxels: Counter[str] = Counter()
    unmapped_legacy_files: Counter[str] = Counter()
    modded_state_voxels: Counter[str] = Counter()
    modded_state_files: Counter[str] = Counter()
    vanilla_uncertain_voxels: Counter[str] = Counter()
    vanilla_uncertain_files: Counter[str] = Counter()
    total_raw_non_air = 0

    # Cache structures lightly only for selected visual samples
    sample_pools: Dict[str, List[Tuple[Dict[str, Any], CanonicalStructure, SemanticView]]] = {
        "mcedit_clean": [],
        "modern_clean": [],
        "quarantined": [],
        "flagship": [],
        "large_problematic": [],
    }
    flagship_targets = (
        "Eiffel Tower",
        "4 Scyscrapers",
        "SpaceX Starship",
        "Elytra Sphere",
        "Lumberjack House",
        "Botanical Garden",
    )

    for f_idx, path in enumerate(files, start=1):
        if f_idx == 1 or f_idx % 200 == 0 or f_idx == len(files):
            print(f"[audit] {f_idx}/{len(files)} ({path.name})", flush=True)
        rel = path.relative_to(in_dir).as_posix()
        rec: Dict[str, Any] = {
            "filename": path.name,
            "relpath": rel,
            "extension": path.suffix.lower(),
            "file_size": int(path.stat().st_size),
            "license_status": "UNVERIFIED_SCRAPE",
            "status": "error",
            "tier1_valid": False,
        }
        try:
            raw_struct = ingest_file(
                path, limits=config.limits, trim_air=True, root_dir=in_dir
            )
            rec["raw_md5"] = raw_struct.provenance.get("md5")
            rec["raw_sha256"] = raw_struct.provenance.get("sha256")
            raw_sv = project_semantic_view(raw_struct)
            raw_m = _semantic_metrics(raw_struct, raw_sv)
            total_raw_non_air += int(raw_m["non_air"])

            rec["source_format"] = raw_struct.source_format
            rec["data_version"] = raw_struct.data_version
            rec["raw_shape"] = list(raw_struct.shape)
            rec["raw_non_air"] = raw_m["non_air"]
            rec["raw_palette_size"] = len(raw_struct.palette)
            rec["raw_terrain_frac"] = raw_m["terrain_frac"]
            rec["raw_fluid_frac"] = raw_m["fluid_frac"]
            rec["raw_unknown_frac"] = raw_m["unknown_frac"]
            rec["raw_arch_count"] = raw_m["arch_count"]
            rec["warnings"] = {
                k: (len(v) if isinstance(v, dict) else v)
                for k, v in raw_struct.conversion_warnings.items()
            }
            for wk in raw_struct.conversion_warnings.keys():
                warning_file_counts[wk] += 1
            unm_dict = raw_struct.conversion_warnings.get("unmapped_legacy_ids", {})
            if unm_dict:
                for st_key, cnt_val in unm_dict.items():
                    unmapped_legacy_voxels[st_key] += int(cnt_val)
                    unmapped_legacy_files[st_key] += 1
            rec["unmapped_state_types"] = len(unm_dict)

            # Track uncertain-role states split cleanly between modded namespaces and valid vanilla blocks
            if raw_m["unknown_frac"] > 0:
                unk_mask = raw_sv.is_uncertain_role
                unk_indices, unk_counts = np.unique(
                    raw_struct.blocks[unk_mask], return_counts=True
                )
                for uid, ucnt in zip(unk_indices.tolist(), unk_counts.tolist()):
                    st_name = raw_struct.palette[uid]
                    if st_name.startswith("legacy:"):
                        continue
                    ns = st_name.split(":", 1)[0] if ":" in st_name else "minecraft"
                    if ns == "minecraft":
                        vanilla_uncertain_voxels[st_name] += int(ucnt)
                        vanilla_uncertain_files[st_name] += 1
                    else:
                        modded_state_voxels[st_name] += int(ucnt)
                        modded_state_files[st_name] += 1

            stripped_struct, stripped_sv, y_cut = strip_terrain_base(raw_struct, raw_sv)
            if y_cut > 0:
                warning_file_counts["terrain_base_layers_stripped"] += 1
            t1_errors = validate_tier1(stripped_struct)
            rec["tier1_valid"] = len(t1_errors) == 0
            rec["tier1_errors"] = t1_errors
            if not rec["tier1_valid"]:
                rec["status"] = "invalid_tier1"
                records.append(rec)
                continue

            st_m = _semantic_metrics(stripped_struct, stripped_sv)
            clf = classify_noise_and_category(
                path.name,
                stripped_struct,
                stripped_sv,
                st_m,
                ml_max_axis=config.ml_max_axis,
            )
            cat_hint = _infer_category_hint(path.name, clf["noise_flags"])
            exact_d4, role_mat_d4 = compute_dihedral_hashes(stripped_struct, stripped_sv)

            rec.update(
                {
                    "status": "ok",
                    "terrain_layers_stripped": y_cut,
                    "stripped_shape": list(stripped_struct.shape),
                    "stripped_non_air": st_m["non_air"],
                    "stripped_palette_size": len(stripped_struct.palette),
                    "stripped_arch_count": st_m["arch_count"],
                    "stripped_arch_frac": st_m["arch_frac"],
                    "stripped_terrain_frac": st_m["terrain_frac"],
                    "stripped_fluid_frac": st_m["fluid_frac"],
                    "stripped_unknown_frac": st_m["unknown_frac"],
                    "category_hint": cat_hint,
                    "exact_d4_hash": exact_d4,
                    "role_mat_d4_hash": role_mat_d4,
                    **clf,
                }
            )

            vox_vol = int(np.prod(stripped_struct.shape))
            sha256 = str(rec.get("raw_sha256") or "")
            if config.save_npz and sha256 and vox_vol <= config.max_save_voxels:
                npz_rel = f"structures/{sha256[:16]}.npz"
                stripped_struct.save_npz(out_dir / npz_rel)
                rec["npz_path"] = npz_rel

            if config.render_samples:
                if any(t in path.name for t in flagship_targets) and len(sample_pools["flagship"]) < 6:
                    sample_pools["flagship"].append((rec, stripped_struct, stripped_sv))
                elif (rec["max_dim"] >= 160 or rec["stripped_unknown_frac"] > 0.08) and len(sample_pools["large_problematic"]) < 6:
                    sample_pools["large_problematic"].append((rec, stripped_struct, stripped_sv))
                elif rec["is_clean_architectural"] and rec["max_dim"] <= 64:
                    if rec["source_format"] == "mcedit" and len(sample_pools["mcedit_clean"]) < 6:
                        sample_pools["mcedit_clean"].append((rec, stripped_struct, stripped_sv))
                    elif rec["source_format"] != "mcedit" and len(sample_pools["modern_clean"]) < 6:
                        sample_pools["modern_clean"].append((rec, stripped_struct, stripped_sv))
                elif not rec["is_clean_architectural"] and len(sample_pools["quarantined"]) < 6:
                    sample_pools["quarantined"].append((rec, stripped_struct, stripped_sv))

        except ResourceLimitError as exc:
            rec["status"] = "skipped_oversized"
            rec["error"] = str(exc)
        except FormatError as exc:
            rec["status"] = "corrupt_or_unsupported"
            rec["error"] = str(exc)
        except IngestError as exc:
            rec["status"] = "ingest_error"
            rec["error"] = str(exc)
        except Exception as exc:
            rec["status"] = "unexpected_error"
            rec["error"] = f"{type(exc).__name__}: {exc}"

        records.append(rec)

    dedup_report = assign_family_clusters(
        records, npz_root=out_dir if config.save_npz else None
    )
    split_report = assign_leak_free_splits(
        records, ratios=config.split_ratios, seed=config.seed
    )
    split_report["split_integrity_verified"] = True

    # Write manifest JSONL
    manifest_path = out_dir / "corpus_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    dedup_path = out_dir / "dedup_report.json"
    dedup_path.write_text(json.dumps(dedup_report, indent=2), encoding="utf-8")

    # Compute audit funnel summary
    status_counts = Counter(r["status"] for r in records)
    format_counts = Counter(r.get("source_format", "unidentified") for r in records)
    noise_counts = Counter(
        flag for r in records if r.get("status") == "ok" for flag in r.get("noise_flags", [])
    )
    clean_records = [r for r in records if r.get("is_clean_architectural")]
    clean_primaries = [r for r in clean_records if r.get("is_family_primary")]
    quarantined_records = [r for r in records if r.get("status") == "ok" and not r.get("is_clean_architectural")]
    cat_counts = Counter(r.get("category_hint", "unknown") for r in clean_primaries)

    cleaned_dimensions = {
        "width": _percentile_stats([r["stripped_shape"][0] for r in clean_primaries]),
        "height": _percentile_stats([r["stripped_shape"][1] for r in clean_primaries]),
        "depth": _percentile_stats([r["stripped_shape"][2] for r in clean_primaries]),
        "max_dim": _percentile_stats([r["max_dim"] for r in clean_primaries]),
        "non_air": _percentile_stats([r["stripped_non_air"] for r in clean_primaries]),
        "arch_frac": _percentile_stats([r["stripped_arch_frac"] for r in clean_primaries]),
        "terrain_frac": _percentile_stats([r["stripped_terrain_frac"] for r in clean_primaries]),
    }

    top_unmapped_legacy = [
        {
            "state": st,
            "voxels": int(cnt),
            "files": int(unmapped_legacy_files[st]),
        }
        for st, cnt in unmapped_legacy_voxels.most_common(25)
    ]
    top_modded_states = [
        {
            "state": st,
            "voxels": int(cnt),
            "files": int(modded_state_files[st]),
        }
        for st, cnt in modded_state_voxels.most_common(25)
    ]
    top_vanilla_uncertain = [
        {
            "state": st,
            "voxels": int(cnt),
            "files": int(vanilla_uncertain_files[st]),
        }
        for st, cnt in vanilla_uncertain_voxels.most_common(25)
    ]

    # Render contact sheets before computing output dataset size
    rendered_files: List[str] = []
    if config.render_samples:
        sheets = [
            ("clean_mcedit_samples.png", sample_pools["mcedit_clean"], "Clean MCEdit Architectural Samples"),
            ("clean_modern_formats.png", sample_pools["modern_clean"], "Clean Modern Format Samples (Sponge / Litematic / NBT)"),
            ("flagship_multiformat.png", sample_pools["flagship"], "Flagship Multi-Format & Large Architecture Spot-Check"),
            ("large_and_problematic.png", sample_pools["large_problematic"], "Large (>=160) & High-Unknown / Unusual Builds"),
            ("quarantined_noise_samples.png", sample_pools["quarantined"], "Quarantined Noise / Terrain / Non-Building Samples"),
        ]
        for fname, pool, title in sheets:
            if pool:
                out_png = vis_dir / fname
                render_contact_sheet(pool, out_png, title)
                rendered_files.append(str(out_png))

    dataset_sizes = {
        "structures_bytes": _dir_size_bytes(npz_dir),
        "visual_samples_bytes": _dir_size_bytes(vis_dir),
        "manifest_and_reports_bytes": int(manifest_path.stat().st_size + dedup_path.stat().st_size),
    }

    summary: Dict[str, Any] = {
        "provenance_notice": (
            "All Scrapper/schematics assets are marked UNVERIFIED_SCRAPE; "
            "licensing/provenance remains unresolved and excluded from redistribution."
        ),
        "input_dir": str(in_dir),
        "seed": config.seed,
        "ml_max_axis": config.ml_max_axis,
        "total_files": len(records),
        "status_funnel": dict(status_counts),
        "format_breakdown": dict(format_counts),
        "tier1_valid_count": sum(1 for r in records if r.get("tier1_valid")),
        "quarantined_count": len(quarantined_records),
        "quarantine_summary": {
            "quarantined_structures": len(quarantined_records),
            "total_flag_occurrences": sum(
                len(r.get("noise_flags", [])) for r in quarantined_records
            ),
            "structures_with_1_flag": sum(
                1 for r in quarantined_records if len(r.get("noise_flags", [])) == 1
            ),
            "structures_with_multiple_flags": sum(
                1 for r in quarantined_records if len(r.get("noise_flags", [])) > 1
            ),
            "flag_counts": dict(noise_counts),
        },
        "terrain_layers_stripped_files": sum(
            1 for r in records if r.get("terrain_layers_stripped", 0) > 0
        ),
        "noise_flag_counts": dict(noise_counts),
        "clean_architectural_all": len(clean_records),
        "clean_architectural_unique_families": len(clean_primaries),
        "clean_technically_eligible_64": sum(
            1 for r in clean_primaries if r.get("is_technically_eligible")
        ),
        "clean_unique_families_by_max_axis": {
            "le_24": sum(1 for r in clean_primaries if r.get("max_dim", 999) <= 24),
            "le_32": sum(1 for r in clean_primaries if r.get("fits_32")),
            "le_48": sum(1 for r in clean_primaries if r.get("fits_48")),
            "le_64": sum(1 for r in clean_primaries if r.get("fits_64")),
            "le_128": sum(1 for r in clean_primaries if r.get("fits_128")),
        },
        "clean_all_records_by_max_axis": {
            "le_32": sum(1 for r in clean_records if r.get("fits_32")),
            "le_48": sum(1 for r in clean_records if r.get("fits_48")),
            "le_64": sum(1 for r in clean_records if r.get("fits_64")),
            "le_128": sum(1 for r in clean_records if r.get("fits_128")),
        },
        "cleaned_dimension_summary": cleaned_dimensions,
        "category_distribution": dict(cat_counts),
        "conversion_warnings_summary": {
            "warning_file_counts": dict(warning_file_counts),
            "total_raw_non_air_voxels": total_raw_non_air,
            "decoding_failures": {
                "skipped_oversized": int(status_counts.get("skipped_oversized", 0)),
                "corrupt_or_unsupported": int(
                    status_counts.get("corrupt_or_unsupported", 0)
                ),
            },
            "unsupported_or_unmapped_legacy_states": {
                "total_voxels": int(sum(unmapped_legacy_voxels.values())),
                "distinct_states": len(unmapped_legacy_voxels),
                "top_states": top_unmapped_legacy,
            },
            "modded_namespaced_states": {
                "total_voxels": int(sum(modded_state_voxels.values())),
                "distinct_states": len(modded_state_voxels),
                "top_states": top_modded_states,
            },
            "vanilla_uncertain_semantic_role": {
                "total_voxels": int(sum(vanilla_uncertain_voxels.values())),
                "distinct_states": len(vanilla_uncertain_voxels),
                "top_states": top_vanilla_uncertain,
            },
        },
        "dedup": {
            k: v
            for k, v in dedup_report.items()
            if k not in ("sample_duplicate_clusters", "near_duplicate_examples")
        },
        "splits": split_report,
        "performance": {
            "duration_seconds": round(time.perf_counter() - t_start, 2),
            "peak_process_rss_mb": _get_peak_rss_mb(),
            "dataset_sizes": dataset_sizes,
        },
        "visual_samples": rendered_files,
    }
    summary_path = out_dir / "audit_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["performance"]["dataset_sizes"]["manifest_and_reports_bytes"] += int(
        summary_path.stat().st_size
    )
    summary["performance"]["dataset_sizes"]["total_output_bytes"] = int(
        _dir_size_bytes(out_dir)
    )
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary

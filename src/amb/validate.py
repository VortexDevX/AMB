"""Three-tier structural validation, creative vs survival feasibility, and reversible repairs.

Validation strictly separates:
- Tier 1: Mandatory execution/representation & syntax integrity
- Tier 2: Profile-specific architectural constraints
- Tier 3: Non-blocking advisory quality metrics
"""

from __future__ import annotations

import math
import re
from collections import Counter, deque
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from .palette import format_block_state, parse_block_state, project_semantic_view
from .schema import (
    CanonicalStructure,
    MaterialGroup,
    RepairEdit,
    RepairProposal,
    SemanticRole,
    SemanticView,
    ValidationReport,
)

VALID_PROFILES = {
    "enclosed_building",
    "open_pavilion",
    "span_structure",
    "freeform_fantasy",
    "unspecified",
}

_BLOCK_NAME_RE = re.compile(r"^[a-z0-9_.-]+:[a-z0-9_./-]+$")
_PROP_KEY_RE = re.compile(r"^[a-z0-9_]+$")

GRAVITY_BLOCKS = {"sand", "red_sand", "gravel", "anvil", "chipped_anvil", "damaged_anvil"}
GROUND_ATTACHED_EXACT = {
    "torch",
    "redstone_torch",
    "soul_torch",
    "flower_pot",
    "wheat",
    "carrots",
    "potatoes",
    "beetroots",
    "dandelion",
    "poppy",
    "blue_orchid",
    "allium",
    "azure_bluet",
    "red_tulip",
    "orange_tulip",
    "white_tulip",
    "pink_tulip",
    "oxeye_daisy",
    "cornflower",
    "lily_of_the_valley",
    "wither_rose",
    "sunflower",
    "lilac",
    "rose_bush",
    "peony",
    "grass",
    "short_grass",
    "tall_grass",
    "large_fern",
    "fern",
    "dead_bush",
    "snow",
    "snow_layer",
    "rail",
    "powered_rail",
    "detector_rail",
    "activator_rail",
    "redstone_wire",
    "repeater",
    "comparator",
    "lever",
    "cake",
}
GROUND_ATTACHED_SUFFIXES = (
    "_carpet",
    "_pressure_plate",
    "_sapling",
    "_sign",
)
WALL_ATTACHED_EXACT = {"wall_torch", "redstone_wall_torch", "soul_wall_torch", "ladder"}
WALL_ATTACHED_SUFFIXES = ("_wall_sign", "_wall_banner")
LIGHT_BLOCKS = {
    "torch",
    "wall_torch",
    "redstone_torch",
    "soul_torch",
    "soul_wall_torch",
    "lantern",
    "soul_lantern",
    "sea_lantern",
    "glowstone",
    "shroomlight",
    "redstone_lamp",
    "end_rod",
    "jack_o_lantern",
    "beacon",
    "campfire",
    "soul_campfire",
}
BACKING_OFFSET = {
    "north": (0, 0, 1),   # facing north (-Z) attaches to block at +Z
    "south": (0, 0, -1),
    "east": (-1, 0, 0),
    "west": (1, 0, 0),
}


def validate_block_state_syntax(state: str) -> bool:
    """Validate canonical block-state syntax."""
    if not state or not isinstance(state, str):
        return False
    if state.startswith("legacy:"):
        parts = state.split(":")
        return len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit()
    base, props = parse_block_state(state)
    if not _BLOCK_NAME_RE.match(base):
        return False
    for k, v in props.items():
        if not _PROP_KEY_RE.match(k) or not v:
            return False
    return True


def validate_tier1(struct: CanonicalStructure, strict_modern_export: bool = False) -> List[str]:
    """Mandatory Tier-1 structural, syntax, and multi-block integrity checks."""
    errors: List[str] = []
    if struct.blocks.ndim != 3 or min(struct.shape) <= 0:
        errors.append(f"invalid shape {struct.shape}")
        return errors
    if not struct.palette or struct.palette[0] != "minecraft:air":
        errors.append("palette[0] must be minecraft:air")
    if struct.blocks.size > 0:
        if int(struct.blocks.min()) < 0 or int(struct.blocks.max()) >= len(struct.palette):
            errors.append("block palette index out of range")
    if struct.non_air_count <= 0:
        errors.append("structure is empty (no non-air blocks)")

    # Block-state syntax & optional export readiness
    for idx, st in enumerate(struct.palette):
        if not validate_block_state_syntax(st):
            errors.append(f"invalid block state syntax at palette[{idx}]: {st!r}")
        elif strict_modern_export and st.startswith(("legacy:", "unknown:")):
            errors.append(f"unmapped state incompatible with modern export: {st}")

    # Multi-block cell bounds and bidirectional door-half pairing
    w, h, d = struct.shape
    for g in struct.multi_block_groups:
        for cx, cy, cz in g.get("cells", []):
            if not (0 <= cx < w and 0 <= cy < h and 0 <= cz < d):
                errors.append(f"multi-block cell out of bounds: {(cx, cy, cz)}")

    door_ids = [i for i, p in enumerate(struct.palette) if "_door[" in p or p.endswith("_door")]
    if door_ids:
        xs, ys, zs = np.where(np.isin(struct.blocks, door_ids))
        for x, y, z in zip(xs.tolist(), ys.tolist(), zs.tolist()):
            base, props = parse_block_state(struct.palette[int(struct.blocks[x, y, z])])
            half = props.get("half", "lower")
            if half == "lower":
                if y + 1 >= h:
                    errors.append(f"broken lower door half at top boundary {(x, y, z)}")
                else:
                    up_base, up_props = parse_block_state(struct.block_state_at(x, y + 1, z))
                    if up_base != base or up_props.get("half") != "upper":
                        errors.append(f"lower door missing matching upper half above {(x, y, z)}")
            elif half == "upper":
                if y - 1 < 0:
                    errors.append(f"broken upper door half at bottom boundary {(x, y, z)}")
                else:
                    dn_base, dn_props = parse_block_state(struct.block_state_at(x, y - 1, z))
                    if dn_base != base or dn_props.get("half") != "lower":
                        errors.append(f"upper door missing matching lower half below {(x, y, z)}")

    return errors


def _connected_components_6(occ: np.ndarray) -> List[List[Tuple[int, int, int]]]:
    """Compute 6-connected components over boolean 3D grid."""
    w, h, d = occ.shape
    visited = np.zeros_like(occ, dtype=bool)
    comps: List[List[Tuple[int, int, int]]] = []
    xs, ys, zs = np.where(occ)
    for sx, sy, sz in zip(xs.tolist(), ys.tolist(), zs.tolist()):
        if visited[sx, sy, sz]:
            continue
        comp: List[Tuple[int, int, int]] = []
        q = deque([(sx, sy, sz)])
        visited[sx, sy, sz] = True
        while q:
            x, y, z = q.popleft()
            comp.append((x, y, z))
            for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                nx, ny, nz = x + dx, y + dy, z + dz
                if 0 <= nx < w and 0 <= ny < h and 0 <= nz < d and occ[nx, ny, nz] and not visited[nx, ny, nz]:
                    visited[nx, ny, nz] = True
                    q.append((nx, ny, nz))
        comps.append(comp)
    return comps


def analyze_disconnected_fragments(
    struct: CanonicalStructure,
    sv: SemanticView,
    max_fragment_size: int = 4,
    min_main_grounded_ratio: float = 0.90,
    max_fragment_ratio: float = 0.02,
) -> Dict[str, Any]:
    """Inspect 6-connected floating fragments relative to the grounded main structure."""
    occ = struct.blocks > 0
    nz = max(1, int(struct.non_air_count))
    comps = _connected_components_6(occ) if np.any(occ) else []
    grounded = [c for c in comps if any(y == 0 for _, y, _ in c)]
    floating = [c for c in comps if not any(y == 0 for _, y, _ in c)]
    main_comp = max(grounded, key=len) if grounded else []
    main_set = set(main_comp)
    main_ratio = len(main_comp) / nz

    fragments: List[Dict[str, Any]] = []
    for c in floating:
        roles = Counter(SemanticRole(int(sv.role[p])).name for p in c)
        adj26 = any(
            (x + dx, y + dy, z + dz) in main_set
            for (x, y, z) in c
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
        )
        has_door = any("_door" in struct.block_state_at(x, y, z) for x, y, z in c)
        repairable = (
            bool(grounded)
            and main_ratio >= min_main_grounded_ratio
            and len(c) <= max_fragment_size
            and (len(c) / nz) <= max_fragment_ratio
            and not has_door
        )
        fragments.append(
            {
                "size": len(c),
                "roles": dict(roles),
                "adj26_to_main": bool(adj26),
                "has_door": has_door,
                "repairable": repairable,
                "coords": c,
            }
        )

    return {
        "component_count_6": len(comps),
        "main_grounded_ratio": round(main_ratio, 6),
        "floating_fragment_count": len(floating),
        "floating_total_voxels": sum(len(c) for c in floating),
        "fragments": fragments,
    }


def check_survival_feasibility(struct: CanonicalStructure) -> List[str]:
    """Evaluate survival-mode physical placement & support constraints."""
    issues: List[str] = []
    w, h, d = struct.shape
    occ = struct.blocks > 0
    comps = _connected_components_6(occ)
    floating_comps = [c for c in comps if not any(y == 0 for _, y, _ in c)]
    if floating_comps:
        total_float = sum(len(c) for c in floating_comps)
        issues.append(
            f"{len(floating_comps)} disconnected floating component(s) ({total_float} blocks) lack ground support at y=0"
        )

    xs, ys, zs = np.where(occ)
    for x, y, z in zip(xs.tolist(), ys.tolist(), zs.tolist()):
        state = struct.block_state_at(x, y, z)
        base, props = parse_block_state(state)
        short = base.split(":", 1)[-1]

        # Gravity blocks
        if short in GRAVITY_BLOCKS or short.endswith("_concrete_powder"):
            if y > 0 and struct.blocks[x, y - 1, z] == 0:
                issues.append(f"gravity block {short} unsupported below at {(x, y, z)}")
                continue

        # Ground-attached blocks
        is_ground_attach = (
            short in GROUND_ATTACHED_EXACT
            or (short.endswith(GROUND_ATTACHED_SUFFIXES) and not short.endswith(WALL_ATTACHED_SUFFIXES))
            or (short.endswith("_door") and props.get("half", "lower") == "lower")
            or (short == "lantern" and props.get("hanging", "false") != "true")
            or (short == "soul_lantern" and props.get("hanging", "false") != "true")
            or (short.endswith("_button") and props.get("face", "wall") == "floor")
        )
        if is_ground_attach and y > 0 and struct.blocks[x, y - 1, z] == 0:
            issues.append(f"ground-attached {short} has air below at {(x, y, z)}")
            continue

        # Ceiling-hanging lantern
        if short in ("lantern", "soul_lantern") and props.get("hanging") == "true":
            if y + 1 >= h or struct.blocks[x, y + 1, z] == 0:
                issues.append(f"hanging {short} lacks solid ceiling block at {(x, y, z)}")
                continue

        # Wall-attached blocks
        is_wall_attach = (
            short in WALL_ATTACHED_EXACT
            or short.endswith(WALL_ATTACHED_SUFFIXES)
            or (short.endswith("_button") and props.get("face", "wall") == "wall")
        )
        if is_wall_attach:
            facing = props.get("facing", "north")
            dx, dy, dz = BACKING_OFFSET.get(facing, (0, 0, 1))
            bx, by, bz = x + dx, y + dy, z + dz
            if not (0 <= bx < w and 0 <= by < h and 0 <= bz < d) or struct.blocks[bx, by, bz] == 0:
                issues.append(f"wall-attached {short}[facing={facing}] lacks backing block at {(x, y, z)}")

    return issues


def compute_interior_walkable_metrics(occ: np.ndarray) -> Dict[str, Any]:
    """Identify exterior-unreachable vs enclosed walkable cavities and overhead roof coverage."""
    w, h, d = occ.shape
    air = ~occ

    # Flood exterior air from outer side boundaries (x in {0, w-1}, z in {0, d-1}, y == h-1)
    ext = np.zeros((w, h, d), dtype=bool)
    q = deque()
    for x in range(w):
        for y in range(h):
            for z in (0, d - 1):
                if air[x, y, z] and not ext[x, y, z]:
                    ext[x, y, z] = True
                    q.append((x, y, z))
    for z in range(d):
        for y in range(h):
            for x in (0, w - 1):
                if air[x, y, z] and not ext[x, y, z]:
                    ext[x, y, z] = True
                    q.append((x, y, z))
    for x in range(w):
        for z in range(d):
            if air[x, h - 1, z] and not ext[x, h - 1, z]:
                ext[x, h - 1, z] = True
                q.append((x, h - 1, z))

    while q:
        x, y, z = q.popleft()
        for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            nx, ny, nz = x + dx, y + dy, z + dz
            if 0 <= nx < w and 0 <= ny < h and 0 <= nz < d and air[nx, ny, nz] and not ext[nx, ny, nz]:
                ext[nx, ny, nz] = True
                q.append((nx, ny, nz))

    interior_air = air & ~ext
    # Fallback for buildings with open doorways/archways: air inside X-Z perimeter bounds with solid overhead block
    if not np.any(interior_air) and w >= 3 and d >= 3 and h >= 4:
        col_top_y = np.where(occ, np.arange(h)[None, :, None], -1).max(axis=1)
        has_roof_above = np.arange(h)[None, :, None] < col_top_y[:, None, :]
        interior_mask = np.zeros((w, h, d), dtype=bool)
        interior_mask[1:-1, 1 : h - 1, 1:-1] = True
        interior_air = air & has_roof_above & interior_mask

    # Count 2-block-tall walkable columns (cell y and y+1 are interior air, y-1 is solid floor/foundation)
    walkable_cols = 0
    covered_walkable_cols = 0
    col_walk_coords: List[Tuple[int, int, int]] = []
    for x in range(w):
        for z in range(d):
            found_col = False
            for y in range(1, h - 2):
                if occ[x, y - 1, z] and interior_air[x, y, z] and interior_air[x, y + 1, z]:
                    walkable_cols += 1
                    col_walk_coords.append((x, y, z))
                    if np.any(occ[x, y + 2 :, z]):
                        covered_walkable_cols += 1
                    found_col = True
                    break
            if found_col:
                continue

    return {
        "interior_air_voxels": int(np.count_nonzero(interior_air)),
        "walkable_columns": walkable_cols,
        "covered_walkable_columns": covered_walkable_cols,
        "roof_coverage_ratio": (
            covered_walkable_cols / walkable_cols if walkable_cols > 0 else 0.0
        ),
        "walkable_cells": col_walk_coords,
    }


def _interior_walkable_analysis(
    struct: CanonicalStructure, sv: SemanticView
) -> Dict[str, Any]:
    """Identify exterior-unreachable vs enclosed walkable cavities and overhead roof coverage."""
    return compute_interior_walkable_metrics(struct.blocks > 0)


def has_perimeter_open_entrance(occ: np.ndarray) -> bool:
    """Return True when a ground-level perimeter wall has a >=2-high solid-floored open doorway."""
    w, h, d = occ.shape
    for y in range(1, min(3, max(2, h - 2))):
        for x in (0, w - 1):
            for z in range(1, d - 1):
                if not occ[x, y, z] and not occ[x, y + 1, z] and occ[x, y - 1, z]:
                    return True
        for z in (0, d - 1):
            for x in range(1, w - 1):
                if not occ[x, y, z] and not occ[x, y + 1, z] and occ[x, y - 1, z]:
                    return True
    return False


def validate_occupancy_profile(
    occ: np.ndarray, profile: str, has_door: bool
) -> List[str]:
    """Shared profile-specific geometric Tier-2 checks for both semantic and realized grids."""
    if profile not in VALID_PROFILES:
        raise ValueError(f"unknown validation profile {profile!r}")
    if profile == "unspecified":
        return []

    errors: List[str] = []
    w, h, d = occ.shape
    nz_count = int(np.count_nonzero(occ))

    if profile == "freeform_fantasy":
        if nz_count < 10:
            errors.append(f"freeform_fantasy structure too sparse ({nz_count} < 10 blocks)")
        return errors

    comps = _connected_components_6(occ) if nz_count > 0 else []
    grounded_comps = [c for c in comps if any(y == 0 for _, y, _ in c)]
    grounded_blocks = sum(len(c) for c in grounded_comps)
    floating_comps = [c for c in comps if not any(y == 0 for _, y, _ in c)]

    if profile == "enclosed_building":
        if not grounded_comps or (grounded_blocks / max(1, nz_count)) < 0.90:
            errors.append("enclosed_building lacks grounded main structure at y=0")
        if floating_comps:
            errors.append(
                f"enclosed_building has {len(floating_comps)} floating disconnected component(s)"
            )
        cav = compute_interior_walkable_metrics(occ)
        if cav["walkable_columns"] <= 0:
            errors.append("enclosed_building lacks a >=2-block-tall walkable interior space")
        if cav["walkable_columns"] > 0 and cav["roof_coverage_ratio"] < 0.60:
            errors.append(
                f"enclosed_building overhead roof coverage {cav['roof_coverage_ratio']:.2f} < 0.60"
            )
        if not has_door and not has_perimeter_open_entrance(occ):
            errors.append("enclosed_building has no door or 2-high ground entrance")
        return errors

    if profile == "open_pavilion":
        if not grounded_comps or (grounded_blocks / max(1, nz_count)) < 0.85:
            errors.append("open_pavilion lacks grounded supports at y=0")
        upper_y = max(2, h // 2)
        canopy = np.any(occ[:, upper_y:, :], axis=1)
        canopy_ratio = float(np.count_nonzero(canopy)) / max(1, w * d)
        if canopy_ratio < 0.30:
            errors.append(f"open_pavilion roof canopy coverage {canopy_ratio:.2f} < 0.30")
        sheltered = 0
        for x in range(w):
            for z in range(d):
                if not canopy[x, z]:
                    continue
                for y in range(1, h - 2):
                    if occ[x, y - 1, z] and not occ[x, y, z] and not occ[x, y + 1, z] and np.any(occ[x, y + 2 :, z]):
                        sheltered += 1
                        break
        if sheltered <= 0:
            errors.append("open_pavilion lacks sheltered >=2-block headroom under canopy")
        return errors

    if profile == "span_structure":
        if len(comps) > 1 and (max(len(c) for c in comps) / max(1, nz_count)) < 0.90:
            errors.append("span_structure deck/piers are disconnected")
        ground_occ = occ[:, 0, :]
        g_patches = _connected_components_6(ground_occ[:, None, :])
        if len(g_patches) < 2:
            x_span = bool(np.any(occ[0, :, :]) and np.any(occ[-1, :, :]))
            z_span = bool(np.any(occ[:, :, 0]) and np.any(occ[:, :, -1]))
            if not (x_span or z_span):
                errors.append("span_structure requires >=2 grounded piers or end-to-end abutments")
        x_connected = any(
            any(x == 0 for x, _, _ in c) and any(x == w - 1 for x, _, _ in c)
            for c in grounded_comps
        )
        z_connected = any(
            any(z == 0 for _, _, z in c) and any(z == d - 1 for _, _, z in c)
            for c in grounded_comps
        )
        if not (x_connected or z_connected):
            errors.append("span_structure fails to span cleanly across primary X or Z axis")
        return errors

    return errors


def validate_tier2(
    struct: CanonicalStructure, sv: SemanticView, profile: str
) -> List[str]:
    """Evaluate profile-specific Tier-2 architectural constraints."""
    has_door = bool(np.any(sv.role == int(SemanticRole.DOOR)))
    return validate_occupancy_profile(struct.blocks > 0, profile=profile, has_door=has_door)


def compute_tier3_scores(
    struct: CanonicalStructure,
    sv: SemanticView,
    profile: str = "enclosed_building",
) -> Dict[str, float]:
    """Compute profile-aware non-blocking advisory architectural quality scores (0..1)."""
    occ = struct.blocks > 0
    nz = max(1, struct.non_air_count)

    # 1. Bilateral horizontal symmetry (max of X-mirror and Z-mirror role IoU)
    rx = np.flip(sv.role, axis=0)
    rz = np.flip(sv.role, axis=2)
    sym_x = int(np.count_nonzero((sv.role > 0) & (sv.role == rx))) / max(
        1, int(np.count_nonzero((sv.role > 0) | (rx > 0)))
    )
    sym_z = int(np.count_nonzero((sv.role > 0) & (sv.role == rz))) / max(
        1, int(np.count_nonzero((sv.role > 0) | (rz > 0)))
    )
    symmetry = max(sym_x, sym_z)

    # 2. Structural support ratio (non-air voxels at y>0 having below/grounded support)
    if struct.shape[1] <= 1:
        support_ratio = 1.0
    else:
        upper_occ = occ[:, 1:, :]
        upper_cnt = max(1, int(np.count_nonzero(upper_occ)))
        direct_below = upper_occ & occ[:, :-1, :]
        # Allow side-connected structural overhang (stairs/roof eaves/arches)
        side_supp = np.zeros_like(upper_occ)
        side_supp[1:, :, :] |= upper_occ[:-1, :, :]
        side_supp[:-1, :, :] |= upper_occ[1:, :, :]
        side_supp[:, :, 1:] |= upper_occ[:, :, :-1]
        side_supp[:, :, :-1] |= upper_occ[:, :, 1:]
        supported = direct_below | (upper_occ & side_supp)
        support_ratio = int(np.count_nonzero(supported)) / upper_cnt

    # 3. Material coherence (sweet spot 2..6 distinct structural material groups)
    mat_vals = sv.material_group[(sv.role > 0) & (sv.material_group != int(MaterialGroup.NONE))]
    n_mats = len(np.unique(mat_vals))
    if n_mats == 0:
        mat_coherence = 0.0
    elif 2 <= n_mats <= 6:
        mat_coherence = 1.0
    elif n_mats == 1:
        mat_coherence = 0.70
    else:
        mat_coherence = max(0.2, 1.0 - 0.1 * (n_mats - 6))

    # 4. Lighting coverage
    light_idx = [
        i
        for i, st in enumerate(struct.palette)
        if parse_block_state(st)[0].split(":", 1)[-1] in LIGHT_BLOCKS
    ]
    light_cnt = int(np.count_nonzero(np.isin(struct.blocks, light_idx))) if light_idx else 0
    footprint = max(1, struct.shape[0] * struct.shape[2])
    ideal_lights = max(1, math.ceil(footprint / 64.0))
    lighting = min(1.0, light_cnt / ideal_lights)

    metrics: Dict[str, float] = {
        "symmetry": round(symmetry, 4),
        "structural_support_ratio": round(support_ratio, 4),
        "material_coherence": round(mat_coherence, 4),
        "lighting_coverage": round(lighting, 4),
    }
    base_weights: Dict[str, float] = {
        "symmetry": 0.22,
        "structural_support_ratio": 0.25,
        "material_coherence": 0.23,
        "lighting_coverage": 0.15,
    }

    # 5. Openings adequacy applies only to wall-bearing architectural profiles
    wall_cnt = int(np.count_nonzero(sv.role == int(SemanticRole.WALL)))
    include_openings = profile == "enclosed_building" or (
        profile in ("freeform_fantasy", "unspecified") and wall_cnt > 0
    )
    if include_openings:
        win_door_cnt = int(
            np.count_nonzero(
                (sv.role == int(SemanticRole.WINDOW)) | (sv.role == int(SemanticRole.DOOR))
            )
        )
        if wall_cnt == 0:
            opening_score = 0.7 if win_door_cnt > 0 else 0.0
        else:
            ratio = win_door_cnt / wall_cnt
            if 0.06 <= ratio <= 0.45:
                opening_score = 1.0
            elif ratio < 0.06:
                opening_score = ratio / 0.06
            else:
                opening_score = max(0.3, 1.0 - (ratio - 0.45))
        metrics["opening_adequacy"] = round(opening_score, 4)
        base_weights["opening_adequacy"] = 0.15

    total_weight = sum(base_weights.values())
    overall = sum((base_weights[k] / total_weight) * metrics[k] for k in base_weights)
    metrics["overall_quality"] = round(overall, 4)
    return metrics


def propose_repairs(
    struct: CanonicalStructure, sv: SemanticView, profile: str
) -> RepairProposal:
    """Generate inspectable, minimal, reversible RepairProposal edits for common defects."""
    edits: List[RepairEdit] = []
    planned_coords: Set[Tuple[int, int, int]] = set()
    w, h, d = struct.shape

    # Rule 1: Complete broken door halves when adjacent vertical cell is air
    door_ids = [i for i, p in enumerate(struct.palette) if "_door[" in p or p.endswith("_door")]
    if door_ids:
        xs, ys, zs = np.where(np.isin(struct.blocks, door_ids))
        for x, y, z in zip(xs.tolist(), ys.tolist(), zs.tolist()):
            st = struct.block_state_at(x, y, z)
            base, props = parse_block_state(st)
            if props.get("half", "lower") == "lower" and y + 1 < h:
                if struct.blocks[x, y + 1, z] == 0 and (x, y + 1, z) not in planned_coords:
                    up_props = dict(props)
                    up_props["half"] = "upper"
                    new_st = format_block_state(base, up_props)
                    edits.append(
                        RepairEdit(
                            x=x,
                            y=y + 1,
                            z=z,
                            old_state="minecraft:air",
                            new_state=new_st,
                            rule_id="DOOR_PAIR_COMPLETE",
                            reason="Complete missing upper half of door",
                        )
                    )
                    planned_coords.add((x, y + 1, z))

    # Rule 2: Remove unanchored floating ground/wall attachments
    xs, ys, zs = np.where(struct.blocks > 0)
    for x, y, z in zip(xs.tolist(), ys.tolist(), zs.tolist()):
        st = struct.block_state_at(x, y, z)
        base, props = parse_block_state(st)
        short = base.split(":", 1)[-1]
        is_ground_attach = (
            short in GROUND_ATTACHED_EXACT
            or (short.endswith(GROUND_ATTACHED_SUFFIXES) and not short.endswith(WALL_ATTACHED_SUFFIXES))
        )
        if is_ground_attach and y > 0 and struct.blocks[x, y - 1, z] == 0:
            if (x, y, z) not in planned_coords:
                edits.append(
                    RepairEdit(
                        x=x,
                        y=y,
                        z=z,
                        old_state=st,
                        new_state="minecraft:air",
                        rule_id="UNANCHORED_ATTACH_PRUNE",
                        reason=f"Remove floating ground-dependent block {short}",
                    )
                )
                planned_coords.add((x, y, z))
                continue

        is_wall_attach = short in WALL_ATTACHED_EXACT or short.endswith(WALL_ATTACHED_SUFFIXES)
        if is_wall_attach:
            facing = props.get("facing", "north")
            dx, dy, dz = BACKING_OFFSET.get(facing, (0, 0, 1))
            bx, by, bz = x + dx, y + dy, z + dz
            if not (0 <= bx < w and 0 <= by < h and 0 <= bz < d) or struct.blocks[bx, by, bz] == 0:
                if (x, y, z) not in planned_coords:
                    edits.append(
                        RepairEdit(
                            x=x,
                            y=y,
                            z=z,
                            old_state=st,
                            new_state="minecraft:air",
                            rule_id="UNANCHORED_WALL_PRUNE",
                            reason=f"Remove unanchored wall attachment {short}",
                        )
                    )
                    planned_coords.add((x, y, z))

    # Rule 3: For enclosed_building missing a door on a solid facade, place a 2-high oak door at center wall
    if profile == "enclosed_building" and not door_ids and w >= 5 and h >= 5 and d >= 5:
        mid_x = w // 2
        if (
            struct.blocks[mid_x, 0, 0] > 0
            and struct.blocks[mid_x, 1, 0] > 0
            and struct.blocks[mid_x, 2, 0] > 0
            and struct.blocks[mid_x, 1, 1] == 0
            and struct.blocks[mid_x, 2, 1] == 0
            and (mid_x, 1, 0) not in planned_coords
            and (mid_x, 2, 0) not in planned_coords
        ):
            edits.append(
                RepairEdit(
                    x=mid_x,
                    y=1,
                    z=0,
                    old_state=struct.block_state_at(mid_x, 1, 0),
                    new_state="minecraft:oak_door[facing=south,half=lower,open=false]",
                    rule_id="DOOR_MISSING_ADD",
                    reason="Add missing front entrance door (lower half)",
                )
            )
            edits.append(
                RepairEdit(
                    x=mid_x,
                    y=2,
                    z=0,
                    old_state=struct.block_state_at(mid_x, 2, 0),
                    new_state="minecraft:oak_door[facing=south,half=upper,open=false]",
                    rule_id="DOOR_MISSING_ADD",
                    reason="Add missing front entrance door (upper half)",
                )
            )
            planned_coords.add((mid_x, 1, 0))
            planned_coords.add((mid_x, 2, 0))

    # Rule 4: Add interior lighting if enclosed_building has zero light blocks and walkable space
    light_idx = [
        i
        for i, st in enumerate(struct.palette)
        if parse_block_state(st)[0].split(":", 1)[-1] in LIGHT_BLOCKS
    ]
    if profile == "enclosed_building" and not light_idx and w >= 5 and h >= 5 and d >= 5:
        cx, cz = w // 2, d // 2
        # Place torch on interior floor if walkable floor exists at y=1 above y=0 solid
        if (
            struct.blocks[cx, 0, cz] > 0
            and struct.blocks[cx, 1, cz] == 0
            and (cx, 1, cz) not in planned_coords
        ):
            edits.append(
                RepairEdit(
                    x=cx,
                    y=1,
                    z=cz,
                    old_state="minecraft:air",
                    new_state="minecraft:torch",
                    rule_id="INTERIOR_LIGHT_ADD",
                    reason="Add interior ground torch for baseline illumination",
                )
            )
            planned_coords.add((cx, 1, cz))

    # Rule 5: Localized pruning for tiny (<= 4 voxels, <= 2% mass) non-door floating fragments
    # only when a >=90% grounded main component exists (never conceals major collapses).
    if profile in ("enclosed_building", "open_pavilion", "span_structure"):
        frag_info = analyze_disconnected_fragments(struct, sv)
        for frag in frag_info["fragments"]:
            if not frag["repairable"]:
                continue
            coords = frag["coords"]
            if any(c in planned_coords for c in coords):
                continue
            role_desc = ", ".join(f"{k}:{v}" for k, v in sorted(frag["roles"].items()))
            for fx, fy, fz in coords:
                old_st = struct.block_state_at(fx, fy, fz)
                edits.append(
                    RepairEdit(
                        x=fx,
                        y=fy,
                        z=fz,
                        old_state=old_st,
                        new_state="minecraft:air",
                        rule_id="FLOATING_FRAGMENT_PRUNE",
                        reason=(
                            f"Remove {frag['size']}-voxel disconnected floating fragment "
                            f"({role_desc}; adj26_to_main={frag['adj26_to_main']})"
                        ),
                    )
                )
                planned_coords.add((fx, fy, fz))

    return RepairProposal(edits=edits, applied=False)


def validate_structure(
    struct: CanonicalStructure,
    profile: str = "enclosed_building",
    strict_modern_export: bool = False,
) -> ValidationReport:
    """Run complete Tier 1/2/3 validation, creative/survival feasibility, and repair proposal."""
    sv = project_semantic_view(struct)
    t1 = validate_tier1(struct, strict_modern_export=strict_modern_export)
    t2 = validate_tier2(struct, sv, profile=profile) if not t1 else ["skipped Tier 2 due to Tier 1 errors"]
    t3 = compute_tier3_scores(struct, sv, profile=profile)
    surv_issues = check_survival_feasibility(struct) if struct.non_air_count > 0 else ["empty structure"]
    can_repair = struct.blocks.ndim == 3 and min(struct.shape) > 0 and struct.non_air_count > 0
    proposal = propose_repairs(struct, sv, profile=profile) if can_repair else RepairProposal()
    return ValidationReport(
        profile=profile,
        tier1_errors=t1,
        tier2_errors=t2,
        tier3_scores=t3,
        creative_feasible=len(t1) == 0,
        survival_feasible=len(t1) == 0 and len(surv_issues) == 0,
        survival_issues=surv_issues,
        repair_proposal=proposal,
    )

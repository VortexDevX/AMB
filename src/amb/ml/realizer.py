"""Deterministic SemanticRole blueprint realizer and Phase 4A ML pipeline.

Converts ML-predicted or synthetic (W, H, D) SemanticRole grids into complete
modern-Minecraft CanonicalStructure objects across configurable material themes
and deterministic palette variations while preserving predicted geometry and
keeping raw semantic, realized, and post-repair metrics strictly separated.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from ..baselines import GenerationError, THEMES, ThemePalette
from ..ingest import _detect_multi_blocks
from ..palette import format_block_state, parse_block_state
from ..schema import BuildSpec, CanonicalStructure, SemanticRole, ValidationReport
from ..validate import (
    _connected_components_6,
    has_perimeter_open_entrance,
    validate_occupancy_profile,
    validate_structure,
)

MATERIAL_VARIANTS: Tuple[str, ...] = ("canonical", "weathered", "accented", "trimmed")
DEFAULT_B4_CHECKPOINT = Path(
    "data_v2/phase3_refinement_kaggle/B4_scale_diversity_s20_BlueprintUNet3D.safetensors"
)
_VALID_ROLE_CODES = frozenset(int(r) for r in SemanticRole)

_DIRS_CW: Tuple[Tuple[str, int, int], ...] = (
    ("north", 0, -1),
    ("east", 1, 0),
    ("south", 0, 1),
    ("west", -1, 0),
)
_DIR_VEC: Dict[str, Tuple[int, int]] = {name: (dx, dz) for name, dx, dz in _DIRS_CW}
_LEFT_OF: Dict[str, str] = {"north": "west", "west": "south", "south": "east", "east": "north"}
_RIGHT_OF: Dict[str, str] = {"north": "east", "east": "south", "south": "west", "west": "north"}
_OPPOSITE_OF: Dict[str, str] = {"north": "south", "south": "north", "east": "west", "west": "east"}

_SOLIDS_MASK_EXCLUDE = (
    int(SemanticRole.AIR),
    int(SemanticRole.FLUID),
    int(SemanticRole.WINDOW),
    int(SemanticRole.DOOR),
    int(SemanticRole.DECOR),
    int(SemanticRole.UNKNOWN),
)
_PANE_DISCONNECT_ROLES = (
    int(SemanticRole.AIR),
    int(SemanticRole.FLUID),
    int(SemanticRole.DECOR),
    int(SemanticRole.UNKNOWN),
)

_WEATHERED_STATES: Dict[str, Tuple[str, ...]] = {
    "minecraft:cobblestone": ("minecraft:cobblestone", "minecraft:mossy_cobblestone"),
    "minecraft:stone_bricks": (
        "minecraft:stone_bricks",
        "minecraft:cracked_stone_bricks",
        "minecraft:mossy_stone_bricks",
    ),
    "minecraft:bricks": ("minecraft:bricks", "minecraft:terracotta"),
    "minecraft:cut_sandstone": ("minecraft:cut_sandstone", "minecraft:sandstone"),
    "minecraft:sandstone": ("minecraft:sandstone", "minecraft:smooth_sandstone"),
    "minecraft:terracotta": ("minecraft:terracotta", "minecraft:brown_terracotta"),
    "minecraft:quartz_block": ("minecraft:quartz_block", "minecraft:chiseled_quartz_block"),
    "minecraft:smooth_quartz": ("minecraft:smooth_quartz", "minecraft:quartz_block"),
    "minecraft:prismarine_bricks": (
        "minecraft:prismarine_bricks",
        "minecraft:prismarine",
        "minecraft:dark_prismarine",
    ),
    "minecraft:nether_bricks": ("minecraft:nether_bricks", "minecraft:cracked_nether_bricks"),
}

_STRIPPED_WOOD_PILLAR: Dict[str, Dict[str, str]] = {
    "minecraft:oak_log": {"y": "minecraft:stripped_oak_log[axis=y]", "x": "minecraft:stripped_oak_log[axis=x]", "z": "minecraft:stripped_oak_log[axis=z]"},
    "minecraft:spruce_log": {"y": "minecraft:stripped_spruce_log[axis=y]", "x": "minecraft:stripped_spruce_log[axis=x]", "z": "minecraft:stripped_spruce_log[axis=z]"},
    "minecraft:birch_log": {"y": "minecraft:stripped_birch_log[axis=y]", "x": "minecraft:stripped_birch_log[axis=x]", "z": "minecraft:stripped_birch_log[axis=z]"},
    "minecraft:dark_oak_log": {"y": "minecraft:stripped_dark_oak_log[axis=y]", "x": "minecraft:stripped_dark_oak_log[axis=x]", "z": "minecraft:stripped_dark_oak_log[axis=z]"},
}


def resolve_theme_palette(
    theme_name: str | ThemePalette = "oak_cobble",
    palette: Optional[ThemePalette | Dict[str, str]] = None,
) -> ThemePalette:
    """Resolve a configurable ThemePalette from theme name, ThemePalette, or override dict."""
    if isinstance(palette, ThemePalette):
        return palette
    if isinstance(theme_name, ThemePalette):
        base = theme_name
    else:
        if theme_name not in THEMES:
            raise ValueError(f"Unknown theme {theme_name!r}; expected one of {sorted(THEMES)}")
        base = THEMES[theme_name]
    if palette is None:
        return base
    valid_fields = set(ThemePalette.__dataclass_fields__.keys())
    unknown = set(palette.keys()) - valid_fields
    if unknown:
        raise ValueError(f"Unknown ThemePalette override keys: {sorted(unknown)}")
    return replace(base, **palette)


def _det_hash(seed: int, x: int, y: int, z: int) -> int:
    """Order-independent deterministic spatial hash for seeded material accents."""
    h = (int(seed) * 0x9E3779B1) ^ (x * 0x85EBCA77) ^ (y * 0xC2B2AE3D) ^ (z * 0x27D4EB2F)
    h &= 0xFFFFFFFF
    h ^= h >> 15
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= h >> 13
    return h


def _in_bounds(roles: np.ndarray, x: int, y: int, z: int) -> bool:
    w, h, d = roles.shape
    return 0 <= x < w and 0 <= y < h and 0 <= z < d


def _role_at(roles: np.ndarray, x: int, y: int, z: int) -> int:
    if not _in_bounds(roles, x, y, z):
        return int(SemanticRole.AIR)
    return int(roles[x, y, z])


def _is_air(roles: np.ndarray, x: int, y: int, z: int) -> bool:
    return _role_at(roles, x, y, z) == int(SemanticRole.AIR)


def _is_solid_like(roles: np.ndarray, x: int, y: int, z: int) -> bool:
    r = _role_at(roles, x, y, z)
    return r in _VALID_ROLE_CODES and r not in _SOLIDS_MASK_EXCLUDE


def _roof_rising_dirs(roles: np.ndarray, x: int, y: int, z: int) -> List[str]:
    roof_code = int(SemanticRole.ROOF)
    return [name for name, dx, dz in _DIRS_CW if _role_at(roles, x + dx, y + 1, z + dz) == roof_code]


def _infer_pillar_state(
    roles: np.ndarray,
    x: int,
    y: int,
    z: int,
    theme: ThemePalette,
    *,
    variant: str,
    seed: int,
) -> str:
    """Assign axial pillar orientation (y vertical columns, x/z pure horizontal beams)."""
    pillar_code = int(SemanticRole.PILLAR)
    has_vert = (
        y == 0
        or _role_at(roles, x, y - 1, z) == pillar_code
        or _role_at(roles, x, y + 1, z) == pillar_code
    )
    has_x = _role_at(roles, x - 1, y, z) == pillar_code or _role_at(roles, x + 1, y, z) == pillar_code
    has_z = _role_at(roles, x, y, z - 1) == pillar_code or _role_at(roles, x, y, z + 1) == pillar_code

    axis = "y"
    base_state = theme.pillar_y
    if not has_vert:
        if has_x and not has_z:
            axis = "x"
            base_state = theme.pillar_x
        elif has_z and not has_x:
            axis = "z"
            base_state = theme.pillar_z

    if variant == "trimmed" and axis == "y" and (y % 4 == 0 or _det_hash(seed, x, y, z) % 5 == 0):
        base_name, _ = parse_block_state(base_state)
        if base_name in _STRIPPED_WOOD_PILLAR:
            return _STRIPPED_WOOD_PILLAR[base_name][axis]
    return base_state


def _infer_roof_state(roles: np.ndarray, x: int, y: int, z: int, theme: ThemePalette) -> str:
    """Choose deterministic stair (with corner shape), ridge slab, or solid roof state."""
    roof_code = int(SemanticRole.ROOF)
    wall_like = (int(SemanticRole.WALL), int(SemanticRole.PILLAR))

    # Covered directly above -> solid structural roof base
    if _is_solid_like(roles, x, y + 1, z):
        return theme.roof_solid

    # Crenellation merlon or solid parapet cap directly above another roof layer
    if _role_at(roles, x, y - 1, z) == roof_code:
        return theme.roof_solid

    rising = _roof_rising_dirs(roles, x, y, z)
    if len(rising) == 1:
        f = rising[0]
        return format_block_state(theme.roof_stair, {"facing": f, "half": "bottom", "shape": "straight"})

    if len(rising) == 2:
        d1, d2 = rising[0], rising[1]
        if _RIGHT_OF[d1] == d2:
            return format_block_state(theme.roof_stair, {"facing": d1, "half": "bottom", "shape": "inner_right"})
        if _LEFT_OF[d1] == d2:
            return format_block_state(theme.roof_stair, {"facing": d1, "half": "bottom", "shape": "inner_left"})
        return theme.roof_solid

    if len(rising) >= 3:
        return theme.roof_solid

    # Check convex outer corner stairs meeting two perpendicular straight-rising tiers
    for f, fx, fz in _DIRS_CW:
        l_dir = _LEFT_OF[f]
        lx, lz = _DIR_VEC[l_dir]
        if _role_at(roles, x + fx + lx, y + 1, z + fz + lz) == roof_code:
            left_rising = _roof_rising_dirs(roles, x + lx, y, z + lz)
            front_rising = _roof_rising_dirs(roles, x + fx, y, z + fz)
            if left_rising == [f] and front_rising == [l_dir]:
                return format_block_state(
                    theme.roof_stair,
                    {"facing": f, "half": "bottom", "shape": "outer_left"},
                )

    # Secondary asymmetrical outer eave corner (adjacent to one single-rising neighbor)
    for f, fx, fz in _DIRS_CW:
        l_dir = _LEFT_OF[f]
        lx, lz = _DIR_VEC[l_dir]
        if _role_at(roles, x + fx + lx, y + 1, z + fz + lz) == roof_code:
            if _roof_rising_dirs(roles, x + lx, y, z + lz) == [f]:
                return format_block_state(
                    theme.roof_stair,
                    {"facing": f, "half": "bottom", "shape": "outer_left"},
                )
        r_dir = _RIGHT_OF[f]
        rx, rz = _DIR_VEC[r_dir]
        if _role_at(roles, x + fx + rx, y + 1, z + fz + rz) == roof_code:
            if _roof_rising_dirs(roles, x + rx, y, z + rz) == [f]:
                return format_block_state(
                    theme.roof_stair,
                    {"facing": f, "half": "bottom", "shape": "outer_right"},
                )

    # Ridge cap slab when flanked by lower stepped roof courses without sitting directly on a wall parapet
    has_horiz_roof = any(_role_at(roles, x + dx, y, z + dz) == roof_code for _, dx, dz in _DIRS_CW)
    has_below_roof_neighbor = any(_role_at(roles, x + dx, y - 1, z + dz) == roof_code for _, dx, dz in _DIRS_CW)
    sits_on_wall = _role_at(roles, x, y - 1, z) in wall_like
    if has_horiz_roof and has_below_roof_neighbor and not sits_on_wall:
        return format_block_state(theme.roof_slab, {"type": "bottom"})

    return theme.roof_solid


def _infer_window_state(
    roles: np.ndarray,
    x: int,
    y: int,
    z: int,
    theme: ThemePalette,
    *,
    variant: str,
    seed: int,
) -> str:
    """Assign full block or 4-way connected pane/bar state for WINDOW cells."""
    base_window = theme.window
    if variant == "trimmed":
        base_name, _ = parse_block_state(base_window)
        if base_name == "minecraft:glass":
            base_window = "minecraft:glass_pane"
        elif base_name.endswith("_stained_glass") and not base_name.endswith("_pane"):
            base_window = f"{base_name}_pane"
    elif variant == "weathered":
        base_name, _ = parse_block_state(base_window)
        if base_name == "minecraft:glass" and _det_hash(seed, x, y, z) % 4 == 0:
            base_window = "minecraft:light_gray_stained_glass"

    win_base, win_props = parse_block_state(base_window)
    short = win_base.split(":", 1)[-1]
    if short.endswith("_pane") or short == "iron_bars":
        props = dict(win_props)
        for name, dx, dz in _DIRS_CW:
            nr = _role_at(roles, x + dx, y, z + dz)
            connected = nr not in _PANE_DISCONNECT_ROLES and nr in _VALID_ROLE_CODES
            props[name] = "true" if connected else "false"
        props["waterlogged"] = "false"
        return format_block_state(win_base, props)
    return base_window


def _infer_door_facing_and_hinge(roles: np.ndarray, x: int, base_y: int, z: int) -> Tuple[str, str]:
    """Choose deterministic outward-consistent door facing and jamb/double-door hinge."""
    air_code = int(SemanticRole.AIR)
    floor_code = int(SemanticRole.FLOOR)
    jamb_codes = (int(SemanticRole.WALL), int(SemanticRole.PILLAR), int(SemanticRole.DOOR))
    door_code = int(SemanticRole.DOOR)
    _, h, _ = roles.shape

    def _clear(cx: int, cy: int, cz: int) -> bool:
        return _role_at(roles, cx, cy, cz) in (air_code, int(SemanticRole.DECOR))

    best_facing = "north"
    best_score = -10**6
    for name, dx, dz in _DIRS_CW:
        if not (_clear(x + dx, base_y, z + dz) and _clear(x + dx, base_y + 1, z + dz)):
            continue
        score = 10
        # Walkthrough back opening
        if _clear(x - dx, base_y, z - dz) and _clear(x - dx, base_y + 1, z - dz):
            score += 5
        # Opposite side has interior floor below -> door faces outward away from interior
        if base_y > 0 and _role_at(roles, x - dx, base_y - 1, z - dz) == floor_code:
            score += 6
        # Opposite column carries a roof overhead (interior) while exterior opens to sky
        ext_covered = any(
            _is_solid_like(roles, x + 2 * dx, yy, z + 2 * dz) for yy in range(base_y + 2, h)
        )
        int_covered = any(
            _is_solid_like(roles, x - 2 * dx, yy, z - 2 * dz) for yy in range(base_y + 2, h)
        )
        if int_covered and not ext_covered:
            score += 4
        # Wall jambs perpendicular to facing
        ldx, ldz = _DIR_VEC[_LEFT_OF[name]]
        rdx, rdz = _DIR_VEC[_RIGHT_OF[name]]
        if _role_at(roles, x + ldx, base_y, z + ldz) in jamb_codes:
            score += 2
        if _role_at(roles, x + rdx, base_y, z + rdz) in jamb_codes:
            score += 2
        if score > best_score:
            best_score = score
            best_facing = name

    # Hinge logic: pair double doors opposite, else anchor to stronger jamb side (default left)
    ldx, ldz = _DIR_VEC[_LEFT_OF[best_facing]]
    rdx, rdz = _DIR_VEC[_RIGHT_OF[best_facing]]
    if _role_at(roles, x + rdx, base_y, z + rdz) == door_code:
        hinge = "left"
    elif _role_at(roles, x + ldx, base_y, z + ldz) == door_code:
        hinge = "right"
    else:
        left_pillar = _role_at(roles, x + ldx, base_y, z + ldz) == int(SemanticRole.PILLAR)
        right_pillar = _role_at(roles, x + rdx, base_y, z + rdz) == int(SemanticRole.PILLAR)
        hinge = "right" if right_pillar and not left_pillar else "left"

    return best_facing, hinge


def _stair_direct_uphill_dir(roles: np.ndarray, x: int, y: int, z: int) -> Optional[str]:
    stair_code = int(SemanticRole.STAIR)
    for name, dx, dz in _DIRS_CW:
        if _role_at(roles, x + dx, y + 1, z + dz) == stair_code:
            return name
    for name, dx, dz in _DIRS_CW:
        if _is_solid_like(roles, x + dx, y + 1, z + dz) and _is_air(roles, x + dx, y + 2, z + dz):
            return name
    for name, dx, dz in _DIRS_CW:
        if _role_at(roles, x - dx, y - 1, z - dz) == stair_code:
            return name
    return None


def _stair_uphill_dir(roles: np.ndarray, x: int, y: int, z: int) -> Optional[str]:
    direct = _stair_direct_uphill_dir(roles, x, y, z)
    if direct is not None:
        return direct
    stair_code = int(SemanticRole.STAIR)
    for _, dx, dz in _DIRS_CW:
        if _role_at(roles, x + dx, y, z + dz) == stair_code:
            ndir = _stair_direct_uphill_dir(roles, x + dx, y, z + dz)
            if ndir is not None:
                return ndir
    return None


def _infer_stair_state(roles: np.ndarray, x: int, y: int, z: int, theme: ThemePalette) -> str:
    """Infer interior stair uphill facing and corner L-bend shape."""
    stair_code = int(SemanticRole.STAIR)
    facing = _stair_uphill_dir(roles, x, y, z) or "north"
    shape = "straight"

    fx, fz = _DIR_VEC[facing]
    bx, bz = -fx, -fz
    # Check perpendicular turning stair ahead (inner) or behind (outer)
    if _role_at(roles, x + fx, y, z + fz) == stair_code:
        f_dir = _stair_uphill_dir(roles, x + fx, y, z + fz)
        if f_dir == _LEFT_OF[facing]:
            shape = "outer_left"
        elif f_dir == _RIGHT_OF[facing]:
            shape = "outer_right"
    elif _role_at(roles, x + bx, y, z + bz) == stair_code:
        b_dir = _stair_uphill_dir(roles, x + bx, y, z + bz)
        if b_dir == _LEFT_OF[facing]:
            shape = "inner_left"
        elif b_dir == _RIGHT_OF[facing]:
            shape = "inner_right"

    return format_block_state(theme.roof_stair, {"facing": facing, "half": "bottom", "shape": shape})


def _infer_decor_state(roles: np.ndarray, x: int, y: int, z: int, theme: ThemePalette) -> str:
    """Choose floor-mounted or ceiling-hung light without concealing unsupported floating decor."""
    _, h, _ = roles.shape
    has_floor = y > 0 and _is_solid_like(roles, x, y - 1, z)
    has_ceiling = y + 1 < h and _is_solid_like(roles, x, y + 1, z)

    if has_floor:
        raw = theme.light_floor
        base, props = parse_block_state(raw)
        if base == "minecraft:end_rod" and "facing" not in props:
            return format_block_state(base, {"facing": "up"})
        return raw
    if has_ceiling:
        raw = theme.light_hang
        base, props = parse_block_state(raw)
        if base == "minecraft:end_rod" and "facing" not in props:
            return format_block_state(base, {"facing": "down"})
        return raw
    return theme.light_floor


def _apply_material_variant(
    state: str,
    role: int,
    roles: np.ndarray,
    x: int,
    y: int,
    z: int,
    theme: ThemePalette,
    variant: str,
    seed: int,
) -> str:
    """Apply deterministic material texture/accent substitutions preserving role & layout."""
    if variant == "canonical":
        return state

    _, h, _ = roles.shape
    hval = _det_hash(seed, x, y, z)
    if variant == "weathered":
        alts = _WEATHERED_STATES.get(state)
        if alts and (hval % 4 == 0):
            return alts[1 + ((hval >> 2) % (len(alts) - 1))]
        return state

    if variant == "accented":
        wall_code = int(SemanticRole.WALL)
        found_code = int(SemanticRole.FOUNDATION)
        roof_code = int(SemanticRole.ROOF)
        if role == wall_code:
            # Ground plinth course above foundation OR top cornice course just below roof
            is_plinth = y > 0 and _role_at(roles, x, y - 1, z) == found_code
            is_cornice = y + 1 < h and _role_at(roles, x, y + 1, z) == roof_code
            if is_plinth or is_cornice:
                return theme.foundation
        elif role == roof_code and state == theme.roof_solid and _role_at(roles, x, y - 1, z) == roof_code:
            alts = _WEATHERED_STATES.get(theme.roof_solid)
            return alts[-1] if alts else theme.roof_solid
        return state

    if variant == "trimmed":
        if role == int(SemanticRole.WALL) and y > 0 and _role_at(roles, x, y - 1, z) == int(SemanticRole.FOUNDATION):
            return theme.foundation
        if role == int(SemanticRole.FOUNDATION):
            alts = _WEATHERED_STATES.get(state)
            if alts and (hval % 3 == 0):
                return alts[1]
        return state

    return state


def realize_semantic_blueprint(
    role_grid: np.ndarray,
    theme_name: str | ThemePalette = "oak_cobble",
    *,
    palette: Optional[ThemePalette | Dict[str, str]] = None,
    seed: int = 0,
    material_variant: str = "canonical",
    crop_air: bool = True,
    generator_mode: str = "ml",
    generator_id: str = "ml:blueprint",
    archetype: str = "house",
    profile: str = "enclosed_building",
    spec_metadata: Optional[Dict[str, Any]] = None,
) -> CanonicalStructure:
    """Realize an (X, Y, Z) SemanticRole uint8 grid into a CanonicalStructure.

    Preserves exact predicted topology without performing hidden structural repairs;
    any invalid/unsupported placements or UNKNOWN semantic roles remain explicitly
    inspectable in CanonicalStructure and ValidationReport.
    """
    if role_grid.ndim != 3:
        raise ValueError(f"role_grid must be 3D (X, Y, Z), got shape {role_grid.shape}")
    if material_variant not in MATERIAL_VARIANTS:
        raise ValueError(
            f"Unknown material_variant {material_variant!r}; expected one of {MATERIAL_VARIANTS}"
        )
    theme = resolve_theme_palette(theme_name, palette)

    grid = np.asarray(role_grid, dtype=np.int32)
    if crop_air:
        coords = np.argwhere(grid != int(SemanticRole.AIR))
        if len(coords) > 0:
            mins = coords.min(axis=0)
            maxs = coords.max(axis=0)
            grid = grid[mins[0] : maxs[0] + 1, mins[1] : maxs[1] + 1, mins[2] : maxs[2] + 1]
        else:
            grid = np.zeros((1, 1, 1), dtype=np.int32)

    w, h, d = grid.shape
    blocks = np.zeros((w, h, d), dtype=np.int32)
    block_palette = ["minecraft:air"]
    pal_map: Dict[str, int] = {"minecraft:air": 0}
    unknown_counts: Dict[str, int] = {}

    def _idx(state: str) -> int:
        if state not in pal_map:
            pal_map[state] = len(block_palette)
            block_palette.append(state)
        return pal_map[state]

    for x in range(w):
        for y in range(h):
            for z in range(d):
                r = int(grid[x, y, z])
                if r == int(SemanticRole.AIR):
                    continue
                if r == int(SemanticRole.FOUNDATION):
                    st = theme.foundation
                elif r == int(SemanticRole.FLOOR):
                    st = theme.floor
                elif r == int(SemanticRole.WALL):
                    st = theme.wall
                elif r == int(SemanticRole.PILLAR):
                    st = _infer_pillar_state(
                        grid, x, y, z, theme, variant=material_variant, seed=seed
                    )
                elif r == int(SemanticRole.ROOF):
                    st = _infer_roof_state(grid, x, y, z, theme)
                elif r == int(SemanticRole.WINDOW):
                    st = _infer_window_state(
                        grid, x, y, z, theme, variant=material_variant, seed=seed
                    )
                elif r == int(SemanticRole.DOOR):
                    has_upper = (y + 1 < h) and int(grid[x, y + 1, z]) == int(SemanticRole.DOOR)
                    has_lower = (y - 1 >= 0) and int(grid[x, y - 1, z]) == int(SemanticRole.DOOR)
                    if has_lower:
                        facing, hinge = _infer_door_facing_and_hinge(grid, x, y - 1, z)
                        half = "upper"
                    elif has_upper:
                        facing, hinge = _infer_door_facing_and_hinge(grid, x, y, z)
                        half = "lower"
                    else:
                        # Preserve broken 1-block predicted door as un-repaired raw defect
                        facing, hinge = _infer_door_facing_and_hinge(grid, x, y, z)
                        half = "lower"
                    st = format_block_state(
                        theme.door,
                        {"facing": facing, "half": half, "hinge": hinge, "open": "false"},
                    )
                elif r == int(SemanticRole.STAIR):
                    st = _infer_stair_state(grid, x, y, z, theme)
                elif r == int(SemanticRole.WATERLOGGED_STRUCT):
                    st = format_block_state(theme.fence, {"waterlogged": "true"})
                elif r == int(SemanticRole.FLUID):
                    st = "minecraft:water[level=0]"
                elif r == int(SemanticRole.DECOR):
                    st = _infer_decor_state(grid, x, y, z, theme)
                elif r == int(SemanticRole.TERRAIN):
                    st = (
                        "minecraft:dirt"
                        if (y + 1 < h and _is_solid_like(grid, x, y + 1, z))
                        else "minecraft:grass_block"
                    )
                else:
                    # Never silently coerce UNKNOWN or unmapped role codes to arbitrary stone
                    st = (
                        "unknown:semantic_role"
                        if r == int(SemanticRole.UNKNOWN)
                        else f"unknown:semantic_role_{r}"
                    )
                    unknown_counts[st] = unknown_counts.get(st, 0) + 1

                if r != int(SemanticRole.UNKNOWN) and r in _VALID_ROLE_CODES:
                    st = _apply_material_variant(
                        st, r, grid, x, y, z, theme, material_variant, seed
                    )
                blocks[x, y, z] = _idx(st)

    pal_tuple = tuple(block_palette)
    warnings: Dict[str, Any] = {}
    if unknown_counts:
        warnings["unknown_semantic_roles"] = dict(sorted(unknown_counts.items()))
        warnings["unknown_semantic_voxels"] = int(sum(unknown_counts.values()))

    provenance: Dict[str, Any] = {
        "generator_mode": generator_mode,
        "generator_id": generator_id,
        "archetype": archetype,
        "profile": profile,
        "theme": theme.name,
        "material_variant": material_variant,
        "realization_seed": int(seed),
        "license_status": "GENERATED_ORIGINAL",
    }
    if spec_metadata is not None:
        provenance["spec"] = dict(spec_metadata)

    return CanonicalStructure(
        palette=pal_tuple,
        blocks=blocks,
        source_format="amb_ml_blueprint",
        multi_block_groups=_detect_multi_blocks(blocks, pal_tuple),
        conversion_warnings=warnings,
        provenance=provenance,
    )


def validate_semantic_blueprint(
    role_grid: np.ndarray,
    *,
    profile: str = "enclosed_building",
    spec: Optional[Any] = None,
) -> Dict[str, Any]:
    """Validate raw SemanticRole topology directly using aligned profile Tier-2 checks."""
    grid = np.asarray(role_grid, dtype=np.int32)
    nz = int(np.count_nonzero(grid != int(SemanticRole.AIR)))
    if nz > 0:
        coords = np.argwhere(grid != int(SemanticRole.AIR))
        mins, maxs = coords.min(axis=0), coords.max(axis=0)
        cropped = grid[mins[0] : maxs[0] + 1, mins[1] : maxs[1] + 1, mins[2] : maxs[2] + 1]
    else:
        cropped = np.zeros((1, 1, 1), dtype=np.int32)

    occ = cropped != int(SemanticRole.AIR)
    w, h, d = cropped.shape
    role_counts: Dict[str, int] = {}
    unknown_voxels = 0
    for code in np.unique(grid):
        c_int = int(code)
        cnt = int(np.count_nonzero(grid == c_int))
        name = SemanticRole(c_int).name if c_int in _VALID_ROLE_CODES else f"INVALID_ROLE_{c_int}"
        role_counts[name] = cnt
        if c_int == int(SemanticRole.UNKNOWN) or c_int not in _VALID_ROLE_CODES:
            unknown_voxels += cnt

    comps = _connected_components_6(occ) if nz > 0 else []
    grounded_comps = [c for c in comps if any(y == 0 for _, y, _ in c)]
    floating_comps = [c for c in comps if not any(y == 0 for _, y, _ in c)]
    main_set = set(max(grounded_comps, key=len)) if grounded_comps else set()

    floating_details: List[Dict[str, Any]] = []
    for c in floating_comps:
        adj26 = any(
            (x + dx, y + dy, z + dz) in main_set
            for (x, y, z) in c
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
        )
        c_roles = sorted(
            {
                SemanticRole(int(cropped[p])).name
                if int(cropped[p]) in _VALID_ROLE_CODES
                else str(int(cropped[p]))
                for p in c
            }
        )
        floating_details.append(
            {
                "size": len(c),
                "roles": c_roles,
                "adj26_to_main": bool(adj26),
                "coords": [list(p) for p in c[:8]],
            }
        )

    # Paired 1x2x1 door column check directly on semantic roles
    door_code = int(SemanticRole.DOOR)
    dxs, dys, dzs = np.where(cropped == door_code)
    paired_door_cols = 0
    broken_door_voxels = 0
    door_coords = set(zip(dxs.tolist(), dys.tolist(), dzs.tolist()))
    for x, y, z in sorted(door_coords):
        above = (x, y + 1, z) in door_coords
        below = (x, y - 1, z) in door_coords
        if above and not below:
            paired_door_cols += 1
        elif not above and not below:
            broken_door_voxels += 1
        elif below and not (y - 2 >= 0 and (x, y - 2, z) in door_coords):
            pass
        elif below:
            broken_door_voxels += 1

    has_open_entry = has_perimeter_open_entrance(occ) if nz > 0 else False
    errors: List[str] = []
    if nz <= 0:
        errors.append("semantic grid is empty")
    if unknown_voxels > 0:
        errors.append(f"semantic grid contains {unknown_voxels} UNKNOWN/unmapped role voxels")
    if broken_door_voxels > 0:
        errors.append(f"semantic {profile} has {broken_door_voxels} malformed DOOR voxel(s)")
    if nz > 0:
        errors.extend(validate_occupancy_profile(occ, profile=profile, has_door=(paired_door_cols > 0)))

    out: Dict[str, Any] = {
        "shape": [int(grid.shape[0]), int(grid.shape[1]), int(grid.shape[2])],
        "cropped_shape": [int(w), int(h), int(d)],
        "non_air_voxels": nz,
        "unknown_role_voxels": unknown_voxels,
        "role_counts": role_counts,
        "component_count_6": len(comps),
        "floating_component_count": len(floating_comps),
        "floating_fragment_voxels": int(sum(len(c) for c in floating_comps)),
        "floating_components": floating_details,
        "paired_door_columns": paired_door_cols,
        "has_open_entrance": bool(has_open_entry),
        "broken_door_voxels": broken_door_voxels,
        "semantic_tier2_passed": len(errors) == 0,
        "semantic_errors": errors,
    }
    if spec is not None:
        from .diagnostics import check_conditioning_adherence

        out["conditioning"] = check_conditioning_adherence(grid.astype(np.uint8), spec)
    return out


def resolve_default_b4_checkpoint(root: Optional[Path] = None) -> Path:
    """Locate the primary frozen B4 BlueprintUNet3D checkpoint without silent fallbacks."""
    base = Path(root) if root is not None else Path(".")
    cand = base / DEFAULT_B4_CHECKPOINT
    if not cand.exists():
        # Fall back to searching relative to package root
        pkg_root = Path(__file__).resolve().parents[3]
        cand_pkg = pkg_root / DEFAULT_B4_CHECKPOINT
        if cand_pkg.exists():
            return cand_pkg
        raise GenerationError(
            f"Primary ML blueprint checkpoint not found at {cand}; pass explicit --checkpoint path."
        )
    return cand


def build_spec_to_compositional_spec(
    spec: BuildSpec,
    *,
    grid_size: int = 24,
    variation: Optional[Tuple[int, ...]] = None,
) -> Any:
    """Map a BuildSpec into a bounded CompositionalSpec supported by frozen B4 without silent fallbacks."""
    from .synth_data import CompositionalSpec

    arch_map = {
        "house": "rect",
        "rect": "rect",
        "l_shape": "l_shape",
        "t_shape": "t_shape",
        "courtyard": "courtyard",
        "setback": "setback",
        "tower": "setback",
        "pavilion": "open_pavilion",
        "open_pavilion": "open_pavilion",
    }
    if spec.archetype not in arch_map:
        raise GenerationError(
            f"ML B4 blueprint generator does not support archetype {spec.archetype!r}; "
            f"supported: {sorted(arch_map)}"
        )
    fp = arch_map[spec.archetype]

    roof_map = {
        "gable": "gable_z",
        "gable_z": "gable_z",
        "gable_x": "gable_x",
        "pyramid": "pyramid",
        "flat": "flat_parapet",
        "flat_parapet": "flat_parapet",
        "crenellated": "crenellated",
    }
    if spec.roof_style not in roof_map:
        raise GenerationError(f"Unsupported roof_style {spec.roof_style!r} for B4 ML generator")
    roof = roof_map[spec.roof_style]

    floors = 2 if (spec.archetype == "tower" and spec.floors < 2) else int(spec.floors)
    floors = max(1, min(3, floors))
    if fp == "open_pavilion":
        floors = 1

    bw = max(9, min(grid_size - 4, int(spec.width)))
    bd = max(9, min(grid_size - 4, int(spec.depth)))
    bh = max(7, min(grid_size - 2, int(spec.height)))
    if floors >= 2 and bh < 11:
        bh = min(grid_size - 2, max(11, bh))
    if floors >= 3 and bh < 15:
        bh = min(grid_size - 2, max(15, bh))

    profile = "open_pavilion" if fp == "open_pavilion" else "enclosed_building"
    attachment = "chimney" if spec.archetype == "tower" else "none"

    door_off = 0 if variation is None else int(variation[0])
    win_stride = 2 if variation is None else int(variation[1])
    win_phase = 0 if variation is None else int(variation[2])
    decor_var = 0 if variation is None else int(variation[3])
    chimney_side = 0 if variation is None else int(variation[4])

    return CompositionalSpec(
        footprint_type=fp,
        roof_style=roof,
        floors=floors,
        attachment=attachment,
        width=bw,
        height=bh,
        depth=bd,
        profile=profile,
        seed=int(spec.seed),
        grid_size=grid_size,
        door_offset=door_off,
        window_stride=win_stride,
        window_phase=win_phase,
        decor_variant=decor_var,
        chimney_side=chimney_side,
    )


def generate_ml_blueprint(
    spec: BuildSpec | Any,
    *,
    checkpoint_path: Optional[str | Path] = None,
    variation: Optional[Tuple[int, ...]] = None,
    device: str = "cpu",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run deterministic inference with frozen B4 (BlueprintUNet3D) without hidden fallbacks."""
    from .candidates import load_model_from_checkpoint
    from .synth_data import CompositionalSample, CompositionalSpec
    from .trainer import predict_unet_batch

    comp_spec = (
        spec
        if isinstance(spec, CompositionalSpec)
        else build_spec_to_compositional_spec(spec, variation=variation)
    )
    ckpt = Path(checkpoint_path) if checkpoint_path is not None else resolve_default_b4_checkpoint()
    if not ckpt.exists():
        raise GenerationError(f"ML checkpoint not found: {ckpt}")

    model, meta = load_model_from_checkpoint(ckpt, device=device)
    dummy = CompositionalSample(
        sample_id="inference",
        split="inference",
        spec=comp_spec,
        roles=np.zeros((comp_spec.grid_size, comp_spec.grid_size, comp_spec.grid_size), dtype=np.uint8),
        d4_hash="",
    )
    preds = predict_unet_batch(model, [dummy])
    role_grid = preds[0].astype(np.uint8)
    gen_meta = {
        "model_class": meta.get("model_class", "BlueprintUNet3D"),
        "checkpoint_path": str(ckpt),
        "model_config": meta.get("model_config", {}),
        "compositional_spec": comp_spec.to_dict(),
    }
    return role_grid, gen_meta


def realize_ml_structure(
    spec: BuildSpec | Any,
    *,
    theme_name: str | ThemePalette = "oak_cobble",
    palette: Optional[ThemePalette | Dict[str, str]] = None,
    material_variant: str = "canonical",
    seed: Optional[int] = None,
    checkpoint_path: Optional[str | Path] = None,
    variation: Optional[Tuple[int, ...]] = None,
    apply_repairs: bool = False,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Generate an ML blueprint via B4, realize it into Minecraft blocks, and log raw/realized/post-repair."""
    from .synth_data import CompositionalSpec

    role_grid, gen_meta = generate_ml_blueprint(
        spec,
        checkpoint_path=checkpoint_path,
        variation=variation,
        device=device,
    )
    comp_dict = gen_meta["compositional_spec"]
    comp_spec = CompositionalSpec(**comp_dict)
    real_seed = int(spec.seed if seed is None else seed)

    semantic_val = validate_semantic_blueprint(
        role_grid,
        profile=comp_spec.profile,
        spec=comp_spec,
    )

    realized = realize_semantic_blueprint(
        role_grid,
        theme_name=theme_name,
        palette=palette,
        seed=real_seed,
        material_variant=material_variant,
        crop_air=True,
        generator_mode="ml",
        generator_id=f"ml:{Path(gen_meta['checkpoint_path']).stem}",
        archetype=comp_spec.footprint_type,
        profile=comp_spec.profile,
        spec_metadata=comp_dict,
    )
    realized_report: ValidationReport = validate_structure(
        realized,
        profile=comp_spec.profile,
        strict_modern_export=True,
    )

    proposal = realized_report.repair_proposal
    repaired_struct = realized
    post_report = realized_report
    revert_exact = True
    repair_applied = False
    if apply_repairs and not proposal.is_empty():
        repaired_struct = proposal.apply(realized)
        post_report = validate_structure(
            repaired_struct,
            profile=comp_spec.profile,
            strict_modern_export=True,
        )
        reverted = proposal.revert(repaired_struct)
        revert_exact = bool(
            reverted.palette == realized.palette
            and np.array_equal(reverted.blocks, realized.blocks)
        )
        repair_applied = True

    return {
        "semantic_grid": role_grid,
        "semantic_validation": semantic_val,
        "realized_structure": realized,
        "realized_validation": realized_report,
        "repair_proposal": proposal,
        "repair_applied": repair_applied,
        "repaired_structure": repaired_struct,
        "post_repair_validation": post_report,
        "revert_exact": revert_exact,
        "metadata": gen_meta,
    }

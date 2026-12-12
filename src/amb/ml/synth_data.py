"""Factorized compositional synthetic blueprint generator and OOD split builder.

Instead of repeating a handful of static procedural templates or random cropping,
this generator composes orthogonal architectural factors (footprint shape,
roof geometry, floor count, secondary attachment, and bounding dimensions) and
holds out unseen factor combinations in ``val_comp_ood`` and ``test_comp_ood``.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..schema import SemanticRole

NUM_ROLES = len(SemanticRole)  # 14 (0..13)

FOOTPRINT_TYPES: Tuple[str, ...] = (
    "rect",
    "l_shape",
    "t_shape",
    "courtyard",
    "setback",
    "open_pavilion",
    "arch_span",
)

ROOF_STYLES: Tuple[str, ...] = (
    "gable_x",
    "gable_z",
    "pyramid",
    "flat_parapet",
    "crenellated",
)

ATTACHMENT_TYPES: Tuple[str, ...] = (
    "none",
    "porch",
    "chimney",
    "side_wing",
)

PROFILES: Tuple[str, ...] = (
    "enclosed_building",
    "open_pavilion",
    "span_structure",
)

# Normalized continuous (width, height, depth, floors) + one-hot factor categories
SPEC_COND_DIM: int = 4 + len(FOOTPRINT_TYPES) + len(ROOF_STYLES) + len(ATTACHMENT_TYPES) + len(PROFILES)

DOOR_OFFSETS: Tuple[int, ...] = (-1, 0, 1)
WINDOW_STRIDES: Tuple[int, ...] = (2, 3, 4)
WINDOW_PHASES: Tuple[int, ...] = (0, 1, 2, 3)
CHIMNEY_SIDES: Tuple[int, ...] = (0, 1)
DECOR_VARIANTS: Tuple[int, ...] = (0, 1, 2, 3)
# Inference-selectable variation conditioning dimension (door_offset + win_stride + win_phase + chimney_side + decor_variant)
SPEC_VAR_DIM: int = (
    len(DOOR_OFFSETS)
    + len(WINDOW_STRIDES)
    + len(WINDOW_PHASES)
    + len(CHIMNEY_SIDES)
    + len(DECOR_VARIANTS)
)  # 16
SPEC_COND_VAR_DIM: int = SPEC_COND_DIM + SPEC_VAR_DIM  # 39

# Disjoint compositional factor tuples (footprint_type, roof_style, floors) reserved for OOD splits.
# Tuple form: (footprint_type, roof_style, floors_or_None) where None matches all floor counts
# for that (footprint_type, roof_style) pair.
VAL_OOD_RULES: Tuple[Tuple[str, str, Optional[int]], ...] = (
    ("l_shape", "pyramid", None),
    ("t_shape", "gable_z", None),
    ("courtyard", "flat_parapet", None),
    ("setback", "crenellated", None),
    ("open_pavilion", "flat_parapet", None),
)

TEST_OOD_RULES: Tuple[Tuple[str, str, Optional[int]], ...] = (
    ("l_shape", "crenellated", None),
    ("t_shape", "pyramid", None),
    ("courtyard", "gable_x", None),
    ("setback", "gable_z", None),
    ("rect", "gable_x", 3),
)


@dataclass(frozen=True)
class CompositionalSpec:
    """Factorized target specification for compositional blueprint ML experiments."""

    footprint_type: str
    roof_style: str
    floors: int
    attachment: str
    width: int
    height: int
    depth: int
    profile: str
    seed: int = 0
    grid_size: int = 24
    # Inference-selectable architectural variation controls (None preserves legacy seed sampling in renderer only)
    door_offset: Optional[int] = None
    window_stride: Optional[int] = None
    window_phase: Optional[int] = None
    chimney_side: Optional[int] = None
    decor_variant: Optional[int] = None

    @property
    def compositional_key(self) -> Tuple[str, str, int]:
        """Factor tuple controlled across train / val_comp_ood / test_comp_ood splits."""
        return (self.footprint_type, self.roof_style, self.floors)

    def resolved_variation(self) -> Tuple[int, int, int, int, int]:
        """Return inference-time variation tuple without ever inspecting ``spec.seed``."""
        d_off = 0 if self.door_offset is None else max(-1, min(1, int(self.door_offset)))
        w_str = 2 if self.window_stride is None else (int(self.window_stride) if int(self.window_stride) in WINDOW_STRIDES else 2)
        w_ph = 0 if self.window_phase is None else (int(self.window_phase) % w_str)
        ch_s = 0 if self.chimney_side is None else (int(self.chimney_side) % 2)
        dec_v = 0 if self.decor_variant is None else (int(self.decor_variant) % 4)
        return d_off, w_str, w_ph, ch_s, dec_v

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CompositionalSample:
    """Generated compositional blueprint sample in SemanticRole space."""

    sample_id: str
    split: str
    spec: CompositionalSpec
    roles: np.ndarray  # (grid_size, grid_size, grid_size) uint8
    d4_hash: str


def profile_for_footprint(footprint_type: str) -> str:
    if footprint_type == "open_pavilion":
        return "open_pavilion"
    if footprint_type == "arch_span":
        return "span_structure"
    return "enclosed_building"


def _matches_rule(
    footprint_type: str,
    roof_style: str,
    floors: int,
    rules: Sequence[Tuple[str, str, Optional[int]]],
) -> bool:
    for fp, rf, fl in rules:
        if fp == footprint_type and rf == roof_style and (fl is None or fl == floors):
            return True
    return False


def encode_compositional_spec(spec: CompositionalSpec, *, include_variation: bool = False) -> np.ndarray:
    """Encode CompositionalSpec into a fixed float32 conditioning vector (zero oracle leakage)."""
    g = float(max(1, spec.grid_size))
    vec: List[float] = [
        spec.width / g,
        spec.height / g,
        spec.depth / g,
        spec.floors / 3.0,
    ]
    for fp in FOOTPRINT_TYPES:
        vec.append(1.0 if spec.footprint_type == fp else 0.0)
    for rf in ROOF_STYLES:
        vec.append(1.0 if spec.roof_style == rf else 0.0)
    for att in ATTACHMENT_TYPES:
        vec.append(1.0 if spec.attachment == att else 0.0)
    for pr in PROFILES:
        vec.append(1.0 if spec.profile == pr else 0.0)
    if include_variation:
        d_off, w_str, w_ph, ch_s, dec_v = spec.resolved_variation()
        for val in DOOR_OFFSETS:
            vec.append(1.0 if d_off == val else 0.0)
        for val in WINDOW_STRIDES:
            vec.append(1.0 if w_str == val else 0.0)
        for val in WINDOW_PHASES:
            vec.append(1.0 if w_ph == val else 0.0)
        for val in CHIMNEY_SIDES:
            vec.append(1.0 if ch_s == val else 0.0)
        for val in DECOR_VARIANTS:
            vec.append(1.0 if dec_v == val else 0.0)
    expected = SPEC_COND_VAR_DIM if include_variation else SPEC_COND_DIM
    arr = np.asarray(vec, dtype=np.float32)
    assert arr.shape == (expected,), f"Expected {expected}, got {arr.shape}"
    return arr


def _role_d4_hash(roles: np.ndarray) -> str:
    """Compute canonical D4 symmetry hash over trimmed non-air SemanticRole grid."""
    coords = np.argwhere(roles != int(SemanticRole.AIR))
    if len(coords) == 0:
        return "empty"
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    trimmed = roles[mins[0] : maxs[0] + 1, mins[1] : maxs[1] + 1, mins[2] : maxs[2] + 1]
    best: Optional[bytes] = None
    for flip in (False, True):
        base = np.flip(trimmed, axis=0) if flip else trimmed
        for k in range(4):
            rot = np.rot90(base, k=k, axes=(0, 2))
            shape_hdr = f"{rot.shape[0]}x{rot.shape[1]}x{rot.shape[2]}:".encode("ascii")
            cand = shape_hdr + np.ascontiguousarray(rot, dtype=np.uint8).tobytes()
            if best is None or cand < best:
                best = cand
    assert best is not None
    return hashlib.sha256(best).hexdigest()[:16]


def _make_footprint_mask(footprint_type: str, w: int, d: int) -> np.ndarray:
    """Create 2D boolean ground footprint mask of shape (w, d)."""
    mask = np.zeros((w, d), dtype=bool)
    if footprint_type in ("rect", "open_pavilion", "arch_span", "setback"):
        mask[:, :] = True
        return mask

    if footprint_type == "l_shape":
        split_x = max(5, (2 * w) // 3)
        split_z = max(5, (2 * d) // 3)
        mask[:, :split_z] = True
        mask[:split_x, :] = True
        return mask

    if footprint_type == "t_shape":
        stem_w = max(5, w // 2)
        sx0 = (w - stem_w) // 2
        sx1 = sx0 + stem_w
        bar_d = max(5, d // 2)
        mask[:, :bar_d] = True
        mask[sx0:sx1, :] = True
        return mask

    if footprint_type == "courtyard":
        mask[:, :] = True
        if w >= 9 and d >= 9:
            rim_x = max(2, w // 4)
            rim_z = max(2, d // 4)
            if w - 2 * rim_x >= 3 and d - 2 * rim_z >= 3:
                mask[rim_x : w - rim_x, rim_z : d - rim_z] = False
        return mask

    raise ValueError(f"Unknown footprint_type {footprint_type!r}")


def _perimeter_mask(fp: np.ndarray) -> np.ndarray:
    """Return 2D boolean mask of footprint cells adjacent to non-footprint (4-connected) or border."""
    w, d = fp.shape
    perim = np.zeros_like(fp)
    for x in range(w):
        for z in range(d):
            if not fp[x, z]:
                continue
            if x == 0 or x == w - 1 or z == 0 or z == d - 1:
                perim[x, z] = True
                continue
            if not (fp[x - 1, z] and fp[x + 1, z] and fp[x, z - 1] and fp[x, z + 1]):
                perim[x, z] = True
    return perim


def _corner_mask(fp: np.ndarray) -> np.ndarray:
    """Return 2D boolean mask of convex/reflex footprint corners suitable for vertical pillars."""
    w, d = fp.shape
    corners = np.zeros_like(fp)
    for x in range(w):
        for z in range(d):
            if not fp[x, z]:
                continue
            nx_m = x > 0 and fp[x - 1, z]
            nx_p = x < w - 1 and fp[x + 1, z]
            nz_m = z > 0 and fp[x, z - 1]
            nz_p = z < d - 1 and fp[x, z + 1]
            axis_deg = int(nx_m) + int(nx_p) + int(nz_m) + int(nz_p)
            # Corner has orthogonal edges (not straight horizontal/vertical run)
            if axis_deg == 2 and not ((nx_m and nx_p) or (nz_m and nz_p)):
                corners[x, z] = True
            elif axis_deg == 3:
                # Inner reflex corner check
                diag_missing = (
                    (nx_m and nz_m and not fp[x - 1, z - 1])
                    or (nx_p and nz_m and not fp[x + 1, z - 1])
                    or (nx_m and nz_p and not fp[x - 1, z + 1])
                    or (nx_p and nz_p and not fp[x + 1, z + 1])
                )
                if diag_missing:
                    corners[x, z] = True
    return corners


def _build_roof_layer(
    grid: np.ndarray,
    fp_slice: np.ndarray,
    wall_top: int,
    max_y: int,
    roof_style: str,
) -> int:
    """Place coherent roof geometry starting at y = wall_top + 1 over ``fp_slice``. Returns peak y."""
    w, d = fp_slice.shape
    y0 = min(max_y, wall_top + 1)
    ROOF = int(SemanticRole.ROOF)
    PILLAR = int(SemanticRole.PILLAR)

    if roof_style == "flat_parapet":
        grid[:w, y0, :d][fp_slice] = ROOF
        if y0 + 1 <= max_y:
            perim = _perimeter_mask(fp_slice)
            grid[:w, y0 + 1, :d][perim] = ROOF
            return y0 + 1
        return y0

    if roof_style == "crenellated":
        grid[:w, y0, :d][fp_slice] = ROOF
        if y0 + 1 <= max_y:
            perim = _perimeter_mask(fp_slice)
            for x in range(w):
                for z in range(d):
                    if perim[x, z] and ((x + z) % 2 == 0):
                        grid[x, y0 + 1, z] = ROOF
            return y0 + 1
        return y0

    # Distance-to-edge transform for pyramid / gable over arbitrary masks
    dist = np.zeros((w, d), dtype=np.int32)
    cur = fp_slice.copy()
    step = 0
    # Compute 4-neighbor distance inside footprint
    while np.any(cur):
        dist[cur] = step
        step += 1
        if roof_style == "pyramid":
            nxt = cur.copy()
            for x in range(w):
                for z in range(d):
                    if not cur[x, z]:
                        continue
                    if (
                        x == 0
                        or x == w - 1
                        or z == 0
                        or z == d - 1
                        or not cur[x - 1, z]
                        or not cur[x + 1, z]
                        or not cur[x, z - 1]
                        or not cur[x, z + 1]
                    ):
                        nxt[x, z] = False
            cur = nxt
        elif roof_style == "gable_z":
            # Ridge runs along X, slopes along Z (erode in Z)
            nxt = cur.copy()
            for x in range(w):
                for z in range(d):
                    if not cur[x, z]:
                        continue
                    if z == 0 or z == d - 1 or not cur[x, z - 1] or not cur[x, z + 1]:
                        nxt[x, z] = False
            cur = nxt
        else:  # gable_x: ridge runs along Z, slopes along X (erode in X)
            nxt = cur.copy()
            for x in range(w):
                for z in range(d):
                    if not cur[x, z]:
                        continue
                    if x == 0 or x == w - 1 or not cur[x - 1, z] or not cur[x + 1, z]:
                        nxt[x, z] = False
            cur = nxt

    avail_h = max(1, max_y - y0 + 1)
    max_step = int(dist[fp_slice].max()) if np.any(fp_slice) else 0
    capped_max = min(max_step, avail_h - 1)
    # Fill solid under-support at roof base perimeter where needed for physical placement,
    # then step layers upward cleanly (each layer k rests diagonally/vertically on k-1).
    peak_y = y0
    for x in range(w):
        for z in range(d):
            if not fp_slice[x, z]:
                continue
            lvl = min(int(dist[x, z]), capped_max)
            # Place supporting collar at lvl-1 if adjacent, plus roof step at lvl
            if lvl > 0:
                grid[x, y0 + lvl - 1, z] = ROOF
            grid[x, y0 + lvl, z] = ROOF
            peak_y = max(peak_y, y0 + lvl)
            # Avoid clipping corners cleanly for gables by keeping gable end filled
            if roof_style in ("gable_x", "gable_z") and lvl > 0:
                for yy in range(y0, y0 + lvl):
                    if grid[x, yy, z] == int(SemanticRole.AIR):
                        # Only enclose gable end faces
                        is_end = (
                            (roof_style == "gable_z" and (x == 0 or x == w - 1 or not fp_slice[x - 1, z] or not fp_slice[x + 1, z]))
                            or (roof_style == "gable_x" and (z == 0 or z == d - 1 or not fp_slice[x, z - 1] or not fp_slice[x, z + 1]))
                        )
                        if is_end:
                            grid[x, yy, z] = ROOF if yy > y0 else PILLAR
    return peak_y


def _render_arch_span(spec: CompositionalSpec) -> np.ndarray:
    rng = random.Random(spec.seed)
    g = spec.grid_size
    grid = np.zeros((g, g, g), dtype=np.uint8)
    w, h, d = min(spec.width, g), min(spec.height, g), min(spec.depth, g)

    FOUND = int(SemanticRole.FOUNDATION)
    FLOOR = int(SemanticRole.FLOOR)
    WALL = int(SemanticRole.WALL)
    PILLAR = int(SemanticRole.PILLAR)
    ROOF = int(SemanticRole.ROOF)
    DECOR = int(SemanticRole.DECOR)

    deck_y = max(2, min(h - 3, 2 + spec.floors + rng.choice([0, 1])))
    abut_len = max(2, w // rng.choice([5, 6, 7]))
    rail_stride = rng.choice([2, 3, 4])
    lantern_inset = rng.choice([1, 2]) if w >= 11 else 1
    for x in range(w):
        for z in range(d):
            if x < abut_len or x >= w - abut_len:
                for y in range(deck_y):
                    grid[x, y, z] = FOUND if y == 0 else WALL
            else:
                norm_x = abs((x - (w - 1) / 2.0) / max(1.0, (w - 2 * abut_len) / 2.0))
                arch_y = int(round((deck_y - 1) * (1.0 - norm_x * norm_x)))
                arch_y = max(0, min(deck_y - 1, arch_y))
                if arch_y == 0:
                    grid[x, 0, z] = FOUND
                else:
                    grid[x, arch_y, z] = FOUND if arch_y == 1 else WALL
                if x == w // 2 and z in (0, d - 1) and spec.attachment == "porch":
                    for yy in range(arch_y):
                        grid[x, yy, z] = FOUND if yy == 0 else PILLAR
            grid[x, deck_y, z] = FLOOR
            if deck_y + 1 < h and z in (0, d - 1):
                grid[x, deck_y + 1, z] = PILLAR if (x % rail_stride == 0 or x in (0, w - 1)) else WALL
                if spec.roof_style == "crenellated" and deck_y + 2 < h and x % 2 == 0:
                    grid[x, deck_y + 2, z] = ROOF
            if deck_y + 2 < h and z in (0, d - 1) and x in (lantern_inset, w - 1 - lantern_inset):
                grid[x, deck_y + 2, z] = DECOR
    return grid


def _render_open_pavilion(spec: CompositionalSpec) -> np.ndarray:
    rng = random.Random(spec.seed)
    g = spec.grid_size
    grid = np.zeros((g, g, g), dtype=np.uint8)
    w, h, d = min(spec.width, g), min(spec.height, g), min(spec.depth, g)

    FOUND = int(SemanticRole.FOUNDATION)
    FLOOR = int(SemanticRole.FLOOR)
    PILLAR = int(SemanticRole.PILLAR)
    DECOR = int(SemanticRole.DECOR)

    fp = np.ones((w, d), dtype=bool)
    perim = _perimeter_mask(fp)
    grid[:w, 0, :d][fp] = FLOOR
    grid[:w, 0, :d][perim] = FOUND

    if spec.roof_style in ("flat_parapet", "crenellated"):
        wall_top = max(3, h - 3)
    else:
        roof_reserve = min(4, max(3, min(w, d) // 3))
        wall_top = max(3, h - 1 - roof_reserve)
    extra_x = {w // 2} if (w >= 11 and rng.random() < 0.65) else set()
    extra_z = {d // 2} if (d >= 11 and rng.random() < 0.65) else set()
    pxs = sorted({0, w - 1} | extra_x)
    pzs = sorted({0, d - 1} | extra_z)
    for px in pxs:
        for pz in pzs:
            if px in (0, w - 1) or pz in (0, d - 1):
                grid[px, 1 : wall_top + 1, pz] = PILLAR

    if spec.attachment == "porch":
        rail_span = 1 if (spec.decor_variant is not None and spec.decor_variant % 2 == 0) else (2 if spec.decor_variant is not None else rng.choice([1, 2]))
        for x in range(w):
            for z in range(d):
                if perim[x, z] and (x in (rail_span, w - 1 - rail_span) or z in (rail_span, d - 1 - rail_span)):
                    if grid[x, 1, z] == int(SemanticRole.AIR):
                        grid[x, 1, z] = DECOR

    _build_roof_layer(grid, fp, wall_top=wall_top, max_y=h - 1, roof_style=spec.roof_style)
    dv = int(spec.decor_variant) if spec.decor_variant is not None else rng.randint(0, 3)
    ox_jit = [-1, 0, 1, 0][dv % 4] if w >= 9 else 0
    oz_jit = [0, 1, 0, -1][dv % 4] if d >= 9 else 0
    cx = max(1, min(w - 2, w // 2 + ox_jit))
    cz = max(1, min(d - 2, d // 2 + oz_jit))
    if grid[cx, wall_top + 1, cz] != int(SemanticRole.AIR) and grid[cx, wall_top, cz] == int(SemanticRole.AIR):
        grid[cx, wall_top, cz] = DECOR
    else:
        grid[cx, 1, cz] = DECOR
    return grid


def render_compositional_roles(spec: CompositionalSpec) -> np.ndarray:
    """Deterministically synthesize a SemanticRole grid of shape (G, G, G) for ``spec``."""
    g = spec.grid_size
    if spec.width > g or spec.height > g or spec.depth > g:
        raise ValueError(
            f"Spec bounds {(spec.width, spec.height, spec.depth)} exceed grid_size={g}"
        )

    if spec.footprint_type == "arch_span":
        return _render_arch_span(spec)
    if spec.footprint_type == "open_pavilion":
        return _render_open_pavilion(spec)

    rng = random.Random(spec.seed)
    grid = np.zeros((g, g, g), dtype=np.uint8)
    w, h, d = spec.width, spec.height, spec.depth

    FOUND = int(SemanticRole.FOUNDATION)
    FLOOR = int(SemanticRole.FLOOR)
    WALL = int(SemanticRole.WALL)
    PILLAR = int(SemanticRole.PILLAR)
    ROOF = int(SemanticRole.ROOF)
    WINDOW = int(SemanticRole.WINDOW)
    DOOR = int(SemanticRole.DOOR)
    STAIR = int(SemanticRole.STAIR)
    DECOR = int(SemanticRole.DECOR)

    porch_margin = 1 if (spec.attachment == "porch" and w >= 9 and d >= 9) else 0
    wing_margin = 2 if (spec.attachment == "side_wing" and w >= 11 and d >= 9) else 0
    bw = w - 2 * porch_margin - wing_margin
    bd = d - 2 * porch_margin
    ox = porch_margin + wing_margin
    oz = porch_margin

    base_fp = _make_footprint_mask(spec.footprint_type, bw, bd)

    roof_reserve = 2 if spec.roof_style in ("flat_parapet", "crenellated") else min(4, max(2, min(bw, bd) // 3))
    max_wall_top = max(4, h - 1 - roof_reserve)
    floors = max(1, min(3, spec.floors))
    floor_h = max(3, (max_wall_top) // floors)

    win_stride = int(spec.window_stride) if spec.window_stride in WINDOW_STRIDES else rng.choice([2, 3, 4])
    win_phase = (int(spec.window_phase) % win_stride) if spec.window_phase is not None else rng.randint(0, win_stride - 1)
    light_corner_idx = int(spec.decor_variant) if spec.decor_variant is not None else rng.randint(0, 7)
    door_shift = max(-1, min(1, int(spec.door_offset))) if spec.door_offset is not None else rng.choice([-1, 0, 1])
    chimney_end = bool(int(spec.chimney_side) % 2) if spec.chimney_side is not None else rng.choice([True, False])

    current_fp = base_fp.copy()
    last_wall_top = 3

    for f_idx in range(floors):
        fy0 = f_idx * floor_h
        fy1 = min(max_wall_top, (f_idx + 1) * floor_h)
        if fy1 - fy0 < 3 and f_idx > 0:
            break

        if f_idx > 0 and spec.footprint_type == "setback":
            eroded = current_fp.copy()
            for x in range(bw):
                for z in range(bd):
                    if not current_fp[x, z]:
                        continue
                    if (
                        x == 0
                        or x == bw - 1
                        or z == 0
                        or z == bd - 1
                        or not current_fp[x - 1, z]
                        or not current_fp[x + 1, z]
                        or not current_fp[x, z - 1]
                        or not current_fp[x, z + 1]
                    ):
                        eroded[x, z] = False
            if int(eroded.sum()) >= 16:
                current_fp = eroded

        perim = _perimeter_mask(current_fp)
        corners = _corner_mask(current_fp)

        if f_idx == 0:
            grid[ox : ox + bw, fy0, oz : oz + bd][current_fp] = FLOOR
            grid[ox : ox + bw, fy0, oz : oz + bd][perim] = FOUND
        else:
            for x in range(bw):
                for z in range(bd):
                    if current_fp[x, z]:
                        if grid[ox + x, fy0, oz + z] == int(SemanticRole.AIR):
                            grid[ox + x, fy0, oz + z] = FLOOR

        for yy in range(fy0 + 1, fy1 + 1):
            for x in range(bw):
                for z in range(bd):
                    if perim[x, z]:
                        grid[ox + x, yy, oz + z] = PILLAR if corners[x, z] else WALL

        if f_idx > 0:
            interior_pts = np.argwhere(current_fp & (~perim))
            if len(interior_pts) >= 2:
                st_off = [-1, 0, 1, 0][light_corner_idx % 4] if spec.decor_variant is not None else rng.choice([-1, 0, 1])
                st_idx = min(len(interior_pts) - 1, max(0, (len(interior_pts) // 2) + st_off))
                cx, cz = interior_pts[st_idx]
                for sy in range((f_idx - 1) * floor_h + 1, min(fy0 + 1, fy0)):
                    grid[ox + int(cx), sy, oz + int(cz)] = STAIR
                grid[ox + int(cx), fy0, oz + int(cz)] = STAIR

        if fy1 - fy0 >= 3:
            win_y = fy0 + 2
            for x in range(1, bw - 1):
                for z in range(1, bd - 1):
                    if not perim[x, z] or corners[x, z]:
                        continue
                    if (x + z + win_phase) % win_stride == 0:
                        grid[ox + x, win_y, oz + z] = WINDOW
            for x in range(2, bw - 2):
                if (x + win_phase) % win_stride == 0:
                    for z in (0, bd - 1):
                        if perim[x, z] and not corners[x, z]:
                            grid[ox + x, win_y, oz + z] = WINDOW
            for z in range(2, bd - 2):
                if (z + win_phase) % win_stride == 0:
                    for x in (0, bw - 1):
                        if perim[x, z] and not corners[x, z]:
                            grid[ox + x, win_y, oz + z] = WINDOW

        interior = np.argwhere(current_fp & (~perim))
        if len(interior) > 0:
            lx, lz = interior[light_corner_idx % len(interior)]
            if grid[ox + int(lx), fy0 + 1, oz + int(lz)] == int(SemanticRole.AIR):
                grid[ox + int(lx), fy0 + 1, oz + int(lz)] = DECOR

        last_wall_top = fy1

    door_placed = False
    for z_try in range(bd):
        xs = [x for x in range(1, bw - 1) if base_fp[x, z_try] and not _corner_mask(base_fp)[x, z_try]]
        if not xs:
            continue
        mid_idx = max(0, min(len(xs) - 1, (len(xs) // 2) + door_shift))
        mid_x = xs[mid_idx]
        if z_try == 0 or not base_fp[mid_x, z_try - 1]:
            grid[ox + mid_x, 1, oz + z_try] = DOOR
            grid[ox + mid_x, 2, oz + z_try] = DOOR
            grid[ox + mid_x, 0, oz + z_try] = FOUND
            if porch_margin > 0 and oz + z_try - 1 >= 0:
                grid[ox + mid_x, 0, oz + z_try - 1] = FLOOR
                if ox + mid_x - 1 >= 0:
                    grid[ox + mid_x - 1, 0, oz + z_try - 1] = FLOOR
                if ox + mid_x + 1 < g:
                    grid[ox + mid_x + 1, 0, oz + z_try - 1] = FLOOR
            door_placed = True
            break
    if not door_placed:
        mid_x = bw // 2
        grid[ox + mid_x, 0, oz] = FOUND
        grid[ox + mid_x, 1, oz] = DOOR
        grid[ox + mid_x, 2, oz] = DOOR

    sub_view = grid[ox : ox + bw, :, oz : oz + bd]
    peak_y = _build_roof_layer(
        sub_view,
        fp_slice=current_fp,
        wall_top=last_wall_top,
        max_y=h - 1,
        roof_style=spec.roof_style,
    )

    if wing_margin > 0:
        # Attach a 1-story side wing flush along the x = ox main wall without disrupting main hull silhouette
        z_attach = [z for z in range(1, bd - 1) if base_fp[0, z]]
        if len(z_attach) >= 3:
            w_depth = max(3, min(len(z_attach), max(3, bd // 2)))
            az0 = z_attach[len(z_attach) - w_depth] if chimney_end else z_attach[0]
            az1 = az0 + w_depth
            wing_top = min(floor_h, last_wall_top)
            for wx in range(wing_margin):
                for wz in range(oz + az0, oz + az1):
                    is_edge = (wx == 0) or (wz == oz + az0) or (wz == oz + az1 - 1)
                    grid[wx, 0, wz] = FOUND if is_edge else FLOOR
                    for wy in range(1, wing_top + 1):
                        if is_edge:
                            grid[wx, wy, wz] = PILLAR if (wx == 0 and wz in (oz + az0, oz + az1 - 1)) else WALL
                    grid[wx, min(h - 1, wing_top + 1), wz] = ROOF
            # Connect wing interior to main hall with an open passage if main edge has plain wall
            z_mid = oz + az0 + w_depth // 2
            if int(grid[ox, 1, z_mid]) == WALL and int(grid[ox, 2, z_mid]) == WALL:
                grid[ox, 0, z_mid] = FLOOR
                grid[ox, 1, z_mid] = int(SemanticRole.AIR)
                grid[ox, 2, z_mid] = int(SemanticRole.AIR)

    if spec.attachment == "chimney":
        perim_pts = np.argwhere(_perimeter_mask(base_fp) & (~_corner_mask(base_fp)))
        if len(perim_pts) > 0:
            pick = -1 if chimney_end else 0
            cx, cz = perim_pts[pick]
            # Avoid overwriting front door
            if grid[ox + int(cx), 1, oz + int(cz)] == DOOR and len(perim_pts) > 1:
                cx, cz = perim_pts[1 if pick == 0 else -2]
            top_chim = min(h - 1, peak_y + 1)
            for yy in range(top_chim + 1):
                if grid[ox + int(cx), yy, oz + int(cz)] not in (DOOR, WINDOW):
                    grid[ox + int(cx), yy, oz + int(cz)] = PILLAR

    return grid


def build_compositional_dataset(
    *,
    grid_size: int = 24,
    seeds_per_combo: int = 2,
    seed: int = 42,
    explicit_variation: bool = False,
    extended_dims: bool = False,
) -> Dict[str, List[CompositionalSample]]:
    """Build deterministic compositional splits separating in-distribution and OOD factor tuples.

    Splits:
        - ``train``: seen factor tuples
        - ``val_id``: same factor tuples as train with held-out dimensions/seeds (in-dist)
        - ``val_comp_ood``: unseen ``(footprint_type, roof_style, floors)`` combos for dev tuning
        - ``test_comp_ood``: frozen unseen factor combos reserved for milestone evaluation
    """
    rng = random.Random(seed)
    splits: Dict[str, List[CompositionalSample]] = {
        "train": [],
        "val_id": [],
        "val_comp_ood": [],
        "test_comp_ood": [],
    }
    seen_train_hashes: set[str] = set()

    sample_idx = 0
    for fp in FOOTPRINT_TYPES:
        profile = profile_for_footprint(fp)
        roofs = ROOF_STYLES if fp != "arch_span" else ("flat_parapet", "crenellated")
        if fp in ("open_pavilion", "arch_span"):
            floor_opts: Tuple[int, ...] = (1,)
        elif fp == "setback":
            floor_opts = (2, 3)
        else:
            floor_opts = (1, 2, 3)

        for rf in roofs:
            for fl in floor_opts:
                is_test = _matches_rule(fp, rf, fl, TEST_OOD_RULES)
                is_val_ood = _matches_rule(fp, rf, fl, VAL_OOD_RULES)

                if is_test:
                    target_splits = ("test_comp_ood",)
                elif is_val_ood:
                    target_splits = ("val_comp_ood",)
                else:
                    target_splits = ("train", "val_id")

                for split_name in target_splits:
                    n_vars = seeds_per_combo if split_name == "train" else 1
                    for var in range(n_vars):
                        if fp == "arch_span":
                            span_pool = (10, 11, 12, 13, 14, 15, 16, 17, 18, 19) if extended_dims else (11, 13, 15, 17, 19)
                            w_opts = [s for s in span_pool if s <= grid_size - 2] or [min(grid_size, 11)]
                            w = rng.choice(w_opts)
                            d = rng.choice([5, 6, 7] if extended_dims else [5, 7])
                            h = rng.choice([7, 8, 9] if extended_dims else [7, 9])
                            att = rng.choice(["none", "porch"])
                        elif fp == "open_pavilion":
                            span_pool = (9, 10, 11, 12, 13, 14, 15) if extended_dims else (9, 11, 13, 15)
                            d_pool = (9, 10, 11, 12, 13) if extended_dims else (9, 11, 13)
                            w_opts = [s for s in span_pool if s <= grid_size - 2] or [min(grid_size, 9)]
                            d_opts = [s for s in d_pool if s <= grid_size - 2] or [min(grid_size, 9)]
                            w = rng.choice(w_opts)
                            d = rng.choice(d_opts)
                            h = rng.choice([8, 9, 10, 11] if extended_dims else [8, 9, 10])
                            att = rng.choice(["none", "porch"])
                        else:
                            min_span = 11 if fp == "courtyard" else 9
                            span_pool = tuple(range(9, min(20, grid_size - 1))) if extended_dims else (9, 11, 13, 15, 17, 19)
                            span_choices = [s for s in span_pool if s >= min_span and s <= grid_size - 2]
                            w = rng.choice(span_choices)
                            d = rng.choice(span_choices)
                            min_h = 6 + (fl - 1) * 4 + (1 if rf in ("gable_x", "gable_z", "pyramid") else 0)
                            h_pool = [9, 10, 11, 12, 13, 14, 15, 16, 17, 18] if extended_dims else [9, 11, 13, 15, 17]
                            h = min(grid_size - 1, max(min_h + 1, rng.choice(h_pool)))
                            att = rng.choice(ATTACHMENT_TYPES)
                            if att == "side_wing" and w < 11:
                                w = min(grid_size - 2, 11)

                        # Ensure val_id uses distinct dimension perturbation from var=0 train when possible
                        if split_name == "val_id":
                            w = min(grid_size - 1, w + 1)

                        if explicit_variation:
                            d_off = rng.choice(DOOR_OFFSETS)
                            w_str = rng.choice(WINDOW_STRIDES)
                            w_ph = rng.randrange(w_str)
                            ch_s = rng.choice(CHIMNEY_SIDES)
                            dec_v = rng.choice(DECOR_VARIANTS)
                        else:
                            d_off = w_str = w_ph = ch_s = dec_v = None

                        spec = CompositionalSpec(
                            footprint_type=fp,
                            roof_style=rf,
                            floors=fl,
                            attachment=att,
                            width=w,
                            height=h,
                            depth=d,
                            profile=profile,
                            seed=seed * 1000 + sample_idx,
                            grid_size=grid_size,
                            door_offset=d_off,
                            window_stride=w_str,
                            window_phase=w_ph,
                            chimney_side=ch_s,
                            decor_variant=dec_v,
                        )
                        roles = render_compositional_roles(spec)
                        d4_h = _role_d4_hash(roles)

                        # Deduplicate against already emitted training exemplars (for both train & val/test!)
                        retries = 0
                        while (d4_h in seen_train_hashes) and retries < 24:
                            retries += 1
                            min_w_alt = 11 if (fp == "courtyard" or att == "side_wing") else 9
                            w_alt = min(grid_size - 1, max(min_w_alt, w + rng.choice([-2, -1, 1, 2])))
                            d_alt = min(grid_size - 1, max(9 if fp != "arch_span" else 5, d + rng.choice([-2, -1, 1, 2])))
                            h_alt = min(grid_size - 1, max(7, h + rng.choice([-1, 1, 2])))
                            att_alt = rng.choice(ATTACHMENT_TYPES) if fp not in ("arch_span", "open_pavilion") else rng.choice(["none", "porch"])
                            if att_alt == "side_wing" and w_alt < 11:
                                w_alt = min(grid_size - 2, 11)
                            d_off_a = rng.choice(DOOR_OFFSETS) if explicit_variation else None
                            w_str_a = rng.choice(WINDOW_STRIDES) if explicit_variation else None
                            w_ph_a = rng.randrange(w_str_a) if (explicit_variation and w_str_a is not None) else None
                            ch_s_a = rng.choice(CHIMNEY_SIDES) if explicit_variation else None
                            dec_v_a = rng.choice(DECOR_VARIANTS) if explicit_variation else None
                            spec = CompositionalSpec(
                                footprint_type=fp,
                                roof_style=rf,
                                floors=fl,
                                attachment=att_alt,
                                width=w_alt,
                                height=h_alt,
                                depth=d_alt,
                                profile=profile,
                                seed=spec.seed + 777 + retries * 13,
                                grid_size=grid_size,
                                door_offset=d_off_a,
                                window_stride=w_str_a,
                                window_phase=w_ph_a,
                                chimney_side=ch_s_a,
                                decor_variant=dec_v_a,
                            )
                            roles = render_compositional_roles(spec)
                            d4_h = _role_d4_hash(roles)

                        if split_name == "train":
                            seen_train_hashes.add(d4_h)

                        splits[split_name].append(
                            CompositionalSample(
                                sample_id=f"{split_name}_{sample_idx:04d}",
                                split=split_name,
                                spec=spec,
                                roles=roles,
                                d4_hash=d4_h,
                            )
                        )
                        sample_idx += 1

    return splits


def make_overfit_subset(n: int = 1, *, grid_size: int = 24, seed: int = 42) -> List[CompositionalSample]:
    """Return deterministic 1-structure or n-structure subset for Phase 3 overfit sanity gates."""
    if n < 1:
        raise ValueError("n must be >= 1")
    ds = build_compositional_dataset(grid_size=grid_size, seeds_per_combo=1, seed=seed)
    train_list = ds["train"]
    if len(train_list) >= n:
        return train_list[:n]
    return train_list


def verify_compositional_splits(splits: Dict[str, List[CompositionalSample]]) -> Dict[str, Any]:
    """Verify compositional key isolation and D4 hash separation across splits."""
    train_keys = {s.spec.compositional_key for s in splits.get("train", [])}
    val_ood_keys = {s.spec.compositional_key for s in splits.get("val_comp_ood", [])}
    test_ood_keys = {s.spec.compositional_key for s in splits.get("test_comp_ood", [])}

    train_hashes = {s.d4_hash for s in splits.get("train", [])}
    val_id_hashes = {s.d4_hash for s in splits.get("val_id", [])}
    val_ood_hashes = {s.d4_hash for s in splits.get("val_comp_ood", [])}
    test_ood_hashes = {s.d4_hash for s in splits.get("test_comp_ood", [])}

    key_overlap_val = len(train_keys & val_ood_keys)
    key_overlap_test = len(train_keys & test_ood_keys)
    key_overlap_val_test = len(val_ood_keys & test_ood_keys)

    hash_overlap_train_val_id = len(train_hashes & val_id_hashes)
    hash_overlap_train_val_ood = len(train_hashes & val_ood_hashes)
    hash_overlap_train_test_ood = len(train_hashes & test_ood_hashes)
    hash_overlap_val_test = len((val_id_hashes | val_ood_hashes) & test_ood_hashes)

    all_clean = (
        key_overlap_val == 0
        and key_overlap_test == 0
        and key_overlap_val_test == 0
        and hash_overlap_train_val_id == 0
        and hash_overlap_train_val_ood == 0
        and hash_overlap_train_test_ood == 0
        and hash_overlap_val_test == 0
    )

    return {
        "counts": {k: len(v) for k, v in splits.items()},
        "unique_compositional_keys": {
            "train": len(train_keys),
            "val_comp_ood": len(val_ood_keys),
            "test_comp_ood": len(test_ood_keys),
        },
        "compositional_key_overlaps": {
            "train_vs_val_comp_ood": key_overlap_val,
            "train_vs_test_comp_ood": key_overlap_test,
            "val_comp_ood_vs_test_comp_ood": key_overlap_val_test,
        },
        "d4_hash_overlaps": {
            "train_vs_val_id": hash_overlap_train_val_id,
            "train_vs_val_comp_ood": hash_overlap_train_val_ood,
            "train_vs_test_comp_ood": hash_overlap_train_test_ood,
            "val_vs_test_comp_ood": hash_overlap_val_test,
        },
        "leakage_free": all_clean,
    }


def measure_seed_variation_stats(samples: Sequence[CompositionalSample]) -> Dict[str, Any]:
    """Measure within-combo structural diversity as seeds_per_combo scales up."""
    from collections import defaultdict

    by_combo: Dict[Tuple[str, str, int], List[CompositionalSample]] = defaultdict(list)
    for s in samples:
        by_combo[s.spec.compositional_key].append(s)

    unique_hashes = {s.d4_hash for s in samples}
    within_dims_unique_rates: List[float] = []
    within_d4_diversities: List[float] = []

    for combo_items in by_combo.values():
        if len(combo_items) < 2:
            continue
        dims = {(it.spec.width, it.spec.height, it.spec.depth) for it in combo_items}
        within_dims_unique_rates.append(len(dims) / len(combo_items))
        # Compare normalized voxel difference on aligned non-air masks when shapes match, or volume difference
        # Exact D4 similarity imported cleanly without circular dependency
        pair_dists: List[float] = []
        for i in range(len(combo_items)):
            for j in range(i + 1, len(combo_items)):
                a = combo_items[i].roles
                b = combo_items[j].roles
                inter = int(np.sum((a != 0) & (b != 0) & (a == b)))
                union = int(np.sum((a != 0) | (b != 0)))
                pair_dists.append(1.0 - (inter / max(1, union)))
        within_d4_diversities.append(sum(pair_dists) / len(pair_dists))

    return {
        "total_samples": len(samples),
        "unique_d4_hashes": len(unique_hashes),
        "unique_d4_ratio": round(len(unique_hashes) / max(1, len(samples)), 4),
        "multi_seed_combos": len(within_d4_diversities),
        "mean_within_combo_dim_uniqueness": round(
            sum(within_dims_unique_rates) / max(1, len(within_dims_unique_rates)), 4
        ),
        "mean_within_combo_voxel_diversity": round(
            sum(within_d4_diversities) / max(1, len(within_d4_diversities)), 4
        ),
    }


PRIOR_CHANNELS_BY_MODE: Dict[str, int] = {
    "v1": 2,
    "arch_v2": 4,
}


def make_spec_spatial_priors(spec: CompositionalSpec, *, prior_mode: str = "v1") -> np.ndarray:
    """Derive 3D spatial priors strictly from requested CompositionalSpec (zero target/seed leakage).

    Modes:
        - ``"v1"`` (2, G, G, G): ``[spec_footprint_prior, spec_floor_planes]``
        - ``"arch_v2"`` (4, G, G, G): adds ``[spec_roof_envelope, spec_attachment_region]``
    """
    if prior_mode not in PRIOR_CHANNELS_BY_MODE:
        raise ValueError(f"Unknown prior_mode={prior_mode!r}; expected {tuple(PRIOR_CHANNELS_BY_MODE)}")

    n_ch = PRIOR_CHANNELS_BY_MODE[prior_mode]
    g = int(spec.grid_size)
    priors = np.zeros((n_ch, g, g, g), dtype=np.float32)
    w, h, d = min(spec.width, g), min(spec.height, g), min(spec.depth, g)

    if spec.footprint_type in ("open_pavilion", "arch_span"):
        fp = np.ones((w, d), dtype=bool)
        ox, oz, bw, bd = 0, 0, w, d
        porch_margin = 0
        wing_margin = 0
    else:
        porch_margin = 1 if (spec.attachment == "porch" and w >= 9 and d >= 9) else 0
        wing_margin = 2 if (spec.attachment == "side_wing" and w >= 11 and d >= 9) else 0
        bw = max(1, w - 2 * porch_margin - wing_margin)
        bd = max(1, d - 2 * porch_margin)
        ox = porch_margin + wing_margin
        oz = porch_margin
        fp = _make_footprint_mask(spec.footprint_type, bw, bd)

    # Channel 0: requested footprint silhouette extruded within [0..h)
    fp_3d = np.broadcast_to(fp[:, None, :], (bw, h, bd))
    priors[0, ox : ox + bw, :h, oz : oz + bd] = fp_3d.astype(np.float32)

    # Channel 1: floor slab plane hints from spec.floors and spec.height only
    if spec.footprint_type == "arch_span":
        deck_y = max(2, min(h - 3, 2 + spec.floors))
        priors[1, :w, deck_y, :d] = 1.0
        floor_h = deck_y
        wall_top_est = deck_y
        top_fp = fp
    elif spec.footprint_type == "open_pavilion":
        priors[1, :w, 0, :d] = 1.0
        if spec.roof_style in ("flat_parapet", "crenellated"):
            wall_top_est = max(3, h - 3)
        else:
            roof_reserve = min(4, max(3, min(w, d) // 3))
            wall_top_est = max(3, h - 1 - roof_reserve)
        floor_h = wall_top_est
        top_fp = fp
    else:
        roof_reserve = 2 if spec.roof_style in ("flat_parapet", "crenellated") else min(4, max(2, min(bw, bd) // 3))
        max_wall_top = max(4, h - 1 - roof_reserve)
        floors = max(1, min(3, spec.floors))
        floor_h = max(3, max_wall_top // floors)
        cur_fp = fp.copy()
        last_wt = 3
        for f_idx in range(floors):
            fy0 = min(h - 1, f_idx * floor_h)
            fy1 = min(max_wall_top, (f_idx + 1) * floor_h)
            if fy1 - fy0 < 3 and f_idx > 0:
                break
            if f_idx > 0 and spec.footprint_type == "setback":
                eroded = cur_fp.copy()
                for x in range(bw):
                    for z in range(bd):
                        if not cur_fp[x, z]:
                            continue
                        if (
                            x == 0
                            or x == bw - 1
                            or z == 0
                            or z == bd - 1
                            or not cur_fp[x - 1, z]
                            or not cur_fp[x + 1, z]
                            or not cur_fp[x, z - 1]
                            or not cur_fp[x, z + 1]
                        ):
                            eroded[x, z] = False
                if int(eroded.sum()) >= 16:
                    cur_fp = eroded
            priors[1, ox : ox + bw, fy0, oz : oz + bd] = cur_fp.astype(np.float32)
            last_wt = fy1
        wall_top_est = last_wt
        top_fp = cur_fp

    if prior_mode == "arch_v2":
        # Channel 2: strictly spec-derived 3D roof envelope (zero seed leakage)
        if spec.footprint_type == "arch_span":
            if wall_top_est + 1 < h:
                priors[2, :w, wall_top_est + 1, 0] = 0.5
                priors[2, :w, wall_top_est + 1, d - 1] = 0.5
                if spec.roof_style == "crenellated" and wall_top_est + 2 < h:
                    for x in range(0, w, 2):
                        priors[2, x, wall_top_est + 2, 0] = 1.0
                        priors[2, x, wall_top_est + 2, d - 1] = 1.0
        else:
            roof_tmp = np.zeros((bw, h, bd), dtype=np.uint8)
            _build_roof_layer(
                roof_tmp,
                fp_slice=top_fp,
                wall_top=wall_top_est,
                max_y=h - 1,
                roof_style=spec.roof_style,
            )
            priors[2, ox : ox + bw, :h, oz : oz + bd] = (roof_tmp > 0).astype(np.float32)

        # Channel 3: strictly spec-derived attachment region hint (zero target leakage)
        if spec.attachment == "porch":
            if spec.footprint_type == "open_pavilion":
                perim = _perimeter_mask(fp)
                priors[3, :w, min(1, h - 1), :d] = perim.astype(np.float32) * 0.5
            elif spec.footprint_type == "arch_span":
                priors[3, w // 2, :wall_top_est, 0] = 1.0
                priors[3, w // 2, :wall_top_est, d - 1] = 1.0
            elif porch_margin > 0:
                priors[3, ox : ox + bw, 0, 0] = 1.0
        elif spec.attachment == "side_wing" and wing_margin > 0:
            z_attach = [z for z in range(1, bd - 1) if fp[0, z]]
            if len(z_attach) >= 3:
                w_depth = max(3, min(len(z_attach), max(3, bd // 2)))
                ch_end = bool(spec.chimney_side % 2) if spec.chimney_side is not None else False
                if spec.chimney_side is not None:
                    az0 = z_attach[len(z_attach) - w_depth] if ch_end else z_attach[0]
                    az1 = az0 + w_depth
                else:
                    az0 = z_attach[0]
                    az1 = z_attach[-1] + 1
                wt = min(h - 1, floor_h + 1)
                priors[3, :wing_margin, : wt + 1, oz + az0 : oz + az1] = 1.0 if spec.chimney_side is not None else 0.75
        elif spec.attachment == "chimney" and spec.footprint_type not in ("open_pavilion", "arch_span"):
            perim_nc = _perimeter_mask(fp) & (~_corner_mask(fp))
            y_hi = min(h, wall_top_est + 4)
            priors[3, ox : ox + bw, :y_hi, oz : oz + bd] = np.broadcast_to(
                perim_nc[:, None, :].astype(np.float32) * 0.5, (bw, y_hi, bd)
            )

    return priors


def build_expanded_val_comp_ood(
    train_samples: Sequence[CompositionalSample],
    test_samples: Sequence[CompositionalSample],
    *,
    seeds_per_combo: int = 4,
    grid_size: int = 24,
    seed: int = 142,
    explicit_variation: bool = False,
) -> List[CompositionalSample]:
    """Build an expanded dev val_comp_ood set (e.g. 48 samples across 12 OOD combos), leakage-free vs train & test."""
    rng = random.Random(seed)
    forbidden_hashes = {s.d4_hash for s in train_samples} | {s.d4_hash for s in test_samples}
    seen_hashes = set(forbidden_hashes)
    expanded: List[CompositionalSample] = []
    idx = 0

    for fp in FOOTPRINT_TYPES:
        profile = profile_for_footprint(fp)
        roofs = ROOF_STYLES if fp != "arch_span" else ("flat_parapet", "crenellated")
        if fp in ("open_pavilion", "arch_span"):
            floor_opts: Tuple[int, ...] = (1,)
        elif fp == "setback":
            floor_opts = (2, 3)
        else:
            floor_opts = (1, 2, 3)

        for rf in roofs:
            for fl in floor_opts:
                if not _matches_rule(fp, rf, fl, VAL_OOD_RULES):
                    continue
                for v in range(seeds_per_combo):
                    for retry in range(20):
                        if fp == "arch_span":
                            w = rng.choice([s for s in (11, 13, 15, 17, 19) if s <= grid_size - 2])
                            d = rng.choice([5, 7])
                            h = rng.choice([7, 9])
                            att = rng.choice(["none", "porch"])
                        elif fp == "open_pavilion":
                            w = rng.choice([s for s in (9, 11, 13, 15) if s <= grid_size - 2])
                            d = rng.choice([s for s in (9, 11, 13) if s <= grid_size - 2])
                            h = rng.choice([8, 9, 10])
                            att = rng.choice(["none", "porch"])
                        else:
                            min_span = 11 if fp == "courtyard" else 9
                            span_choices = [s for s in (9, 11, 13, 15, 17, 19) if s >= min_span and s <= grid_size - 2]
                            w = rng.choice(span_choices)
                            d = rng.choice(span_choices)
                            min_h = 6 + (fl - 1) * 4 + (1 if rf in ("gable_x", "gable_z", "pyramid") else 0)
                            h = min(grid_size - 1, max(min_h + 1, rng.choice([9, 11, 13, 15, 17])))
                            att = rng.choice(ATTACHMENT_TYPES)
                            if att == "side_wing" and w < 11:
                                w = min(grid_size - 2, 11)

                        if explicit_variation:
                            d_off = rng.choice(DOOR_OFFSETS)
                            w_str = rng.choice(WINDOW_STRIDES)
                            w_ph = rng.randrange(w_str)
                            ch_s = rng.choice(CHIMNEY_SIDES)
                            dec_v = rng.choice(DECOR_VARIANTS)
                        else:
                            d_off = w_str = w_ph = ch_s = dec_v = None

                        spec = CompositionalSpec(
                            footprint_type=fp,
                            roof_style=rf,
                            floors=fl,
                            attachment=att,
                            width=w,
                            height=h,
                            depth=d,
                            profile=profile,
                            seed=seed * 1000 + idx * 17 + retry,
                            grid_size=grid_size,
                            door_offset=d_off,
                            window_stride=w_str,
                            window_phase=w_ph,
                            chimney_side=ch_s,
                            decor_variant=dec_v,
                        )
                        roles = render_compositional_roles(spec)
                        d4_h = _role_d4_hash(roles)
                        if d4_h not in seen_hashes:
                            seen_hashes.add(d4_h)
                            expanded.append(
                                CompositionalSample(
                                    sample_id=f"val_comp_ood_exp_{idx:04d}",
                                    split="val_comp_ood_expanded",
                                    spec=spec,
                                    roles=roles,
                                    d4_hash=d4_h,
                                )
                            )
                            idx += 1
                            break
    return expanded

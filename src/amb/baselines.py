"""Independent procedural and non-destructive retrieval generation baselines.

Both modes operate strictly independently (zero silent fallbacks) and emit
CanonicalStructure instances stamped with generator provenance.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .palette import (
    format_block_state,
    parse_block_state,
    project_semantic_view,
    rotate_block_state_d4,
)
from .schema import BuildSpec, CanonicalStructure, SemanticRole


class GenerationError(Exception):
    """Base error for procedural or retrieval generation failures."""


class RetrievalError(GenerationError):
    """Raised when no authorized retrieval candidate fits the BuildSpec without cropping."""


@dataclass(frozen=True)
class ThemePalette:
    name: str
    foundation: str
    floor: str
    wall: str
    pillar_y: str
    pillar_x: str
    pillar_z: str
    roof_solid: str
    roof_stair: str
    roof_slab: str
    window: str
    door: str
    fence: str
    light_floor: str
    light_hang: str


THEMES: Dict[str, ThemePalette] = {
    "oak_cobble": ThemePalette(
        name="oak_cobble",
        foundation="minecraft:cobblestone",
        floor="minecraft:oak_planks",
        wall="minecraft:oak_planks",
        pillar_y="minecraft:oak_log[axis=y]",
        pillar_x="minecraft:oak_log[axis=x]",
        pillar_z="minecraft:oak_log[axis=z]",
        roof_solid="minecraft:spruce_planks",
        roof_stair="minecraft:spruce_stairs",
        roof_slab="minecraft:spruce_slab",
        window="minecraft:glass_pane",
        door="minecraft:oak_door",
        fence="minecraft:oak_fence",
        light_floor="minecraft:torch",
        light_hang="minecraft:lantern[hanging=true]",
    ),
    "spruce_stonebrick": ThemePalette(
        name="spruce_stonebrick",
        foundation="minecraft:stone_bricks",
        floor="minecraft:spruce_planks",
        wall="minecraft:spruce_planks",
        pillar_y="minecraft:spruce_log[axis=y]",
        pillar_x="minecraft:spruce_log[axis=x]",
        pillar_z="minecraft:spruce_log[axis=z]",
        roof_solid="minecraft:cobblestone",
        roof_stair="minecraft:cobblestone_stairs",
        roof_slab="minecraft:cobblestone_slab",
        window="minecraft:light_gray_stained_glass",
        door="minecraft:spruce_door",
        fence="minecraft:spruce_fence",
        light_floor="minecraft:lantern[hanging=false]",
        light_hang="minecraft:lantern[hanging=true]",
    ),
    "birch_brick": ThemePalette(
        name="birch_brick",
        foundation="minecraft:stone_bricks",
        floor="minecraft:birch_planks",
        wall="minecraft:bricks",
        pillar_y="minecraft:birch_log[axis=y]",
        pillar_x="minecraft:birch_log[axis=x]",
        pillar_z="minecraft:birch_log[axis=z]",
        roof_solid="minecraft:dark_oak_planks",
        roof_stair="minecraft:dark_oak_stairs",
        roof_slab="minecraft:dark_oak_slab",
        window="minecraft:glass",
        door="minecraft:birch_door",
        fence="minecraft:birch_fence",
        light_floor="minecraft:torch",
        light_hang="minecraft:lantern[hanging=true]",
    ),
    "sandstone_terracotta": ThemePalette(
        name="sandstone_terracotta",
        foundation="minecraft:cut_sandstone",
        floor="minecraft:sandstone",
        wall="minecraft:white_terracotta",
        pillar_y="minecraft:chiseled_sandstone",
        pillar_x="minecraft:sandstone",
        pillar_z="minecraft:sandstone",
        roof_solid="minecraft:terracotta",
        roof_stair="minecraft:red_sandstone_stairs",
        roof_slab="minecraft:red_sandstone_slab",
        window="minecraft:light_blue_stained_glass",
        door="minecraft:acacia_door",
        fence="minecraft:acacia_fence",
        light_floor="minecraft:lantern[hanging=false]",
        light_hang="minecraft:lantern[hanging=true]",
    ),
    "quartz_prismarine": ThemePalette(
        name="quartz_prismarine",
        foundation="minecraft:quartz_block",
        floor="minecraft:smooth_quartz",
        wall="minecraft:quartz_block",
        pillar_y="minecraft:quartz_pillar[axis=y]",
        pillar_x="minecraft:quartz_pillar[axis=x]",
        pillar_z="minecraft:quartz_pillar[axis=z]",
        roof_solid="minecraft:prismarine_bricks",
        roof_stair="minecraft:prismarine_brick_stairs",
        roof_slab="minecraft:prismarine_brick_slab",
        window="minecraft:cyan_stained_glass",
        door="minecraft:birch_door",
        fence="minecraft:birch_fence",
        light_floor="minecraft:sea_lantern",
        light_hang="minecraft:end_rod",
    ),
    "dark_oak_stone": ThemePalette(
        name="dark_oak_stone",
        foundation="minecraft:cobblestone",
        floor="minecraft:dark_oak_planks",
        wall="minecraft:stone_bricks",
        pillar_y="minecraft:dark_oak_log[axis=y]",
        pillar_x="minecraft:dark_oak_log[axis=x]",
        pillar_z="minecraft:dark_oak_log[axis=z]",
        roof_solid="minecraft:nether_bricks",
        roof_stair="minecraft:nether_brick_stairs",
        roof_slab="minecraft:nether_brick_slab",
        window="minecraft:iron_bars",
        door="minecraft:dark_oak_door",
        fence="minecraft:dark_oak_fence",
        light_floor="minecraft:soul_lantern[hanging=false]",
        light_hang="minecraft:soul_lantern[hanging=true]",
    ),
}


class _VoxelBuilder:
    """Helper accumulating canonical block states cleanly into an (X, Y, Z) grid."""

    def __init__(self, width: int, height: int, depth: int) -> None:
        self.w = int(width)
        self.h = int(height)
        self.d = int(depth)
        self.grid = np.zeros((self.w, self.h, self.d), dtype=np.int32)
        self.palette = ["minecraft:air"]
        self._map: Dict[str, int] = {"minecraft:air": 0}

    def set(self, x: int, y: int, z: int, state: str) -> None:
        if not (0 <= x < self.w and 0 <= y < self.h and 0 <= z < self.d):
            return
        if state not in self._map:
            self._map[state] = len(self.palette)
            self.palette.append(state)
        self.grid[x, y, z] = self._map[state]

    def fill(self, x0: int, y0: int, z0: int, x1: int, y1: int, z1: int, state: str) -> None:
        for x in range(max(0, x0), min(self.w, x1 + 1)):
            for y in range(max(0, y0), min(self.h, y1 + 1)):
                for z in range(max(0, z0), min(self.d, z1 + 1)):
                    self.set(x, y, z, state)

    def build(
        self,
        generator_mode: str,
        generator_id: str,
        archetype: str,
        profile: str,
        theme: str,
    ) -> CanonicalStructure:
        from .ingest import _detect_multi_blocks

        pal = tuple(self.palette)
        return CanonicalStructure(
            palette=pal,
            blocks=self.grid,
            source_format="amb_generated",
            multi_block_groups=_detect_multi_blocks(self.grid, pal),
            provenance={
                "generator_mode": generator_mode,
                "generator_id": generator_id,
                "archetype": archetype,
                "profile": profile,
                "theme": theme,
                "license_status": "GENERATED_ORIGINAL",
            },
        )


def _get_theme(name: str) -> ThemePalette:
    if name not in THEMES:
        raise GenerationError(f"unknown theme {name!r}; available: {sorted(THEMES)}")
    return THEMES[name]


def _stair(theme: ThemePalette, facing: str, half: str = "bottom") -> str:
    return format_block_state(theme.roof_stair, {"facing": facing, "half": half})


def _slab(theme: ThemePalette, slab_type: str = "bottom") -> str:
    return format_block_state(theme.roof_slab, {"type": slab_type})


def _door(theme: ThemePalette, facing: str, half: str) -> str:
    return format_block_state(theme.door, {"facing": facing, "half": half, "open": "false"})


def _build_house(spec: BuildSpec, theme: ThemePalette) -> CanonicalStructure:
    rng = random.Random(spec.seed)
    w, h, d = max(7, spec.width), max(6, spec.height), max(7, spec.depth)
    vb = _VoxelBuilder(w, h, d)

    # Leave 1-block eave/step margin when dimensions allow
    inset = 1 if (w >= 9 and d >= 9) else 0
    x0, x1 = inset, w - 1 - inset
    z0, z1 = inset, d - 1 - inset

    # Reserve roof height
    span_half = max(2, min(x1 - x0, z1 - z0) // 2 + 1)
    roof_h = min(max(2, h // 3), span_half)
    wall_top = max(4, h - roof_h)

    # 1. Foundation & floor at y=0
    vb.fill(x0, 0, z0, x1, 0, z1, theme.floor)
    for x in range(x0, x1 + 1):
        vb.set(x, 0, z0, theme.foundation)
        vb.set(x, 0, z1, theme.foundation)
    for z in range(z0, z1 + 1):
        vb.set(x0, 0, z, theme.foundation)
        vb.set(x1, 0, z, theme.foundation)

    # 2. Walls & corner pillars up to wall_top
    for y in range(1, wall_top + 1):
        is_plinth = y == 1 and wall_top >= 5
        wall_mat = theme.foundation if is_plinth else theme.wall
        for x in range(x0, x1 + 1):
            vb.set(x, y, z0, wall_mat)
            vb.set(x, y, z1, wall_mat)
        for z in range(z0, z1 + 1):
            vb.set(x0, y, z, wall_mat)
            vb.set(x1, y, z, wall_mat)
        for cx in (x0, x1):
            for cz in (z0, z1):
                vb.set(cx, y, cz, theme.pillar_y)

    # Optional multi-story interior floor & vertical ladder/stair access
    num_floors = max(1, min(spec.floors, (wall_top - 1) // 4))
    if num_floors >= 2:
        mid_y = wall_top // 2 + 1
        vb.fill(x0 + 1, mid_y, z0 + 1, x1 - 1, mid_y, z1 - 1, theme.floor)
        # Leave ladder stairwell near rear-right corner
        lx, lz = x1 - 1, z1 - 1
        vb.set(lx, mid_y, lz, "minecraft:air")
        for ly in range(1, mid_y + 1):
            vb.set(lx, ly, lz, format_block_state("minecraft:ladder", {"facing": "west"}))

    # 3. Ground entrance door on South wall (z1) with deterministic offset choice
    door_x = (x0 + x1) // 2 + (rng.choice([-1, 0, 1]) if (x1 - x0) >= 8 else 0)
    door_x = max(x0 + 2, min(x1 - 2, door_x))
    vb.set(door_x, 1, z1, _door(theme, facing="north", half="lower"))
    vb.set(door_x, 2, z1, _door(theme, facing="north", half="upper"))
    if z1 + 1 < d:
        vb.set(door_x, 0, z1 + 1, _stair(theme, facing="north", half="bottom"))
        if w >= 9 and x0 + 2 < door_x:
            vb.set(door_x - 1, 0, z1 + 1, theme.foundation)
            if "lantern" in theme.light_floor:
                vb.set(door_x - 1, 1, z1 + 1, theme.light_floor)

    # 4. Windows along walls (ground + optional second floor)
    win_ys = [2]
    if wall_top >= 8 and num_floors >= 2:
        win_ys.append(wall_top // 2 + 3)
    for wy in win_ys:
        if wy >= wall_top:
            continue
        for x in range(x0 + 2, x1 - 1, 2):
            if wy <= 2 and abs(x - door_x) <= 1:
                pass
            else:
                vb.set(x, wy, z1, theme.window)
            vb.set(x, wy, z0, theme.window)
        for z in range(z0 + 2, z1 - 1, 2):
            vb.set(x0, wy, z, theme.window)
            vb.set(x1, wy, z, theme.window)

    # 5. Roof (gable | pyramid | flat) with optional overhang
    over = 1 if inset >= 1 else 0
    rx0, rx1 = x0 - over, x1 + over
    rz0, rz1 = z0 - over, z1 + over
    if spec.roof_style == "flat":
        vb.fill(x0, wall_top + 1, z0, x1, wall_top + 1, z1, theme.roof_solid)
        for x in range(x0, x1 + 1):
            vb.set(x, min(h - 1, wall_top + 2), z0, _slab(theme, "bottom"))
            vb.set(x, min(h - 1, wall_top + 2), z1, _slab(theme, "bottom"))
        for z in range(z0, z1 + 1):
            vb.set(x0, min(h - 1, wall_top + 2), z, _slab(theme, "bottom"))
            vb.set(x1, min(h - 1, wall_top + 2), z, _slab(theme, "bottom"))
    elif spec.roof_style == "pyramid":
        # Stepped pyramid roof
        step = 0
        while wall_top + 1 + step < h and (rx0 + step) <= (rx1 - step) and (rz0 + step) <= (rz1 - step):
            ry = wall_top + 1 + step
            ax0, ax1 = rx0 + step, rx1 - step
            az0, az1 = rz0 + step, rz1 - step
            vb.fill(ax0, ry, az0, ax1, ry, az1, theme.roof_solid)
            if ax1 - ax0 >= 2 and az1 - az0 >= 2:
                for x in range(ax0, ax1 + 1):
                    vb.set(x, ry, az0, _stair(theme, facing="south"))
                    vb.set(x, ry, az1, _stair(theme, facing="north"))
                for z in range(az0 + 1, az1):
                    vb.set(ax0, ry, z, _stair(theme, facing="east"))
                    vb.set(ax1, ry, z, _stair(theme, facing="west"))
            step += 1
    else:
        # Classic pitched gable roof along Z or X (ridge along longer axis)
        ridge_z = (z1 - z0) >= (x1 - x0)
        layers = max(2, h - 1 - wall_top)
        for step in range(layers):
            ry = wall_top + 1 + step
            if ry >= h:
                break
            if ridge_z:
                ax0, ax1 = rx0 + step, rx1 - step
                if ax0 > ax1:
                    break
                # Fill ceiling under gable & gable end wall
                if ax0 <= x0 and ax1 >= x1:
                    pass
                for z in range(z0, z1 + 1):
                    for x in range(max(x0, ax0), min(x1, ax1) + 1):
                        vb.set(x, ry, z, theme.wall if z in (z0, z1) else "minecraft:air")
                if ax0 == ax1:
                    vb.fill(ax0, ry, rz0, ax1, ry, rz1, _slab(theme, "bottom"))
                    break
                elif ax1 - ax0 == 1:
                    vb.fill(ax0, ry, rz0, ax1, ry, rz1, theme.roof_solid)
                    break
                else:
                    for z in range(rz0, rz1 + 1):
                        vb.set(ax0, ry, z, _stair(theme, facing="east"))
                        vb.set(ax1, ry, z, _stair(theme, facing="west"))
                        vb.set(ax0 + 1, ry, z, theme.roof_solid)
                        vb.set(ax1 - 1, ry, z, theme.roof_solid)
            else:
                az0, az1 = rz0 + step, rz1 - step
                if az0 > az1:
                    break
                for x in range(x0, x1 + 1):
                    for z in range(max(z0, az0), min(z1, az1) + 1):
                        vb.set(x, ry, z, theme.wall if x in (x0, x1) else "minecraft:air")
                if az0 == az1:
                    vb.fill(rx0, ry, az0, rx1, ry, az1, _slab(theme, "bottom"))
                    break
                elif az1 - az0 == 1:
                    vb.fill(rx0, ry, az0, rx1, ry, az1, theme.roof_solid)
                    break
                else:
                    for x in range(rx0, rx1 + 1):
                        vb.set(x, ry, az0, _stair(theme, facing="south"))
                        vb.set(x, ry, az1, _stair(theme, facing="north"))
                        vb.set(x, ry, az0 + 1, theme.roof_solid)
                        vb.set(x, ry, az1 - 1, theme.roof_solid)

    # Ensure ceiling enclosure right at wall_top+1 above interior so roof covers cleanly
    vb.fill(x0 + 1, wall_top, z0 + 1, x1 - 1, wall_top, z1 - 1, theme.floor)
    # Re-open stairwell hole if multi-floor
    if num_floors >= 2:
        vb.set(x1 - 1, wall_top, z1 - 1, "minecraft:air")

    # 6. Interior lighting (grounded torch/lantern inside floor or corners)
    ix, iz = (x0 + x1) // 2, (z0 + z1) // 2
    if num_floors < 2:
        vb.set(x0 + 1, 1, z0 + 1, theme.light_floor)
        if x1 - x0 >= 6:
            vb.set(x1 - 1, 1, z0 + 1, theme.light_floor)
    else:
        vb.set(x0 + 1, 1, z0 + 1, theme.light_floor)
        vb.set(x0 + 1, (wall_top // 2 + 1) + 1, z0 + 1, theme.light_floor)

    return vb.build("procedural", f"procedural:house_{spec.roof_style}", "house", spec.profile, theme.name)


def _build_tower(spec: BuildSpec, theme: ThemePalette) -> CanonicalStructure:
    w, h, d = max(7, spec.width), max(11, spec.height), max(7, spec.depth)
    vb = _VoxelBuilder(w, h, d)

    inset = 1 if (w >= 9 and d >= 9) else 0
    x0, x1 = inset, w - 1 - inset
    z0, z1 = inset, d - 1 - inset
    deck_y = h - 3  # room for parapet/roof

    # Foundation + ground floor
    vb.fill(x0, 0, z0, x1, 0, z1, theme.foundation)
    vb.fill(x0 + 1, 0, z0 + 1, x1 - 1, 0, z1 - 1, theme.floor)

    # Shaft walls + corner buttresses
    for y in range(1, deck_y + 1):
        mat = theme.foundation if y <= 2 else theme.wall
        for x in range(x0, x1 + 1):
            vb.set(x, y, z0, mat)
            vb.set(x, y, z1, mat)
        for z in range(z0, z1 + 1):
            vb.set(x0, y, z, mat)
            vb.set(x1, y, z, mat)
        for cx in (x0, x1):
            for cz in (z0, z1):
                vb.set(cx, y, cz, theme.pillar_y)

    # Intermediate floors every 4 blocks + continuous interior ladder up shaft
    lx, lz = x1 - 1, z1 - 1
    floor_ys = [y for y in range(4, deck_y, 4)]
    floor_ys.append(deck_y)
    for fy in floor_ys:
        vb.fill(x0 + 1, fy, z0 + 1, x1 - 1, fy, z1 - 1, theme.floor)
        vb.set(x0 + 1, fy + 1, z0 + 1, theme.light_floor)
    for y in range(1, deck_y + 1):
        vb.set(lx, y, lz, format_block_state("minecraft:ladder", {"facing": "west"}))

    # Entrance door at y=1..2 on South face + arrow-slit windows every 4 vertical blocks
    door_x = (x0 + x1) // 2
    vb.set(door_x, 1, z1, _door(theme, facing="north", half="lower"))
    vb.set(door_x, 2, z1, _door(theme, facing="north", half="upper"))
    if z1 + 1 < d:
        vb.set(door_x, 0, z1 + 1, _stair(theme, facing="north", half="bottom"))

    mid_z = (z0 + z1) // 2
    for wy in range(2, deck_y - 1, 4):
        vb.set(door_x, wy, z0, theme.window)
        if wy > 2:
            vb.set(door_x, wy, z1, theme.window)
        vb.set(x0, wy, mid_z, theme.window)
        vb.set(x1, wy, mid_z, theme.window)

    # Battlement crenellations or pyramid spire on top
    px0, px1 = max(0, x0 - inset), min(w - 1, x1 + inset)
    pz0, pz1 = max(0, z0 - inset), min(d - 1, z1 + inset)
    if spec.roof_style == "pyramid" and h >= 13:
        for step in range(3):
            ry = deck_y + 1 + step
            ax0, ax1 = px0 + step, px1 - step
            az0, az1 = pz0 + step, pz1 - step
            if ry >= h or ax0 > ax1 or az0 > az1:
                break
            vb.fill(ax0, ry, az0, ax1, ry, az1, theme.roof_solid)
    else:
        vb.fill(px0, deck_y, pz0, px1, deck_y, pz1, theme.foundation)
        for x in range(px0, px1 + 1):
            for z in (pz0, pz1):
                vb.set(x, deck_y + 1, z, theme.wall)
                if (x + z) % 2 == 0 and deck_y + 2 < h:
                    vb.set(x, deck_y + 2, z, theme.foundation)
        for z in range(pz0, pz1 + 1):
            for x in (px0, px1):
                vb.set(x, deck_y + 1, z, theme.wall)
                if (x + z) % 2 == 0 and deck_y + 2 < h:
                    vb.set(x, deck_y + 2, z, theme.foundation)
        # Keep tower deck enclosed cleanly underneath parapet
        vb.fill(x0 + 1, deck_y, z0 + 1, x1 - 1, deck_y, z1 - 1, theme.floor)

    return vb.build("procedural", f"procedural:tower_{spec.roof_style}", "tower", spec.profile, theme.name)


def _build_pavilion(spec: BuildSpec, theme: ThemePalette) -> CanonicalStructure:
    w, h, d = max(7, spec.width), max(6, spec.height), max(7, spec.depth)
    vb = _VoxelBuilder(w, h, d)

    # Raised floor platform + perimeter steps
    vb.fill(1, 0, 1, w - 2, 0, d - 2, theme.foundation)
    vb.fill(2, 0, 2, w - 3, 0, d - 3, theme.floor)
    for x in range(2, w - 2):
        vb.set(x, 0, 0, _stair(theme, facing="south"))
        vb.set(x, 0, d - 1, _stair(theme, facing="north"))
    for z in range(2, d - 2):
        vb.set(0, 0, z, _stair(theme, facing="east"))
        vb.set(w - 1, 0, z, _stair(theme, facing="west"))

    # Open colonnade pillars + decorative corner fence railings (wide open center sides)
    eave_y = max(4, h - 3)
    pxs = sorted({1, w - 2, *((w // 2,) if w >= 13 else ())})
    pzs = sorted({1, d - 2, *((d // 2,) if d >= 13 else ())})
    for px in pxs:
        for pz in pzs:
            if px in (1, w - 2) or pz in (1, d - 2):
                for y in range(1, eave_y + 1):
                    vb.set(px, y, pz, theme.pillar_y)

    # Corner railing fences leaving wide open walkthroughs in the center
    for x in (2, w - 3):
        if x != w // 2:
            vb.set(x, 1, 1, theme.fence)
            vb.set(x, 1, d - 2, theme.fence)
    for z in (2, d - 3):
        if z != d // 2:
            vb.set(1, 1, z, theme.fence)
            vb.set(w - 2, 1, z, theme.fence)

    # Tiered pyramid canopy roof + hanging center lantern
    for step in range(max(2, h - eave_y)):
        ry = eave_y + step
        if ry >= h:
            break
        ax0, ax1 = min(w // 2 - 1, step), max(w // 2 + 1, w - 1 - step)
        az0, az1 = min(d // 2 - 1, step), max(d // 2 + 1, d - 1 - step)
        if ax0 > ax1 or az0 > az1:
            break
        if step == 0 or (ax1 - ax0 <= 2 and az1 - az0 <= 2):
            for x in range(ax0, ax1 + 1):
                for z in range(az0, az1 + 1):
                    if step == 0 and (x in (ax0, ax1) or z in (az0, az1)):
                        vb.set(x, ry, z, _slab(theme, "bottom"))
                    else:
                        vb.set(x, ry, z, theme.roof_solid)
        else:
            vb.fill(ax0, ry, az0, ax1, ry, az1, theme.roof_solid)
            for x in range(ax0, ax1 + 1):
                vb.set(x, ry, az0, _stair(theme, facing="south"))
                vb.set(x, ry, az1, _stair(theme, facing="north"))
            for z in range(az0 + 1, az1):
                vb.set(ax0, ry, z, _stair(theme, facing="east"))
                vb.set(ax1, ry, z, _stair(theme, facing="west"))

    # Fill canopy underside cleanly at eave_y+1 and hang lantern below ceiling
    vb.fill(1, eave_y, 1, w - 2, eave_y, d - 2, theme.roof_solid)
    vb.set(w // 2, eave_y - 1, d // 2, theme.light_hang)

    return vb.build("procedural", f"procedural:pavilion_{spec.roof_style}", "pavilion", spec.profile, theme.name)


def _build_bridge(spec: BuildSpec, theme: ThemePalette) -> CanonicalStructure:
    # Build canonical span along X, then rotate 90 deg if depth > width
    span_along_z = spec.depth > spec.width
    span_len = max(9, spec.depth if span_along_z else spec.width)
    road_w = max(5, spec.width if span_along_z else spec.depth)
    h = max(6, spec.height)

    vb = _VoxelBuilder(span_len, h, road_w)
    arch_rise = min(2, max(1, h - 5))
    mid = (span_len - 1) / 2.0

    # Compute arch profile first so deck transitions stay 6-connected via stone arch ribs
    deck_ys = []
    for x in range(span_len):
        norm = 1.0 - (abs(x - mid) / max(1.0, mid))
        dy = min(h - 3, 1 + int(round(arch_rise * norm)))
        deck_ys.append(dy)

    # 1. Grounded stone piers on both ends (and midspan pier for long bridges)
    pier_xs = {0, 1, span_len - 2, span_len - 1}
    if span_len >= 17:
        pier_xs.add(span_len // 2)

    for x, deck_y in enumerate(deck_ys):
        if x in pier_xs:
            for py in range(0, deck_y):
                vb.fill(x, py, 0, x, py, road_w - 1, theme.foundation)
        elif deck_y > 1:
            left_dy = deck_ys[x - 1]
            right_dy = deck_ys[x + 1]
            min_nb = min(left_dy, right_dy)
            # Fill spandrel haunch blocks so ascending arch steps remain 6-connected to neighbors
            for sy in range(min_nb, deck_y):
                vb.fill(x, sy, 0, x, sy, road_w - 1, theme.foundation)

        # Arch support underside & walkable road surface
        vb.fill(x, deck_y, 0, x, deck_y, road_w - 1, theme.foundation)
        vb.fill(x, deck_y, 1, x, deck_y, road_w - 2, theme.floor)

        # Side parapets + periodic illuminated posts
        is_post = x in (0, span_len - 1, span_len // 2)
        for pz in (0, road_w - 1):
            vb.set(x, deck_y + 1, pz, theme.pillar_y if is_post else theme.fence)
            if is_post and deck_y + 2 < h:
                vb.set(x, deck_y + 2, pz, theme.light_floor)

    # Add grounded access ramps at x=0 and x=span_len-1 at y=0
    vb.fill(0, 0, 0, 1, 0, road_w - 1, theme.foundation)
    vb.fill(span_len - 2, 0, 0, span_len - 1, 0, road_w - 1, theme.foundation)

    struct = vb.build("procedural", "procedural:bridge_arch", "bridge", spec.profile, theme.name)
    if not span_along_z:
        return struct

    # Rotate 90 degrees around Y so span runs along Z cleanly
    return rotate_structure_d4(struct, flip_x=False, rot_k=1)


def rotate_structure_d4(
    struct: CanonicalStructure, flip_x: bool = False, rot_k: int = 0
) -> CanonicalStructure:
    """Rotate/mirror a CanonicalStructure around Y and transform block facing/axis properties."""
    k_mod = rot_k % 4
    if not flip_x and k_mod == 0:
        return struct
    blocks = struct.blocks.copy()
    if flip_x:
        blocks = np.flip(blocks, axis=0)
    if k_mod:
        blocks = np.rot90(blocks, k=k_mod, axes=(0, 2))
    blocks = np.ascontiguousarray(blocks)

    new_pal = tuple(rotate_block_state_d4(st, flip_x=flip_x, rot_k=k_mod) for st in struct.palette)
    from .ingest import _detect_multi_blocks

    return CanonicalStructure(
        palette=new_pal,
        blocks=blocks,
        source_format=struct.source_format,
        data_version=struct.data_version,
        multi_block_groups=_detect_multi_blocks(blocks, new_pal),
        conversion_warnings=dict(struct.conversion_warnings),
        provenance=dict(struct.provenance),
    )


def generate_procedural(spec: BuildSpec) -> CanonicalStructure:
    """Independently generate a coherent architectural structure from BuildSpec."""
    theme = _get_theme(spec.theme)
    arch = spec.archetype.lower()
    if arch == "any":
        arch = {
            "open_pavilion": "pavilion",
            "span_structure": "bridge",
        }.get(spec.profile, "house")

    if arch == "house":
        return _build_house(spec, theme)
    if arch == "tower":
        return _build_tower(spec, theme)
    if arch == "pavilion":
        return _build_pavilion(spec, theme)
    if arch == "bridge":
        return _build_bridge(spec, theme)
    raise GenerationError(
        f"unsupported procedural archetype {spec.archetype!r}; choose house, tower, pavilion, or bridge"
    )


@dataclass
class AuthorizedFixtureItem:
    fixture_id: str
    archetype: str
    profile: str
    structure: CanonicalStructure


class AuthorizedFixtureBank:
    """Explicitly authorized synthetic reference library for retrieval adaptation.

    Refuses to load entries marked ``UNVERIFIED_SCRAPE``.
    """

    def __init__(self, items: List[AuthorizedFixtureItem]) -> None:
        self.items = list(items)

    @classmethod
    def from_directory(cls, directory: str | Path) -> "AuthorizedFixtureBank":
        root = Path(directory)
        manifest = root / "manifest.jsonl"
        if not manifest.exists():
            raise RetrievalError(f"missing authorized manifest at {manifest}")
        items: List[AuthorizedFixtureItem] = []
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("license_status") == "UNVERIFIED_SCRAPE":
                raise RetrievalError(
                    f"refusing unverified-license item {row.get('fixture_id')} for retrieval benchmark"
                )
            st = CanonicalStructure.load_npz(root / row["npz_path"])
            items.append(
                AuthorizedFixtureItem(
                    fixture_id=row["fixture_id"],
                    archetype=row["archetype"],
                    profile=row["profile"],
                    structure=st,
                )
            )
        return cls(items)

    def save_to_directory(self, directory: str | Path) -> Path:
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        lines: List[str] = []
        for item in self.items:
            rel = f"{item.fixture_id}.npz"
            item.structure.save_npz(root / rel)
            lines.append(
                json.dumps(
                    {
                        "fixture_id": item.fixture_id,
                        "archetype": item.archetype,
                        "profile": item.profile,
                        "shape": list(item.structure.shape),
                        "license_status": "AUTHORIZED_SYNTHETIC_FIXTURE",
                        "npz_path": rel,
                    }
                )
            )
        (root / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return root


def build_authorized_fixture_bank() -> AuthorizedFixtureBank:
    """Construct diverse authorized canonical reference fixtures across profiles & scales."""
    specs = [
        ("fx_cottage_sm", "house", "enclosed_building", BuildSpec("house", 9, 8, 9, "enclosed_building", "oak_cobble", 1, "gable", 101)),
        ("fx_cottage_rect", "house", "enclosed_building", BuildSpec("house", 13, 9, 9, "enclosed_building", "birch_brick", 1, "gable", 102)),
        ("fx_manor_2fl", "house", "enclosed_building", BuildSpec("house", 13, 12, 11, "enclosed_building", "spruce_stonebrick", 2, "pyramid", 103)),
        ("fx_villa_flat", "house", "enclosed_building", BuildSpec("house", 11, 8, 11, "enclosed_building", "sandstone_terracotta", 1, "flat", 104)),
        ("fx_townhouse", "house", "enclosed_building", BuildSpec("house", 9, 12, 11, "enclosed_building", "quartz_prismarine", 2, "gable", 105)),
        ("fx_watchtower_sm", "tower", "enclosed_building", BuildSpec("tower", 7, 11, 7, "enclosed_building", "dark_oak_stone", 2, "crenellated", 201)),
        ("fx_keep_tall", "tower", "enclosed_building", BuildSpec("tower", 9, 15, 9, "enclosed_building", "spruce_stonebrick", 3, "crenellated", 202)),
        ("fx_spire_tower", "tower", "enclosed_building", BuildSpec("tower", 9, 16, 9, "enclosed_building", "quartz_prismarine", 3, "pyramid", 203)),
        ("fx_gazebo_sm", "pavilion", "open_pavilion", BuildSpec("pavilion", 7, 7, 7, "open_pavilion", "oak_cobble", 1, "pyramid", 301)),
        ("fx_pavilion_md", "pavilion", "open_pavilion", BuildSpec("pavilion", 11, 8, 9, "open_pavilion", "birch_brick", 1, "gable", 302)),
        ("fx_pavilion_lg", "pavilion", "open_pavilion", BuildSpec("pavilion", 13, 9, 13, "open_pavilion", "sandstone_terracotta", 1, "pyramid", 303)),
        ("fx_bridge_short", "bridge", "span_structure", BuildSpec("bridge", 11, 6, 5, "span_structure", "oak_cobble", 1, "flat", 401)),
        ("fx_bridge_med", "bridge", "span_structure", BuildSpec("bridge", 15, 7, 5, "span_structure", "spruce_stonebrick", 1, "flat", 402)),
        ("fx_bridge_wide", "bridge", "span_structure", BuildSpec("bridge", 17, 7, 7, "span_structure", "quartz_prismarine", 1, "flat", 403)),
    ]
    items: List[AuthorizedFixtureItem] = []
    for fid, arch, prof, sp in specs:
        st = generate_procedural(sp)
        st.provenance["license_status"] = "AUTHORIZED_SYNTHETIC_FIXTURE"
        st.provenance["fixture_id"] = fid
        items.append(AuthorizedFixtureItem(fid, arch, prof, st))
    return AuthorizedFixtureBank(items)


def _reskin_state(state: str, role: SemanticRole, theme: ThemePalette) -> str:
    """Reskin block material to target ThemePalette while preserving orientation/open/half syntax."""
    if state == "minecraft:air":
        return state
    base, props = parse_block_state(state)
    short = base.split(":", 1)[-1]

    if role == SemanticRole.DOOR or short.endswith("_door"):
        return format_block_state(theme.door, props)
    if short.endswith("_stairs"):
        return format_block_state(theme.roof_stair, props)
    if short.endswith("_slab"):
        return format_block_state(theme.roof_slab, props)
    if short.endswith("_fence"):
        return theme.fence
    if role == SemanticRole.WINDOW:
        return theme.window
    if role == SemanticRole.FOUNDATION:
        return theme.foundation
    if role == SemanticRole.PILLAR:
        ax = props.get("axis", "y")
        return {"x": theme.pillar_x, "z": theme.pillar_z}.get(ax, theme.pillar_y)
    if role == SemanticRole.ROOF:
        return theme.roof_solid
    if role == SemanticRole.FLOOR:
        return theme.floor
    if role == SemanticRole.WALL:
        return theme.wall
    if short in ("torch", "wall_torch", "lantern", "soul_lantern", "sea_lantern", "end_rod"):
        if props.get("hanging") == "true":
            return theme.light_hang
        if short == "wall_torch":
            return state
        return theme.light_floor
    return state


def adapt_retrieved_structure(
    item: AuthorizedFixtureItem, rot_k: int, target_theme: str
) -> CanonicalStructure:
    """Non-destructively rotate (with valid facing/axis transform) and theme-adapt a fixture."""
    theme = _get_theme(target_theme)
    rotated = rotate_structure_d4(item.structure, flip_x=False, rot_k=rot_k)
    sv = project_semantic_view(rotated)

    # Reskin per (palette_idx, most common role) so distinct semantic roles map cleanly
    new_pal = ["minecraft:air"]
    st_to_idx: Dict[str, int] = {"minecraft:air": 0}
    new_blocks = np.zeros_like(rotated.blocks)

    for old_idx in range(1, len(rotated.palette)):
        old_st = rotated.palette[old_idx]
        mask = rotated.blocks == old_idx
        if not np.any(mask):
            continue
        # Handle ground-level foundation vs upper wall separately
        roles_here = np.unique(sv.role[mask])
        for r_val in roles_here.tolist():
            sub_mask = mask & (sv.role == r_val)
            mapped_st = _reskin_state(old_st, SemanticRole(r_val), theme)
            if mapped_st not in st_to_idx:
                st_to_idx[mapped_st] = len(new_pal)
                new_pal.append(mapped_st)
            new_blocks[sub_mask] = st_to_idx[mapped_st]

    from .ingest import _detect_multi_blocks

    pal_tup = tuple(new_pal)
    return CanonicalStructure(
        palette=pal_tup,
        blocks=new_blocks,
        source_format="amb_retrieved",
        multi_block_groups=_detect_multi_blocks(new_blocks, pal_tup),
        provenance={
            "generator_mode": "retrieval",
            "generator_id": f"retrieval:{item.fixture_id}",
            "source_fixture_id": item.fixture_id,
            "rotation_k": rot_k,
            "theme": theme.name,
            "license_status": "AUTHORIZED_SYNTHETIC_FIXTURE",
        },
    )


def generate_retrieval(
    spec: BuildSpec,
    bank: Optional[AuthorizedFixtureBank] = None,
) -> CanonicalStructure:
    """Retrieve a non-destructively fitting authorized structure and adapt orientation/theme."""
    lib = bank if bank is not None else build_authorized_fixture_bank()
    candidates: List[Tuple[float, AuthorizedFixtureItem, int]] = []

    target_vol = max(1, spec.width * spec.height * spec.depth)
    target_ratio = spec.width / max(1, spec.depth)

    for item in lib.items:
        if spec.profile != "unspecified" and item.profile != spec.profile:
            continue
        sw, sh, sd = item.structure.shape
        if sh > spec.height:
            continue
        for rot_k in range(4):
            rw, rd = (sw, sd) if (rot_k % 2 == 0) else (sd, sw)
            if rw > spec.width or rd > spec.depth:
                continue
            arch_bonus = 1.0 if (spec.archetype in ("any", item.archetype)) else 0.35
            fill_score = (rw * sh * rd) / target_vol
            cand_ratio = rw / max(1, rd)
            aspect_penalty = abs(cand_ratio - target_ratio) / max(cand_ratio, target_ratio)
            score = arch_bonus + 0.6 * fill_score - 0.25 * aspect_penalty
            candidates.append((score, item, rot_k))

    if not candidates:
        raise RetrievalError(
            f"no authorized fixture fits bounds {(spec.width, spec.height, spec.depth)} "
            f"for profile={spec.profile!r} without cropping"
        )

    candidates.sort(key=lambda t: (-t[0], t[1].fixture_id, t[2]))
    # Pick deterministically from top compatible rotations/candidates via seed
    # Deduplicate same fixture_id keeping its highest-scoring rotation first
    top_unique: List[Tuple[float, AuthorizedFixtureItem, int]] = []
    seen_ids = set()
    for sc, it, rk in candidates:
        if it.fixture_id not in seen_ids:
            seen_ids.add(it.fixture_id)
            top_unique.append((sc, it, rk))
        if len(top_unique) >= 3:
            break

    # Deterministic selection among top matches whose scores are within 0.25 of best
    best_sc = top_unique[0][0]
    pool = [c for c in top_unique if (best_sc - c[0]) <= 0.25]
    rng = random.Random(spec.seed)
    _, chosen_item, chosen_rot = rng.choice(pool)
    return adapt_retrieved_structure(chosen_item, rot_k=chosen_rot, target_theme=spec.theme)

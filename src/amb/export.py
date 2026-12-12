"""Minecraft-compatible exporters (.schem, .mcfunction, JSON) and visual renderers."""

from __future__ import annotations

import gzip
import io
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import nbtlib
import numpy as np
from nbtlib.tag import ByteArray, Compound, Int, IntArray, List as NbtList, Short

from .curate import ROLE_RGB, _orthographic_projection_rgb
from .palette import normalize_modern_block_state, parse_block_state, project_semantic_view
from .schema import BuildPlan, CanonicalStructure, SemanticRole, ValidationReport


def _encode_varints(values: np.ndarray) -> bytes:
    """Encode 1D int32 palette indices into LEB128 varint byte stream."""
    if values.size == 0:
        return b""
    if int(values.max()) < 0x80 and int(values.min()) >= 0:
        return values.astype(np.uint8).tobytes()
    buf = bytearray()
    for val in values.tolist():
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


def export_sponge_schem(struct: CanonicalStructure, out_path: str | Path) -> Path:
    """Export CanonicalStructure as valid gzipped Sponge Schematic v2 (.schem)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    w, h, d = struct.shape

    pal_comp = Compound({st: Int(i) for i, st in enumerate(struct.palette)})
    # Convert (X, Y, Z) -> YZX flat order expected by Sponge v2
    yzx = np.transpose(struct.blocks, (1, 2, 0)).reshape(-1)
    bdata = np.frombuffer(_encode_varints(yzx), dtype=np.int8)

    be_list = NbtList[Compound](
        [
            Compound(
                {
                    "Id": nbtlib.tag.String(str(be.get("id", "minecraft:chest"))),
                    "Pos": IntArray([int(be["x"]), int(be["y"]), int(be["z"])]),
                }
            )
            for be in struct.block_entities
        ]
    )

    comp = Compound(
        {
            "Version": Int(2),
            "DataVersion": Int(struct.data_version or 3465),
            "Width": Short(w),
            "Height": Short(h),
            "Length": Short(d),
            "Offset": IntArray([0, 0, 0]),
            "PaletteMax": Int(len(struct.palette)),
            "Palette": pal_comp,
            "BlockData": ByteArray(bdata),
            "Entities": NbtList[Compound]([]),
            "BlockEntities": be_list,
        }
    )
    buf = io.BytesIO()
    nbtlib.File(comp, root_name="Schematic").write(buf)
    out.write_bytes(gzip.compress(buf.getvalue()))
    return out


def export_mcfunction(
    plan: BuildPlan,
    out_path: str | Path,
    origin: Tuple[int, int, int] = (0, 0, 0),
) -> Path:
    """Export deterministic BuildPlan actions as Minecraft setblock commands (.mcfunction)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ox, oy, oz = origin

    lines = [
        f"# AMB V2 BuildPlan | mode={plan.generator_mode} | id={plan.generator_id} "
        f"| repair_applied={plan.repair_applied} | feasibility={plan.feasibility_mode}",
        f"# target_shape={list(plan.target_shape)} | actions={len(plan.actions)}",
    ]
    for act in plan.actions:
        if act.op == "STOP":
            lines.append(f"# STOP after {act.step} operations")
            continue
        state = act.block_state if act.op == "PLACE" else "minecraft:air"
        lines.append(f"setblock ~{ox + act.x} ~{oy + act.y} ~{oz + act.z} {state} replace")

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


_SETBLOCK_RE = re.compile(
    r"^setblock\s+~(-?\d+)\s+~(-?\d+)\s+~(-?\d+)\s+(\S+)(?:\s+replace)?$"
)


def parse_mcfunction_to_structure(
    path: str | Path,
    shape: Tuple[int, int, int],
    origin: Tuple[int, int, int] = (0, 0, 0),
) -> CanonicalStructure:
    """Reconstruct a CanonicalStructure by replaying relative setblock lines from .mcfunction."""
    ox, oy, oz = origin
    w, h, d = shape
    grid = np.zeros((w, h, d), dtype=np.int32)
    pal = ["minecraft:air"]
    st_map: Dict[str, int] = {"minecraft:air": 0}

    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _SETBLOCK_RE.match(line)
        if not m:
            raise ValueError(f"unsupported mcfunction line: {line!r}")
        x, y, z = int(m.group(1)) - ox, int(m.group(2)) - oy, int(m.group(3)) - oz
        if not (0 <= x < w and 0 <= y < h and 0 <= z < d):
            raise ValueError(f"mcfunction coord out of bounds: {(x, y, z)}")
        canon = normalize_modern_block_state(m.group(4))
        if canon not in st_map:
            st_map[canon] = len(pal)
            pal.append(canon)
        grid[x, y, z] = st_map[canon]

    from .ingest import _detect_multi_blocks

    pal_tup = tuple(pal)
    return CanonicalStructure(
        palette=pal_tup,
        blocks=grid,
        source_format="mcfunction_replay",
        multi_block_groups=_detect_multi_blocks(grid, pal_tup),
    )


def export_build_json(
    struct: CanonicalStructure,
    plan: BuildPlan,
    report: ValidationReport,
    out_path: str | Path,
) -> Path:
    """Export unified JSON bundle containing structure metadata, validation, and BuildPlan."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "generator_mode": plan.generator_mode,
        "generator_id": plan.generator_id,
        "repair_applied": plan.repair_applied,
        "feasibility_mode": plan.feasibility_mode,
        "shape": list(struct.shape),
        "non_air_count": struct.non_air_count,
        "palette": list(struct.palette),
        "provenance": struct.provenance,
        "validation": report.to_dict(),
        "build_plan": plan.to_dict(),
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def render_structure_views(
    struct: CanonicalStructure,
    out_path: str | Path,
    title: str = "AMB V2 Structure Views",
) -> Path:
    """Render Front (X-Y), Side (Z-Y), and Top (X-Z) orthographic views with role legend."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    sv = project_semantic_view(struct)
    roles = sv.role
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), dpi=140)
    fig.suptitle(title, fontsize=11.5, fontweight="bold")

    for ax, view, vtitle in zip(
        axes, ("front", "side", "top"), ("Front (X-Y)", "Side (Z-Y)", "Top Plan (X-Z)")
    ):
        ax.imshow(_orthographic_projection_rgb(roles, view), interpolation="nearest")
        ax.set_title(vtitle, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

    legend_roles = [
        ("Foundation", SemanticRole.FOUNDATION),
        ("Floor", SemanticRole.FLOOR),
        ("Wall", SemanticRole.WALL),
        ("Pillar", SemanticRole.PILLAR),
        ("Roof", SemanticRole.ROOF),
        ("Window", SemanticRole.WINDOW),
        ("Door", SemanticRole.DOOR),
        ("Stair", SemanticRole.STAIR),
        ("Decor", SemanticRole.DECOR),
    ]
    patches = [
        mpatches.Patch(color=ROLE_RGB[int(r)], label=lbl) for lbl, r in legend_roles
    ]
    fig.legend(
        handles=patches,
        loc="lower center",
        ncol=5,
        fontsize=8,
        frameon=False,
        bbox_to_anchor=(0.5, 0.01),
    )
    plt.tight_layout(rect=(0.0, 0.10, 1.0, 0.93))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def render_construction_sequence(
    struct: CanonicalStructure,
    plan: BuildPlan,
    out_path: str | Path,
    title: str = "AMB V2 Construction Sequence",
) -> Path:
    """Visualize progressive empty-world BuildPlan replay snapshots (20%..100%)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    place_actions = [a for a in plan.actions if a.op in ("PLACE", "REMOVE")]
    total = max(1, len(place_actions))
    fractions = (0.2, 0.4, 0.6, 0.8, 1.0)
    checkpoints = [max(1, min(total, int(round(f * total)))) for f in fractions]

    w, h, d = struct.shape
    pal_list = list(struct.palette)
    st_to_idx = {st: i for i, st in enumerate(pal_list)}
    grid = np.zeros((w, h, d), dtype=np.int32)

    snapshots: List[Tuple[str, np.ndarray]] = []
    next_cp = 0
    for step_idx, act in enumerate(place_actions, start=1):
        if act.op == "REMOVE":
            grid[act.x, act.y, act.z] = 0
        else:
            if act.block_state not in st_to_idx:
                st_to_idx[act.block_state] = len(pal_list)
                pal_list.append(act.block_state)
            grid[act.x, act.y, act.z] = st_to_idx[act.block_state]

        while next_cp < len(checkpoints) and step_idx >= checkpoints[next_cp]:
            tmp_st = CanonicalStructure(
                palette=tuple(pal_list),
                blocks=grid.copy(),
                source_format=struct.source_format,
            )
            sv = project_semantic_view(tmp_st)
            pct = int(round(fractions[next_cp] * 100))
            snapshots.append((f"{pct}% ({step_idx}/{total})", sv.role))
            next_cp += 1

    fig, axes = plt.subplots(2, len(snapshots), figsize=(3.0 * len(snapshots), 6.0), dpi=130, squeeze=False)
    fig.suptitle(title, fontsize=11.5, fontweight="bold")
    for col, (label, roles) in enumerate(snapshots):
        axes[0][col].imshow(_orthographic_projection_rgb(roles, "front"), interpolation="nearest")
        axes[0][col].set_title(f"Front — {label}", fontsize=9)
        axes[0][col].set_xticks([])
        axes[0][col].set_yticks([])

        axes[1][col].imshow(_orthographic_projection_rgb(roles, "top"), interpolation="nearest")
        axes[1][col].set_title(f"Top — {label}", fontsize=9)
        axes[1][col].set_xticks([])
        axes[1][col].set_yticks([])

    plt.tight_layout(rect=(0.0, 0.02, 1.0, 0.93))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


_MATERIAL_RGB_RULES: Tuple[Tuple[Tuple[str, ...], Tuple[float, float, float]], ...] = (
    (("white_terracotta", "quartz_block", "smooth_quartz", "chiseled_quartz"), (0.91, 0.89, 0.85)),
    (("red_sandstone", "terracotta", "red_terracotta"), (0.72, 0.37, 0.25)),
    (("brown_terracotta",), (0.45, 0.30, 0.22)),
    (("sandstone", "cut_sandstone", "smooth_sandstone"), (0.85, 0.78, 0.56)),
    (("dark_prismarine",), (0.18, 0.38, 0.36)),
    (("prismarine", "cyan_stained_glass"), (0.28, 0.66, 0.62)),
    (("nether_brick",), (0.27, 0.16, 0.18)),
    (("mossy_cobblestone", "mossy_stone_bricks"), (0.42, 0.52, 0.39)),
    (("stone_bricks", "cracked_stone_bricks", "cobblestone"), (0.53, 0.54, 0.56)),
    (("bricks",), (0.67, 0.34, 0.27)),
    (("dark_oak",), (0.31, 0.21, 0.13)),
    (("spruce",), (0.44, 0.31, 0.19)),
    (("birch",), (0.82, 0.75, 0.56)),
    (("acacia",), (0.72, 0.41, 0.24)),
    (("oak",), (0.67, 0.53, 0.33)),
    (("soul_lantern", "sea_lantern"), (0.50, 0.86, 0.88)),
    (("lantern", "torch", "end_rod", "glowstone"), (0.98, 0.82, 0.32)),
    (("iron_bars",), (0.38, 0.42, 0.46)),
    (("light_blue_stained_glass",), (0.55, 0.78, 0.94)),
    (("light_gray_stained_glass",), (0.68, 0.72, 0.75)),
    (("glass",), (0.76, 0.89, 0.96)),
    (("water",), (0.24, 0.49, 0.86)),
    (("grass_block",), (0.38, 0.65, 0.29)),
    (("dirt",), (0.49, 0.36, 0.24)),
    (("unknown:",), (0.92, 0.20, 0.68)),
)


def _material_rgb_for_state(state: str) -> Tuple[float, float, float]:
    """Map a Minecraft block state string to a recognizable material RGB color."""
    if state == "minecraft:air":
        return (1.0, 1.0, 1.0)
    if state.startswith("unknown:"):
        return (0.92, 0.20, 0.68)
    base, _ = parse_block_state(state)
    short = base.split(":", 1)[-1]
    for tokens, rgb in _MATERIAL_RGB_RULES:
        if any(tok in short for tok in tokens):
            if short.endswith("_door"):
                return (round(rgb[0] * 0.72, 3), round(rgb[1] * 0.72, 3), round(rgb[2] * 0.72, 3))
            return rgb
    return (0.62, 0.62, 0.64)


def _orthographic_material_rgb(struct: CanonicalStructure, view: str = "front") -> np.ndarray:
    """Render an orthographic (front | side | top) true-material RGB projection with depth shading."""
    blocks = struct.blocks
    w, h, d = blocks.shape
    pal_rgb = np.array([_material_rgb_for_state(st) for st in struct.palette], dtype=np.float32)

    if view == "front":
        img = np.ones((h, w, 3), dtype=np.float32) * 0.97
        for y in range(h):
            for x in range(w):
                nz = np.where(blocks[x, y, :] > 0)[0]
                if nz.size > 0:
                    z = int(nz[0])
                    shade = 0.74 + 0.26 * (1.0 - z / max(1, d - 1))
                    img[h - 1 - y, x] = np.clip(pal_rgb[int(blocks[x, y, z])] * shade, 0.0, 1.0)
        return img

    if view == "side":
        img = np.ones((h, d, 3), dtype=np.float32) * 0.97
        for y in range(h):
            for z in range(d):
                nx = np.where(blocks[:, y, z] > 0)[0]
                if nx.size > 0:
                    x = int(nx[0])
                    shade = 0.74 + 0.26 * (1.0 - x / max(1, w - 1))
                    img[h - 1 - y, z] = np.clip(pal_rgb[int(blocks[x, y, z])] * shade, 0.0, 1.0)
        return img

    # top view (X-Z, highest Y on top)
    img = np.ones((d, w, 3), dtype=np.float32) * 0.97
    for z in range(d):
        for x in range(w):
            ny = np.where(blocks[x, :, z] > 0)[0]
            if ny.size > 0:
                y = int(ny[-1])
                shade = 0.72 + 0.28 * (y / max(1, h - 1))
                img[z, x] = np.clip(pal_rgb[int(blocks[x, y, z])] * shade, 0.0, 1.0)
    return img


def export_litematic(
    struct: CanonicalStructure,
    out_path: str | Path,
    *,
    name: str = "AMB_V2_Structure",
    author: str = "AMB_V2",
) -> Path:
    """Export CanonicalStructure as a Minecraft Litematica (.litematic) file."""
    import litemapy

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    w, h, d = struct.shape

    for st in struct.palette:
        if st.startswith(("legacy:", "unknown:")):
            raise ValueError(f"Cannot export unmapped state to .litematic: {st!r}")

    pal_states = [None]
    for st in struct.palette[1:]:
        base, props = parse_block_state(st)
        pal_states.append(litemapy.BlockState(base, **props))

    reg = litemapy.Region(0, 0, 0, w, h, d)
    xs, ys, zs = np.where(struct.blocks > 0)
    for x, y, z in zip(xs.tolist(), ys.tolist(), zs.tolist()):
        reg[x, y, z] = pal_states[int(struct.blocks[x, y, z])]

    schem = reg.as_schematic(
        name=name,
        author=author,
        description="Exported by AMB V2 deterministic realization pipeline",
        mc_version=int(struct.data_version or 3465),
    )
    schem.save(str(out))
    return out


def render_multi_style_comparison(
    role_grid: np.ndarray,
    realized_by_style: Dict[str, CanonicalStructure],
    out_path: str | Path,
    *,
    title: str = "AMB V2 Phase 4A — Semantic Blueprint vs Realized Material Styles",
) -> Path:
    """Render side-by-side Semantic Blueprint and multiple realized material styles (Front & Top)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    coords = np.argwhere(role_grid != int(SemanticRole.AIR))
    if len(coords) > 0:
        mins = coords.min(axis=0)
        maxs = coords.max(axis=0)
        cropped_roles = role_grid[mins[0] : maxs[0] + 1, mins[1] : maxs[1] + 1, mins[2] : maxs[2] + 1]
    else:
        cropped_roles = role_grid

    cols = 1 + len(realized_by_style)
    fig, axes = plt.subplots(2, cols, figsize=(3.4 * cols, 7.0), dpi=150, squeeze=False)
    fig.suptitle(title, fontsize=11.5, fontweight="bold")

    axes[0][0].imshow(_orthographic_projection_rgb(cropped_roles, "front"), interpolation="nearest")
    axes[0][0].set_title("Semantic Blueprint\nFront (X-Y)", fontsize=9)
    axes[1][0].imshow(_orthographic_projection_rgb(cropped_roles, "top"), interpolation="nearest")
    axes[1][0].set_title("Top Plan (X-Z)", fontsize=9)

    for c_idx, (style_name, struct) in enumerate(realized_by_style.items(), start=1):
        axes[0][c_idx].imshow(_orthographic_material_rgb(struct, "front"), interpolation="nearest")
        axes[0][c_idx].set_title(f"{style_name}\nFront (Materials)", fontsize=9)
        axes[1][c_idx].imshow(_orthographic_material_rgb(struct, "top"), interpolation="nearest")
        axes[1][c_idx].set_title("Top (Materials)", fontsize=9)

    for r in range(2):
        for c in range(cols):
            axes[r][c].set_xticks([])
            axes[r][c].set_yticks([])

    plt.tight_layout(rect=(0.0, 0.02, 1.0, 0.93), h_pad=1.6)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out

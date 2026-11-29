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
from .palette import normalize_modern_block_state, project_semantic_view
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

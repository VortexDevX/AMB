"""Core V2 data representations for AMB.

CanonicalStructure is the authoritative lossless representation of parsed
Minecraft builds. SemanticView is a derived, explicitly lossy projection used
for validation, indexing, and ML training.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Optional

import numpy as np


class SemanticRole(IntEnum):
    """Derived architectural roles inferred from block states and geometry."""

    AIR = 0
    FOUNDATION = 1
    FLOOR = 2
    WALL = 3
    PILLAR = 4
    ROOF = 5
    WINDOW = 6
    DOOR = 7
    STAIR = 8
    WATERLOGGED_STRUCT = 9
    FLUID = 10
    DECOR = 11
    TERRAIN = 12
    UNKNOWN = 13


class Orientation(IntEnum):
    """Canonical directional or axial orientation."""

    NONE = 0
    NORTH = 1
    SOUTH = 2
    EAST = 3
    WEST = 4
    UP = 5
    DOWN = 6
    AXIS_X = 7
    AXIS_Y = 8
    AXIS_Z = 9


class MaterialGroup(IntEnum):
    """Coarse Minecraft material families."""

    NONE = 0
    STONE = 1
    COBBLE = 2
    BRICK = 3
    WOOD_PLANK = 4
    WOOD_LOG = 5
    GLASS = 6
    METAL_GEM = 7
    TERRACOTTA_CONCRETE = 8
    QUARTZ_PRISMARINE = 9
    ROOF_SHINGLE = 10
    VEGETATION = 11
    EARTH_FLUID = 12
    DECOR_MISC = 13
    UNKNOWN = 14


@dataclass
class CanonicalStructure:
    """Authoritative lossless working representation of a Minecraft structure.

    Coordinate convention is always (X, Y, Z) with shape (width, height, depth).
    Index 0 in ``palette`` is always ``"minecraft:air"``.
    """

    palette: tuple[str, ...]
    blocks: np.ndarray
    source_format: str
    data_version: Optional[int] = None
    block_entities: list[dict[str, Any]] = field(default_factory=list)
    entities_count: int = 0
    multi_block_groups: list[dict[str, Any]] = field(default_factory=list)
    conversion_warnings: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.palette or self.palette[0] != "minecraft:air":
            raise ValueError("CanonicalStructure palette[0] must be 'minecraft:air'")
        arr = np.asarray(self.blocks, dtype=np.int32)
        if arr.ndim != 3:
            raise ValueError(f"blocks must be 3D (X, Y, Z), got shape {arr.shape}")
        if arr.size > 0 and (int(arr.min()) < 0 or int(arr.max()) >= len(self.palette)):
            raise ValueError(
                f"block indices out of palette bounds [0, {len(self.palette)})"
            )
        self.blocks = arr

    @property
    def shape(self) -> tuple[int, int, int]:
        w, h, d = self.blocks.shape
        return (int(w), int(h), int(d))

    @property
    def non_air_count(self) -> int:
        return int(np.count_nonzero(self.blocks))

    def block_state_at(self, x: int, y: int, z: int) -> str:
        """Return canonical block-state string at (x, y, z)."""
        return self.palette[int(self.blocks[x, y, z])]

    def save_npz(self, path: str | Path) -> None:
        """Save structure without pickle serialization."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "palette": list(self.palette),
            "source_format": self.source_format,
            "data_version": self.data_version,
            "block_entities": self.block_entities,
            "entities_count": self.entities_count,
            "multi_block_groups": self.multi_block_groups,
            "conversion_warnings": self.conversion_warnings,
            "provenance": self.provenance,
        }
        compact_dtype = np.uint16 if len(self.palette) <= 65535 else np.int32
        np.savez_compressed(
            out,
            blocks=self.blocks.astype(compact_dtype),
            meta_json=np.array(json.dumps(meta, ensure_ascii=False)),
        )

    @classmethod
    def load_npz(cls, path: str | Path) -> "CanonicalStructure":
        """Load structure safely with allow_pickle=False."""
        with np.load(Path(path), allow_pickle=False) as zf:
            blocks = zf["blocks"].astype(np.int32)
            meta = json.loads(str(zf["meta_json"].item()))
        return cls(
            palette=tuple(meta["palette"]),
            blocks=blocks,
            source_format=meta["source_format"],
            data_version=meta.get("data_version"),
            block_entities=meta.get("block_entities", []),
            entities_count=int(meta.get("entities_count", 0)),
            multi_block_groups=meta.get("multi_block_groups", []),
            conversion_warnings=meta.get("conversion_warnings", {}),
            provenance=meta.get("provenance", {}),
        )


@dataclass
class SemanticView:
    """Derived, explicitly lossy architectural view computed from CanonicalStructure."""

    role: np.ndarray
    orientation: np.ndarray
    material_group: np.ndarray
    is_waterlogged: np.ndarray
    is_uncertain_role: np.ndarray


@dataclass(frozen=True)
class BuildSpec:
    """Target architectural specification passed to procedural or retrieval generators."""

    archetype: str = "house"
    width: int = 11
    height: int = 9
    depth: int = 11
    profile: str = "enclosed_building"
    theme: str = "oak_cobble"
    floors: int = 1
    roof_style: str = "gable"
    seed: int = 42
    feasibility_mode: str = "creative"

    def to_dict(self) -> dict[str, Any]:
        return {
            "archetype": self.archetype,
            "width": int(self.width),
            "height": int(self.height),
            "depth": int(self.depth),
            "profile": self.profile,
            "theme": self.theme,
            "floors": int(self.floors),
            "roof_style": self.roof_style,
            "seed": int(self.seed),
            "feasibility_mode": self.feasibility_mode,
        }


@dataclass(frozen=True)
class RepairEdit:
    """Single reversible voxel edit proposed by validation repair rules."""

    x: int
    y: int
    z: int
    old_state: str
    new_state: str
    rule_id: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": int(self.x),
            "y": int(self.y),
            "z": int(self.z),
            "old_state": self.old_state,
            "new_state": self.new_state,
            "rule_id": self.rule_id,
            "reason": self.reason,
        }


@dataclass
class RepairProposal:
    """Inspectable, non-destructive, reversible diff list over CanonicalStructure."""

    edits: list[RepairEdit] = field(default_factory=list)
    applied: bool = False

    def is_empty(self) -> bool:
        return len(self.edits) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "applied": self.applied,
            "edit_count": len(self.edits),
            "edits": [e.to_dict() for e in self.edits],
        }

    def apply(self, struct: CanonicalStructure) -> CanonicalStructure:
        """Return a new CanonicalStructure with edits applied without mutating input."""
        return _apply_voxel_diffs(struct, self.edits, reverse=False)

    def revert(self, struct: CanonicalStructure) -> CanonicalStructure:
        """Return a new CanonicalStructure reverting these exact edits."""
        return _apply_voxel_diffs(struct, self.edits, reverse=True)


def _apply_voxel_diffs(
    struct: CanonicalStructure, edits: list[RepairEdit], reverse: bool
) -> CanonicalStructure:
    blocks = struct.blocks.copy()
    pal_list = list(struct.palette)
    state_to_idx = {st: i for i, st in enumerate(pal_list)}

    ordered = reversed(edits) if reverse else edits
    for ed in ordered:
        if not (
            0 <= ed.x < blocks.shape[0]
            and 0 <= ed.y < blocks.shape[1]
            and 0 <= ed.z < blocks.shape[2]
        ):
            raise ValueError(f"repair coordinate out of bounds: {(ed.x, ed.y, ed.z)}")
        target_state = ed.old_state if reverse else ed.new_state
        expected_prev = ed.new_state if reverse else ed.old_state
        cur_state = pal_list[int(blocks[ed.x, ed.y, ed.z])]
        if cur_state != expected_prev:
            raise ValueError(
                f"state mismatch at {(ed.x, ed.y, ed.z)}: expected {expected_prev}, got {cur_state}"
            )
        if target_state not in state_to_idx:
            state_to_idx[target_state] = len(pal_list)
            pal_list.append(target_state)
        blocks[ed.x, ed.y, ed.z] = state_to_idx[target_state]

    # Compact unused palette entries when reverting so exact palette parity holds
    if reverse:
        used = {int(i) for i in np.unique(blocks)} | {0}
        if len(used) < len(pal_list):
            remap: dict[int, int] = {}
            compact_pal: list[str] = []
            for idx, st in enumerate(pal_list):
                if idx in used:
                    remap[idx] = len(compact_pal)
                    compact_pal.append(st)
            vec = np.empty_like(blocks)
            for old_i, new_i in remap.items():
                vec[blocks == old_i] = new_i
            blocks = vec
            pal_list = compact_pal

    # Rebuild paired door groups consistently after edits
    from .ingest import _detect_multi_blocks

    palette = tuple(pal_list)
    warnings = dict(struct.conversion_warnings)
    if reverse:
        warnings.pop("repairs_applied", None)
    else:
        warnings["repairs_applied"] = len(edits)

    return CanonicalStructure(
        palette=palette,
        blocks=blocks,
        source_format=struct.source_format,
        data_version=struct.data_version,
        block_entities=list(struct.block_entities),
        entities_count=struct.entities_count,
        multi_block_groups=_detect_multi_blocks(blocks, palette),
        conversion_warnings=warnings,
        provenance=dict(struct.provenance),
    )


@dataclass
class ValidationReport:
    """Unified Tier-1/2/3 validation output with creative vs survival feasibility."""

    profile: str
    tier1_errors: list[str]
    tier2_errors: list[str]
    tier3_scores: dict[str, float]
    creative_feasible: bool
    survival_feasible: bool
    survival_issues: list[str]
    repair_proposal: RepairProposal = field(default_factory=RepairProposal)

    @property
    def tier1_passed(self) -> bool:
        return len(self.tier1_errors) == 0

    @property
    def tier2_passed(self) -> bool:
        return self.tier1_passed and len(self.tier2_errors) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "tier1_passed": self.tier1_passed,
            "tier1_errors": list(self.tier1_errors),
            "tier2_passed": self.tier2_passed,
            "tier2_errors": list(self.tier2_errors),
            "tier3_scores": {k: round(float(v), 4) for k, v in self.tier3_scores.items()},
            "creative_feasible": self.creative_feasible,
            "survival_feasible": self.survival_feasible,
            "survival_feasibility_scope": "physical_placement_dependencies_only",
            "survival_issues": list(self.survival_issues),
            "repair_proposal": self.repair_proposal.to_dict(),
        }


@dataclass(frozen=True)
class BuildAction:
    """Single deterministic construction step."""

    step: int
    op: str  # PLACE | REMOVE | STOP
    x: int
    y: int
    z: int
    block_state: str = "minecraft:air"
    phase: str = "structure"
    support_ok_survival: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": int(self.step),
            "op": self.op,
            "x": int(self.x),
            "y": int(self.y),
            "z": int(self.z),
            "block_state": self.block_state,
            "phase": self.phase,
            "support_ok_survival": bool(self.support_ok_survival),
        }


@dataclass
class BuildPlan:
    """Transport-agnostic construction plan with exact empty-world replay target."""

    actions: list[BuildAction]
    target_shape: tuple[int, int, int]
    target_palette: tuple[str, ...]
    feasibility_mode: str = "creative"
    generator_mode: str = "unknown"
    generator_id: str = "unknown"
    repair_applied: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_shape": list(self.target_shape),
            "target_palette": list(self.target_palette),
            "feasibility_mode": self.feasibility_mode,
            "generator_mode": self.generator_mode,
            "generator_id": self.generator_id,
            "repair_applied": bool(self.repair_applied),
            "action_count": len(self.actions),
            "metadata": self.metadata,
            "actions": [a.to_dict() for a in self.actions],
        }

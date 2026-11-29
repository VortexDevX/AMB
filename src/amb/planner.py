"""Deterministic bottom-up construction planning and exact empty-world replay verification."""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Set, Tuple

import numpy as np

from .palette import parse_block_state, project_semantic_view
from .schema import BuildAction, BuildPlan, CanonicalStructure, SemanticRole
from .validate import (
    BACKING_OFFSET,
    GRAVITY_BLOCKS,
    GROUND_ATTACHED_EXACT,
    GROUND_ATTACHED_SUFFIXES,
    WALL_ATTACHED_EXACT,
    WALL_ATTACHED_SUFFIXES,
)


def _classify_phase_priority(state: str, role: int) -> Tuple[int, str]:
    """Assign dependency ordering priority within each Y layer."""
    base, props = parse_block_state(state)
    short = base.split(":", 1)[-1]

    is_wall_attach = (
        short in WALL_ATTACHED_EXACT
        or short.endswith(WALL_ATTACHED_SUFFIXES)
        or (short.endswith("_button") and props.get("face", "wall") == "wall")
    )
    is_ground_attach = (
        short in GROUND_ATTACHED_EXACT
        or (short.endswith(GROUND_ATTACHED_SUFFIXES) and not short.endswith(WALL_ATTACHED_SUFFIXES))
        or (short.endswith("_button") and props.get("face", "wall") == "floor")
        or (short in ("lantern", "soul_lantern") and props.get("hanging", "false") != "true")
    )

    if role == int(SemanticRole.FLUID):
        return (5, "fluid")
    if is_wall_attach or is_ground_attach or role == int(SemanticRole.DECOR):
        return (4, "decor")
    if role == int(SemanticRole.DOOR):
        # Ensure lower half precedes upper half
        return (2 if props.get("half", "lower") == "lower" else 3, "openings")
    if role == int(SemanticRole.WINDOW):
        return (2, "openings")
    if role == int(SemanticRole.ROOF) or role == int(SemanticRole.STAIR):
        return (3, "roof")
    if role in (int(SemanticRole.FOUNDATION), int(SemanticRole.FLOOR), int(SemanticRole.TERRAIN)):
        return (0, "foundation")
    return (1, "walls")


def _order_structural_layer_bfs(
    coords: List[Tuple[int, int, int]],
    y: int,
    placed: Set[Tuple[int, int, int]],
) -> List[Tuple[int, int, int]]:
    """Order structural voxels inside a Y layer outward from supported cells."""
    coord_set = set(coords)
    if not coord_set:
        return []
    ordered: List[Tuple[int, int, int]] = []
    visited: Set[Tuple[int, int, int]] = set()

    # Seed BFS from cells on y==0, supported from y-1, or horizontally braced by already-placed blocks
    seeds = sorted(
        c
        for c in coord_set
        if y == 0
        or (c[0], c[1] - 1, c[2]) in placed
        or any((c[0] + dx, c[1], c[2] + dz) in placed for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)))
    )
    if not seeds:
        seeds = [min(coord_set)]

    q = deque(seeds)
    visited.update(seeds)
    while q or len(visited) < len(coord_set):
        if not q:
            rem = min(coord_set - visited)
            q.append(rem)
            visited.add(rem)
        cx, cy, cz = q.popleft()
        ordered.append((cx, cy, cz))
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = (cx + dx, cy, cz + dz)
            if nb in coord_set and nb not in visited:
                visited.add(nb)
                q.append(nb)
    return ordered


def _step_has_survival_support(
    x: int,
    y: int,
    z: int,
    state: str,
    placed: Set[Tuple[int, int, int]],
    shape: Tuple[int, int, int],
) -> bool:
    """Verify whether placing ``state`` at ``(x, y, z)`` is physically supported given ``placed``."""
    base, props = parse_block_state(state)
    short = base.split(":", 1)[-1]
    w, h, d = shape

    is_wall_attach = (
        short in WALL_ATTACHED_EXACT
        or short.endswith(WALL_ATTACHED_SUFFIXES)
        or (short.endswith("_button") and props.get("face", "wall") == "wall")
    )
    if is_wall_attach:
        facing = props.get("facing", "north")
        dx, dy, dz = BACKING_OFFSET.get(facing, (0, 0, 1))
        return (x + dx, y + dy, z + dz) in placed

    if short in ("lantern", "soul_lantern") and props.get("hanging") == "true":
        return (x, y + 1, z) in placed or ((x, y - 1, z) in placed if y > 0 else True)

    is_ground_attach = (
        short in GROUND_ATTACHED_EXACT
        or (short.endswith(GROUND_ATTACHED_SUFFIXES) and not short.endswith(WALL_ATTACHED_SUFFIXES))
        or (short.endswith("_door") and props.get("half", "lower") == "lower")
        or short in GRAVITY_BLOCKS
        or short.endswith("_concrete_powder")
    )
    if is_ground_attach:
        return y == 0 or (x, y - 1, z) in placed

    if y == 0:
        return True
    if (x, y - 1, z) in placed:
        return True
    # Any adjacent structural support (scaffold/bridge span)
    for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1), (0, 1, 0)):
        nx, ny, nz = x + dx, y + dy, z + dz
        if 0 <= nx < w and 0 <= ny < h and 0 <= nz < d and (nx, ny, nz) in placed:
            return True
    return False


def plan_construction(
    struct: CanonicalStructure,
    feasibility_mode: str = "creative",
    generator_mode: str = "unknown",
    generator_id: str = "unknown",
    repair_applied: bool = False,
) -> BuildPlan:
    """Compile any CanonicalStructure into a deterministic bottom-up BuildPlan."""
    if feasibility_mode not in ("creative", "survival"):
        raise ValueError(f"unsupported feasibility_mode {feasibility_mode!r}")

    sv = project_semantic_view(struct)
    w, h, d = struct.shape
    actions: List[BuildAction] = []
    placed: Set[Tuple[int, int, int]] = set()
    step = 0

    for y in range(h):
        layer_xs, layer_zs = np.where(struct.blocks[:, y, :] > 0)
        if len(layer_xs) == 0:
            continue

        # Bucket coordinates inside layer Y by phase priority
        buckets: Dict[int, List[Tuple[int, int, int, str, str]]] = {i: [] for i in range(6)}
        for x, z in zip(layer_xs.tolist(), layer_zs.tolist()):
            st = struct.block_state_at(x, y, z)
            role = int(sv.role[x, y, z])
            prio, phase_name = _classify_phase_priority(st, role)
            buckets[prio].append((x, y, z, st, phase_name))

        # Place structural foundation & walls/roof in BFS connectivity order first
        for prio in (0, 1, 2, 3, 4, 5):
            items = buckets[prio]
            if not items:
                continue
            item_map = {(x, yy, z): (st, ph) for x, yy, z, st, ph in items}
            if prio in (0, 1, 3):
                ordered_coords = _order_structural_layer_bfs(
                    [(x, yy, z) for x, yy, z, _, _ in items], y=y, placed=placed
                )
            else:
                ordered_coords = sorted(item_map.keys(), key=lambda c: (c[2], c[0], c[1]))

            # Exclude ceiling-hanging blocks from `placed` until their y+1 ceiling is built
            for x, yy, z in ordered_coords:
                st, phase_name = item_map[(x, yy, z)]
                b_name, b_props = parse_block_state(st)
                is_ceiling_hang = (
                    b_name.split(":", 1)[-1] in ("lantern", "soul_lantern")
                    and b_props.get("hanging") == "true"
                    and yy + 1 < h
                    and struct.blocks[x, yy + 1, z] > 0
                )
                actions.append(
                    BuildAction(
                        step=step,
                        op="PLACE",
                        x=x,
                        y=yy,
                        z=z,
                        block_state=st,
                        phase=phase_name,
                        support_ok_survival=True,
                    )
                )
                if not is_ceiling_hang:
                    placed.add((x, yy, z))
                step += 1

    # Reorder ceiling-hanging blocks after their y+1 ceiling block and verify final per-step support
    actions = _defer_ceiling_attachments(actions)
    placed_sim: Set[Tuple[int, int, int]] = set()
    for idx, act in enumerate(actions):
        ok_surv = (
            _step_has_survival_support(act.x, act.y, act.z, act.block_state, placed_sim, (w, h, d))
            if act.op == "PLACE"
            else True
        )
        actions[idx] = BuildAction(
            step=idx,
            op=act.op,
            x=act.x,
            y=act.y,
            z=act.z,
            block_state=act.block_state,
            phase=act.phase,
            support_ok_survival=ok_surv,
        )
        if act.op == "PLACE":
            placed_sim.add((act.x, act.y, act.z))

    actions.append(
        BuildAction(
            step=len(actions),
            op="STOP",
            x=0,
            y=0,
            z=0,
            block_state="minecraft:air",
            phase="finalize",
            support_ok_survival=True,
        )
    )

    return BuildPlan(
        actions=actions,
        target_shape=struct.shape,
        target_palette=struct.palette,
        feasibility_mode=feasibility_mode,
        generator_mode=generator_mode,
        generator_id=generator_id,
        repair_applied=repair_applied,
        metadata={
            "non_air_blocks": struct.non_air_count,
            "total_steps": len(actions),
        },
    )


def _defer_ceiling_attachments(actions: List[BuildAction]) -> List[BuildAction]:
    """Ensure ceiling-hanging attachments are placed after the ceiling block at (x, y+1, z)."""
    place_index: Dict[Tuple[int, int, int], int] = {}
    for i, a in enumerate(actions):
        if a.op == "PLACE":
            place_index[(a.x, a.y, a.z)] = i

    deferred: List[Tuple[int, BuildAction]] = []
    keep: List[BuildAction] = []
    for i, a in enumerate(actions):
        if a.op != "PLACE":
            keep.append(a)
            continue
        base, props = parse_block_state(a.block_state)
        short = base.split(":", 1)[-1]
        if short in ("lantern", "soul_lantern") and props.get("hanging") == "true":
            ceil_idx = place_index.get((a.x, a.y + 1, a.z))
            if ceil_idx is not None and ceil_idx > i:
                deferred.append((ceil_idx, a))
                continue
        keep.append(a)

    if not deferred:
        return actions

    # Insert right after their ceiling block's position
    out: List[BuildAction] = []
    by_ceiling: Dict[Tuple[int, int, int], List[BuildAction]] = {}
    for _, da in deferred:
        by_ceiling.setdefault((da.x, da.y + 1, da.z), []).append(da)

    for a in keep:
        out.append(a)
        for da in by_ceiling.get((a.x, a.y, a.z), []):
            out.append(
                BuildAction(
                    step=da.step,
                    op=da.op,
                    x=da.x,
                    y=da.y,
                    z=da.z,
                    block_state=da.block_state,
                    phase=da.phase,
                    support_ok_survival=True,
                )
            )
    return out


def verify_build_plan(plan: BuildPlan, target: CanonicalStructure) -> Dict[str, Any]:
    """Replay BuildPlan from an empty grid and verify exact state/coordinate identity."""
    w, h, d = target.shape
    if plan.target_shape != target.shape:
        return {
            "exact_state_match": False,
            "error": f"shape mismatch {plan.target_shape} != {target.shape}",
        }

    replay_pal = ["minecraft:air"]
    state_to_idx: Dict[str, int] = {"minecraft:air": 0}
    grid = np.zeros((w, h, d), dtype=np.int32)
    placed_coords: Set[Tuple[int, int, int]] = set()

    stopped = False
    out_of_bounds = 0
    survival_step_violations = 0
    place_steps = 0
    remove_steps = 0

    for expected_step, act in enumerate(plan.actions):
        if stopped:
            return {
                "exact_state_match": False,
                "error": f"action present after STOP at step {expected_step}",
            }
        if act.step != expected_step:
            return {
                "exact_state_match": False,
                "error": f"non-sequential step index {act.step} != {expected_step}",
            }
        if act.op == "STOP":
            stopped = True
            continue
        if not (0 <= act.x < w and 0 <= act.y < h and 0 <= act.z < d):
            out_of_bounds += 1
            continue

        if act.op == "PLACE":
            place_steps += 1
            if not _step_has_survival_support(
                act.x, act.y, act.z, act.block_state, placed_coords, (w, h, d)
            ):
                survival_step_violations += 1
            if act.block_state not in state_to_idx:
                state_to_idx[act.block_state] = len(replay_pal)
                replay_pal.append(act.block_state)
            grid[act.x, act.y, act.z] = state_to_idx[act.block_state]
            if act.block_state == "minecraft:air":
                placed_coords.discard((act.x, act.y, act.z))
            else:
                placed_coords.add((act.x, act.y, act.z))
        elif act.op == "REMOVE":
            remove_steps += 1
            grid[act.x, act.y, act.z] = 0
            placed_coords.discard((act.x, act.y, act.z))
        else:
            return {"exact_state_match": False, "error": f"unknown op {act.op!r}"}

    if not stopped:
        return {"exact_state_match": False, "error": "BuildPlan missing terminal STOP action"}

    # Compare exact block-state string at every coordinate (x, y, z)
    target_to_replay = np.full(len(target.palette), -1, dtype=np.int32)
    for ti, st in enumerate(target.palette):
        target_to_replay[ti] = state_to_idx.get(st, -1)

    mapped_target = target_to_replay[target.blocks]
    mismatched_mask = (mapped_target < 0) | (mapped_target != grid)
    mismatched = int(np.count_nonzero(mismatched_mask))
    occ_target = target.blocks > 0
    occ_replay = grid > 0
    missing = int(np.count_nonzero(occ_target & ~occ_replay))
    extra = int(np.count_nonzero(~occ_target & occ_replay))

    exact_match = (mismatched == 0) and (out_of_bounds == 0)
    return {
        "exact_state_match": exact_match,
        "mismatched_voxels": mismatched,
        "missing_voxels": missing,
        "extra_voxels": extra,
        "out_of_bounds": out_of_bounds,
        "place_steps": place_steps,
        "remove_steps": remove_steps,
        "total_actions": len(plan.actions),
        "survival_step_violations": survival_step_violations,
        "survival_replay_feasible": exact_match and (survival_step_violations == 0),
        "survival_feasibility_scope": "physical_placement_dependencies_only",
        "creative_replay_feasible": exact_match,
    }

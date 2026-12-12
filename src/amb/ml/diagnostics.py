"""Phase 3 generalization diagnostics, memorization guards, and experiment planning."""

from __future__ import annotations

import os
import time
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..palette import project_semantic_view
from ..planner import plan_construction, verify_build_plan
from ..schema import SemanticRole, SemanticView
from ..validate import validate_structure
from .candidates import (
    BlueprintUNet3D,
    FrontierSpatialPolicy,
    RetrievalResidualRefiner,
    compute_blueprint_loss,
    count_parameters,
)
from .realizer import realize_semantic_blueprint
from .synth_data import (
    PRIOR_CHANNELS_BY_MODE,
    WINDOW_STRIDES,
    CompositionalSample,
    CompositionalSpec,
    build_compositional_dataset,
    encode_compositional_spec,
    make_spec_spatial_priors,
    verify_compositional_splits,
)


def _trim_role_bbox(roles: np.ndarray) -> np.ndarray:
    coords = np.argwhere(roles != int(SemanticRole.AIR))
    if len(coords) == 0:
        return np.zeros((1, 1, 1), dtype=np.uint8)
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    return np.asarray(
        roles[mins[0] : maxs[0] + 1, mins[1] : maxs[1] + 1, mins[2] : maxs[2] + 1],
        dtype=np.uint8,
    )


def _best_d4_role_similarity(a_roles: np.ndarray, b_roles: np.ndarray) -> Tuple[float, float]:
    """Return best (occupancy_iou, role_iou) across all 8 horizontal D4 symmetries."""
    ta = _trim_role_bbox(a_roles)
    tb = _trim_role_bbox(b_roles)
    best_occ = 0.0
    best_role = 0.0
    occ_b = tb != int(SemanticRole.AIR)

    for flip in (False, True):
        base = np.flip(ta, axis=0) if flip else ta
        for k in range(4):
            rot = np.rot90(base, k=k, axes=(0, 2))
            mw = min(rot.shape[0], tb.shape[0])
            mh = min(rot.shape[1], tb.shape[1])
            md = min(rot.shape[2], tb.shape[2])
            if mw == 0 or mh == 0 or md == 0:
                continue

            ra = rot[:mw, :mh, :md]
            rb = tb[:mw, :mh, :md]
            oa = ra != int(SemanticRole.AIR)
            ob = occ_b[:mw, :mh, :md]

            # Exact overlap over common sub-box + full union sizes across padded shapes
            inter_occ = int(np.sum(oa & ob))
            total_occ = int(np.sum(rot != int(SemanticRole.AIR)) + np.sum(occ_b) - inter_occ)
            if total_occ > 0:
                occ_iou = inter_occ / total_occ
                if occ_iou > best_occ:
                    best_occ = occ_iou

            inter_role = int(np.sum(oa & ob & (ra == rb)))
            if total_occ > 0:
                role_iou = inter_role / total_occ
                if role_iou > best_role:
                    best_role = role_iou

    return float(round(best_occ, 4)), float(round(best_role, 4))


def nearest_neighbor_d4_similarity(
    pred_roles: np.ndarray,
    train_roles: Sequence[np.ndarray],
) -> Dict[str, Any]:
    """Measure max D4 occupancy & role IoU of a prediction against all training exemplars."""
    if not train_roles:
        return {"max_nn_d4_occ_iou": 0.0, "max_nn_d4_role_iou": 0.0, "nearest_idx": -1}

    trimmed_pred = _trim_role_bbox(pred_roles)
    pred_fg = int(np.sum(trimmed_pred != int(SemanticRole.AIR)))

    best_occ = 0.0
    best_role = 0.0
    best_idx = -1

    for idx, tr in enumerate(train_roles):
        tr_fg = int(np.sum(tr != int(SemanticRole.AIR)))
        # Exact mathematical upper bound on IoU: min(fgA, fgB) / max(fgA, fgB)
        if pred_fg == 0 and tr_fg == 0:
            occ_iou, role_iou = 1.0, 1.0
        elif pred_fg == 0 or tr_fg == 0:
            occ_iou, role_iou = 0.0, 0.0
        else:
            upper_bound = min(pred_fg, tr_fg) / max(pred_fg, tr_fg)
            if upper_bound <= best_role and upper_bound <= best_occ:
                continue
            occ_iou, role_iou = _best_d4_role_similarity(trimmed_pred, tr)

        if role_iou > best_role or (role_iou == best_role and occ_iou > best_occ):
            best_role = role_iou
            best_occ = occ_iou
            best_idx = idx
            if best_role >= 0.9999:
                break

    return {
        "max_nn_d4_occ_iou": round(best_occ, 4),
        "max_nn_d4_role_iou": round(best_role, 4),
        "nearest_idx": best_idx,
    }


def _semantic_grounded_fraction(roles: np.ndarray) -> float:
    """Fraction of non-air semantic voxels with a 6-connected path to y=0 (pre-realizer check)."""
    occ = roles != int(SemanticRole.AIR)
    total = int(np.sum(occ))
    if total == 0:
        return 0.0
    w, h, d = occ.shape
    visited = np.zeros_like(occ)
    from collections import deque

    q = deque()
    for x in range(w):
        for z in range(d):
            if occ[x, 0, z]:
                visited[x, 0, z] = True
                q.append((x, 0, z))
    while q:
        x, y, z = q.popleft()
        for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            nx, ny, nz = x + dx, y + dy, z + dz
            if 0 <= nx < w and 0 <= ny < h and 0 <= nz < d and occ[nx, ny, nz] and not visited[nx, ny, nz]:
                visited[nx, ny, nz] = True
                q.append((nx, ny, nz))
    return float(np.sum(visited)) / float(total)


def classify_conditioning_factors(role_grid: np.ndarray) -> Dict[str, Any]:
    """Infer architectural factors directly from SemanticRole predictions (pre-realizer)."""
    trimmed = _trim_role_bbox(role_grid)
    w, h, d = trimmed.shape
    if int(np.sum(trimmed != int(SemanticRole.AIR))) == 0:
        return {
            "footprint_type": "empty",
            "roof_style": "none",
            "floors": 0,
            "attachment": "none",
            "shape": [0, 0, 0],
        }

    GROUND = trimmed[:, 0, :] != int(SemanticRole.AIR)
    wall_band = (trimmed[:, 1 : min(h, 4), :] == int(SemanticRole.WALL)).any(axis=1)
    pillar_band = (trimmed[:, 1 : min(h, 4), :] == int(SemanticRole.PILLAR)).any(axis=1)
    roof_mask = (trimmed == int(SemanticRole.ROOF)).any(axis=1)

    # 1. Footprint classification + clean stripping of optional exterior attachments (porch / side_wing)
    mid_x0, mid_x1 = max(1, w // 3), max(2, (2 * w) // 3)
    mid_ground_frac = float(np.mean(GROUND[mid_x0:mid_x1, :])) if mid_x1 > mid_x0 else 1.0
    elevated_floor = (
        any(float(np.mean(trimmed[:, yy, :] == int(SemanticRole.FLOOR))) >= 0.5 for yy in range(2, min(h, 6)))
        and int(np.sum(trimmed == int(SemanticRole.DOOR))) == 0
    )
    detected_side_wing = False
    detected_porch_apron = False

    if mid_ground_frac < 0.35 and elevated_floor and w >= 7:
        fp_pred = "arch_span"
    elif (
        int(np.sum(trimmed == int(SemanticRole.WALL))) <= max(4, int(0.08 * (w + d) * 2))
        and int(np.sum(pillar_band)) >= 4
        and bool(np.any(roof_mask))
        and int(np.sum(trimmed == int(SemanticRole.DOOR))) == 0
    ):
        fp_pred = "open_pavilion"
    else:
        hull = GROUND.copy()
        hz0 = 0
        hx0 = 0
        # Detect optional 1-row front porch landing at z=0 before analyzing base hull
        if h > 1 and int(np.sum(hull[:, 0])) <= max(4, w // 2) and float(np.mean(hull[:, 1])) >= 0.45:
            hz0 = 1
            detected_porch_apron = True

        # Detect protruding 1-story side_wing at x=0..1 (wing spans partial Z, steps wider right at x=2)
        if w >= 9 and d >= 7 and not detected_porch_apron:
            x0_col = GROUND[0, hz0:]
            x1_col = GROUND[1, hz0:]
            x2_col = GROUND[2, hz0:] if w > 2 else np.zeros_like(x0_col)
            x0_cnt = int(np.sum(x0_col))
            x2_cnt = int(np.sum(x2_col))
            wing_has_walls = bool(h >= 4 and np.any((trimmed[0, 1:4, :] == int(SemanticRole.WALL)) | (trimmed[0, 1:4, :] == int(SemanticRole.PILLAR))))
            wing_zs = np.where(x0_col)[0]
            contiguous_wing = (
                3 <= x0_cnt <= (d - hz0 - 2)
                and len(wing_zs) >= 3
                and (int(wing_zs.max()) - int(wing_zs.min()) + 1) <= x0_cnt + 1
            )
            step_at_x2 = (
                np.array_equal(x0_col, x1_col)
                and x2_cnt >= x0_cnt + 1
                and bool(np.all(x0_col <= x2_col))
            )
            x0_roof_ys = np.where(trimmed[0, :, hz0:] == int(SemanticRole.ROOF))[0]
            x0_roof_top = int(x0_roof_ys.max()) if len(x0_roof_ys) > 0 else min(h - 1, 5)
            above_wing_clear = (
                x0_roof_top + 1 >= h
                or int(
                    np.sum(
                        (trimmed[0, x0_roof_top + 1 :, hz0:] == int(SemanticRole.WALL))
                        | (trimmed[0, x0_roof_top + 1 :, hz0:] == int(SemanticRole.PILLAR))
                    )
                )
                == 0
            )
            if contiguous_wing and step_at_x2 and wing_has_walls and above_wing_clear:
                detected_side_wing = True
                hx0 = 2

        sub_hull = hull[hx0:, hz0:]
        sh_w, sh_d = sub_hull.shape

        # Check enclosed courtyard air hole (interior air surrounded by ground on all 4 directions)
        has_courtyard_hole = False
        for x in range(2, max(2, sh_w - 2)):
            for z in range(2, max(2, sh_d - 2)):
                if not sub_hull[x, z]:
                    if (
                        np.any(sub_hull[:x, z])
                        and np.any(sub_hull[x + 1 :, z])
                        and np.any(sub_hull[x, :z])
                        and np.any(sub_hull[x, z + 1 :])
                    ):
                        has_courtyard_hole = True
                        break
            if has_courtyard_hole:
                break

        # Detect floor slabs within sub_hull (use windowless interior floor bands on narrow courtyard rings)
        ground_area = max(1, int(np.sum(sub_hull)))
        floor_ys_pre: List[int] = []
        for yy in range(h):
            sl = trimmed[hx0:, yy, hz0:]
            cnt = int(np.sum((sl == int(SemanticRole.FLOOR)) | (sl == int(SemanticRole.FOUNDATION))))
            win_cnt = int(np.sum(sl == int(SemanticRole.WINDOW)))
            wall_cnt = int(np.sum(sl == int(SemanticRole.WALL)))
            min_slab = max(2, int(0.03 * ground_area)) if (has_courtyard_hole and win_cnt == 0 and wall_cnt >= 16) else max(4, int(0.25 * ground_area))
            if cnt >= min_slab and (not floor_ys_pre or (yy - floor_ys_pre[-1]) >= 2):
                floor_ys_pre.append(yy)

        # Check multi-story horizontal setback using WALL bounding inset on all 4 sides (immune to outer chimney PILLARs)
        is_setback = False
        if len(floor_ys_pre) >= 2 and not has_courtyard_hole:
            y_story_top = min(h - 2, floor_ys_pre[-1] + 1)
            bot_mask = (trimmed[hx0:, 1, hz0:] == int(SemanticRole.WALL)) | (trimmed[hx0:, 1, hz0:] == int(SemanticRole.DOOR))
            top_mask = trimmed[hx0:, y_story_top, hz0:] == int(SemanticRole.WALL)
            bot_pts = np.argwhere(bot_mask)
            top_pts = np.argwhere(top_mask)
            if len(bot_pts) >= 12 and len(top_pts) >= 4:
                bx0, bz0 = bot_pts.min(axis=0)
                bx1, bz1 = bot_pts.max(axis=0)
                tx0, tz0 = top_pts.min(axis=0)
                tx1, tz1 = top_pts.max(axis=0)
                all_four_inset = (tx0 > bx0) and (tx1 < bx1) and (tz0 > bz0) and (tz1 < bz1)
                area_shrink = len(top_pts) <= int(0.92 * len(bot_pts))
                if all_four_inset and area_shrink:
                    is_setback = True

        # Check corner cutouts for L / T shapes (note corner pixels of sub_hull)
        corner_missing = [
            not bool(sub_hull[0, 0]),
            not bool(sub_hull[sh_w - 1, 0]),
            not bool(sub_hull[0, sh_d - 1]),
            not bool(sub_hull[sh_w - 1, sh_d - 1]),
        ]
        n_empty_corners = sum(1 for c in corner_missing if c)

        if has_courtyard_hole:
            fp_pred = "courtyard"
        elif is_setback:
            fp_pred = "setback"
        elif n_empty_corners >= 2 and sh_w >= 7 and sh_d >= 7:
            fp_pred = "t_shape"
        elif n_empty_corners == 1:
            br_empty = int(np.sum(~sub_hull[-max(2, sh_w // 4) :, -max(2, sh_d // 4) :]))
            bl_empty = int(np.sum(~sub_hull[: max(2, sh_w // 4), -max(2, sh_d // 4) :]))
            tl_empty = int(np.sum(~sub_hull[: max(2, sh_w // 4), : max(2, sh_d // 4)]))
            tr_empty = int(np.sum(~sub_hull[-max(2, sh_w // 4) :, : max(2, sh_d // 4)]))
            if max(br_empty, bl_empty, tl_empty, tr_empty) >= 4:
                fp_pred = "l_shape"
            else:
                fp_pred = "rect"
        else:
            fp_pred = "rect"

    # 2. Floors count
    if fp_pred in ("open_pavilion", "arch_span"):
        floors_pred = 1
    else:
        floor_ys = []
        sh_x0 = 2 if detected_side_wing else 0
        sh_z0 = 1 if detected_porch_apron else 0
        base_area = max(1, int(np.sum(GROUND[sh_x0:, sh_z0:])))
        for yy in range(h):
            sl = trimmed[sh_x0:, yy, sh_z0:]
            cnt = int(np.sum((sl == int(SemanticRole.FLOOR)) | (sl == int(SemanticRole.FOUNDATION))))
            win_cnt = int(np.sum(sl == int(SemanticRole.WINDOW)))
            wall_cnt = int(np.sum(sl == int(SemanticRole.WALL)))
            min_slab = (
                max(2, int(0.03 * base_area))
                if (fp_pred == "courtyard" and win_cnt == 0 and wall_cnt >= 16)
                else max(4, int(0.25 * base_area))
            )
            if cnt >= min_slab:
                if not floor_ys or (yy - floor_ys[-1]) >= 2:
                    floor_ys.append(yy)
        floors_pred = max(1, min(3, len(floor_ys)))

    # 3. Roof style classification (focus on main roof mass above main wall top, ignoring lower side-wing cap)
    roof_coords = np.argwhere(trimmed == int(SemanticRole.ROOF))
    if detected_side_wing and len(roof_coords) > 0:
        # Exclude low 1F side_wing roof slice if main roof sits higher or past x >= 2
        main_roof_coords = roof_coords[roof_coords[:, 0] >= 2]
        if len(main_roof_coords) > 0:
            roof_coords = main_roof_coords

    if fp_pred == "arch_span":
        top_parapet_cnt = int(np.sum(trimmed[:, -1, :] == int(SemanticRole.ROOF))) if h > 0 else 0
        roof_pred = "crenellated" if top_parapet_cnt >= 2 else "flat_parapet"
    elif len(roof_coords) == 0:
        roof_pred = "none"
    else:
        r_ymin = int(roof_coords[:, 1].min())
        r_ymax = int(roof_coords[:, 1].max())
        hmap = np.full((w, d), -1, dtype=np.int32)
        for rx, ry, rz in roof_coords:
            if ry > hmap[rx, rz]:
                hmap[rx, rz] = int(ry)
        r_fp = hmap >= 0
        top_mask = hmap == r_ymax
        top_count = int(np.sum(top_mask))
        top_pts = np.argwhere(top_mask)

        # Compute roof perimeter of active roof mask to tell perimeter parapets apart from interior peaks
        r_perim = np.zeros_like(r_fp)
        for x in range(w):
            for z in range(d):
                if not r_fp[x, z]:
                    continue
                if x == 0 or x == w - 1 or z == 0 or z == d - 1 or not (r_fp[x - 1, z] and r_fp[x + 1, z] and r_fp[x, z - 1] and r_fp[x, z + 1]):
                    r_perim[x, z] = True

        on_perim_cnt = int(np.sum(top_mask & r_perim))
        on_perim_frac = on_perim_cnt / max(1, top_count)

        rx0, rx1 = int(roof_coords[:, 0].min()), int(roof_coords[:, 0].max())
        rz0, rz1 = int(roof_coords[:, 2].min()), int(roof_coords[:, 2].max())
        # Count distinct columns strictly above base layer on each opposite extreme roof face
        x0_high = int(np.sum(hmap[rx0, :] > r_ymin))
        x1_high = int(np.sum(hmap[rx1, :] > r_ymin))
        z0_high = int(np.sum(hmap[:, rz0] > r_ymin))
        z1_high = int(np.sum(hmap[:, rz1] > r_ymin))
        edge_x_elevated = (x0_high >= 1 and x1_high >= 1) and (z0_high == 0 and z1_high == 0)
        edge_z_elevated = (z0_high >= 1 and z1_high >= 1) and (x0_high == 0 and x1_high == 0)

        if r_ymax == r_ymin and top_count >= 4:
            roof_pred = "flat_parapet"
        elif (r_ymax - r_ymin) == 1 and top_count >= 4 and on_perim_frac >= 0.55:
            parities = {(int(px) + int(pz)) % 2 for px, pz in top_pts}
            adj_same = 0
            for px, pz in top_pts:
                if (px + 1 < w and top_mask[px + 1, pz]) or (pz + 1 < d and top_mask[px, pz + 1]):
                    adj_same += 1
            if len(parities) == 1 or adj_same <= max(1, len(top_pts) // 4):
                roof_pred = "crenellated"
            else:
                roof_pred = "flat_parapet"
        elif edge_x_elevated:
            roof_pred = "gable_z"
        elif edge_z_elevated:
            roof_pred = "gable_x"
        elif (r_ymax - r_ymin) >= 1 and on_perim_frac < 0.45:
            # Interior peak / hip slopes on both axes (including 1-step courtyard pyramids)
            roof_pred = "pyramid"
        else:
            # Ambiguous gable / noisy multi-height edges: compare opposite edge elevation bias
            edge_x_max = int(np.max(hmap[rx0, :])) >= r_ymax and int(np.max(hmap[rx1, :])) >= r_ymax
            edge_z_max = int(np.max(hmap[:, rz0])) >= r_ymax and int(np.max(hmap[:, rz1])) >= r_ymax
            if edge_x_max and not edge_z_max:
                roof_pred = "gable_z"
            elif edge_z_max and not edge_x_max:
                roof_pred = "gable_x"
            elif edge_x_max and edge_z_max and len(top_pts) > 0:
                span_x = int(top_pts[:, 0].max() - top_pts[:, 0].min() + 1)
                span_z = int(top_pts[:, 1].max() - top_pts[:, 1].min() + 1)
                roof_pred = "gable_x" if span_z > span_x else "gable_z"
            elif (r_ymax - r_ymin) <= 1:
                roof_pred = "flat_parapet"
            else:
                roof_pred = "pyramid"

    # 4. Attachment classification
    if fp_pred == "open_pavilion":
        decor_y1 = int(np.sum(trimmed[:, 1, :] == int(SemanticRole.DECOR))) if h > 1 else 0
        att_pred = "porch" if decor_y1 >= 3 else "none"
    elif fp_pred == "arch_span":
        mid_x = w // 2
        has_mid_pier = (
            h > 1
            and (int(trimmed[mid_x, 0, 0]) == int(SemanticRole.FOUNDATION) or int(trimmed[mid_x, 1, 0]) == int(SemanticRole.PILLAR))
        )
        att_pred = "porch" if has_mid_pier else "none"
    else:
        roof_y0 = int(roof_coords[:, 1].min()) if len(roof_coords) > 0 else h - 2
        has_chimney = bool(h > roof_y0 + 1 and np.any(trimmed[:, roof_y0 + 1 :, :] == int(SemanticRole.PILLAR)))
        if has_chimney:
            att_pred = "chimney"
        elif detected_porch_apron:
            att_pred = "porch"
        elif detected_side_wing:
            att_pred = "side_wing"
        else:
            att_pred = "none"

    return {
        "footprint_type": fp_pred,
        "roof_style": roof_pred,
        "floors": floors_pred,
        "attachment": att_pred,
        "shape": [w, h, d],
    }


def check_conditioning_adherence(
    role_grid: np.ndarray,
    spec: CompositionalSpec,
    *,
    dim_tol: int = 2,
) -> Dict[str, Any]:
    """Evaluate individual factor conditioning accuracy directly on SemanticRole grid."""
    pred = classify_conditioning_factors(role_grid)
    pw, ph, pd = pred["shape"]

    footprint_match = pred["footprint_type"] == spec.footprint_type
    # Note: open_pavilion/enclosed check roof_style directly; arch_span always uses flat_parapet or crenellated
    roof_match = pred["roof_style"] == spec.roof_style
    floors_match = int(pred["floors"]) == int(spec.floors)
    attachment_match = pred["attachment"] == spec.attachment
    dims_match = (
        pw > 0
        and pw <= spec.grid_size
        and ph <= spec.grid_size
        and pd <= spec.grid_size
        and abs(pw - spec.width) <= dim_tol
        and abs(ph - spec.height) <= dim_tol
        and abs(pd - spec.depth) <= dim_tol
    )
    core_match = footprint_match and roof_match and floors_match and dims_match
    strict_match = core_match and attachment_match

    return {
        "predicted": pred,
        "footprint_match": footprint_match,
        "roof_match": roof_match,
        "floors_match": floors_match,
        "attachment_match": attachment_match,
        "dims_match": dims_match,
        "all_core_factors_match": core_match,
        "all_factors_strict_match": strict_match,
    }


def compute_semantic_prediction_metrics(
    pred_roles: np.ndarray,
    spec: CompositionalSpec,
    target_roles: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute raw SemanticRole quality BEFORE deterministic realization into CanonicalStructure."""
    trimmed = _trim_role_bbox(pred_roles)
    w, h, d = trimmed.shape
    non_air = int(np.sum(pred_roles != int(SemanticRole.AIR)))
    grounded_frac = _semantic_grounded_fraction(pred_roles)
    floating_frac = 1.0 - grounded_frac if non_air > 0 else 1.0
    cond_check = check_conditioning_adherence(pred_roles, spec)

    out: Dict[str, Any] = {
        "non_air_blocks": non_air,
        "empty_prediction": non_air == 0,
        "semantic_shape": [w, h, d] if non_air > 0 else [0, 0, 0],
        "semantic_grounded_fraction": round(grounded_frac, 4),
        "semantic_floating_voxel_rate": round(floating_frac, 4),
        "conditioning": cond_check,
    }

    if target_roles is not None:
        fg_p = pred_roles != int(SemanticRole.AIR)
        fg_t = target_roles != int(SemanticRole.AIR)
        inter_occ = int(np.sum(fg_p & fg_t))
        union_occ = int(np.sum(fg_p | fg_t))
        fg_occ_iou = inter_occ / max(1, union_occ)
        fg_role_acc = (
            float(np.mean(pred_roles[fg_t] == target_roles[fg_t])) if np.any(fg_t) else 0.0
        )
        # Strict foreground role IoU (matching position AND exact SemanticRole over union)
        inter_role = int(np.sum(fg_p & fg_t & (pred_roles == target_roles)))
        fg_role_iou = inter_role / max(1, union_occ)

        # D4-invariant IoU vs ground truth target
        d4_occ_iou, d4_role_iou = _best_d4_role_similarity(pred_roles, target_roles)
        out.update(
            {
                "semantic_fg_occ_iou": round(fg_occ_iou, 4),
                "semantic_fg_role_acc": round(fg_role_acc, 4),
                "semantic_fg_role_iou": round(fg_role_iou, 4),
                "semantic_d4_occ_iou": d4_occ_iou,
                "semantic_d4_role_iou": d4_role_iou,
            }
        )
    return out


def spec_adherence_metrics(role_grid: np.ndarray, spec: CompositionalSpec) -> Dict[str, Any]:
    """Check whether predicted blueprint respects requested footprint dimensions and role grammar."""
    trimmed = _trim_role_bbox(role_grid)
    w, h, d = trimmed.shape
    non_air = int(np.sum(trimmed != int(SemanticRole.AIR)))

    fits_bounds = w <= spec.width and h <= spec.height and d <= spec.depth
    height_ratio = h / max(1, spec.height)
    area_ratio = (w * d) / max(1, spec.width * spec.depth)

    has_foundation = bool(np.any(trimmed == int(SemanticRole.FOUNDATION)))
    has_wall = bool(np.any(trimmed == int(SemanticRole.WALL)))
    has_roof = bool(np.any(trimmed == int(SemanticRole.ROOF)))
    has_door = bool(np.any(trimmed == int(SemanticRole.DOOR)))
    has_floor = bool(np.any(trimmed == int(SemanticRole.FLOOR)))

    if spec.profile == "enclosed_building":
        grammar_ok = has_foundation and has_wall and has_roof and has_door
    elif spec.profile == "open_pavilion":
        grammar_ok = has_roof and has_floor
    else:
        grammar_ok = has_floor and has_foundation

    cond = check_conditioning_adherence(role_grid, spec)
    return {
        "actual_shape": [w, h, d],
        "target_shape": [spec.width, spec.height, spec.depth],
        "non_air_blocks": non_air,
        "fits_bounds": fits_bounds,
        "height_ratio": round(height_ratio, 4),
        "footprint_area_ratio": round(area_ratio, 4),
        "grammar_roles_present": grammar_ok,
        "conditioning": cond,
    }


def diagnose_generalization(
    specs_and_preds: Sequence[Tuple[CompositionalSpec, np.ndarray]],
    train_roles: Sequence[np.ndarray],
    *,
    copy_threshold: float = 0.90,
    ground_truth_roles: Optional[Sequence[np.ndarray]] = None,
) -> Dict[str, Any]:
    """Aggregate memorization, per-factor conditioning, and semantic metrics across a batch."""
    if not specs_and_preds:
        return {"count": 0}

    nn_occ: List[float] = []
    nn_role: List[float] = []
    fit_flags: List[float] = []
    grammar_flags: List[float] = []
    fp_flags: List[float] = []
    roof_flags: List[float] = []
    floor_flags: List[float] = []
    att_flags: List[float] = []
    dim_flags: List[float] = []
    core_flags: List[float] = []
    strict_flags: List[float] = []
    sem_grounded: List[float] = []
    sem_occ_ious: List[float] = []
    sem_role_accs: List[float] = []
    sem_role_ious: List[float] = []
    trimmed_preds: List[np.ndarray] = []

    for idx, (spec, pred_grid) in enumerate(specs_and_preds):
        nn = nearest_neighbor_d4_similarity(pred_grid, train_roles)
        adh = spec_adherence_metrics(pred_grid, spec)
        gt = ground_truth_roles[idx] if ground_truth_roles is not None and idx < len(ground_truth_roles) else None
        sem = compute_semantic_prediction_metrics(pred_grid, spec, target_roles=gt)

        cond = adh["conditioning"]
        nn_occ.append(nn["max_nn_d4_occ_iou"])
        nn_role.append(nn["max_nn_d4_role_iou"])
        fit_flags.append(1.0 if adh["fits_bounds"] else 0.0)
        grammar_flags.append(1.0 if adh["grammar_roles_present"] else 0.0)
        fp_flags.append(1.0 if cond["footprint_match"] else 0.0)
        roof_flags.append(1.0 if cond["roof_match"] else 0.0)
        floor_flags.append(1.0 if cond["floors_match"] else 0.0)
        att_flags.append(1.0 if cond["attachment_match"] else 0.0)
        dim_flags.append(1.0 if cond["dims_match"] else 0.0)
        core_flags.append(1.0 if cond["all_core_factors_match"] else 0.0)
        strict_flags.append(1.0 if cond["all_factors_strict_match"] else 0.0)
        sem_grounded.append(sem["semantic_grounded_fraction"])
        if "semantic_fg_occ_iou" in sem:
            sem_occ_ious.append(sem["semantic_fg_occ_iou"])
            sem_role_accs.append(sem["semantic_fg_role_acc"])
            sem_role_ious.append(sem["semantic_fg_role_iou"])
        trimmed_preds.append(_trim_role_bbox(pred_grid))

    n = len(specs_and_preds)
    copy_rate = sum(1 for x in nn_role if x >= copy_threshold) / n

    pair_sims: List[float] = []
    for i in range(len(trimmed_preds)):
        for j in range(i + 1, len(trimmed_preds)):
            _, r_iou = _best_d4_role_similarity(trimmed_preds[i], trimmed_preds[j])
            pair_sims.append(r_iou)
    diversity = 1.0 - (sum(pair_sims) / len(pair_sims)) if pair_sims else 1.0

    out: Dict[str, Any] = {
        "count": n,
        "mean_nn_d4_occ_iou": round(sum(nn_occ) / n, 4),
        "mean_nn_d4_role_iou": round(sum(nn_role) / n, 4),
        "max_nn_d4_role_iou": round(max(nn_role), 4),
        "memorization_copy_rate": round(copy_rate, 4),
        "spec_bounds_adherence_rate": round(sum(fit_flags) / n, 4),
        "spec_grammar_adherence_rate": round(sum(grammar_flags) / n, 4),
        "conditioning_accuracy": {
            "footprint_acc": round(sum(fp_flags) / n, 4),
            "roof_acc": round(sum(roof_flags) / n, 4),
            "floors_acc": round(sum(floor_flags) / n, 4),
            "attachment_acc": round(sum(att_flags) / n, 4),
            "dims_acc": round(sum(dim_flags) / n, 4),
            "all_core_factors_acc": round(sum(core_flags) / n, 4),
            "all_factors_strict_acc": round(sum(strict_flags) / n, 4),
        },
        "semantic_prediction_metrics": {
            "mean_grounded_fraction": round(sum(sem_grounded) / n, 4),
            "mean_floating_voxel_rate": round(1.0 - (sum(sem_grounded) / n), 4),
        },
        "inter_sample_diversity": round(diversity, 4),
    }
    if sem_occ_ious:
        out["semantic_prediction_metrics"].update(
            {
                "mean_fg_occ_iou": round(sum(sem_occ_ious) / len(sem_occ_ious), 4),
                "mean_fg_role_acc": round(sum(sem_role_accs) / len(sem_role_accs), 4),
                "mean_fg_role_iou": round(sum(sem_role_ious) / len(sem_role_ious), 4),
            }
        )
    return out


_REPORTED_ROLES: Tuple[Tuple[int, str], ...] = (
    (int(SemanticRole.FOUNDATION), "FOUNDATION"),
    (int(SemanticRole.FLOOR), "FLOOR"),
    (int(SemanticRole.WALL), "WALL"),
    (int(SemanticRole.PILLAR), "PILLAR"),
    (int(SemanticRole.ROOF), "ROOF"),
    (int(SemanticRole.WINDOW), "WINDOW"),
    (int(SemanticRole.DOOR), "DOOR"),
    (int(SemanticRole.STAIR), "STAIR"),
    (int(SemanticRole.DECOR), "DECOR"),
)


def compute_per_role_metrics(
    preds: Sequence[np.ndarray],
    targets: Sequence[np.ndarray],
) -> Dict[str, Dict[str, Any]]:
    """Compute dataset-level precision, recall, and IoU for every key SemanticRole."""
    tp: Dict[int, int] = {r_id: 0 for r_id, _ in _REPORTED_ROLES}
    fp: Dict[int, int] = {r_id: 0 for r_id, _ in _REPORTED_ROLES}
    fn: Dict[int, int] = {r_id: 0 for r_id, _ in _REPORTED_ROLES}

    paired_door_voxels = 0
    total_door_voxels = 0

    for pred, tgt in zip(preds, targets):
        for r_id, _ in _REPORTED_ROLES:
            pm = pred == r_id
            tm = tgt == r_id
            tp[r_id] += int(np.sum(pm & tm))
            fp[r_id] += int(np.sum(pm & (~tm)))
            fn[r_id] += int(np.sum((~pm) & tm))

        # Check semantic door-pair integrity directly on predicted role grid (pre-realizer)
        d_coords = np.argwhere(pred == int(SemanticRole.DOOR))
        total_door_voxels += len(d_coords)
        h = pred.shape[1]
        for x, y, z in d_coords:
            has_up = (y + 1 < h) and int(pred[x, y + 1, z]) == int(SemanticRole.DOOR)
            has_dn = (y - 1 >= 0) and int(pred[x, y - 1, z]) == int(SemanticRole.DOOR)
            if has_up or has_dn:
                paired_door_voxels += 1

    out: Dict[str, Dict[str, Any]] = {}
    for r_id, name in _REPORTED_ROLES:
        t_p = tp[r_id]
        f_p = fp[r_id]
        f_n = fn[r_id]
        prec = t_p / (t_p + f_p) if (t_p + f_p) > 0 else 0.0
        rec = t_p / (t_p + f_n) if (t_p + f_n) > 0 else 0.0
        iou = t_p / (t_p + f_p + f_n) if (t_p + f_p + f_n) > 0 else 0.0
        out[name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "iou": round(iou, 4),
            "gt_voxels": t_p + f_n,
            "pred_voxels": t_p + f_p,
        }
    out["_door_pair_integrity"] = {
        "paired_door_voxel_ratio": round(paired_door_voxels / max(1, total_door_voxels), 4)
        if total_door_voxels > 0
        else 0.0,
        "total_pred_door_voxels": total_door_voxels,
    }
    return out


def _extract_6cc_components(mask: np.ndarray) -> List[List[Tuple[int, int, int]]]:
    """Return 6-connected components of True voxels in a 3D boolean grid."""
    gx, gy, gz = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    comps: List[List[Tuple[int, int, int]]] = []
    coords = np.argwhere(mask)
    for cx, cy, cz in coords:
        sx, sy, sz = int(cx), int(cy), int(cz)
        if visited[sx, sy, sz]:
            continue
        q: deque[Tuple[int, int, int]] = deque([(sx, sy, sz)])
        visited[sx, sy, sz] = True
        pts: List[Tuple[int, int, int]] = []
        while q:
            x, y, z = q.popleft()
            pts.append((x, y, z))
            for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                nx, ny, nz = x + dx, y + dy, z + dz
                if 0 <= nx < gx and 0 <= ny < gy and 0 <= nz < gz and mask[nx, ny, nz] and not visited[nx, ny, nz]:
                    visited[nx, ny, nz] = True
                    q.append((nx, ny, nz))
        comps.append(pts)
    return comps


def _extract_horiz_4cc_components_2d(mask2d: np.ndarray) -> List[List[Tuple[int, int]]]:
    """Return 4-connected components on a 2D (X, Z) slice."""
    gx, gz = mask2d.shape
    visited = np.zeros_like(mask2d, dtype=bool)
    comps: List[List[Tuple[int, int]]] = []
    for cx, cz in np.argwhere(mask2d):
        sx, sz = int(cx), int(cz)
        if visited[sx, sz]:
            continue
        q: deque[Tuple[int, int]] = deque([(sx, sz)])
        visited[sx, sz] = True
        pts: List[Tuple[int, int]] = []
        while q:
            x, z = q.popleft()
            pts.append((x, z))
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, nz = x + dx, z + dz
                if 0 <= nx < gx and 0 <= nz < gz and mask2d[nx, nz] and not visited[nx, nz]:
                    visited[nx, nz] = True
                    q.append((nx, nz))
        comps.append(pts)
    return comps


def compute_opening_component_metrics(
    preds: Sequence[np.ndarray],
    specs: Sequence[CompositionalSpec],
    targets: Optional[Sequence[np.ndarray]] = None,
) -> Dict[str, Any]:
    """Evaluate frozen component-level door & discrete window placement metrics pre-realizer."""
    r_air = int(SemanticRole.AIR)
    r_found = int(SemanticRole.FOUNDATION)
    r_floor = int(SemanticRole.FLOOR)
    r_wall = int(SemanticRole.WALL)
    r_pillar = int(SemanticRole.PILLAR)
    r_win = int(SemanticRole.WINDOW)
    r_door = int(SemanticRole.DOOR)
    r_stair = int(SemanticRole.STAIR)
    r_roof = int(SemanticRole.ROOF)
    r_decor = int(SemanticRole.DECOR)

    wall_set = {r_wall, r_pillar, r_win, r_door}
    frame_v_set = {r_found, r_floor, r_wall, r_pillar, r_roof}
    support_below_set = {r_found, r_floor, r_wall, r_pillar, r_stair}
    passable_set = {r_air, r_stair, r_decor}

    enclosed_count = 0
    enclosed_with_door = 0
    enclosed_exact_door_buildings = 0
    enclosed_accessible_door_buildings = 0
    total_door_comps = 0
    valid_1x2x1_door_comps = 0
    accessible_door_comps = 0
    broken_1x1x1_doors = 0
    malformed_other_doors = 0

    enclosed_with_windows = 0
    total_pred_win_voxels = 0
    total_gt_win_voxels = 0
    win_ribbon_voxels = 0
    total_win_2d_comps = 0
    discrete_win_2d_comps = 0
    framed_win_voxels = 0
    pier_separated_pairs = 0
    total_adjacent_line_pairs = 0
    cadence_consistent_runs = 0
    legitimate_win_runs = 0
    total_win_runs = 0
    sym_matched_wins = 0
    sym_eval_wins = 0
    enclosed_legit_window_buildings = 0

    def _passable(grid: np.ndarray, x: int, y: int, z: int) -> bool:
        g = grid.shape[0]
        if not (0 <= x < g and 0 <= y < g and 0 <= z < g):
            return True
        return int(grid[x, y, z]) in passable_set

    def _walkable_below(grid: np.ndarray, x: int, y_below: int, z: int) -> bool:
        g = grid.shape[0]
        if not (0 <= x < g and 0 <= z < g):
            return y_below == 0
        if y_below < 0:
            return True
        val = int(grid[x, y_below, z])
        if y_below == 0 and val == r_air:
            return True
        return val in support_below_set

    def _has_interior_support(grid: np.ndarray, x: int, y_below: int, z: int) -> bool:
        g = grid.shape[0]
        if not (0 <= x < g and 0 <= y_below < g and 0 <= z < g):
            return False
        return int(grid[x, y_below, z]) in (r_found, r_floor, r_stair)

    for idx, (pred, spec) in enumerate(zip(preds, specs)):
        tgt = targets[idx] if targets is not None and idx < len(targets) else None
        if spec.profile != "enclosed_building":
            continue
        enclosed_count += 1
        g = pred.shape[0]

        # ---- Door component audit ----
        d_mask = pred == r_door
        if d_mask.any():
            enclosed_with_door += 1
        d_comps = _extract_6cc_components(d_mask)
        total_door_comps += len(d_comps)
        all_doors_valid = len(d_comps) > 0
        has_accessible_door = False

        for pts in d_comps:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            zs = [p[2] for p in pts]
            dx = max(xs) - min(xs) + 1
            dy = max(ys) - min(ys) + 1
            dz = max(zs) - min(zs) + 1
            if len(pts) == 2 and dx == 1 and dy == 2 and dz == 1:
                x0, y0, z0 = xs[0], min(ys), zs[0]
                grounded = y0 - 1 >= 0 and int(pred[x0, y0 - 1, z0]) in support_below_set
                lintel_ok = y0 + 2 < g and int(pred[x0, y0 + 2, z0]) != r_air
                if grounded:
                    valid_1x2x1_door_comps += 1
                    # Check functional passage along X (jambs Z) or along Z (jambs X)
                    x_pass = (
                        _passable(pred, x0 - 1, y0, z0)
                        and _passable(pred, x0 - 1, y0 + 1, z0)
                        and _passable(pred, x0 + 1, y0, z0)
                        and _passable(pred, x0 + 1, y0 + 1, z0)
                        and _walkable_below(pred, x0 - 1, y0 - 1, z0)
                        and _walkable_below(pred, x0 + 1, y0 - 1, z0)
                        and (_has_interior_support(pred, x0 - 1, y0 - 1, z0) or _has_interior_support(pred, x0 + 1, y0 - 1, z0))
                    )
                    x_jamb = (
                        z0 - 1 >= 0
                        and z0 + 1 < g
                        and int(pred[x0, y0, z0 - 1]) in (r_wall, r_pillar, r_win)
                        and int(pred[x0, y0, z0 + 1]) in (r_wall, r_pillar, r_win)
                    )
                    z_pass = (
                        _passable(pred, x0, y0, z0 - 1)
                        and _passable(pred, x0, y0 + 1, z0 - 1)
                        and _passable(pred, x0, y0, z0 + 1)
                        and _passable(pred, x0, y0 + 1, z0 + 1)
                        and _walkable_below(pred, x0, y0 - 1, z0 - 1)
                        and _walkable_below(pred, x0, y0 - 1, z0 + 1)
                        and (_has_interior_support(pred, x0, y0 - 1, z0 - 1) or _has_interior_support(pred, x0, y0 - 1, z0 + 1))
                    )
                    z_jamb = (
                        x0 - 1 >= 0
                        and x0 + 1 < g
                        and int(pred[x0 - 1, y0, z0]) in (r_wall, r_pillar, r_win)
                        and int(pred[x0 + 1, y0, z0]) in (r_wall, r_pillar, r_win)
                    )
                    if lintel_ok and ((x_pass and x_jamb) or (z_pass and z_jamb)):
                        accessible_door_comps += 1
                        has_accessible_door = True
                else:
                    all_doors_valid = False
                    malformed_other_doors += 1
            elif len(pts) == 1:
                all_doors_valid = False
                broken_1x1x1_doors += 1
            else:
                all_doors_valid = False
                malformed_other_doors += 1

        if all_doors_valid:
            enclosed_exact_door_buildings += 1
        if has_accessible_door:
            enclosed_accessible_door_buildings += 1

        # ---- Window component & cadence audit ----
        w_mask = pred == r_win
        if tgt is not None:
            total_gt_win_voxels += int(np.sum(tgt == r_win))
        w_cnt = int(np.sum(w_mask))
        total_pred_win_voxels += w_cnt
        if w_cnt > 0:
            enclosed_with_windows += 1

        # 4-adjacent horizontal touching & framing
        for wx, wy, wz in np.argwhere(w_mask):
            x, y, z = int(wx), int(wy), int(wz)
            touching = any(
                0 <= x + dx < g and 0 <= z + dz < g and w_mask[x + dx, y, z + dz]
                for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1))
            )
            if touching:
                win_ribbon_voxels += 1
            v_framed = (
                y - 1 >= 0
                and y + 1 < g
                and int(pred[x, y - 1, z]) in frame_v_set
                and int(pred[x, y + 1, z]) in frame_v_set
            )
            h_wall_nbrs = sum(
                1
                for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1))
                if 0 <= x + dx < g and 0 <= z + dz < g and int(pred[x + dx, y, z + dz]) in wall_set
            )
            if v_framed and h_wall_nbrs >= 2:
                framed_win_voxels += 1

        for y in range(g):
            comps_2d = _extract_horiz_4cc_components_2d(w_mask[:, y, :])
            total_win_2d_comps += len(comps_2d)
            discrete_win_2d_comps += sum(1 for c in comps_2d if len(c) == 1)

        # Linear wall-run spacing, cadence, symmetry, and valid multi-arrangement rate
        bldg_has_runs = False
        bldg_all_runs_legit = True
        for y in range(1, g - 1):
            for axis in (0, 2):
                for fixed_c in range(g):
                    line = [int(pred[i, y, fixed_c]) if axis == 0 else int(pred[fixed_c, y, i]) for i in range(g)]
                    # Extract maximal contiguous segments of wall_set of length >= 3
                    p = 0
                    while p < g:
                        if line[p] not in wall_set:
                            p += 1
                            continue
                        q = p
                        while q < g and line[q] in wall_set:
                            q += 1
                        seg_len = q - p
                        w_pos = [i for i in range(p, q) if line[i] == r_win]
                        if seg_len >= 5 and w_pos:
                            bldg_has_runs = True
                            total_win_runs += 1
                            # Symmetry check across segment [p, q-1] (ignoring positions whose mirror is DOOR)
                            for wp in w_pos:
                                mir = (p + q - 1) - wp
                                if line[mir] != r_door:
                                    sym_eval_wins += 1
                                    if line[mir] == r_win:
                                        sym_matched_wins += 1

                            diffs = [w_pos[k + 1] - w_pos[k] for k in range(len(w_pos) - 1)]
                            if diffs:
                                total_adjacent_line_pairs += len(diffs)
                                pier_separated_pairs += sum(1 for d_step in diffs if d_step >= 2)

                            # Split contiguous wall sub-runs across DOOR positions for arithmetic stride check
                            sub_groups: List[List[int]] = []
                            cur_g: List[int] = []
                            for i in range(p, q):
                                if line[i] == r_door:
                                    if cur_g:
                                        sub_groups.append(cur_g)
                                        cur_g = []
                                elif line[i] == r_win:
                                    cur_g.append(i)
                            if cur_g:
                                sub_groups.append(cur_g)

                            all_framed = all(
                                (
                                    (int(pred[wp, y - 1, fixed_c]) in frame_v_set and int(pred[wp, y + 1, fixed_c]) in frame_v_set)
                                    if axis == 0
                                    else (int(pred[fixed_c, y - 1, wp]) in frame_v_set and int(pred[fixed_c, y + 1, wp]) in frame_v_set)
                                )
                                for wp in w_pos
                            )
                            no_touch = all(d_step >= 2 for d_step in diffs)
                            sub_cadence_ok = True
                            stride_ok = True
                            for sg in sub_groups:
                                if len(sg) >= 2:
                                    s_diffs = [sg[k + 1] - sg[k] for k in range(len(sg) - 1)]
                                    if min(s_diffs) < 2 or (max(s_diffs) - min(s_diffs)) > 1:
                                        sub_cadence_ok = False
                                    matches_s = any(
                                        all((pos - sg[0]) % s == 0 for pos in sg) for s in WINDOW_STRIDES
                                    )
                                    if not matches_s:
                                        stride_ok = False
                            if diffs and sub_cadence_ok and no_touch:
                                cadence_consistent_runs += 1
                            if no_touch and all_framed and (stride_ok or (sub_cadence_ok)):
                                legitimate_win_runs += 1
                            else:
                                bldg_all_runs_legit = False
                        p = q

        if bldg_has_runs and w_cnt > 0 and bldg_all_runs_legit:
            enclosed_legit_window_buildings += 1

    enc_n = max(1, enclosed_count)
    return {
        "enclosed_count": enclosed_count,
        "door": {
            "buildings_with_door": enclosed_with_door,
            "buildings_with_door_rate": round(enclosed_with_door / enc_n, 4),
            "exact_1x2x1_door_buildings": enclosed_exact_door_buildings,
            "exact_1x2x1_door_building_rate": round(enclosed_exact_door_buildings / enc_n, 4),
            "accessible_door_buildings": enclosed_accessible_door_buildings,
            "accessible_door_building_rate": round(enclosed_accessible_door_buildings / enc_n, 4),
            "total_door_components": total_door_comps,
            "valid_1x2x1_door_components": valid_1x2x1_door_comps,
            "valid_1x2x1_door_component_rate": round(valid_1x2x1_door_comps / max(1, total_door_comps), 4)
            if total_door_comps > 0
            else 0.0,
            "accessible_door_component_rate": round(accessible_door_comps / max(1, total_door_comps), 4)
            if total_door_comps > 0
            else 0.0,
            "broken_1x1x1_door_components": broken_1x1x1_doors,
            "malformed_other_door_components": malformed_other_doors,
        },
        "window": {
            "buildings_with_windows": enclosed_with_windows,
            "buildings_with_windows_rate": round(enclosed_with_windows / enc_n, 4),
            "total_pred_window_voxels": total_pred_win_voxels,
            "total_gt_window_voxels": total_gt_win_voxels,
            "window_ribbon_voxels": win_ribbon_voxels,
            "window_ribbon_voxel_rate": round(win_ribbon_voxels / max(1, total_pred_win_voxels), 4)
            if total_pred_win_voxels > 0
            else 0.0,
            "total_window_2d_components": total_win_2d_comps,
            "discrete_window_2d_components": discrete_win_2d_comps,
            "window_discrete_component_rate": round(discrete_win_2d_comps / max(1, total_win_2d_comps), 4)
            if total_win_2d_comps > 0
            else 0.0,
            "window_masonry_framed_rate": round(framed_win_voxels / max(1, total_pred_win_voxels), 4)
            if total_pred_win_voxels > 0
            else 0.0,
            "window_pier_separated_rate": round(pier_separated_pairs / max(1, total_adjacent_line_pairs), 4)
            if total_adjacent_line_pairs > 0
            else (1.0 if total_pred_win_voxels > 0 and win_ribbon_voxels == 0 else 0.0),
            "window_cadence_consistent_rate": round(cadence_consistent_runs / max(1, total_win_runs), 4)
            if total_win_runs > 0
            else 0.0,
            "window_wall_symmetry_score": round(sym_matched_wins / max(1, sym_eval_wins), 4)
            if sym_eval_wins > 0
            else 0.0,
            "window_legitimate_arrangement_rate": round(legitimate_win_runs / max(1, total_win_runs), 4)
            if total_win_runs > 0
            else 0.0,
            "enclosed_legit_window_buildings": enclosed_legit_window_buildings,
            "enclosed_legit_window_building_rate": round(enclosed_legit_window_buildings / enc_n, 4),
        },
    }


def _perimeter_2d(mask2d: np.ndarray) -> np.ndarray:
    gx, gz = mask2d.shape
    perim = np.zeros_like(mask2d)
    for x in range(gx):
        for z in range(gz):
            if not mask2d[x, z]:
                continue
            if x == 0 or x == gx - 1 or z == 0 or z == gz - 1:
                perim[x, z] = True
            elif not (mask2d[x - 1, z] and mask2d[x + 1, z] and mask2d[x, z - 1] and mask2d[x, z + 1]):
                perim[x, z] = True
    return perim


def predict_spatial_prior_baseline(
    spec: CompositionalSpec,
    *,
    prior_mode: str = "v1",
) -> np.ndarray:
    """Deterministic non-ML baseline built strictly from spec-derived spatial priors.

    - ``"v1"``: uses only Channel 0 (footprint) + Channel 1 (floor slabs), flat roof cap.
    - ``"arch_v2"``: also uses Channel 2 (roof envelope) + Channel 3 (attachment zone) without
      accessing ``spec.roof_style``, ``spec.attachment``, or ``spec.seed`` directly — isolating
      exact ML contribution (openings, stairs, decor, chimney resolution) above supplied priors.
    """
    if prior_mode not in PRIOR_CHANNELS_BY_MODE:
        raise ValueError(f"Unknown prior_mode={prior_mode!r}")
    priors = make_spec_spatial_priors(spec, prior_mode=prior_mode)
    fp_3d = priors[0] > 0.5
    floors_3d = priors[1] > 0.5
    g = spec.grid_size
    out = np.zeros((g, g, g), dtype=np.uint8)

    fp_2d = fp_3d[:, 0, :] if not np.all(floors_3d == 0) else fp_3d.any(axis=1)
    if not np.any(fp_2d):
        fp_2d = fp_3d.any(axis=1)

    perim = _perimeter_2d(fp_2d)

    if prior_mode == "arch_v2":
        roof_env = priors[2]
        att_zone = priors[3]
        out[floors_3d] = int(SemanticRole.FLOOR)

        if spec.footprint_type == "arch_span":
            w = min(spec.width, g)
            d = min(spec.depth, g)
            abut = max(2, w // 6)
            deck_ys = np.where(floors_3d.any(axis=(0, 2)))[0]
            dy = int(deck_ys[0]) if len(deck_ys) > 0 else 2
            for x in range(w):
                for z in range(d):
                    if x < abut or x >= w - abut:
                        for yy in range(dy):
                            out[x, yy, z] = int(SemanticRole.FOUNDATION if yy == 0 else SemanticRole.WALL)
                    out[x, dy, z] = int(SemanticRole.FLOOR)
            # Bridge rails / merlons directly from Channel 2 envelope
            out[(roof_env > 0.25) & (roof_env < 0.75)] = int(SemanticRole.WALL)
            out[roof_env >= 0.75] = int(SemanticRole.ROOF)
            if (att_zone[:, :dy, :] >= 0.9).any():
                # Porch pier hint under span center
                xs_p, ys_p, zs_p = np.where(att_zone >= 0.9)
                for px, py, pz in zip(xs_p, ys_p, zs_p):
                    if out[int(px), int(py), int(pz)] == 0:
                        out[int(px), int(py), int(pz)] = int(
                            SemanticRole.FOUNDATION if int(py) == 0 else SemanticRole.PILLAR
                        )
            return out

        roof_ys = np.where((roof_env > 0.5).any(axis=(0, 2)))[0]
        wall_top = int(roof_ys.min()) if len(roof_ys) > 0 else min(g - 1, max(3, spec.height - 1))

        out[:, 0, :][perim] = int(SemanticRole.FOUNDATION)
        if spec.footprint_type == "open_pavilion":
            xs, zs = np.where(perim)
            for px in (int(xs.min()), int(xs.max())):
                for pz in (int(zs.min()), int(zs.max())):
                    out[px, 1:wall_top, pz] = int(SemanticRole.PILLAR)
            out[roof_env >= 0.75] = int(SemanticRole.ROOF)
            return out

        # Enclosed building extruded strictly per active floor mask up to wall_top
        cur_fp = fp_2d.copy()
        for y in range(wall_top):
            if floors_3d[:, y, :].any():
                cur_fp = floors_3d[:, y, :].copy()
                if y == 0:
                    out[:, 0, :][cur_fp] = int(SemanticRole.FLOOR)
                    out[:, 0, :][_perimeter_2d(cur_fp)] = int(SemanticRole.FOUNDATION)
                    continue
            cur_perim = _perimeter_2d(cur_fp)
            if y >= 1:
                for x in range(g):
                    for z in range(g):
                        if cur_perim[x, z] and out[x, y, z] == 0:
                            out[x, y, z] = int(SemanticRole.WALL)

        # Roof strictly from Channel 2
        out[roof_env >= 0.75] = int(SemanticRole.ROOF)

        # Attachment hints from Channel 3 (porch >= 0.9 on y=0; side_wing >= 0.7 outside fp_2d)
        porch_pad = (att_zone[:, 0, :] >= 0.9) & (~fp_2d)
        if porch_pad.any():
            out[:, 0, :][porch_pad] = int(SemanticRole.FOUNDATION)

        wing_3d = (att_zone >= 0.7) & (~fp_3d)
        wing_2d = wing_3d.any(axis=1)
        if wing_2d.any() and (wing_3d[:, 1:, :].any()):
            w_ys = np.where(wing_3d.any(axis=(0, 2)))[0]
            w_top = int(w_ys.max())
            w_perim = _perimeter_2d(wing_2d)
            out[:, 0, :][wing_2d] = int(SemanticRole.FLOOR)
            out[:, 0, :][w_perim] = int(SemanticRole.FOUNDATION)
            for yy in range(1, w_top):
                for x in range(g):
                    for z in range(g):
                        if w_perim[x, z] and out[x, yy, z] == 0:
                            out[x, yy, z] = int(SemanticRole.WALL)
            out[:, w_top, :][wing_2d] = int(SemanticRole.ROOF)

        # Minimal centered ground door at smallest z
        for z in range(g):
            xs = [x for x in range(g) if perim[x, z]]
            if len(xs) >= 3:
                mx = xs[len(xs) // 2]
                out[mx, 1, z] = int(SemanticRole.DOOR)
                if 2 < wall_top:
                    out[mx, 2, z] = int(SemanticRole.DOOR)
                break
        return out

    # ---- Legacy "v1" prior baseline (footprint + floor planes only, flat roof cap) ----
    max_h = min(g - 1, max(3, spec.height - 1))
    out[floors_3d] = int(SemanticRole.FLOOR)
    if spec.footprint_type == "arch_span":
        w = min(spec.width, g)
        abut = max(2, w // 6)
        deck_ys = np.where(floors_3d.any(axis=(0, 2)))[0]
        dy = int(deck_ys[0]) if len(deck_ys) > 0 else 2
        for x in range(w):
            for z in range(min(spec.depth, g)):
                if x < abut or x >= w - abut:
                    for yy in range(dy):
                        out[x, yy, z] = int(SemanticRole.FOUNDATION if yy == 0 else SemanticRole.WALL)
                out[x, dy, z] = int(SemanticRole.FLOOR)
        return out

    out[:, 0, :][perim] = int(SemanticRole.FOUNDATION)
    if spec.footprint_type == "open_pavilion":
        xs, zs = np.where(perim)
        for px in (int(xs.min()), int(xs.max())):
            for pz in (int(zs.min()), int(zs.max())):
                out[px, 1:max_h, pz] = int(SemanticRole.PILLAR)
        out[:, max_h, :][fp_2d] = int(SemanticRole.ROOF)
        return out

    for y in range(1, max_h):
        for x in range(g):
            for z in range(g):
                if perim[x, z] and out[x, y, z] == 0:
                    out[x, y, z] = int(SemanticRole.WALL)
    out[:, max_h, :][fp_2d] = int(SemanticRole.ROOF)

    for z in range(g):
        xs = [x for x in range(g) if perim[x, z]]
        if len(xs) >= 3:
            mx = xs[len(xs) // 2]
            out[mx, 1, z] = int(SemanticRole.DOOR)
            out[mx, 2, z] = int(SemanticRole.DOOR)
            break
    return out


def evaluate_spatial_prior_baseline(
    eval_samples: Sequence[CompositionalSample],
    train_roles: Sequence[np.ndarray],
    *,
    prior_mode: str = "v1",
) -> Dict[str, Any]:
    """Evaluate deterministic baseline built solely from spec-derived spatial priors."""
    t0 = time.perf_counter()
    preds = [predict_spatial_prior_baseline(s.spec, prior_mode=prior_mode) for s in eval_samples]
    rep = evaluate_ml_blueprints(
        [(s.spec, p) for s, p in zip(eval_samples, preds)],
        train_roles,
        ground_truth_roles=[s.roles for s in eval_samples],
    )
    mode_name = (
        "deterministic_spatial_prior_baseline"
        if prior_mode == "v1"
        else f"deterministic_spatial_prior_{prior_mode}_baseline"
    )
    return {
        "mode": mode_name,
        "prior_mode": prior_mode,
        "eval_count": len(eval_samples),
        "eval_seconds": round(time.perf_counter() - t0, 3),
        "semantic_metrics": rep["semantic_metrics"],
        "conditioning_accuracy": rep["conditioning_accuracy"],
        "conditioning_counts": rep["conditioning_counts"],
        "opening_metrics": rep["opening_metrics"],
        "raw_metrics": rep["raw_metrics"],
        "raw_counts": rep["raw_counts"],
        "post_repair_metrics": rep["post_repair_metrics"],
        "post_repair_counts": rep["post_repair_counts"],
        "per_combo": rep["per_combo"],
        "nn_d4_role_iou": rep["generalization_diagnostics"]["mean_nn_d4_role_iou"],
        "memorization_copy_rate": rep["generalization_diagnostics"]["memorization_copy_rate"],
    }


def evaluate_ml_blueprints(
    specs_and_preds: Sequence[Tuple[CompositionalSpec, np.ndarray]],
    train_roles: Sequence[np.ndarray],
    *,
    theme_name: str = "oak_cobble",
    apply_repairs: bool = True,
    ground_truth_roles: Optional[Sequence[np.ndarray]] = None,
) -> Dict[str, Any]:
    """Run honest pre-realizer semantic audit, raw-vs-post-repair validation, replay, and OOD generalization audit."""
    rows: List[Dict[str, Any]] = []
    for idx, (spec, role_grid) in enumerate(specs_and_preds):
        gt = ground_truth_roles[idx] if ground_truth_roles is not None and idx < len(ground_truth_roles) else None
        sem = compute_semantic_prediction_metrics(role_grid, spec, target_roles=gt)

        raw_struct = realize_semantic_blueprint(
            role_grid,
            theme_name=theme_name,
            generator_mode="ml",
            generator_id=f"ml:{spec.footprint_type}",
            archetype=spec.footprint_type,
            profile=spec.profile,
        )
        raw_val = validate_structure(raw_struct, profile=spec.profile, strict_modern_export=True)
        raw_plan = plan_construction(
            raw_struct,
            feasibility_mode="survival",
            generator_mode="ml",
            generator_id="ml:blueprint",
            repair_applied=False,
        )
        raw_replay = verify_build_plan(raw_plan, raw_struct)

        post_struct = raw_struct
        post_val = raw_val
        post_replay = raw_replay
        repair_applied = False
        if apply_repairs and not raw_val.repair_proposal.is_empty():
            post_struct = raw_val.repair_proposal.apply(raw_struct)
            post_val = validate_structure(post_struct, profile=spec.profile, strict_modern_export=True)
            post_plan = plan_construction(
                post_struct,
                feasibility_mode="survival",
                generator_mode="ml",
                generator_id="ml:blueprint",
                repair_applied=True,
            )
            post_replay = verify_build_plan(post_plan, post_struct)
            repair_applied = True

        adh = spec_adherence_metrics(role_grid, spec)
        cond = adh["conditioning"]
        rows.append(
            {
                "idx": idx,
                "footprint": spec.footprint_type,
                "roof_style": spec.roof_style,
                "floors": spec.floors,
                "attachment": spec.attachment,
                "semantic": sem,
                "raw_tier1_pass": raw_val.tier1_passed,
                "raw_tier2_pass": raw_val.tier2_passed,
                "raw_physical_survival_feasible": raw_val.survival_feasible,
                "raw_quality_score": round(float(raw_val.tier3_scores.get("overall_quality", 0.0)), 4),
                "raw_replay_exact": raw_replay["exact_state_match"],
                "raw_conditioned_valid": bool(raw_val.tier2_passed and cond["all_core_factors_match"]),
                "repair_applied": repair_applied,
                "post_tier1_pass": post_val.tier1_passed,
                "post_tier2_pass": post_val.tier2_passed,
                "post_physical_survival_feasible": post_val.survival_feasible,
                "post_quality_score": round(float(post_val.tier3_scores.get("overall_quality", 0.0)), 4),
                "post_replay_exact": post_replay["exact_state_match"],
                "adherence": adh,
            }
        )

    total = len(rows)
    n = max(1, total)
    gen_diag = diagnose_generalization(
        specs_and_preds,
        train_roles,
        ground_truth_roles=ground_truth_roles,
    )
    sem_metrics = dict(gen_diag.get("semantic_prediction_metrics", {}))
    if ground_truth_roles is not None and len(ground_truth_roles) == len(specs_and_preds):
        per_role = compute_per_role_metrics(
            [p for _, p in specs_and_preds],
            list(ground_truth_roles),
        )
        sem_metrics["per_role"] = per_role

    opening_metrics = compute_opening_component_metrics(
        [p for _, p in specs_and_preds],
        [s for s, _ in specs_and_preds],
        targets=ground_truth_roles,
    )

    raw_t1_c = sum(1 for r in rows if r["raw_tier1_pass"])
    raw_t2_c = sum(1 for r in rows if r["raw_tier2_pass"])
    raw_ct2_c = sum(1 for r in rows if r["raw_conditioned_valid"])
    raw_surv_c = sum(1 for r in rows if r["raw_physical_survival_feasible"])
    raw_rep_c = sum(1 for r in rows if r["raw_replay_exact"])

    post_t1_c = sum(1 for r in rows if r["post_tier1_pass"])
    post_t2_c = sum(1 for r in rows if r["post_tier2_pass"])
    post_surv_c = sum(1 for r in rows if r["post_physical_survival_feasible"])
    post_rep_c = sum(1 for r in rows if r["post_replay_exact"])

    cond_counts = {
        "total": total,
        "footprint_match": sum(1 for r in rows if r["adherence"]["conditioning"]["footprint_match"]),
        "roof_match": sum(1 for r in rows if r["adherence"]["conditioning"]["roof_match"]),
        "floors_match": sum(1 for r in rows if r["adherence"]["conditioning"]["floors_match"]),
        "attachment_match": sum(1 for r in rows if r["adherence"]["conditioning"]["attachment_match"]),
        "dims_match": sum(1 for r in rows if r["adherence"]["conditioning"]["dims_match"]),
        "all_core_factors_match": sum(1 for r in rows if r["adherence"]["conditioning"]["all_core_factors_match"]),
        "all_factors_strict_match": sum(1 for r in rows if r["adherence"]["conditioning"]["all_factors_strict_match"]),
    }

    by_combo: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_combo[(str(r["footprint"]), str(r["roof_style"]), int(r["floors"]))].append(r)

    per_combo: Dict[str, Dict[str, Any]] = {}
    for fp, rf, fl in sorted(by_combo):
        items = by_combo[(fp, rf, fl)]
        cn = len(items)
        key = f"{fp}/{rf}/{fl}F"
        entry: Dict[str, Any] = {
            "count": cn,
            "raw_tier1_pass": sum(1 for r in items if r["raw_tier1_pass"]),
            "raw_tier1_rate": round(sum(1 for r in items if r["raw_tier1_pass"]) / cn, 4),
            "raw_tier2_pass": sum(1 for r in items if r["raw_tier2_pass"]),
            "raw_tier2_rate": round(sum(1 for r in items if r["raw_tier2_pass"]) / cn, 4),
            "raw_conditioned_tier2_pass": sum(1 for r in items if r["raw_conditioned_valid"]),
            "raw_conditioned_tier2_rate": round(sum(1 for r in items if r["raw_conditioned_valid"]) / cn, 4),
            "footprint_match": sum(1 for r in items if r["adherence"]["conditioning"]["footprint_match"]),
            "roof_match": sum(1 for r in items if r["adherence"]["conditioning"]["roof_match"]),
            "floors_match": sum(1 for r in items if r["adherence"]["conditioning"]["floors_match"]),
            "attachment_match": sum(1 for r in items if r["adherence"]["conditioning"]["attachment_match"]),
            "dims_match": sum(1 for r in items if r["adherence"]["conditioning"]["dims_match"]),
            "all_core_match": sum(1 for r in items if r["adherence"]["conditioning"]["all_core_factors_match"]),
            "all_strict_match": sum(1 for r in items if r["adherence"]["conditioning"]["all_factors_strict_match"]),
        }
        fg_ious = [r["semantic"]["semantic_fg_role_iou"] for r in items if "semantic_fg_role_iou" in r["semantic"]]
        if fg_ious:
            entry["mean_fg_role_iou"] = round(sum(fg_ious) / len(fg_ious), 4)
        per_combo[key] = entry

    return {
        "count": total,
        "semantic_metrics": sem_metrics,
        "opening_metrics": opening_metrics,
        "conditioning_accuracy": gen_diag.get("conditioning_accuracy", {}),
        "conditioning_counts": cond_counts,
        "raw_metrics": {
            "tier1_pass_rate": round(raw_t1_c / n, 4),
            "tier2_pass_rate": round(raw_t2_c / n, 4),
            "conditioned_tier2_pass_rate": round(raw_ct2_c / n, 4),
            "physical_survival_rate": round(raw_surv_c / n, 4),
            "replay_exact_rate": round(raw_rep_c / n, 4),
            "mean_quality_score": round(sum(r["raw_quality_score"] for r in rows) / n, 4),
        },
        "raw_counts": {
            "total": total,
            "tier1_pass": raw_t1_c,
            "tier2_pass": raw_t2_c,
            "conditioned_tier2_pass": raw_ct2_c,
            "physical_survival": raw_surv_c,
            "replay_exact": raw_rep_c,
        },
        "post_repair_metrics": {
            "tier1_pass_rate": round(post_t1_c / n, 4),
            "tier2_pass_rate": round(post_t2_c / n, 4),
            "physical_survival_rate": round(post_surv_c / n, 4),
            "replay_exact_rate": round(post_rep_c / n, 4),
            "mean_quality_score": round(sum(r["post_quality_score"] for r in rows) / n, 4),
        },
        "post_repair_counts": {
            "total": total,
            "tier1_pass": post_t1_c,
            "tier2_pass": post_t2_c,
            "physical_survival": post_surv_c,
            "replay_exact": post_rep_c,
        },
        "per_combo": per_combo,
        "generalization_diagnostics": gen_diag,
        "survival_feasibility_scope": "physical_placement_dependencies_only",
        "rows": rows,
    }


def _benchmark_single_step_cpu(model: torch.nn.Module, kind: str, grid_size: int = 24, batch_size: int = 4) -> Dict[str, Any]:
    """Measure one dry-run forward+backward CPU pass (no training loop) for resource planning."""
    model.train()
    cond_dim = int(getattr(model, "cond_dim", 21))
    cond = torch.randn(batch_size, cond_dim)
    bounds = torch.tensor([[13, 11, 13]] * batch_size, dtype=torch.float32)
    targets = torch.zeros((batch_size, grid_size, grid_size, grid_size), dtype=torch.long)
    targets[:, :12, 0, :12] = 1
    targets[:, :12, 1:5, :12] = 3

    t0 = time.perf_counter()
    if kind == "unet":
        logits = model(cond, bounds, grid_size=grid_size)
        loss = compute_blueprint_loss(logits, targets)["total"]
    elif kind == "refiner":
        retrieved = torch.zeros_like(targets)
        retrieved[:, :10, 0, :10] = 1
        logits = model(retrieved, cond, bounds)
        loss = compute_blueprint_loss(logits, targets)["total"]
    elif kind == "frontier":
        partial = torch.zeros_like(targets)
        partial[:, :10, 0, :10] = 1
        out = model(partial, cond, bounds)
        loss = compute_blueprint_loss(out["role_logits"], targets)["total"] + out["stop_logit"].pow(2).mean()
    else:
        raise ValueError(kind)
    loss.backward()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    model.zero_grad(set_to_none=True)

    return {
        "model": model.__class__.__name__,
        "parameters": count_parameters(model),
        "single_step_cpu_ms_b4": round(elapsed_ms, 2),
        "grid_size": grid_size,
    }


def format_ml_experiment_plan(
    *,
    grid_size: int = 24,
    seeds_per_combo: int = 2,
    seed: int = 42,
    measure_timing: bool = True,
) -> Dict[str, Any]:
    """Assemble the complete Phase 3 experimental plan, split audit, and CPU compute estimates."""
    splits = build_compositional_dataset(grid_size=grid_size, seeds_per_combo=seeds_per_combo, seed=seed)
    split_audit = verify_compositional_splits(splits)

    # Verify ground-truth synthetic blueprints pass deterministic realization & validation
    val_ood_gt = [(s.spec, s.roles) for s in splits["val_comp_ood"]]
    train_roles = [s.roles for s in splits["train"]]
    gt_audit = evaluate_ml_blueprints(val_ood_gt, train_roles, apply_repairs=False)

    unet = BlueprintUNet3D()
    refiner = RetrievalResidualRefiner()
    frontier = FrontierSpatialPolicy()

    candidates: List[Dict[str, Any]]
    if measure_timing:
        candidates = [
            _benchmark_single_step_cpu(unet, "unet", grid_size=grid_size, batch_size=4),
            _benchmark_single_step_cpu(refiner, "refiner", grid_size=grid_size, batch_size=4),
            _benchmark_single_step_cpu(frontier, "frontier", grid_size=grid_size, batch_size=4),
        ]
    else:
        candidates = [
            {"model": unet.__class__.__name__, "parameters": count_parameters(unet)},
            {"model": refiner.__class__.__name__, "parameters": count_parameters(refiner)},
            {"model": frontier.__class__.__name__, "parameters": count_parameters(frontier)},
        ]

    return {
        "hardware": {
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cpu_count": os.cpu_count(),
            "device": "cpu" if not torch.cuda.is_available() else torch.cuda.get_device_name(0),
        },
        "dataset_plan": split_audit,
        "val_comp_ood_ground_truth_audit": {
            "raw_metrics": gt_audit["raw_metrics"],
            "mean_nn_d4_role_iou_to_train": gt_audit["generalization_diagnostics"]["mean_nn_d4_role_iou"],
            "memorization_copy_rate": gt_audit["generalization_diagnostics"]["memorization_copy_rate"],
        },
        "candidates": candidates,
        "recommended_gates": {
            "overfit_1_struct_target_fg_iou": 0.95,
            "overfit_10_struct_target_fg_iou": 0.90,
            "val_comp_ood_raw_tier1_min": 0.90,
            "val_comp_ood_raw_tier2_min": 0.80,
            "val_comp_ood_max_nn_copy_rate": 0.15,
            "val_comp_ood_spec_adherence_min": 0.85,
        },
        "training_executed": False,
    }

"""Unit and dry-run smoke tests for Phase 3 ML experimental infrastructure."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from amb.ml import (
    BlueprintUNet3D,
    CompositionalSpec,
    FrontierSpatialPolicy,
    NUM_ROLES,
    RetrievalResidualRefiner,
    SPEC_COND_DIM,
    build_compositional_dataset,
    build_expanded_val_comp_ood,
    check_conditioning_adherence,
    compute_blueprint_loss,
    compute_blueprint_loss_v2,
    compute_frontier_mask,
    compute_per_role_metrics,
    count_parameters,
    diagnose_generalization,
    encode_compositional_spec,
    evaluate_ml_blueprints,
    evaluate_spatial_prior_baseline,
    evaluate_synthetic_retrieval_baseline,
    format_ml_experiment_plan,
    load_safe_checkpoint,
    make_overfit_subset,
    make_spec_spatial_priors,
    measure_seed_variation_stats,
    nearest_neighbor_d4_similarity,
    realize_semantic_blueprint,
    render_compositional_roles,
    rollout_frontier_policy,
    run_frontier_experiment,
    save_safe_checkpoint,
    verify_compositional_splits,
)
from amb.planner import plan_construction, verify_build_plan
from amb.schema import SemanticRole
from amb.validate import validate_structure


def test_compositional_dataset_splits_and_zero_leakage():
    ds = build_compositional_dataset(grid_size=24, seeds_per_combo=2, seed=42)
    audit = verify_compositional_splits(ds)

    assert audit["counts"]["train"] > 0
    assert audit["counts"]["val_id"] > 0
    assert audit["counts"]["val_comp_ood"] > 0
    assert audit["counts"]["test_comp_ood"] > 0
    assert audit["compositional_key_overlaps"]["train_vs_val_comp_ood"] == 0
    assert audit["compositional_key_overlaps"]["train_vs_test_comp_ood"] == 0
    assert audit["compositional_key_overlaps"]["val_comp_ood_vs_test_comp_ood"] == 0
    assert audit["d4_hash_overlaps"]["train_vs_val_id"] == 0
    assert audit["d4_hash_overlaps"]["train_vs_val_comp_ood"] == 0
    assert audit["d4_hash_overlaps"]["train_vs_test_comp_ood"] == 0
    assert audit["leakage_free"] is True


def test_overfit_subset_and_realizer_valid_replay():
    sub1 = make_overfit_subset(n=1)
    sub10 = make_overfit_subset(n=10)
    assert len(sub1) == 1
    assert len(sub10) == 10

    ds = build_compositional_dataset(grid_size=24, seeds_per_combo=1, seed=42)
    for sample in ds["val_comp_ood"][:4] + ds["train"][:4]:
        struct = realize_semantic_blueprint(
            sample.roles,
            theme_name="spruce_stonebrick",
            archetype=sample.spec.footprint_type,
            profile=sample.spec.profile,
        )
        rep = validate_structure(struct, profile=sample.spec.profile, strict_modern_export=True)
        assert rep.tier1_passed is True, rep.tier1_errors
        assert rep.tier2_passed is True, rep.tier2_errors
        assert rep.survival_feasible is True, rep.survival_issues

        plan = plan_construction(struct, feasibility_mode="survival", generator_mode="ml", generator_id="test")
        replay = verify_build_plan(plan, struct)
        assert replay["exact_state_match"] is True


def test_realizer_does_not_secretly_repair_defects():
    """Isolated 1-block floating door must remain invalid pre-repair (zero silent repairs)."""
    grid = np.zeros((7, 6, 7), dtype=np.uint8)
    grid[:, 0, :] = int(SemanticRole.FOUNDATION)
    grid[3, 3, 3] = int(SemanticRole.DOOR)  # floating 1-high door

    raw_struct = realize_semantic_blueprint(grid, crop_air=False)
    rep = validate_structure(raw_struct, profile="enclosed_building")
    assert rep.tier1_passed is False or rep.tier2_passed is False
    msgs = " ".join(rep.tier1_errors + rep.tier2_errors).lower()
    assert "door" in msgs or "floating" in msgs or "support" in msgs


def test_candidate_models_forward_backward_and_checkpoint_roundtrip(tmp_path: Path):
    torch.manual_seed(0)
    spec = CompositionalSpec("l_shape", "pyramid", 2, "porch", 13, 12, 13, "enclosed_building", seed=1, grid_size=16)
    cond = torch.from_numpy(encode_compositional_spec(spec)).unsqueeze(0)  # (1, SPEC_COND_DIM)
    assert cond.shape == (1, SPEC_COND_DIM)

    bounds = torch.tensor([[spec.width, spec.height, spec.depth]], dtype=torch.float32)
    target = torch.from_numpy(render_compositional_roles(spec)).long().unsqueeze(0)  # (1, 16, 16, 16)

    # Candidate A: BlueprintUNet3D
    unet = BlueprintUNet3D(base_channels=12)
    assert count_parameters(unet) > 0
    logits_a = unet(cond, bounds, grid_size=16)
    assert logits_a.shape == (1, NUM_ROLES, 16, 16, 16)
    loss_a = compute_blueprint_loss(logits_a, target)["total"]
    assert torch.isfinite(loss_a)
    loss_a.backward()

    # Candidate B: RetrievalResidualRefiner
    refiner = RetrievalResidualRefiner(base_channels=12)
    retrieved = target.clone()
    retrieved[:, :, 4:, :] = 0
    logits_b = refiner(retrieved, cond, bounds)
    assert logits_b.shape == (1, NUM_ROLES, 16, 16, 16)
    loss_b = compute_blueprint_loss(logits_b, target)["total"]
    assert torch.isfinite(loss_b)
    loss_b.backward()

    # Candidate C: FrontierSpatialPolicy + frontier mask enforcement
    policy = FrontierSpatialPolicy(channels=12)
    partial = torch.zeros_like(target)
    partial[:, 2:5, 0, 2:5] = int(SemanticRole.FOUNDATION)
    frontier = compute_frontier_mask(partial, bounds)
    assert frontier[0, 2, 0, 2].item() is False  # occupied must be illegal
    assert frontier[0, 2, 1, 2].item() is True   # directly above ground block is legal
    assert frontier[0, 2, 3, 2].item() is False  # floating cell is illegal

    out_c = policy(partial, cond, bounds, frontier_mask=frontier)
    assert out_c["place_logits"].shape == (1, 16, 16, 16)
    assert out_c["role_logits"].shape == (1, NUM_ROLES, 16, 16, 16)
    assert out_c["stop_logit"].shape == (1, 1)
    assert out_c["place_logits"][0, 2, 0, 2].item() <= -1e3
    loss_c = compute_blueprint_loss(out_c["role_logits"], target)["total"] + out_c["stop_logit"].pow(2).mean()
    assert torch.isfinite(loss_c)
    loss_c.backward()

    # SafeTensors checkpoint roundtrip
    ckpt_path = save_safe_checkpoint(unet, tmp_path / "unet.safetensors", metadata={"stage": "smoke"})
    unet_loaded = BlueprintUNet3D(base_channels=12)
    meta = load_safe_checkpoint(unet_loaded, ckpt_path)
    assert meta["model_class"] == "BlueprintUNet3D"
    with torch.no_grad():
        reloaded_logits = unet_loaded(cond, bounds, grid_size=16)
        assert torch.allclose(logits_a, reloaded_logits, atol=1e-5)


def test_memorization_and_generalization_diagnostics():
    ds = build_compositional_dataset(grid_size=24, seeds_per_combo=1, seed=42)
    train_roles = [s.roles for s in ds["train"]]

    # Exact rotated copy of a training build must flag nn_d4_role_iou == 1.0
    train_0 = ds["train"][0]
    rotated_copy = np.rot90(train_0.roles, k=2, axes=(0, 2)).copy()
    nn_copy = nearest_neighbor_d4_similarity(rotated_copy, train_roles)
    assert nn_copy["max_nn_d4_role_iou"] == 1.0

    # Novel OOD composition should score meaningfully lower than an exact copy
    ood_sample = ds["val_comp_ood"][0]
    diag = diagnose_generalization([(ood_sample.spec, ood_sample.roles)], train_roles)
    assert diag["max_nn_d4_role_iou"] < 0.90
    assert diag["memorization_copy_rate"] == 0.0

    eval_out = evaluate_ml_blueprints([(ood_sample.spec, ood_sample.roles)], train_roles)
    assert eval_out["raw_metrics"]["tier1_pass_rate"] == 1.0
    assert eval_out["raw_metrics"]["replay_exact_rate"] == 1.0


def test_format_ml_experiment_plan_runs_dry_without_training():
    plan = format_ml_experiment_plan(grid_size=16, seeds_per_combo=1, measure_timing=False)
    assert plan["training_executed"] is False
    assert plan["dataset_plan"]["leakage_free"] is True
    assert len(plan["candidates"]) == 3


def test_conditioning_classifiers_and_seed_variation():
    ds = build_compositional_dataset(grid_size=24, seeds_per_combo=5, seed=42)
    audit = verify_compositional_splits(ds)
    assert audit["leakage_free"] is True

    var_stats = measure_seed_variation_stats(ds["train"])
    assert var_stats["unique_d4_ratio"] >= 0.90
    assert var_stats["mean_within_combo_voxel_diversity"] > 0.15

    # Verify per-factor conditioning classifier self-consistency on ground truth
    eval_gt = ds["val_comp_ood"] + ds["train"][:20]
    fp_ok = 0
    roof_ok = 0
    fl_ok = 0
    dim_ok = 0
    for s in eval_gt:
        res = check_conditioning_adherence(s.roles, s.spec)
        fp_ok += int(res["footprint_match"])
        roof_ok += int(res["roof_match"])
        fl_ok += int(res["floors_match"])
        dim_ok += int(res["dims_match"])

    n = len(eval_gt)
    assert fp_ok / n >= 0.85
    assert roof_ok / n >= 0.85
    assert fl_ok / n >= 0.90
    assert dim_ok / n >= 0.90


def test_synthetic_retrieval_and_frontier_rollout_smoke():
    ds = build_compositional_dataset(grid_size=24, seeds_per_combo=1, seed=42)
    ret_rep = evaluate_synthetic_retrieval_baseline(ds["val_comp_ood"][:3], ds["train"])
    assert "coverage_rate" in ret_rep
    assert "overall_including_misses" in ret_rep

    sub1 = make_overfit_subset(n=1, grid_size=24)
    policy, tel = run_frontier_experiment(sub1, max_steps=2, max_seconds=15.0, batch_size=1)
    assert tel["steps_done"] == 2
    preds, r_info = rollout_frontier_policy(policy, sub1, max_steps=6, min_steps=2, batch_size=1)
    assert len(preds) == 1
    assert r_info["mean_steps"] >= 1
    assert np.any(preds[0] != 0)


def test_spatial_priors_no_seed_leak_expanded_val_and_loss_v2():
    # Spatial priors must depend ONLY on CompositionalSpec, never on spec.seed or target
    s1 = CompositionalSpec("l_shape", "pyramid", 2, "porch", 13, 12, 13, "enclosed_building", seed=1, grid_size=24)
    s2 = CompositionalSpec("l_shape", "pyramid", 2, "porch", 13, 12, 13, "enclosed_building", seed=9999, grid_size=24)
    p1 = make_spec_spatial_priors(s1)
    p2 = make_spec_spatial_priors(s2)
    assert p1.shape == (2, 24, 24, 24)
    assert np.array_equal(p1, p2)

    # Expanded val_comp_ood must contain 48 examples with zero D4 overlap vs train & frozen test
    ds = build_compositional_dataset(grid_size=24, seeds_per_combo=2, seed=42)
    exp48 = build_expanded_val_comp_ood(ds["train"], ds["test_comp_ood"], seeds_per_combo=4, grid_size=24, seed=142)
    assert len(exp48) == 48
    exp_hashes = {s.d4_hash for s in exp48}
    assert len(exp_hashes & {s.d4_hash for s in ds["train"]}) == 0
    assert len(exp_hashes & {s.d4_hash for s in ds["test_comp_ood"]}) == 0

    # Loss v2 + spatial-prior UNet & Refiner backward smoke
    cond = torch.from_numpy(encode_compositional_spec(s1)).unsqueeze(0)
    bounds = torch.tensor([[s1.width, s1.height, s1.depth]], dtype=torch.float32)
    priors = torch.from_numpy(p1).unsqueeze(0)
    target = torch.from_numpy(render_compositional_roles(s1)).long().unsqueeze(0)

    unet_sp = BlueprintUNet3D(base_channels=12, spatial_prior_channels=2)
    out_u = unet_sp(cond, bounds, grid_size=24, spatial_priors=priors)
    loss_u = compute_blueprint_loss_v2(out_u, target)
    assert torch.isfinite(loss_u["total"])
    loss_u["total"].backward()

    ref_sp = RetrievalResidualRefiner(base_channels=12, spatial_prior_channels=2)
    out_r = ref_sp(target, cond, bounds, spatial_priors=priors)
    loss_r = compute_blueprint_loss_v2(out_r, target)
    assert torch.isfinite(loss_r["total"])
    loss_r["total"].backward()

    # Deterministic spatial-prior baseline & per-role precision/recall/IoU check
    sp_base = evaluate_spatial_prior_baseline(ds["val_comp_ood"][:4], [s.roles for s in ds["train"]])
    assert "per_role" in sp_base["semantic_metrics"]
    assert sp_base["semantic_metrics"]["per_role"]["DOOR"]["iou"] >= 0.0
    per_r = compute_per_role_metrics([ds["val_comp_ood"][0].roles], [ds["val_comp_ood"][0].roles])
    assert per_r["WALL"]["iou"] == 1.0
    assert per_r["_door_pair_integrity"]["paired_door_voxel_ratio"] == 1.0


def test_resumable_checkpoint_selection_curve_and_portable_zip(tmp_path: Path):
    import zipfile
    import pytest
    from amb.ml import run_unet_experiment
    from amb.ml.experiments import build_portable_training_zip, plot_training_curves

    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA GPU required"):
            sub1 = make_overfit_subset(n=1, grid_size=16)
            run_unet_experiment(sub1, max_steps=1, require_gpu=True)

    ds = build_compositional_dataset(grid_size=16, seeds_per_combo=1, seed=42)
    sub2 = ds["train"][:2]
    val2 = ds["val_id"][:2]
    ckpt = tmp_path / "unet_test.safetensors"

    # Train 2 steps with checkpoint_every=2, then resume cleanly to step 4
    _, tel1 = run_unet_experiment(
        sub2,
        val_samples=val2,
        max_steps=2,
        max_seconds=30.0,
        batch_size=2,
        val_eval_every=2,
        checkpoint_every=2,
        checkpoint_path=ckpt,
        use_spatial_priors=True,
        loss_mode="v2",
    )
    assert tel1["steps_done"] == 2
    assert tel1["checkpoint_selection_criterion"] == "conditioned_tier2_plus_spec_adherence"
    resume_file = ckpt.with_suffix(".resume.pt")
    assert resume_file.exists()
    assert ckpt.with_name("unet_test.last.safetensors").exists()
    assert ckpt.exists()

    _, tel2 = run_unet_experiment(
        sub2,
        val_samples=val2,
        max_steps=4,
        max_seconds=30.0,
        batch_size=2,
        val_eval_every=2,
        checkpoint_every=2,
        checkpoint_path=ckpt,
        resume_from=resume_file,
        use_spatial_priors=True,
        loss_mode="v2",
    )
    assert tel2["resumed_from_step"] == 2
    assert tel2["steps_done"] == 4
    assert len(tel2["val_history"]) == 2
    assert "selection_score" in tel2["val_history"][-1]

    curve_png = plot_training_curves(tel2, tmp_path / "curves.png", "Resume Smoke")
    assert curve_png.exists() and curve_png.stat().st_size > 1000

    # Portable training ZIP must package src/amb & exclude data_v2, Scrapper, archive, .git
    repo_root = Path(__file__).resolve().parents[1]
    zip_info = build_portable_training_zip(repo_root, tmp_path / "amb_pkg.zip")
    assert zip_info["file_count"] >= 20
    assert len(zip_info["sha256"]) == 64
    with zipfile.ZipFile(zip_info["zip_path"], "r") as zf:
        names = zf.namelist()
    assert "pyproject.toml" in names
    assert "src/amb/ml/trainer.py" in names
    assert not any(
        n.startswith(("Scrapper/", "archive/", "data_v2/", ".git/", ".venv/")) or n.endswith(".safetensors")
        for n in names
    )


def test_conditioning_classifiers_valid_and_deliberately_broken() -> None:
    """Classifiers accurately identify valid geometries and catch deliberately corrupted structures."""
    from amb.ml import (
        CompositionalSpec,
        check_conditioning_adherence,
        render_compositional_roles,
    )
    from amb.schema import SemanticRole

    # 1. Valid tricky combinations: t_shape/gable_z, courtyard/pyramid, setback/crenellated/chimney, side_wing
    specs = [
        CompositionalSpec("t_shape", "gable_z", 2, "side_wing", 19, 17, 15, "enclosed_building", seed=17),
        CompositionalSpec("courtyard", "pyramid", 1, "porch", 13, 13, 13, "enclosed_building", seed=23),
        CompositionalSpec("setback", "crenellated", 2, "chimney", 15, 13, 15, "enclosed_building", seed=31),
        CompositionalSpec("rect", "crenellated", 1, "side_wing", 20, 15, 19, "enclosed_building", seed=41),
        CompositionalSpec("open_pavilion", "gable_x", 1, "none", 11, 9, 11, "open_pavilion", seed=51),
    ]
    for sp in specs:
        roles = render_compositional_roles(sp)
        chk = check_conditioning_adherence(roles, sp)
        assert chk["footprint_match"], f"Failed footprint on valid {sp}: {chk['predicted']}"
        assert chk["roof_match"], f"Failed roof on valid {sp}: {chk['predicted']}"
        assert chk["floors_match"], f"Failed floors on valid {sp}: {chk['predicted']}"
        assert chk["attachment_match"], f"Failed attachment on valid {sp}: {chk['predicted']}"

    # 2. Deliberately corrupt roof on t_shape/gable_z -> flatten roof -> must fail roof_match
    gable_sp = specs[0]
    gable_roles = render_compositional_roles(gable_sp).copy()
    gable_roles[gable_roles == int(SemanticRole.ROOF)] = int(SemanticRole.AIR)
    gable_roles[: gable_sp.width, gable_sp.height - 2, : gable_sp.depth] = int(SemanticRole.ROOF)
    corrupted_roof = check_conditioning_adherence(gable_roles, gable_sp)
    assert not corrupted_roof["roof_match"]

    # 3. Deliberately corrupt attachment (strip chimney pillars above roof) -> must fail attachment_match
    chim_sp = specs[2]
    chim_roles = render_compositional_roles(chim_sp).copy()
    roof_ys = np.where(chim_roles == int(SemanticRole.ROOF))[1]
    y_top_roof = int(roof_ys.min())
    chim_roles[:, y_top_roof + 1 :, :][chim_roles[:, y_top_roof + 1 :, :] == int(SemanticRole.PILLAR)] = int(
        SemanticRole.AIR
    )
    corrupted_att = check_conditioning_adherence(chim_roles, chim_sp)
    assert not corrupted_att["attachment_match"]


def test_arch_v2_priors_and_variation_zero_seed_leakage() -> None:
    """Spec-derived arch_v2 priors and variation encodings never inspect spec.seed."""
    from amb.ml import (
        PRIOR_CHANNELS_BY_MODE,
        SPEC_COND_VAR_DIM,
        CompositionalSpec,
        build_compositional_dataset,
        encode_compositional_spec,
        evaluate_spatial_prior_baseline,
        make_spec_spatial_priors,
        predict_spatial_prior_baseline,
        verify_compositional_splits,
    )

    sp_a = CompositionalSpec(
        "courtyard", "gable_z", 2, "side_wing", 15, 13, 15, "enclosed_building",
        seed=11, door_offset=-1, window_stride=3, window_phase=1, chimney_side=1, decor_variant=2,
    )
    sp_b = CompositionalSpec(
        "courtyard", "gable_z", 2, "side_wing", 15, 13, 15, "enclosed_building",
        seed=987654, door_offset=-1, window_stride=3, window_phase=1, chimney_side=1, decor_variant=2,
    )
    sp_alt = CompositionalSpec(
        "courtyard", "gable_z", 2, "side_wing", 15, 13, 15, "enclosed_building",
        seed=11, door_offset=1, window_stride=4, window_phase=0, chimney_side=0, decor_variant=1,
    )

    enc_a = encode_compositional_spec(sp_a, include_variation=True)
    enc_b = encode_compositional_spec(sp_b, include_variation=True)
    enc_alt = encode_compositional_spec(sp_alt, include_variation=True)
    assert enc_a.shape == (SPEC_COND_VAR_DIM,)
    assert np.array_equal(enc_a, enc_b)
    assert not np.array_equal(enc_a, enc_alt)

    pr_a = make_spec_spatial_priors(sp_a, prior_mode="arch_v2")
    pr_b = make_spec_spatial_priors(sp_b, prior_mode="arch_v2")
    assert pr_a.shape == (PRIOR_CHANNELS_BY_MODE["arch_v2"], 24, 24, 24)
    assert np.array_equal(pr_a, pr_b)
    assert pr_a[2].sum() > 0  # Spec roof envelope populated
    assert pr_a[3].sum() > 0  # Spec attachment region populated

    base_v2_a = predict_spatial_prior_baseline(sp_a, prior_mode="arch_v2")
    base_v2_b = predict_spatial_prior_baseline(sp_b, prior_mode="arch_v2")
    assert np.array_equal(base_v2_a, base_v2_b)

    ds_var = build_compositional_dataset(
        grid_size=24, seeds_per_combo=2, seed=42, explicit_variation=True, extended_dims=True
    )
    assert verify_compositional_splits(ds_var)["leakage_free"]
    assert ds_var["train"][0].spec.door_offset is not None
    b_rep = evaluate_spatial_prior_baseline(
        ds_var["val_comp_ood"][:4], [s.roles for s in ds_var["train"]], prior_mode="arch_v2"
    )
    assert b_rep["prior_mode"] == "arch_v2"


def test_frozen_opening_component_metrics_and_anti_ribbon() -> None:
    """Opening metrics distinguish coherent 1x2x1 doors & discrete windows from stubs/ribbons."""
    from amb.ml import (
        CompositionalSpec,
        compute_opening_component_metrics,
        render_compositional_roles,
    )
    from amb.schema import SemanticRole

    sp = CompositionalSpec(
        "rect", "gable_z", 1, "none", 13, 9, 13, "enclosed_building",
        seed=5, door_offset=0, window_stride=2, window_phase=0,
    )
    gt = render_compositional_roles(sp)

    clean = compute_opening_component_metrics([gt], [sp], targets=[gt])
    assert clean["door"]["exact_1x2x1_door_building_rate"] == 1.0
    assert clean["door"]["accessible_door_building_rate"] == 1.0
    assert clean["window"]["window_ribbon_voxel_rate"] == 0.0
    assert clean["window"]["window_discrete_component_rate"] == 1.0
    assert clean["window"]["window_pier_separated_rate"] == 1.0
    assert clean["window"]["window_legitimate_arrangement_rate"] == 1.0

    # Break upper door block (y=2 -> WALL) and paint touching 4-voxel window ribbon
    broken = gt.copy()
    door_xs, door_zs = np.where(broken[:, 2, :] == int(SemanticRole.DOOR))
    broken[door_xs[0], 2, door_zs[0]] = int(SemanticRole.WALL)
    broken[2:6, 2, 0] = int(SemanticRole.WINDOW)
    bad = compute_opening_component_metrics([broken], [sp], targets=[gt])
    assert bad["door"]["exact_1x2x1_door_building_rate"] == 0.0
    assert bad["door"]["broken_1x1x1_door_components"] == 1
    assert bad["window"]["window_ribbon_voxel_rate"] > 0.0
    assert bad["window"]["window_legitimate_arrangement_rate"] < 1.0

    # Valid alternative discrete stride=3 arrangement (matches valid cadence even if shifted vs GT stride=2)
    sp_alt = CompositionalSpec(
        "rect", "gable_z", 1, "none", 13, 9, 13, "enclosed_building",
        seed=5, door_offset=0, window_stride=3, window_phase=1,
    )
    alt_grid = render_compositional_roles(sp_alt)
    alt_eval = compute_opening_component_metrics([alt_grid], [sp], targets=[gt])
    assert alt_eval["window"]["window_ribbon_voxel_rate"] == 0.0
    assert alt_eval["window"]["window_legitimate_arrangement_rate"] == 1.0


def test_decomposed_models_loss_v3_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    """Decomposed UNet & Refiner support loss_v3 backward, checkpoint config reload, and CLI parser."""
    import torch

    from amb.cli import build_parser
    from amb.ml import (
        BlueprintUNet3D,
        RetrievalResidualRefiner,
        SPEC_COND_VAR_DIM,
        build_compositional_dataset,
        compute_blueprint_loss_v3,
        encode_compositional_spec,
        load_model_from_checkpoint,
        make_spec_spatial_priors,
        predict_unet_batch,
        run_unet_experiment,
        save_safe_checkpoint,
    )

    ds = build_compositional_dataset(grid_size=24, seeds_per_combo=1, seed=42, explicit_variation=True)
    sub = ds["train"][:2]
    cond = torch.from_numpy(np.stack([encode_compositional_spec(s.spec, include_variation=True) for s in sub]))
    bounds = torch.tensor([[s.spec.width, s.spec.height, s.spec.depth] for s in sub], dtype=torch.float32)
    priors = torch.from_numpy(np.stack([make_spec_spatial_priors(s.spec, prior_mode="arch_v2") for s in sub]))
    tgt = torch.from_numpy(np.stack([s.roles for s in sub])).long()

    unet = BlueprintUNet3D(cond_dim=SPEC_COND_VAR_DIM, spatial_prior_channels=4, dropout=0.1, decomposed=True)
    u_out = unet.forward_decomposed(cond, bounds, grid_size=24, spatial_priors=priors)
    assert {"logits", "coarse_logits", "door_col_logits", "window_logits", "detail_logits"} <= set(u_out)
    u_loss = compute_blueprint_loss_v3(u_out["logits"], tgt, decomp_outputs=u_out)
    assert torch.isfinite(u_loss["total"])
    u_loss["total"].backward()

    ref = RetrievalResidualRefiner(cond_dim=SPEC_COND_VAR_DIM, spatial_prior_channels=4, dropout=0.1, decomposed=True)
    r_out = ref.forward_decomposed(tgt, cond, bounds, spatial_priors=priors)
    r_loss = compute_blueprint_loss_v3(r_out["logits"], tgt, decomp_outputs=r_out)
    assert torch.isfinite(r_loss["total"])
    r_loss["total"].backward()

    ckpt = tmp_path / "decomp_unet.safetensors"
    trained_u, tel = run_unet_experiment(
        sub,
        val_samples=ds["val_id"][:4],
        max_steps=3,
        max_seconds=30.0,
        batch_size=2,
        val_eval_every=2,
        checkpoint_path=ckpt,
        use_spatial_priors=True,
        prior_mode="arch_v2",
        include_variation=True,
        decomposed=True,
        dropout=0.1,
        weight_decay=1e-3,
        loss_mode="v3",
    )
    assert tel["prior_mode"] == "arch_v2"
    assert tel["decomposed"] is True
    assert "val_win_ribbon_rate" in tel["val_history"][-1]

    reloaded, meta = load_model_from_checkpoint(ckpt, device="cpu")
    assert meta["model_config"]["decomposed"] is True
    assert meta["model_config"]["spatial_prior_channels"] == 4
    p1 = predict_unet_batch(trained_u, ds["val_comp_ood"][:2])
    p2 = predict_unet_batch(reloaded, ds["val_comp_ood"][:2])  # type: ignore[arg-type]
    assert all(np.array_equal(a, b) for a, b in zip(p1, p2))

    args = build_parser().parse_args(["phase3-ablation-v2", "--output", str(tmp_path / "out")])
    assert args.command == "phase3-ablation-v2"

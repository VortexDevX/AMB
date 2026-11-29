# AMB V2 Progress Log

## Current Milestone
- **Active Phase:** Phase 2 — Deterministic Baselines, Validator, Planner & Exporters (**Complete & Approved With Refinements — Preparing Phase 3 Strategy**)
- **Next Gate:** Owner review of Phase 3 experimental design, synthetic dataset strategy, evaluation criteria, and compute requirements prior to launching full-scale training.

---

## Phase 2 Summary

### Changes & Implementation
- Extended [schema.py](file:///v:/Projects/AI-Automation/AMB/src/amb/schema.py) with `BuildSpec`, `RepairEdit`, `RepairProposal` (`.apply()` and lossless `.revert()` without mutating inputs), `ValidationReport` (explicitly tagging `survival_feasibility_scope: "physical_placement_dependencies_only"`), `BuildAction`, and `BuildPlan`.
- Expanded `rotate_block_state_d4` in [palette.py](file:///v:/Projects/AI-Automation/AMB/src/amb/palette.py) to transform `facing`, `axis`, door `hinge` (`left <-> right` on mirror), stair `shape` (`inner_left`/`outer_left` mirror chirality), rail `shape` (`ascending_*`, `south_east`, `north_south`, etc.), and 4-way directional connections (`north`/`east`/`south`/`west`).
- Built profile-aware 3-tier validation engine in [validate.py](file:///v:/Projects/AI-Automation/AMB/src/amb/validate.py):
  - **Tier 1:** Bounds, palette integrity, canonical syntax, optional `strict_modern_export` checks, and bidirectional door-half integrity.
  - **Tier 2 Profiles:** `enclosed_building` (ground support, 0 floating parts, >=2-block walkable cavity, doorway/open entry, >=60% overhead roof cover), `open_pavilion` (grounded supports, >=30% upper canopy, sheltered headroom, walls waived), `span_structure` (grounded piers/abutments, continuous 6-connected span across primary axis), `freeform_fantasy`, and `unspecified`.
  - **Tier 3 Advisory Scores:** Profile-specific weight normalization — `open_pavilion` and `span_structure` exclude `opening_adequacy` and normalize active weights (`symmetry`, `structural_support_ratio`, `material_coherence`, `lighting_coverage`) cleanly to `1.0`.
  - **Creative vs Physical-Placement Survival Feasibility:** `creative_feasible` vs `survival_feasible` (physical placement dependencies only — 6-connected ground reachability, gravity blocks, ground/ceiling attachments, wall-facing backing blocks; does not prove Survival player/bot pathfinding or reachability).
  - **Inspectable Reversible Repairs:** `DOOR_PAIR_COMPLETE`, `UNANCHORED_ATTACH_PRUNE`, `UNANCHORED_WALL_PRUNE`, `DOOR_MISSING_ADD`, and `INTERIOR_LIGHT_ADD`.
- Built deterministic bottom-up planner and exact replay verifier in [planner.py](file:///v:/Projects/AI-Automation/AMB/src/amb/planner.py): orders `Y=0..H-1` via `foundation -> walls (horizontal-seeded BFS) -> openings (lower door before upper) -> roof -> decor -> fluid`, defers ceiling-hanging `lantern[hanging=true]` after `(x, y+1, z)` support, checks step-by-step physical placement dependencies, and verifies voxel-for-voxel state/coordinate equality from an empty grid (`verify_build_plan`, tagging `survival_feasibility_scope: "physical_placement_dependencies_only"`).
- Implemented strictly isolated generation modes in [baselines.py](file:///v:/Projects/AI-Automation/AMB/src/amb/baselines.py):
  - `procedural`: 4 coherent archetypes (`house`, `tower`, `pavilion`, `bridge`) across 6 material themes (`oak_cobble`, `spruce_stonebrick`, `birch_brick`, `sandstone_terracotta`, `quartz_prismarine`, `dark_oak_stone`), with 6-connected bridge arch ribs and grounded exterior lantern pedestals.
  - `retrieval`: `AuthorizedFixtureBank` (14 authorized synthetic reference fixtures; rejects `UNVERIFIED_SCRAPE` manifests) performing non-destructive `D4` rotation alignment and semantic theme reskinning without cropping or resizing (`RetrievalError` on no fit; zero silent fallback).
- Built Minecraft exporters, visualizers, evaluation harness, and unified CLI:
  - [export.py](file:///v:/Projects/AI-Automation/AMB/src/amb/export.py): gzipped Sponge `.schem` v2 exporter, `.mcfunction` `setblock` exporter + `parse_mcfunction_to_structure`, JSON bundle exporter, multi-view `render_structure_views`, and 5-stage `render_construction_sequence` (`20%..100%`).
  - [eval.py](file:///v:/Projects/AI-Automation/AMB/src/amb/eval.py): matched-condition `evaluate_mode` & `run_phase2_benchmark` logging raw vs post-repair metrics, internal exporter/parser round-trip rates (`scope: "internal_exporter_parser_roundtrip_only_not_ingame_verified"`), and pairwise `D4` diversity separately.
  - [cli.py](file:///v:/Projects/AI-Automation/AMB/src/amb/cli.py): unified subcommands `generate`, `validate`, `benchmark`, and `audit`.
- Added [tests/test_phase2.py](file:///v:/Projects/AI-Automation/AMB/tests/test_phase2.py) (7 comprehensive unit & end-to-end tests).

### Verification, Benchmark & Example Results
- **Test Suite (`python -m pytest -q`):** `24 passed in 16.16s` across [test_amb.py](file:///v:/Projects/AI-Automation/AMB/tests/test_amb.py), [test_ingest.py](file:///v:/Projects/AI-Automation/AMB/tests/test_ingest.py), [test_curate.py](file:///v:/Projects/AI-Automation/AMB/tests/test_curate.py), and [test_phase2.py](file:///v:/Projects/AI-Automation/AMB/tests/test_phase2.py).
- **10-Spec Matched-Condition Benchmark ([phase2_benchmark.json](file:///v:/Projects/AI-Automation/AMB/data_v2/phase2_eval/phase2_benchmark.json)):**
  - `procedural` (`0.569 s`): `tier1=1.0`, `tier2=1.0`, `creative=1.0`, `survival=1.0` (physical placement dependencies), `replay_exact=1.0`, `survival_replay=1.0`, `internal_schem_roundtrip=1.0`, `internal_mcfunction_roundtrip=1.0`, `mean_quality_score=0.9253`, `inter_sample_diversity=0.6373` (`mean_nn_d4_occ_iou=0.3627`).
  - `retrieval` (`0.467 s`, 14 authorized fixtures): `tier1=1.0`, `tier2=1.0`, `creative=1.0`, `survival=1.0` (physical placement dependencies), `replay_exact=1.0`, `survival_replay=1.0`, `internal_schem_roundtrip=1.0`, `internal_mcfunction_roundtrip=1.0`, `mean_quality_score=0.9648`, `inter_sample_diversity=0.2939` (`mean_nn_d4_occ_iou=0.7061` — lower diversity reflects fixture reuse when target specs vary continuously without cropping/resizing).
- **Example Generated Artifacts Inspected:**
  - Procedural 2-story gable house (`[13, 11, 11]`, `584` actions, `quality=0.9388`): [views.png](file:///v:/Projects/AI-Automation/AMB/data_v2/phase2_samples/house_procedural/views.png), [sequence.png](file:///v:/Projects/AI-Automation/AMB/data_v2/phase2_samples/house_procedural/sequence.png), [structure.schem](file:///v:/Projects/AI-Automation/AMB/data_v2/phase2_samples/house_procedural/structure.schem), [plan.mcfunction](file:///v:/Projects/AI-Automation/AMB/data_v2/phase2_samples/house_procedural/plan.mcfunction).
  - Retrieval-adapted sandstone bridge (`[5, 7, 15]` rotated from `fx_bridge_med`, `152` actions, `quality=1.0`): [views.png](file:///v:/Projects/AI-Automation/AMB/data_v2/phase2_samples/bridge_retrieval/views.png), [sequence.png](file:///v:/Projects/AI-Automation/AMB/data_v2/phase2_samples/bridge_retrieval/sequence.png), [structure.schem](file:///v:/Projects/AI-Automation/AMB/data_v2/phase2_samples/bridge_retrieval/structure.schem), [plan.mcfunction](file:///v:/Projects/AI-Automation/AMB/data_v2/phase2_samples/bridge_retrieval/plan.mcfunction).
  - Benchmark contact sheets: [procedural_benchmark_samples.png](file:///v:/Projects/AI-Automation/AMB/data_v2/phase2_eval/procedural_benchmark_samples.png) and [retrieval_benchmark_samples.png](file:///v:/Projects/AI-Automation/AMB/data_v2/phase2_eval/retrieval_benchmark_samples.png).

### Remaining Limitations Going Into Phase 3
- **Authorized Retrieval Library Size:** Current `AuthorizedFixtureBank` holds `14` synthetic fixtures (`inter_sample_diversity=0.2939` vs procedural `0.6373`), because `Scrapper/schematics/` remains `UNVERIFIED_SCRAPE`.
- **In-Game Export Verification:** `.schem` and `.mcfunction` verification establishes internal AMB parser/exporter round-trip consistency; live import inside a Minecraft client / WorldEdit server has not yet been tested.
- **Physical-Dependency Survival Scope:** Survival checks verify physical placement support and ordering dependencies rather than proving full Survival player or bot reachability/execution.

---

## Phase 1 Summary *(Complete & Approved)*

### Changes & Implementation
- Updated [AGENTS.md](file:///v:/Projects/AI-Automation/AMB/AGENTS.md) and [CLAUDE.md](file:///v:/Projects/AI-Automation/AMB/CLAUDE.md) for the consolidated V2 repository layout, CLI commands, dual-layer data contract, resource bounds, and phase approval gates.
- Installed Phase 1 dependencies (`nbtlib==2.0.4`, `litemapy==0.11.0b0`, `matplotlib==3.10.8`, `pytest==9.0.3`, `numpy==2.4.2`, `torch==2.12.1`) and updated [requirements.txt](file:///v:/Projects/AI-Automation/AMB/requirements.txt) and [.gitignore](file:///v:/Projects/AI-Automation/AMB/.gitignore) (`data_v2/` ignored).
- Implemented canonical representation, ingestion, validation, and curation under `src/amb/`:
  - [schema.py](file:///v:/Projects/AI-Automation/AMB/src/amb/schema.py): `CanonicalStructure` (lossless `(X, Y, Z)` grid + `palette` + sidecar metadata + pickle-free `.save_npz`/`.load_npz`), `SemanticView`, `SemanticRole`, `Orientation`, and `MaterialGroup`.
  - [palette.py](file:///v:/Projects/AI-Automation/AMB/src/amb/palette.py): Canonical block-state normalization, legacy 1.12 `(id, data)` migration with explicit `legacy:<id>:<data>` fallback, and context-refined `SemanticView` projection keeping modded/unmapped/technical states explicitly `SemanticRole.UNKNOWN` (`is_uncertain_role=True`).
  - [ingest.py](file:///v:/Projects/AI-Automation/AMB/src/amb/ingest.py): Bounded streaming gzip decompression + iterative NBT preflight (`ResourceLimits`: `32 MiB` compressed, `128 MiB` decompressed, `512` max axis, `16,777,216` max voxels, `64` max NBT depth), header-sniffed dispatch across MCEdit (`Data` + `AddBlocks` nibbles), Sponge v1/v2/v3 (LEB128 varints + vectorized fast path), vectorized 64-bit multi-region negative-`Size` Litematica, and vanilla `.nbt`.
  - [validate.py](file:///v:/Projects/AI-Automation/AMB/src/amb/validate.py): Tier-1 integrity validation (`validate_tier1`).
  - [curate.py](file:///v:/Projects/AI-Automation/AMB/src/amb/curate.py) and [cli.py](file:///v:/Projects/AI-Automation/AMB/src/amb/cli.py): `amb.cli audit` pipeline performing conservative bottom terrain-base stripping on derived copies, multi-label noise & 2D flat-billboard quarantine, exact MD5 + `D4` dihedral (`uint16` up to `65,535` palette entries, `uint32` above) + geometric `D4` near-duplicate family clustering (`role_iou >= 0.85` and `occ_iou >= 0.85`), family-grouped deterministic `train`/`val`/`test` (`75%/15%/10%`) splitting with leak verification under implemented criteria, `.npz` caching, and headless orthographic PNG contact sheets.
- Added automated test suites [tests/test_ingest.py](file:///v:/Projects/AI-Automation/AMB/tests/test_ingest.py) (6 tests) and [tests/test_curate.py](file:///v:/Projects/AI-Automation/AMB/tests/test_curate.py) (6 tests).

### Verification & Full Corpus Audit Results (`Scrapper/schematics/`, `1,977` Files)
- **Raw Data Preservation:** `1,977 / 1,977` files in `Scrapper/schematics/` verified bit-identical against [schematics_pre_phase0.sha256.json](file:///v:/Projects/AI-Automation/AMB/archive/manifests/schematics_pre_phase0.sha256.json).
- **Split Integrity Clarification:** Split integrity checks establish zero overlap under our implemented detection criteria (`raw_md5`, `exact_d4_hash`, `role_mat_d4_hash`, and `D4` `occ_iou, role_iou >= 0.85`), rather than an absolute guarantee against every possible near-duplicate.
- **Test Suite (`python -m pytest -q`):** `17 passed in 11.63s` across `tests/test_amb.py`, `tests/test_ingest.py`, and `tests/test_curate.py`, including:
  - Exhaustive voxel-for-voxel Litematica parity vs `litemapy.Schematic.from_nbt` across 5-, 6-, and 7-bit cross-long boundaries and negative-`Size` multi-regions.
  - Sorted-palette `D4` hashing verified at the `65,535` (`uint16`) -> `65,540` (`uint32`) boundary without overflow or cross-width collision.
  - Geometric `D4` near-duplicate clustering verified on rotated/slightly edited houses preventing split leakage.
- **Ingestion Funnel (`1,977` Total):**
  - Decoded & Tier-1 valid (`ok`): `1,940` (`98.1%`) — `mcedit: 1,556`, `sponge_v2: 232`, `litematic: 144`, `sponge_v1: 6`, `sponge_v3: 1`, `vanilla_nbt: 1`.
  - Decoding failures (`37` unidentified): `30` `skipped_oversized` (`> 512` axis, `> 16.78M` voxels, or `> 128 MiB` decompressed payload) + `7` `corrupt_or_unsupported` (invalid NBT root tags, truncated gzip, non-positive dims, 0 non-air blocks).
- **Cleaning, Terrain Stripping & Multi-Label Quarantine (`1,940` Valid):**
  - Derived bottom terrain-pedestal layers conservatively stripped: `445` structures (raw files untouched).
  - **Quarantined (`377` unique structures / `466` total flag occurrences):** `300` triggered `1` flag and `77` triggered multiple flags (`terrain_or_fluid_dominated: 104`, `flat_2d_billboard: 95`, `low_architectural_signal: 59`, `arena_map: 37`, `vehicle_craft: 37`, `pixel_art: 35`, `statue_organics: 34`, `redstone_contraption: 32`, `high_uncertain_role_ratio: 22`, `foliage_dominated: 11`).
  - Clean architectural corpus: `1,563` records -> **`1,545` unique clean architectural families**.
  - **Technically eligible unique clean families by `max_dim`** *(grid size alone does not establish architectural quality or training suitability)*: `<= 24`: `245`, `<= 32`: `408`, `<= 48`: `660`, **`<= 64`: `856`** (`864` records), `<= 128`: `1,255` (`1,269` records).
- **Cleaned Dimension Percentiles (`1,545` Unique Clean Families):**
  - `width`: min `2`, p25 `25`, median `43`, p75 `83`, p90 `141.6`, max `475`
  - `height`: min `3`, p25 `18`, median `30`, p75 `56`, p90 `98`, max `330`
  - `depth`: min `2`, p25 `23`, median `45`, p75 `85`, p90 `139`, max `456`
  - `max_dim`: min `4`, p25 `31`, median `58`, p75 `105`, p90 `173`, max `475`
  - `non_air`: min `29`, p25 `2,442`, median `9,651`, p75 `39,120`, p90 `143,654`, max `6,071,257`
  - `arch_frac`: median `0.7899` (`p25=0.6362`, `p90=0.9775`) | `terrain_frac`: median `0.0756` (`p90=0.3599`)
- **Clean Category Distribution (`1,545` Unique Families, Coarse Filename Hints):** `other_building: 920` (~59.5%), `house_cottage: 248`, `temple_church: 114`, `modern_villa: 108`, `tower_spire: 69`, `castle_fortress: 55`, `bridge_gate: 20`, `barn_mill_farm: 11`. *(Category refinement deferred as a future requirement before conditional generation.)*
- **Block-State & Warning Breakdown (`172,537,331` Total Raw Non-Air Voxels):**
  - Pipeline warnings (`file counts`): `air_trimmed_offset: 952`, `terrain_base_layers_stripped: 445`, `unmapped_legacy_ids: 88`, `used_add_blocks: 53`.
  - Decoding failures: `30` oversized + `7` corrupt/unsupported files.
  - Unsupported/unmapped legacy IDs (`legacy:<id>:<data>`): `41,890` voxels (`0.024%`, `506` distinct states across `88` files — predominantly modded 1.12 IDs such as `legacy:449:3`, `legacy:4095:0`, `legacy:256:0`).
  - Modded namespaced states (`ns != minecraft`): `102,855` voxels (`0.060%`, `201` distinct states — e.g., `blue_skies:smooth_midnight_sandstone`, `lightestlamp:light_air`, `create:*`, `simplylight:*`, `prefab:*`).
  - Valid vanilla blocks with uncertain semantic role (`minecraft:*` -> `SemanticRole.UNKNOWN`): `257,663` voxels (`0.149%`, `188` distinct states — led by valid technical `minecraft:barrier` [`252,772` voxels / `82` files], `minecraft:light`, and `minecraft:spawner`, preserved losslessly without mislabeling them as unsupported).
- **Deduplication (`1,940` Valid):** `1,913` unique families (`27` duplicate members removed across `26` clusters: `21` exact MD5 / `D4` collisions + `1` extra `role_mat_d4` collision + `5` geometric `D4` near-duplicate merges at `occ_iou, role_iou >= 0.85`).
- **Split Integrity (`seed=42`, `0%` Family/MD5/`D4` Overlap Verified):**
  - All clean (`1,545` families / `1,563` records): `train=1,159` (`1,170` records), `val=232` (`235` records), `test=154` (`158` records).
  - `<= 48` clean (`660` families): `train=495`, `val=100`, `test=65`.
  - `<= 64` technically eligible (`856` families): `train=642`, `val=129`, `test=85`.
- **Performance & Footprint (`data_v2/`):** `357.0s` runtime, `1,335.65 MB` peak OS RSS, `23,248,015` bytes (`22.17 MiB`) total output (`19,701,219` B `.npz` cache, `2,861,836` B manifest & reports, `684,960` B PNG sheets).
- **Visual Contact Sheets (`data_v2/visual_samples/`):**
  - `data_v2/visual_samples/clean_mcedit_samples.png`
  - `data_v2/visual_samples/clean_modern_formats.png`
  - `data_v2/visual_samples/flagship_multiformat.png`
  - `data_v2/visual_samples/large_and_problematic.png`
  - `data_v2/visual_samples/quarantined_noise_samples.png`

### Unresolved Issues & Phase 2 Boundaries
- **Licensing & Provenance (`UNVERIFIED_SCRAPE`):** All `1,977` schematics remain unresolved; no ML training has started and Phase 2 procedural/retrieval benchmarks must run on procedural or explicitly authorized fixtures while permissions remain unresolved.
- **Deferred Work:** Category refinement (`other_building` ~59.5%) is explicitly deferred until conditional generation requirements justify it.

---

## Phase 0 Summary *(Approved)*

### Changes Made
- Consolidated canonical `src/amb/`, created `pyproject.toml` and `tests/test_amb.py`, archived V1 checkpoints/scripts under `archive/v1/`, generated SHA-256 baseline manifests under `archive/manifests/`, cleaned `.gitignore`, removed `legacy/`, `amb/`, duplicates, and active secrets, and created `docs/{ARCHITECTURE,ROADMAP,PROGRESS}_V2.md`.
- Security note: rotate historical `SECRET_KEY` from commit `bddd0b9` if ever deployed.

# AMB V2 Architecture

**Status:** Approved Design (Phase 4A Realization Integrated)  
**Scope:** Offline structure design, validation, deterministic semantic-to-Minecraft realization, construction planning, visualization, and Minecraft export; decoupled interface preserved for future live agents.

## 1. Core Design Principle

AMB V2 adopts a **blueprint-first hierarchical hybrid** architecture. Instead of training one neural network to simultaneously invent global geometry and predict raw next-block coordinates from an empty grid, responsibilities are separated by what benefits from learning versus what should be deterministic:

- **Creative Form & Adaptation (Retrieval + ML):** Spatial layout, architectural massing, proportion, style composition, and partial-build completion.
- **Physics, Ordering & Syntax (Deterministic Code):** Format ingestion, 3-tier constraint checks, reversible repair diffs, bottom-up/dependency build scheduling, block-state realization, and Minecraft export.

## 2. Target Package Layout (`src/amb/`)

During Phase 0, the working V1 package (`data/`, `models/`, `training/`, `inference/`) lives inside `src/amb/` while keeping existing smoke tests green. Phases 1–3 consolidate into this lean V2 module layout:

- `schema.py` — `CanonicalStructure`, `SemanticView`, `BuildAction`, `BuildPlan`, `RepairProposal`, and explicit `legacy:<id>:<data>` / `Role.UNKNOWN` definitions.
- `ingest.py` — NBT header-sniffing parser (`nbtlib` + `litemapy`), bounded resource limits, legacy `(id, data)` migration with warning logs, air-trimming, deduplication, and plain JSONL manifests (`train`/`val`/`test`).
- `validate.py` — 3-tier validation engine, localized disconnected-fragment diagnostics (`analyze_disconnected_fragments`), and diff-based, opt-in reversible repairs (`RepairProposal` Rules 1–5).
- `planner.py` — Converts any validated structure into an ordered `BuildPlan` (`BuildAction[]`) + exact empty-world replay verifier.
- `baselines.py` — Independent `procedural` generator (parametric archetypes / `THEMES`) and `retrieval` generator (metadata + geometric similarity + rotation/palette adaptation).
- `export.py` — Exporters for `.schem`, `.litematic`, `.mcfunction`, JSON, and headless multi-view & multi-style PNG contact sheets.
- `cli.py` — Single entrypoint (`audit`, `generate --mode procedural|retrieval|ml`, `validate`, `benchmark`, ML experiment commands).
- `ml/` — Factorized compositional dataset & spec-prior pipeline (`synth_data.py`), neural candidates `BlueprintUNet3D` / `RetrievalResidualRefiner` / paused `FrontierSpatialPolicy` (`candidates.py`), pre-realizer & opening/OOD diagnostics (`diagnostics.py`), AMP training & experiment runners (`trainer.py`, `experiments.py`), and the Phase 4A deterministic realization & validation pipeline (`realizer.py`, default frozen `B4`).

Storage remains simple: compressed NumPy `.npz` structures and plain JSONL manifests. No databases, vector stores, or web services are introduced unless scale benchmarks justify them.

## 3. Dual-Layer Data Representation

### Authoritative Store: `CanonicalStructure`
Preserves source fidelity without silently guessing or discarding block data:
- `palette`: Deduplicated list of canonical block states (`minecraft:<name>` + properties dict). Unmapped legacy or modded blocks remain explicit tokens (`legacy:<id>:<data>`, `unknown:<name>`) rather than being coerced to `wall` or `stone`.
- `blocks`: Dense or compressed index grid `(X, Y, Z)` referencing `palette`.
- `sidecar`: `block_entities` (chests, signs, banners), `entities`, `multi_block_groups` (doors, beds, double plants), `source_format`, `data_version`, and provenance metadata.
- `conversion_warnings`: Explicit flags (`unmapped_ids`, `missing_data`, `used_add_blocks`, `dropped_nbt`) enabling quality filtering while original raw files stay untouched on disk.

### Derived View: `SemanticView`
A regenerable, explicitly lossy projection computed from `CanonicalStructure` for retrieval indexing, ML training, and Tier-2 validation:
- Channels: `role` (`AIR, FOUNDATION, FLOOR, WALL, PILLAR, ROOF, WINDOW, DOOR, STAIR, WATERLOGGED_STRUCT, FLUID, DECOR, UNKNOWN`), `orientation`, `material_group`, and flags (`is_waterlogged`, `is_uncertain_role`).
- When editing or retrieving real builds, untouched voxels keep their exact `CanonicalStructure` palette index. When synthesizing new builds from semantic output, `ml/realizer.py` computes D4-equivariant roof/interior stair `facing`/`half`/`shape` (`straight`, `inner_left`, `inner_right`, `outer_left`, `outer_right`), axial pillar orientation (`axis=x|y|z`), 4-way pane/bar connectivity (`north/east/south/west`, `waterlogged=false`), paired door `facing`/`half`/`hinge`, and ground/hanging decor deterministically for a given `(spec, ThemePalette, material_variant, seed)` while preserving predicted geometry and mapping `SemanticRole.UNKNOWN` explicitly to `unknown:semantic_role*`.

## 4. Three-Tier Validation & Reversible Repairs

Validation never conflates physics/syntax errors with house-specific aesthetics:
1. **Tier 1 (Mandatory Execution & Representation):** Valid bounds, palette integrity, intact multi-block pairs, valid block-state syntax, and anchor checks for placement-dependent blocks when survival-strict mode is enabled.
2. **Tier 2 (Profile-Specific Architectural Constraints):** Selected by target archetype (`enclosed_building` requires walkable cavity, entrance, overhead cover, ground support; `span_structure` allows open spans anchored at piers; `open_pavilion` waives wall enclosure; `freeform_fantasy` allows floating islands; `unspecified` enforces Tier 1 only).
3. **Tier 3 (Advisory Quality Scores):** Non-blocking metrics (symmetry, lighting, window/wall rhythm, material coherence, novelty distance).

Auto-repair is opt-in and emits an inspectable, reversible `RepairProposal` diff list (`(x, y, z, old_state, new_state, rule_id, reason)`), including strictly bounded pruning (`FLOATING_FRAGMENT_PRUNE`, `<= 4` voxels and `<= 2%` mass when a `>= 90%` grounded main structure exists) so localized fragment artifacts are fixed cleanly without concealing major structural collapses. Phase 4A ML pipelines always log **raw semantic validation**, **realized structure validation**, and **post-repair validation** strictly separately.

## 5. Independent Generation Modes & Evaluation

- Every run specifies an explicit `--mode procedural | retrieval | ml` with **zero silent fallbacks** between modes. Output artifacts stamp `generator_mode`, model/baseline ID, and `repair_applied`.
- `procedural` and `retrieval` remain standalone usable modes even without trained weights, and serve as matched-condition baselines for ML.
- **Evaluation Tuple:** Models are judged on `(Tier-1/2 raw pass rate, completion rate, role/proportion sanity, transform-aware nearest-neighbor IoU, inter-sample diversity, visual PNG contact sheets)`. Low training similarity is never treated as proof of quality without structural coherence and visual inspection.
- **Split Discipline:** Data splits (`train`/`val`/`test`) are grouped by `structure_family_id` + near-duplicate cluster prior to augmentation. Model/architecture selection uses `val` only; `test` remains frozen for milestone verification.

## 6. Future Execution Boundary

Offline construction planning (`planner.py`) emits a transport-agnostic `BuildPlan` containing `PLACE`, `REMOVE`, and `STOP` actions verified by exact voxel-for-voxel state replay from an empty grid. Future live Minecraft bot adapters (e.g., Mineflayer/Baritone) or local preview UIs consume `BuildPlan` cleanly without altering core data or ML modules.

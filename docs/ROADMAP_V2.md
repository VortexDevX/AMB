# AMB V2 Implementation Roadmap

Each phase ends with an explicit verification report and owner approval gate before the next phase starts. Do not advance into later phases if an earlier gate fails.

---

## Phase 0 — Package Consolidation & Hygiene *(Complete & Approved)*
- **Objective:** Establish a single canonical Python package and clean repository state while preserving all raw data, checkpoints, docs, and local edits.
- **Deliverables:** `pyproject.toml`, canonical `src/amb/`, consolidated `tests/test_amb.py`, `archive/v1/` (checkpoints, notebooks, V1 test scripts), `docs/archive/LEGACY_OVERVIEW.md`, SHA-256 baseline manifests (`archive/manifests/`), cleaned `.gitignore`, `docs/{ARCHITECTURE,ROADMAP,PROGRESS}_V2.md`.
- **Removed:** Nested `amb/` (`amb/.git`, `amb/amb/`), root duplicate package copies, `legacy/` & `amb/legacy/` (including dangling `160000` gitlink and exposed `.env*`), unrelated root scripts (`combiner.py`, `maker.py`, `tree.py`).
- **Acceptance Criteria:** Single `import amb` resolves to `src/amb/`; `pytest -q` runs once and passes; pre/post SHA-256 manifests match on all 1,977 schematics and 5 checkpoints; `Scrapper/schematics/` and `archive/v1/checkpoints/` are untracked from Git index without local deletion; active tree secret scan is clean.

## Phase 1 — Lossless Ingestion, Corpus Audit & Leak-Free Splits *(Complete & Approved)*
- **Objective:** Decode and audit all 1,977 local schematics honestly, strip terrain/non-building noise, and publish reproducible `train`/`val`/`test` manifests.
- **Implemented Modules:** `schema.py`, `palette.py`, `ingest.py` (NBT preflight + header dispatch, Sponge v1/v2/v3 varint+Palette, vectorized 64-bit multi-region negative-Size Litematica, MCEdit `AddBlocks` + `legacy:<id>:<data>` explicit warnings, resource limits), `validate.py` (Tier 1), `curate.py` (conservative bottom terrain strip, multi-label noise & 2D billboard quarantine, exact MD5 + `D4` dihedral + geometric `D4` near-duplicate family clustering, family-grouped `train`/`val`/`test` splits, orthographic contact sheets, `.npz` caching), and `cli.py` (`amb.cli audit`).
- **Dependencies:** Phase 0 approval; `nbtlib`, `litemapy`, `matplotlib`, `pytest` installed in editable environment.
- **Acceptance Criteria Status:**
  - Format-identified, decoded, oversized/corrupt, Tier-1 valid, multi-label quarantined, and technically eligible (`<= 64³`) counts reported transparently in `data_v2/audit_summary.json`.
  - Conversion statistics explicitly separate decoding failures, unsupported/unmapped legacy IDs, modded namespaces, and valid vanilla blocks with uncertain semantic roles (e.g., `minecraft:barrier`).
  - Automated tests (`tests/test_ingest.py`, `tests/test_curate.py`) cover MCEdit, Sponge v2/v3, Litematica 5/6/7-bit `litemapy` parity, vanilla `.nbt`, resource limits, `uint16`/`uint32` dihedral hashing, and near-duplicate family grouping (`17 passed` across V1+V2).
  - Exact, `D4` transform, and geometric `D4` near-duplicate deduplication and zero overlap under implemented detection criteria (`raw_md5`, `exact_d4_hash`, `role_mat_d4_hash`, and `D4` `occ_iou, role_iou >= 0.85`; not an absolute guarantee against every possible near-duplicate) verified across `train`/`val`/`test`.
  - 5 multi-view PNG contact sheets in `data_v2/visual_samples/` generated for independent owner review; category refinement (`other_building` ~59.5%) deferred to pre-conditional-generation work; `Scrapper/schematics/` remains `UNVERIFIED_SCRAPE` (`1,977/1,977` SHA-256 intact).

## Phase 2 — Deterministic Baselines, Validator, Planner & Exporters *(Complete & Approved With Refinements)*
- **Objective:** Ship a complete end-to-end non-ML AMB V2 that validates, plans, replays, visualizes, and exports coherent Minecraft builds.
- **Implemented Modules:** `schema.py` (`BuildSpec`, `RepairEdit`, `RepairProposal`, `ValidationReport`, `BuildAction`, `BuildPlan`), `palette.py` (`rotate_block_state_d4` handling `facing`, `axis`, `hinge`, stair/rail `shape`, and 4-way directional connections), `validate.py` (profile-aware Tier 1/2/3 normalizing active weights, creative vs physical placement-dependency survival feasibility, reversible `RepairProposal`), `planner.py` (dependency-ordered `BuildPlan` + exact empty-world replay verifier), `baselines.py` (`procedural` across 4 coherent archetypes / 6 themes + isolated non-destructive `retrieval` over `AuthorizedFixtureBank`), `export.py` (`.schem` v2, `.mcfunction` + parser, JSON bundle, orthographic views + progressive construction sequence PNGs), `eval.py` (`evaluate_mode`, `run_phase2_benchmark`), and `cli.py` (`generate`, `validate`, `benchmark`, `audit`).
- **Roadmap Scope Note:** Because raw `Scrapper/schematics/` licensing remains `UNVERIFIED_SCRAPE`, Phase 2 retrieval & matched-condition benchmarks ran on an explicitly authorized `14`-fixture synthetic bank (`AuthorizedFixtureBank`) rather than the scraped `val` split.
- **Acceptance Criteria Status:**
  - Exact empty-world replay reproduces target `CanonicalStructure` block states and coordinates identically (`10/10` procedural and `10/10` retrieval physical-placement replay pass).
  - Exported `.schem` (including `>127` varint palettes) and `.mcfunction` files pass internal exporter/parser round-trip verification (`1.0` internal round-trip rates; independent in-game Minecraft/WorldEdit import remains unverified).
  - `procedural` and `retrieval` execute independently via `--mode` with zero silent fallbacks (`24 passed in 16.16s`; raw & post-repair metrics logged in `data_v2/phase2_eval/phase2_benchmark.json`).

## Phase 3 — Experimental ML Bake-Off & Held-Out Benchmark *(First Learned Generator)*
- **Objective:** Train and compare minimal ML architectures under a fixed compute budget against Phase 2 baselines using `val`, then run a one-time milestone evaluation on frozen `test`.
- **Deliverables:** Unified training/evaluation loop (replacing standalone Kaggle model copies with thin notebooks calling `amb`), schema-versioned safe checkpoints (`safetensors` / `weights_only=True`), and comparison report across candidates (e.g., spatial blueprint predictor, retrieval-initialized refiner, frontier-masked sequential policy).
- **Fallback Contingency (If Clean Dataset <= 200–300 Builds):**
  1. Prioritize `16³`/`24³` architectural component learning extracted from larger builds + retrieval-conditioned spatial refinement.
  2. Test controlled procedural pretraining with strict template-similarity guards.
  3. **Stop-and-Reconsider Rule:** If no candidate demonstrates meaningful learned capability on `val`, halt advancement to Phase 4, diagnose data/representation bottlenecks, and reconsider the approach rather than forcing later phases.
- **Acceptance Criteria:** 1-structure and 10-structure overfit checks pass; raw (un-repaired) ML completes builds reliably on `val`, passes Tier-2/diversity/transform-aware similarity checks and visual contact-sheet review, runs on both CPU and GPU, and completes one frozen `test` milestone evaluation.

## Phase 4 — Style/Material Skinning, Components & Partial Completion
- **Objective:** Upgrade semantic geometry to rich, orientation-accurate Minecraft block palettes and enable partial-world completion.
- **Deliverables:** Deterministic state realizer + style/biome palette skinner, component-level composition (if warranted by Phase 3), masked partial-state conditioning (`starting_state`).
- **Dependencies:** Passing Phase 3 milestone gate.
- **Acceptance Criteria:** Generated blueprints realize coherently across multiple material themes with valid stair/door/waterlogged states, and partial footprints complete validly on held-out `val`/`test`.

## Phase 5+ — Deferred Extensions *(Only After Core Excels)*
- **Candidates:** Self-correcting validator-guided refinement loop (`PLACE`/`REMOVE`/`REPLAN`), terrain-heightmap adaptation, local LLM natural-language spec parser, lightweight local AMB Studio 3D previewer, and an optional live Mineflayer execution adapter consuming `BuildPlan`.

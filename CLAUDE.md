# AMB Agent Instructions

## Environment & Dependencies

- Canonical package: `src/amb/` installed editably (`pip install -e ".[io,viz,dev]"`), primary deps in `pyproject.toml` and `requirements.txt`.
- Key dependencies: `numpy`, `torch`, `nbtlib`, `litemapy`, `matplotlib`, `pytest`.
- Keep large datasets (`Scrapper/schematics/`), cached `.npz` datasets, checkpoints (`archive/v1/checkpoints/`, `checkpoints/`), and generated renders out of Git commits unless explicitly requested.

## Architecture & Development Workflow

- Before making design or code changes, read `docs/ARCHITECTURE_V2.md`, `docs/ROADMAP_V2.md`, and `docs/PROGRESS_V2.md` (alongside historical context in `docs/amb_problem_and_solution.md` and `docs/AUDIT.md`).
- **Blueprint-first hierarchical hybrid:** creative form and adaptation belong to Retrieval + ML; physics, ordering, block-state syntax, and 3-tier validation belong to deterministic code.
- **Authoritative lossless data:** preserve original raw files untouched; store canonical block states (`legacy:<id>:<data>` when unmapped) and `conversion_warnings` in `CanonicalStructure`. Treat semantic role grids (`SemanticView`) as derived, lossy views.
- **Independent generation modes:** `--mode procedural | retrieval | ml` must stay isolated with zero hidden fallbacks; always log pre-repair vs post-repair metrics separately.
- **Phase gates:** Do not advance across roadmap phases without passing the active phase's acceptance criteria and getting explicit owner approval.

## File-Scoped Commands

| Task                | Command                                                                                 |
| ------------------- | --------------------------------------------------------------------------------------- |
| Unit tests          | `python -m pytest -q` (or `python -m pytest path/to/test_file.py -q`)                   |
| Phase 1 corpus CLI  | `python -m amb.cli audit --input Scrapper/schematics --output data_v2`                  |
| Archived V1 smoke   | `python archive/v1/test/test_model.py --checkpoint archive/v1/checkpoints/best.pt --max-steps 50` |

## Model, Data & Validation Contracts

- Never fabricate block data on parse failures or coerce unknown blocks into structural roles (`WALL`, `FLOOR`, etc.).
- Bound compressed/decompressed bytes, voxel grid dimensions, and NBT recursion depth before allocating arrays.
- Deduplicate exact and dihedral-transformed structures and split `train`/`val`/`test` strictly by `structure_family_id` prior to augmentation. Keep `test` frozen between milestones.
- Never equate decreasing training loss or raw voxel novelty alone with quality; require Tier-1/2 validity, transform-aware similarity, diversity, exact coordinate/state replay checks, and multi-view visual inspection.
- Test CPU fallback; CUDA success alone is not portability proof.

## Safety, Provenance & Git

- Treat `Scrapper/schematics/` and external builds as license/provenance-sensitive (`UNVERIFIED_SCRAPE` unless verified); never redistribute without license clearance.
- Never commit secrets, `.env` files, raw schematics, or binary checkpoints.
- Commit, rewrite Git history, or push only when explicitly requested. Inspect diffs and run secret scans beforehand, preserve existing Git identity without AI attribution trailers, and use one concise natural commit subject.

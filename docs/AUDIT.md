# **AMB — Independent technical audit**

**Repository:** [VortexDevX/AMB](https://github.com/VortexDevX/AMB?utm_source=chatgpt.com)\
**Branch:** `main`\
**Reviewed commit:** [`a8404be3`](https://github.com/VortexDevX/AMB/commit/a8404be32389d997c4b1298b9d04f4190f341ea9?utm_source=chatgpt.com)\
**Review type:** Read-only source-code and architectural audit

## **Executive summary**

I agree with several of your agent's findings, having independently verified them against the GitHub source. However, I would go further in challenging AMB's underlying approach.

**AMB has three fundamental problems:**

- **Data integrity:** The preprocessing pipeline destroys or misinterprets valuable architectural information.
- **Learning formulation:** The model is expected to make construction decisions without sufficient information about what it is supposed to build.
- **Architecture and execution:** The neural network, training pipeline and inference engine operate under inconsistent assumptions.

Fixing the existing bugs would make AMB more functional, but it would not necessarily make it a capable autonomous builder.

## **Technical assessment**

Qualitative assessment from the inspected source code, not benchmark scores.

Project concept

8/10

Current ML formulation

3/10

Model architecture

3/10

Data pipeline

2/10

Training reliability

2/10

Inference reliability

2/10

Code organization

3/10

Future potential

8/10

The concept is worth preserving. The current implementation needs substantial restructuring.

My review is based on the committed GitHub source. The local dataset, checkpoint execution results and `.agents/skills/` files are not independently accessible in my environment. Direct repository cloning was also unavailable, so this is a static review through GitHub rather than a full runtime audit. I will distinguish those limitations from confirmed source-code findings.

# **1. Problems and fixes**

## **P0 — Fundamental problems**

### **1.1 The model doesn't know what it is building**

This is arguably the most important conceptual problem, and I would give it more attention than your agent did.

The current model receives:

- The partially built structure.
- The current construction phase.
- Construction progress.

It predicts the next block's position and type.

At the beginning of generation, different buildings can have identical model inputs but require different actions. An unconditional generative model can theoretically learn this distribution and sample different trajectories, but AMB has no explicit mechanism to commit to a particular architectural intent and maintain it throughout construction.

Deterministic generation further reduces diversity.

**Fix:** Introduce persistent conditioning, such as structure type, target dimensions, footprint, style or a learned design representation.

Do not expect a partially completed voxel grid alone to encode every decision about an unfinished building.

**Evidence:** [BuilderTransformer.forward(), lines 183–223](https://github.com/VortexDevX/AMB/blob/a8404be32389d997c4b1298b9d04f4190f341ea9/amb/models/builder_transformer.py?utm_source=chatgpt.com#L183-L223).

### **1.2 The training process gives the model information unavailable during inference**

Training supplies two values derived from the completed target structure:

- Phase is taken directly from the ground-truth next action.
- Progress is calculated using the total number of blocks the finished structure contains.

During inference, phase and progress are estimated using the maximum allowed generation steps.

| Input                         | Training                           | Inference                        |
| ----------------------------- | ---------------------------------- | -------------------------------- |
| Phase                         | Correct phase of target action     | Heuristic thresholds             |
| Progress                      | Fraction of actual build completed | Fraction of step budget consumed |
| Position for block prediction | Ground-truth coordinate            | Predicted coordinate             |

For example, a finished 100-block structure would have progress `1.0` during training. During generation with a 1,000-step budget, placing 100 blocks would produce approximately `0.1` progress.

There is a deeper issue here than inconsistent calculations: **the phase input can reveal information about the correct output during training.** The model can learn shortcuts from the phase instead of learning structural reasoning.

**Fix:** Predict phase transitions and termination from observable state, or let an explicit construction planner manage them. Never supply training inputs that cannot be reproduced during inference.

**Evidence:** [Sequence generator, lines 126–167](https://github.com/VortexDevX/AMB/blob/a8404be32389d997c4b1298b9d04f4190f341ea9/amb/data/sequence_generator.py?utm_source=chatgpt.com#L126-L167), [training loop, lines 61–79](https://github.com/VortexDevX/AMB/blob/a8404be32389d997c4b1298b9d04f4190f341ea9/amb/training/train.py?utm_source=chatgpt.com#L61-L79), [inference generator, lines 87–127](https://github.com/VortexDevX/AMB/blob/a8404be32389d997c4b1298b9d04f4190f341ea9/amb/inference/generator.py?utm_source=chatgpt.com#L87-L127).

### **1.3 The Transformer architecture is largely unjustified**

I independently confirmed your agent's finding.

The state encoder compresses the complete voxel grid into one feature vector, which is then converted into a sequence containing exactly one token.

With one token, self-attention cannot learn relationships between different tokens. The layers still perform transformations, but the central benefit of using a Transformer is absent.

Meanwhile, global average pooling removes explicit spatial organization before the model attempts to predict precise spatial coordinates.

**Fix:** Replace it with a lightweight spatial 3D CNN or U-Net policy that outputs scores directly for candidate voxel positions. Establish this simpler baseline before introducing actual multi-token attention.

**Evidence:** [StateEncoder, lines 58–95](https://github.com/VortexDevX/AMB/blob/a8404be32389d997c4b1298b9d04f4190f341ea9/amb/models/state_encoder.py?utm_source=chatgpt.com#L58-L95), [BuilderTransformer, lines 204–223](https://github.com/VortexDevX/AMB/blob/a8404be32389d997c4b1298b9d04f4190f341ea9/amb/models/builder_transformer.py?utm_source=chatgpt.com#L204-L223).

### **1.4 The training targets penalize perfectly valid construction decisions**

The sequence generator randomizes block placement order within construction layers.

Suppose a partially completed foundation has four valid next positions. The training sample selects one of those positions as the correct answer. Cross-entropy then penalizes the other three, even if all four would eventually produce exactly the same building.

The model is partly learning arbitrary construction ordering rather than architectural correctness.

**Fix:**

Use deterministic construction ordering initially. Later, introduce multiple valid target actions or a set-based objective that rewards any placement consistent with the intended structure.

This is important for sample efficiency. Generating thousands of ambiguous actions from a building does not automatically produce thousands of useful independent examples.

**Evidence:** [BuildSequenceGenerator, lines 61–122](https://github.com/VortexDevX/AMB/blob/a8404be32389d997c4b1298b9d04f4190f341ea9/amb/data/sequence_generator.py?utm_source=chatgpt.com#L61-L122).

### **1.5 The inference engine cannot reliably recover from mistakes**

The generator predicts an action, checks whether it is valid, and silently skips it if it isn't.

However, the model is not prevented from selecting that same invalid position again.

There is also an implementation error in `predict_action()` where a newly calculated block prediction is immediately overwritten by an earlier prediction. During sampling, the selected block type can correspond to a different coordinate.

**Fix:**

- Mask invalid positions before action selection.
- Predict block type using the actual selected position.
- Introduce explicit `PLACE`, `STOP` and failure outcomes.
- Detect stalled generation.
- Separate successful placements from attempted actions.
- Validate starting states and handle cases where no valid actions remain.

**Evidence:** [Generator, lines 102–135](https://github.com/VortexDevX/AMB/blob/main/amb/inference/generator.py?utm_source=chatgpt.com#L102-L135), [BuilderTransformer, lines 225–267](https://github.com/VortexDevX/AMB/blob/main/amb/models/builder_transformer.py?utm_source=chatgpt.com#L225-L267).

### **1.6 STOP is implemented incorrectly**

STOP is represented as an action at coordinate `(0, 0, 0)` with block type `0` and phase `0`.

The position loss is still calculated for this action. Consequently, the model is penalized unless it predicts the origin when a building is finished.

Stopping construction and placing a block are fundamentally different decisions. They should not share position supervision.

**Fix:** Introduce a dedicated termination head and exclude STOP samples from position and material losses.

**Evidence:** [AMBLoss, lines 57–95](https://github.com/VortexDevX/AMB/blob/main/amb/training/losses.py?utm_source=chatgpt.com#L57-L95).

## **P1 — Data integrity and training problems**

### **1.7 Schematic processing actively corrupts the dataset**

I confirmed several serious issues in the schematic loader.

| Problem                               | Consequence                                         |
| ------------------------------------- | --------------------------------------------------- |
| File extension-based format detection | Misnamed files are rejected                         |
| Missing Sponge palette decoding       | Incorrect block identities                          |
| Incomplete Litematica parsing         | Incomplete structures                               |
| Fake solid-cube fallback              | Fabricated training data                            |
| Fixed corner cropping                 | Buildings lose their architectural meaning          |
| Missing parser dependency             | Unreliable environment setup                        |
| Loss of block-state properties        | Block orientation and material information are lost |

The most alarming implementation is:

```
blocks = bytes([1] * min(total_blocks, 32768))
```

When the fallback Litematica parser cannot properly reconstruct a structure, it fabricates solid blocks.

A model cannot learn meaningful architecture from buildings that the parser has helpfully converted into bricks of nonsense.

**Fix:** Rebuild schematic ingestion around reliable NBT parsing, format-specific adapters, strict validation and a lossless intermediate representation. Failed parsing must never silently become training data.

**Evidence:** [Schematic loader](https://github.com/VortexDevX/AMB/blob/main/amb/data/schematic_loader.py?utm_source=chatgpt.com), [Requirements](https://github.com/VortexDevX/AMB/blob/main/requirements.txt?utm_source=chatgpt.com).

### **1.8 Semantic roles are assigned without architectural context**

The existing simplifier attempts to determine structural roles primarily from Minecraft block IDs and names.

But a material does not inherently determine its architectural role.

[Minecraft medievil castle walls – Artofit](https://images.openai.com/static-rsc-4/9H6WM7uiuCAp4DCwWjeLcyl4u_0jPGkq8bWdJGN7LYeCexMLwFRVAs2Ws9_fuTyNP3A5cwwkbwOY8KS_y4qzFmfYF52dQ3GumObbLuJBBoMY4O12zGr9BEBYngrSOb-jBw00tCKEtxCxzE3kULk5I_u6DWUI6I4Zj0jIA7-f6-g?purpose=inline)

**Stone bricks as walls**

[Постройка Просторный замок в Minecraft](https://images.openai.com/static-rsc-4/24GVix0zD83zIn_9CC5J9GyKmBQP68qianyYY-uIQ8sHQ3TdWCAHDdo6ZKGP0HUTbb6AOrIyZ3ZskEAludgwnQUradCRO7op3-hqxeLb35G2_DM9iqZo8wKuBSYd7g1NQ8dxOT_nkS7RP8J0w5CRcRZSsPP0tysuyt7QnU_IzcE?purpose=inline)

**Stone bricks as flooring**

[Cómo hacer un techo Minecraft \[Tutorial\]](https://images.openai.com/static-rsc-4/PSnJIpn4i52UGW6yKH_dhWjOUR-EFIrKquwhXIwLhniLJtEKjnjv79uJje46gMuAEBaupKirzv_0mBUKSJZ23C05WZv1QW6wQZCkYVpwjBScBYvHGRjudLAqyLVXOZVxrZvtlmECMj0BGGIkEEl2hol2sCfymEY4Xb8zqJv2n20?purpose=inline)

**Stairs as roofing**

[Minecraft House Interior with Staircase](https://images.openai.com/static-rsc-4/nXBxiFXdo9YTqRe3NPksj8I2DryrR2Bc38O1DMjLXx-F-2oCTfHIhutY9uXz47wU_P3lkEpR7HdDnecjCp1WTpW_KBfBMiPnpBb7b-BUzSzpwWUiuOTCQvcSoC4AdVRrvrieb50VMWRqcYg__yn_bZYjcgTC7yL2ejeIGoAxGiQ?purpose=inline)

**Stairs as staircases**

The same material can have multiple architectural purposes.

Currently, stairs and slabs generally become roofs, unknown blocks generally become walls, and walls at ground level become floors.

**Fix:** Separate material classification from architectural role inference. Use geometry, neighboring blocks, height, connectivity and orientation to infer roles. Preserve original block information even when semantic classification is uncertain.

**Evidence:** [BlockSimplifier](https://github.com/VortexDevX/AMB/blob/main/amb/data/simplifier.py?utm_source=chatgpt.com).

### **1.9 The phase system is too rigid**

The current construction hierarchy is:

Foundation → Walls → Roof → Windows → Details.

This might work for a basic single-storey house, but it becomes problematic for multi-storey buildings, bridges, towers, underground structures and complex roofs.

The phase segmenter also classifies all floors as foundation and potentially classifies the highest blocks as roofing.

**Fix:** Treat construction phases as flexible component dependencies instead of a universal five-step process.

For example, a three-storey building could have separate foundation, floor, wall and staircase components for each storey.

Additionally, distinguish Minecraft's actual placement requirements from optional architectural constraints. Most solid Minecraft blocks can float, while certain other blocks require specific support.

**Evidence:** [PhaseSegmenter, lines 52–104](https://github.com/VortexDevX/AMB/blob/main/amb/data/phase_segmenter.py?utm_source=chatgpt.com#L52-L104).

### **1.10 The dataset implementation will not scale efficiently**

Every construction step stores a copy of the partial voxel grid.

Consider the approximate memory required for a single structure, using the existing 32-bit state representation.

**Estimated dataset caching memory**

Raw voxel states with four rotations, excluding Python objects, tensors and other overhead.

16³32³64³

Average structure occupancy

**20%**

Structures

**1,000**

Training samples

# **3,280,000**

Estimated raw memory

# **50.05 GiB**

The non-cached implementation isn't a satisfactory alternative either. It repeatedly regenerates construction samples, ignores rotation indexing and can produce inconsistent results for the same dataset index.

**Fix:** Store compact construction trajectories and reconstruct only the required partial state. Use deterministic indexing, lazy sampling, optional intermediate snapshots and bounded caching.

**Evidence:** [AMBDataset, lines 153–249](https://github.com/VortexDevX/AMB/blob/main/amb/data/dataset.py?utm_source=chatgpt.com#L153-L249).

### **1.11 Training metrics do not demonstrate building ability**

The notebooks select their best models using training loss or training position accuracy.

There is no proper held-out structure evaluation in those notebook pipelines.

Additionally, the block accuracy metric can look reasonable even when the model mainly predicts the dominant structural role.

AMB needs to distinguish between:

| Metric               | What it actually demonstrates                          |
| -------------------- | ------------------------------------------------------ |
| Training loss        | How well the model fits training examples              |
| Next-action accuracy | How well it matches a particular construction sequence |
| Rollout completion   | Whether it can finish an entire building               |
| Structural validity  | Whether the result forms a coherent structure          |
| Generalization       | Whether it works on unseen designs                     |
| Diversity            | Whether it generates meaningfully different buildings  |

**Fix:** Split datasets by source structure before augmentation and select checkpoints using held-out, complete-generation metrics.

**Evidence:** [Curriculum notebook](https://github.com/VortexDevX/AMB/blob/main/kaggle_curriculum.ipynb?utm_source=chatgpt.com), [V3 notebook](https://github.com/VortexDevX/AMB/blob/main/kaggle_v3.ipynb?utm_source=chatgpt.com), [Training loop](https://github.com/VortexDevX/AMB/blob/main/amb/training/train.py?utm_source=chatgpt.com).

### **1.12 The notebooks and Python package are separate implementations**

This deserves more attention than ordinary code duplication.

There are three architectures:

| Implementation                       | Model                |
| ------------------------------------ | -------------------- |
| Main Python package                  | `BuilderTransformer` |
| Curriculum notebook and testing code | `SmallModel`         |
| V3 notebook                          | `SimpleModel`        |

The notebooks also have their own dataset processing, model definitions, training loops and inference logic.

Therefore, fixing the primary Python package does not automatically fix Kaggle training.

**Fix:** Make the notebooks thin interfaces to the canonical Python package. They should configure and launch experiments, not reimplement them.

Otherwise, your next training session could use an entirely different implementation from the one you just spent days repairing.

**Evidence:** [Kaggle curriculum](https://github.com/VortexDevX/AMB/blob/main/kaggle_curriculum.ipynb?utm_source=chatgpt.com), [Kaggle V3](https://github.com/VortexDevX/AMB/blob/main/kaggle_v3.ipynb?utm_source=chatgpt.com), [Test model](https://github.com/VortexDevX/AMB/blob/main/test/model.py?utm_source=chatgpt.com).

## **P2 — Engineering and maintainability problems**

These problems are less conceptually interesting but still need addressing.

| Finding                          | Recommended fix                                                        |
| -------------------------------- | ---------------------------------------------------------------------- |
| Triple-nested package copies     | Establish a single canonical `src/amb/` package                        |
| Incompatible checkpoint formats  | Store architecture, configuration, vocabulary and schema version       |
| Checkpoint loading security      | Explicitly use safe weight loading                                     |
| Missing robust packaging         | Introduce `pyproject.toml` and dependency groups                       |
| Inadequate smoke tests           | Add assertions, regression tests and full rollout tests                |
| Misleading reconstruction method | Actually condition on or compare against the target structure          |
| Inconsistent device handling     | Centralize CPU/CUDA configuration                                      |
| Stale dataset hash indexing      | Rebuild manifests from actual existing files                           |
| Incomplete scraper               | Add reliable retries, deduplication and download validation            |
| Missing dataset provenance       | Record source, creator, licensing and permitted usage                  |
| Unnecessary repository files     | Separate development utilities, research artifacts and production code |
| Unbounded parsing resources      | Limit decompression size, dimensions and malformed input processing    |
| Inconsistent validation metrics  | Aggregate sample-weighted metrics and global confusion counts          |

I directly confirmed the package duplication by fetching `models/builder_transformer.py`, `amb/models/builder_transformer.py` and `amb/amb/models/builder_transformer.py`.

Relevant sources: [Repository README](https://github.com/VortexDevX/AMB/blob/main/README.md?utm_source=chatgpt.com), [Dataset organizer](https://github.com/VortexDevX/AMB/blob/main/datasets/organize.py?utm_source=chatgpt.com), [Downloader](https://github.com/VortexDevX/AMB/blob/main/Scrapper/tools/downloader.py?utm_source=chatgpt.com), [Inference generator](https://github.com/VortexDevX/AMB/blob/main/amb/inference/generator.py?utm_source=chatgpt.com), [Smoke tests](https://github.com/VortexDevX/AMB/blob/main/amb/test_amb.py?utm_source=chatgpt.com).

## **Legacy verdict**

The legacy documentation describes a per-structure-type 3D U-Net trained using synthetic structures. It also documents earlier failed real-data experiments and conditioning problems.

I would **not restore the legacy implementation**.

However, I disagree with treating one-shot generation itself as a failed concept. The failure of one particular implementation is not proof that an entire class of approaches is unsuitable.

Preserve useful research notes and integration concepts, tag the historical implementation where possible, then remove the redundant legacy directories from the active project.

**Evidence:** [Legacy project overview](https://github.com/VortexDevX/AMB/blob/main/legacy/OLD%20PROJECT%20OVERVIEW.md?utm_source=chatgpt.com), [Problem and solution document](https://github.com/VortexDevX/AMB/blob/main/docs/amb_problem_and_solution.md?utm_source=chatgpt.com).

# **2. Future improvements and suggestions**

From this point onward, assume all the previously identified problems have been resolved.

These are independent opportunities to make AMB a substantially more capable project, rather than additional bug fixes.

## **2.1 Hierarchical building intelligence**

Top recommendation

I would fundamentally reconsider whether individual block placement should be AMB's primary unit of intelligence.

Imagine teaching a human to build a castle by making them predict the coordinates of every individual brick without first understanding the castle's design.

That is approximately what the existing approach attempts.

Instead, introduce multiple abstraction levels.

The ML component could learn architectural decisions, while a deterministic construction planner handles repetitive block placements.

**Benefits:** Better global coherence, lower computational requirements, easier debugging and improved scalability.

**Trade-off:** Requires designing an intermediate architectural representation.

**Feasibility:** High, if initially limited to basic houses and towers.

## **2.2 Introduce an architectural building language**

Rather than learning exclusively from raw voxels, create a structured representation of buildings.

For example:

```
structure:
  type: house
  style: medieval
  dimensions: [12, 9, 10]

components:
  - type: foundation
    size: [12, 10]

  - type: walls
    height: 5
    material: oak_planks

  - type: doorway
    side: south
    centered: true

  - type: windows
    layout: symmetric

  - type: roof
    shape: gable
    material: spruce_stairs
```

An AMB compiler could convert this representation into a voxel blueprint and then into executable construction actions.

Eventually, a small model could generate these architectural instructions instead of thousands of individual block predictions.

This would also make generated buildings editable before construction.

**Feasibility:** High.

**Trade-off:** An excessively rigid building language could restrict creative designs. It should support custom voxel components as an escape hatch.

## **2.3 Learn reusable architectural components**

Instead of training AMB exclusively on entire buildings, allow it to learn architectural patterns.

[Minecraft Builds & Tutorials on Instagram: “Creative Window Designs ☀️ By: @rale_design - Follow … | Minecraft blueprints, Minecraft tutorial, Easy minecraft houses](https://images.openai.com/static-rsc-4/VqGmBh7S7EZYmcFpGJLxnQfviUStbo609iya4fbXnNwdg_C-pSs4BmsUA8UR6iAhvSp4sfXEjtjK63_uPboDZqsyQbE63NKLVvqLOxLuffv0gtGACwb-vKF_BmbYSKIw2weDROzwZo_Fcs0bhYxVpbMPRm2GjdygeaTc8OSeGE8?purpose=inline)

Windows

[Here's my 5th guide that has 11 different roof profiles that you can try out in your builds. : r/Minecraft](https://images.openai.com/static-rsc-4/xcYWFsUVoLMaDey1b79cbtO5sUntnSkcj0RwbiO2k-2HoBdVfwnECaNZN6bPSelu7OVJDlPbJaYSN-bCZ_nBpZACVBzH0Te3BxWHe1va8BzUmXI7hqKgcCX_ggEMN_aHCLjJLXsbFIrBWAS7VIBy94-KfF5yo_YbrKfyJnXkyk4?purpose=inline)

Roofs

[Minecraft Stone Archway](https://images.openai.com/static-rsc-4/9tlG-l2KHL5nsZojOf8BtNylyThUyPw22FmekIjJ9fACMyb1hizz147D-n5LeIOEHW9C3TU_ZpFo0lPTmzCND7CB4YXCrvObj8SQlIR_tSNLE8Xl4_ABoFiLplmNfG4M74452ud2z8Cqna7WCKiCq7SqFEQ-DddvEcUnrdFgBlo?purpose=inline)

Archways

[FischVogels House Blocks - Medieval | MCModels](https://images.openai.com/static-rsc-4/NT6eriqr-m2yK8vf3SDZUU6IGnbXQScbnbx-0XiruKawFMhjwubhrh3LXh89Xsn5osj5yu-eKZ1s23Q-EUCKvuuSCpi1QyTJgJHQM7FJgejKwTJLTBf0jht5-sveQ38rDV1eyKewgjK3WLZCLF_RrTvVR3oX-kY5xgJcgypXM4g?purpose=inline)

Wall patterns

[Stairs Design Minecraft](https://images.openai.com/static-rsc-4/b6uvI60yfuPY8zzEhMcMnVY4WzyBLAa05eZCFUUtDfONwsC8ridNwUDUA4PMNu9MNQdFslSaNg3ckbPjNJi1I2CrPJaQ-z3_5of155HrWjkkBtGv-q1GlLMgw529fh2gL11Y0oggYVv7MNWe1R1b0JkHDRrYtX_QYfK-cX_5DzU?purpose=inline)

Staircases

[Fantasy Iron Farm Tower - Minecraft](https://images.openai.com/static-rsc-4/PZWECpIyoN1b4YFX3HjjHpLiKQZdoLnwCUAWi3-BWfe0j0DbqpJMZ239xiP34E3RS8BQkMFwFSKLiebO_W3zze_u0SYdkISn4JZgbfyUVfsYG1df3ZOz9MmkhFdunukDdJzxap6VyPXGklWsyixV_9GpgeRCkxhvZdkPX_jmqF8?purpose=inline)

Tower tops

This directly addresses your limited training data.

One castle might provide dozens of reusable architectural components, although they must still be grouped correctly for evaluation and deduplication.

AMB could learn how to generate, combine and modify these components to construct novel buildings.

**Feasibility:** Medium to high.

**Trade-off:** Automatically extracting clean architectural components is itself a challenging geometry problem.

## **2.4 Retrieval-augmented building generation**

You already understand the concept of retrieval-augmented AI from software development. Apply a similar principle to Minecraft.

Create a searchable library of structures and architectural components.

"Build a medieval tower"

**Retrieve relevant architectural examples**

[Circular Minecraft House with Ivy](https://images.openai.com/static-rsc-4/W2pcHjJqEIYD83pmulutPERkWGbdVVsRoaKJ03-psL6ohq59T12LEKEYxW_oqZ0_8Yevhd7w-RiqlGrGYxZueXZFqYUcFvLxDv4wEWdT3gsw3Glsdnj6bb90Odgp2mvDZx88UsM3ciUVKb5ddUxWefoocswlsupN6rfmYxg0Lkk?purpose=inline)

Base

[Medieval tower house in minecraft – Artofit](https://images.openai.com/static-rsc-4/GWiwjNRLegStT7ZrUjPkiDeOHOshh76pnFmGogsARuVZtQRAmcVVuOLlFPENqLbDORe14cVvMOzwvK5JBi-Umw26lI8eV4bVdK89yxKzp7uy0bfYtF-NDm2yAeXvyfbPRnc0_sZtFUTGkEC4tGNhrRTlNo-_jX9IuOidO4fY-dE?purpose=inline)

Windows

[32 Things to Build in Minecraft When You're Bored 2025 - Mom's Got the Stuff | Minecraft castle, Minecraft houses, Minecraft blueprints](https://images.openai.com/static-rsc-4/AFMz0kCzjCP56y5VMwgRW0l34odE3OFdzO_zmVu_wyAZt0BBT8Xg_6CRV3_bKdi1ZYTZNXzwYNweU5gYzPX1ZF2ykJnn5Z5QnRL9XvjN2e_36LGLG_-eaBvF9bvIfpnoSBYPjAoVA-DLk7VRbSA3FV5PbvEanhV7lsVSEQFgy3Q?purpose=inline)

Roof

**Adapt and combine components**

Generate validated structure

Instead of memorizing every architectural pattern in model weights, AMB retrieves relevant examples and adapts them.

This can reduce the required model size and training burden substantially.

Start with metadata and geometric similarity. A vector database isn't necessary until you have demonstrated that simpler retrieval is insufficient.

**Feasibility:** High.

**Trade-off:** Requires tracking originality and avoiding unwanted reproduction of existing builds.

## **2.5 Make synthetic data useful rather than abandoning it**

Your previous synthetic training failed. That doesn't mean synthetic training has no value.

I would replace arbitrary voxel generators with a configurable procedural architecture engine.

Generate examples by varying:

- Dimensions and floor plans.
- Roof pitch and shape.
- Window spacing.
- Number of floors.
- Structural symmetry.
- Architectural style.
- Material palettes.
- Component combinations.

Each generated structure would automatically have correct labels, known architectural components and valid construction plans.

Use real schematics to learn architectural diversity and procedural structures to teach controlled construction behavior.

A sufficiently good procedural generator also becomes a usable AMB feature in its own right, even before training succeeds.

## **2.6 Build a self-correcting generation system**

Current AMB makes irreversible placement decisions.

A more capable builder should inspect its work and correct mistakes.

Potential actions could include `PLACE`, `REMOVE`, `REPLACE`, `ROTATE`, `REPLAN` and `FINISH`.

A validator would detect broken symmetry, inaccessible rooms, incomplete roofs, blocked doorways and other violations of the intended design.

Initially, this can be entirely rule-based. Learned correction policies or reinforcement learning can be introduced later.

**Value:** AMB becomes a system capable of repairing generated or existing structures rather than merely placing blocks.

## **2.7 Separate structural design and visual style**

[Get more from Airtugmc on Patreon | Minecraft houses, Minecraft house plans, Minecraft cottage](https://images.openai.com/static-rsc-4/vHxhGfMhiJJhi2fntwGvIGceY1QGsnkSlrDJO0CUE0eLm3NM2VzPqIon9h4GtjQKrXp1ivhWBNoCyXQeDwSK_eW1pix0VVOxC3MYPQUJTU-V6ATPWqTGSs8UhCTxfT-BulzlgHY6bL8tN5wY6iJwCsWscfU2RdLoR522Z3SS7_k?purpose=inline)

Medieval

[7 amazing modern house designs for Minecraft in 2022](https://images.openai.com/static-rsc-4/_JB_wu-xVU6sV-k5QuMHpoyT7h4EH8xCu1rbYo3t6kRMwO7C7LgKsuce49XdvqQDNfjgtbnNN306TGAB081a1cAjgO5DJ-pP6hl6tnMhlKTS3VRlj7b3DlpRAI6Bpv-HWXI1xFaDbbjfcUWlLH6REqSsRulQ1yk9dqxKNII_4H0?purpose=inline)

Modern

[\[ベスト\] minecraft 魔女の家 284949-Minecraft 魔女の家](https://images.openai.com/static-rsc-4/_kNgWysVd-KGG0D_fnZGO8iGKAaDF5m7GjFrZk7Va9-Poy6kDpYDEoxR_qIn9xtN42pRRZyMdzux7g1o34LoQD1eJADofETKFT4ZCKdIrjYB7wU3p-9yiNf2PgHVuMWHzXO0XB9kyIMWMXfHc0S4gQrKSbcenOT15AeMX2D8yNs?purpose=inline)

Fantasy

Allow the same underlying structure to be adapted to different visual styles through palette mapping, decorative components and material constraints.

Features could include biome-specific materials, survival-friendly palettes, material budgets, block substitutions and style presets.

This provides considerable practical value without requiring a large neural network.

## **2.8 Terrain-aware construction**

Real Minecraft buildings rarely exist in perfectly empty cubic environments.

AMB could accept surrounding terrain and adapt its construction accordingly.

[Shr3k on Instagram: "Medieval Builds🔥🔥 . By @loading_the_builder -Follow: @minecraft.lover8848 . . . . #minecraft #minecraftmedieval #minecraftbase #minecraft… | Minecraft houses, Minecraft architecture, Minecraft house plans](https://images.openai.com/static-rsc-4/ssVJL9nx3biew9E27XfaSH8GrdeKZ_DJQ71mUjRSNbqFYDR7lo0Cp8hRM7wFPQUEw1jyPKUiOe5FLXpC_OGhPnAA4wbhzcZdcyFOKJb47ggZ9nq8u46volg1KzVMXWlBQEMLgrTJ5-i1grFwiL6llqu83BTWdA90ATkB4zR1HPc?purpose=inline)

[Minecraft medieval bridge – Artofit](https://images.openai.com/static-rsc-4/0nN83xT79rNZK48jN4KOTeRzDSUxBdTGeHi4C7y6NgVbfj6g3egND7XYPiVrecmdNJwGciVh8odsnKyaS7Twv4Tqmy1MZ3YPfTv2J5rY66ylwc9jeTp8-Q38YsCo9XdI-Rbr2w1yuguxd_aUqYaR7O8cZoMceXvHnzlg5uSmcPI?purpose=inline)

[TrixyBlox on Instagram: "▪️ 3 survival mountain house designs ⛏️ 🗻🏚️——————————————————————————— ▪️Check out the video out on my YouTube 🎥 ▪️Shaders: BSL 🌄 ⚠… | Minecraft houses, Minecraft houses survival, Cool minecraft houses](https://images.openai.com/static-rsc-4/2o-bJRrK0vJutv4f8ZVkq3J9lCm8-c1FWT5bA294__3mpqxNdQLS6jHhBggBSCo8VZkL-5CYJTW5YGOWOLk9ic4TYl6Ie7dFvV3d6U60GQBnBLk43kitZhokffyCPHximMqFSjKsBqu07mWdWbCXKPP_yKdx8iS34cC2Rr0QjQc?purpose=inline)

17

Potential capabilities include foundation height adaptation, terrain leveling, slope-aware construction, bridges between terrain points and entrance alignment with surrounding paths.

This would make AMB significantly more interesting than a generic voxel generator.

**Feasibility:** Medium.

**Trade-off:** The environment adds substantially more complexity to planning and validation.

## **2.9 Develop an AMB Studio**

This is a future product direction rather than a requirement for the ML experiments.

A local application providing:

**AMB Studio**

Concept interface

Structure settings

Type

House

Style

Medieval

Dimensions

12 × 10 × 9

Generate

[1 Chunk | Medieval House \[DOWNLOAD\] Minecraft Map](https://images.openai.com/static-rsc-4/lY_vuqeQB1p6bigzzzojO8Z99lbxyP2K7OI2P-tBSaEjVpH3O1y7i_p3TenDEQYyfFPwTE96T1O_b_00zUStArMDHsP1eqRD9q9XEhKjEl5JP77EcETCu6pDFxCJ-TprA3uxZnDPe-dkLcn-0qk4795EjnoFRhHj5ZME1MTsXUQ?purpose=inline)

[planetminecraft.com](https://www.planetminecraft.com/project/1-chunk-medieval-house-download/?utm_source=chatgpt.com)

3D preview

Blueprint

Materials

Build sequence

Export

The eventual application could support dataset inspection, model comparisons, generation previews, construction playback, editing, material estimates and Minecraft export.

Given your full-stack development experience, this is something you could realistically build around a working Python core.

But build the engine first. A beautiful dashboard displaying three floating walls would be a rather depressing achievement.

## **2.10 Natural language building control**

Eventually, AMB could accept instructions such as:

> Build a two-storey medieval house with a balcony, an entrance facing south and a spruce roof. Keep it within 15×15 blocks.

A local LLM could convert the request into the architectural building language proposed earlier.

User's natural language request

Local LLM via LM Studio

Structured architecture specification

AMB design and construction engine

Validated Minecraft building

The LLM handles interpreting intent. AMB handles geometry, architectural generation, validation and construction.

This is particularly compatible with your existing LM Studio workflow, and it avoids needing to train a large language model yourself.&#x20;

## **2.11 Advanced research directions**

These are worth experimenting with once AMB has a reliable baseline.

| Research direction                  | Purpose                                             | Difficulty |
| ----------------------------------- | --------------------------------------------------- | ---------- |
| Sparse spatial Transformers         | Learn long-range structural relationships           | High       |
| Graph neural networks               | Model relationships between building components     | High       |
| Discrete diffusion models           | Generate and refine voxel blueprints                | Very high  |
| Imitation learning                  | Learn valid construction strategies                 | Medium     |
| Reinforcement learning              | Improve full-generation architectural quality       | Very high  |
| Multi-scale generation              | Generate overall shape before fine details          | High       |
| Learned architectural embeddings    | Retrieve and combine similar building components    | Medium     |
| Constraint-guided search            | Explore alternative valid construction actions      | Medium     |
| Procedural-neural hybrid generation | Combine deterministic rules with learned creativity | Medium     |

I would not immediately implement reinforcement learning or a large sparse Transformer.

Standard cached Transformer attention, for instance, still grows in cost with the number of previous tokens. It does not provide constant-cost generation indefinitely. Larger models and longer construction sequences could quickly consume your computational resources.

These techniques should earn their place through experiments rather than being included because they sound impressive.

# **3. Which architecture should AMB use?**

I see four serious options.

| Approach                   | Data requirements    | Compute              | Controllability | Development complexity |
| -------------------------- | -------------------- | -------------------- | --------------- | ---------------------- |
| Pure sequential voxel ML   | High                 | High                 | Low–medium      | High                   |
| One-shot voxel generation  | High                 | Medium–high          | Medium          | Medium                 |
| Procedural generation only | Low                  | Low                  | High            | Medium                 |
| Hierarchical hybrid AI     | Low–medium initially | Low–medium initially | High            | High                   |

These are relative estimates for AMB, not measured benchmark results.

**I recommend the hierarchical hybrid approach**, but retain a pure sequential ML policy as a research experiment so you can compare the two.

## **Proposed AMB V2 architecture**

The important difference is that ML is no longer responsible for every aspect of building. It is used where learning actually provides an advantage.

# **4. What I would do now**

Your immediate objective should not be implementing all these suggestions. It should be establishing the first genuinely working AMB baseline.

**Phase 1 — Repository and research preservation**

Remove duplication, archive previous experiments, resolve security issues and establish a canonical package. Preserve all usable schematics and training records.

Exit condition: One consistent, reproducible project.

**Phase 2 — Dataset engineering**

Rebuild schematic ingestion, validation, normalization, classification and inspection tools. Measure how many genuinely usable structures you possess.

Exit condition: Visually verified and reproducible training dataset.

**Phase 3 — Deterministic building baseline**

Build a rule-based planner capable of converting a known blueprint into valid sequential placement actions.

Exit condition: Successful construction without any trained model.

**Phase 4 — Controlled ML experiments**

Compare a small spatial CNN policy, a conditioned blueprint generator and the deterministic baseline. Start with one building category and deliberately overfit a tiny verified dataset as a sanity check.

Exit condition: Demonstrated learning and successful complete rollouts.

**Phase 5 — Hierarchical intelligence**

Introduce architectural components, retrieval, conditional generation and style mapping.

Exit condition: Diverse, controllable and structurally valid buildings.

**Phase 6 — Minecraft integration**

Export structures, introduce visualization and eventually implement live autonomous construction.

Exit condition: AMB produces usable results inside Minecraft.

# **5. Final verdict**

## **Where I agree and disagree with your agent**

| Subject                | Your agent's recommendation                       | My recommendation                                    |
| ---------------------- | ------------------------------------------------- | ---------------------------------------------------- |
| Repository cleanup     | Remove duplication                                | Agree                                                |
| Legacy                 | Remove                                            | Agree, after preservation                            |
| Dataset                | Repair and expand                                 | Agree, prioritize integrity                          |
| Transformer            | Replace with genuine Transformer or spatial U-Net | Start with a lightweight spatial baseline            |
| Sequential generation  | Preserve as primary formulation                   | Preserve as a research track and execution mechanism |
| Reinforcement learning | Future improvement                                | Defer until strong supervised baselines              |
| Larger structures      | Increase grid size                                | Prefer component-based generation                    |
| Material synthesis     | Separate from geometry                            | Agree                                                |
| Overall direction      | Improve sequential ML builder                     | Explore hierarchical hybrid building intelligence    |

The biggest difference between our audits is that your agent primarily investigated **how to make the existing approach work**, whereas I am questioning whether that approach should remain the primary one.

I would redefine AMB as:

> A hybrid AI system that understands architectural intent, generates Minecraft structures, plans their construction, and autonomously executes and validates the building process.

That is a more ambitious project in capability, but potentially much less demanding in model training.

**Don't discard AMB. Discard the assumption that AMB must learn everything through next-block prediction.**
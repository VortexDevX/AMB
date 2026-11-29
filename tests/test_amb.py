"""
AMB Quick Test Script
---------------------
Run this to verify the model can forward pass and generate.
"""

import sys
import numpy as np
import torch

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def test_data_pipeline():
    """Test data preprocessing components."""
    print("=" * 50)
    print("Testing Data Pipeline")
    print("=" * 50)

    from amb.data.simplifier import BlockSimplifier, Role
    from amb.data.phase_segmenter import PhaseSegmenter, Phase
    from amb.data.sequence_generator import BuildSequenceGenerator

    # Create a simple test structure
    blocks = np.zeros((8, 8, 8), dtype=np.int32)

    # Add a simple house shape
    # Floor
    blocks[1:7, 0, 1:7] = 4  # cobblestone (maps to WALL)
    # Walls
    blocks[1, 1:4, 1:7] = 4
    blocks[6, 1:4, 1:7] = 4
    blocks[1:7, 1:4, 1] = 4
    blocks[1:7, 1:4, 6] = 4
    # Window
    blocks[3, 2, 1] = 20  # glass
    blocks[4, 2, 1] = 20

    # Simplify
    simplifier = BlockSimplifier()
    roles = simplifier.simplify_blocks(blocks)
    roles = simplifier.assign_floor_from_position(roles)
    assert roles.shape == blocks.shape
    non_air_count = int(np.count_nonzero(roles))
    assert non_air_count > 0
    assert int(np.count_nonzero(roles == Role.WINDOW)) == 2
    print(f"Roles shape: {roles.shape}")
    print(f"Non-air blocks: {non_air_count}")

    # Segment phases
    segmenter = PhaseSegmenter()
    phases = segmenter.segment(roles)
    assert phases.shape == roles.shape
    non_air_mask = roles != Role.AIR
    assert np.all(phases[non_air_mask] >= 0)
    assert np.all(phases[non_air_mask] < Phase.num_phases())
    for phase in range(Phase.num_phases()):
        count = np.sum((phases == phase) & (roles != Role.AIR))
        print(f"  Phase {Phase.names()[phase]}: {count} blocks")

    # Generate sequence
    generator = BuildSequenceGenerator(seed=42)
    sequence = generator.generate_sequence(roles, phases)
    assert len(sequence) == non_air_count + 1
    assert sequence[-1].is_stop()
    placements = [(action.x, action.y, action.z) for action in sequence[:-1]]
    assert len(set(placements)) == non_air_count
    print(f"Build sequence length: {len(sequence)} (incl. STOP)")

    # Generate samples
    samples = list(generator.generate_samples(roles, phases))
    assert len(samples) == len(sequence)
    assert np.count_nonzero(samples[0].state) == 0
    assert np.array_equal(samples[-1].state, roles)
    assert samples[-1].action.is_stop()
    assert samples[-1].progress == 1.0
    print(f"Training samples: {len(samples)}")

    print("✓ Data pipeline OK\n")


def test_model():
    """Test model forward pass."""
    print("=" * 50)
    print("Testing Model")
    print("=" * 50)

    from amb.models.builder_transformer import BuilderTransformer, count_parameters

    torch.manual_seed(42)

    # Create small model
    model = BuilderTransformer(max_size=8, d_model=128, n_layers=2)
    model.eval()
    print(f"Parameters: {count_parameters(model):,}")
    assert count_parameters(model) > 0

    # Test forward pass
    B = 2
    state = torch.randint(0, 6, (B, 8, 8, 8))
    phase = torch.randint(0, 5, (B,))
    progress = torch.rand(B)

    pos_logits, block_logits = model(state, phase, progress)
    assert pos_logits.shape == (B, 8**3)
    assert block_logits.shape == (B, 6)
    assert torch.isfinite(pos_logits).all()
    assert torch.isfinite(block_logits).all()
    print(f"Position logits shape: {pos_logits.shape}")  # (B, 512)
    print(f"Block logits shape: {block_logits.shape}")  # (B, 6)

    # Test with teacher forcing
    target_pos = torch.randint(0, 8, (B, 3))
    teacher_pos_logits, teacher_block_logits = model(
        state, phase, progress, target_pos=target_pos
    )
    assert teacher_pos_logits.shape == pos_logits.shape
    assert teacher_block_logits.shape == block_logits.shape
    assert torch.isfinite(teacher_pos_logits).all()
    assert torch.isfinite(teacher_block_logits).all()
    print(f"With teacher forcing: OK")

    print("✓ Model OK\n")


def test_loss():
    """Test loss computation."""
    print("=" * 50)
    print("Testing Loss")
    print("=" * 50)

    from amb.training.losses import AMBLoss, PositionAccuracy, BlockAccuracy

    loss_fn = AMBLoss(max_size=8)

    B = 4
    target_x = torch.tensor([0, 1, 2, 3])
    target_y = torch.tensor([1, 2, 3, 4])
    target_z = torch.tensor([2, 3, 4, 5])
    target_block = torch.tensor([0, 1, 2, 3])
    target_pos = target_x * 8 * 8 + target_y * 8 + target_z

    pos_logits = torch.full((B, 512), -5.0)
    block_logits = torch.full((B, 6), -5.0)
    pos_logits[torch.arange(B), target_pos] = 5.0
    block_logits[torch.arange(B), target_block] = 5.0

    losses = loss_fn(
        pos_logits, block_logits, target_x, target_y, target_z, target_block
    )
    assert set(losses) == {"total", "position", "block"}
    assert all(loss.ndim == 0 and torch.isfinite(loss) for loss in losses.values())
    torch.testing.assert_close(losses["total"], losses["position"] + losses["block"])
    assert PositionAccuracy(max_size=8)(
        pos_logits, target_x, target_y, target_z
    ) == 1.0
    assert BlockAccuracy()(block_logits, target_block) == 1.0
    print(f"Total loss: {losses['total']:.4f}")
    print(f"Position loss: {losses['position']:.4f}")
    print(f"Block loss: {losses['block']:.4f}")

    print("✓ Loss OK\n")


def test_inference():
    """Test inference generator."""
    print("=" * 50)
    print("Testing Inference")
    print("=" * 50)

    from amb.models.builder_transformer import BuilderTransformer
    from amb.inference.generator import StructureGenerator

    torch.manual_seed(42)
    model = BuilderTransformer(max_size=8, d_model=64, n_layers=1)
    generator = StructureGenerator(model, device="cpu", max_size=8)

    max_steps = 20
    result = generator.generate(max_steps=max_steps, temperature=0.5, sample=False)

    assert result.structure.shape == (8, 8, 8)
    assert result.structure.dtype == np.int32
    assert 0 <= result.num_steps <= max_steps
    assert len(result.history) <= result.num_steps
    assert int(np.count_nonzero(result.structure)) == len(result.history)
    assert result.stopped_naturally == (result.num_steps < max_steps)
    for x, y, z, block_type in result.history:
        assert 0 <= x < 8 and 0 <= y < 8 and 0 <= z < 8
        assert 1 <= block_type <= 5

    print(f"Steps taken: {result.num_steps}")
    print(f"Stopped naturally: {result.stopped_naturally}")
    print(f"Blocks placed: {len(result.history)}")
    print(f"Non-air in final: {np.count_nonzero(result.structure)}")

    print("✓ Inference OK\n")


if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("AMB VERIFICATION TEST")
    print("=" * 50 + "\n")

    test_data_pipeline()
    test_model()
    test_loss()
    test_inference()

    print("=" * 50)
    print("ALL TESTS PASSED ✓")
    print("=" * 50)

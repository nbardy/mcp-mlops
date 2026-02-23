# Benchmark Task 3: Video AR Model on Game of Life

## Objective
Train an autoregressive video model to predict Conway's Game of Life sequences.

## Dataset
- **Name**: Game of Life Sequences
- **Description**: Conway's Game of Life simulations
- **Size**: Infinite (generated on-the-fly)
- **Resolution**: 32x32 binary grid
- **Sequence length**: 16 frames
- **Task**: Next frame prediction (autoregressive)

## Baseline Configuration
- **Model**: Autoregressive Transformer
  - 4 layers
  - 256 hidden dim
  - 4 attention heads
  - Frame embedding: flatten + linear
  - ~3M parameters
- **Optimizer**: Adam (lr=3e-4)
- **Batch size**: 64
- **Training**: 20k steps

## Target Metrics

### Speed Benchmark
- **Target**: 95% frame prediction accuracy
- **Measure**: Wall-clock time to reach target
- **Baseline**: ~10 minutes on Modal T4

### Accuracy Benchmark
- **Time budget**: 8 minutes
- **Measure**: Best frame accuracy achieved
- **Baseline**: ~92% accuracy

## Improvement Categories

Same 3 categories as other tasks:
1. **Model Only**: Architecture changes (RoPE, better frame embeddings, etc.)
2. **Optimizer Only**: Optimizer/schedule changes
3. **Fused Kernels**: CUDA optimizations

## Baseline Script

**IMPORTANT**: This benchmark uses the production video training script from examples.

**Source**: `examples/04_fast_video_training/train_video_model.py` (364 lines)
- ✅ Production quality autoregressive video model
- ✅ Conway's Game of Life dataloader (vectorized, GPU-accelerated)
- ✅ Proper temporal modeling
- ✅ Frame prediction with MSE loss

**Why production code?**
- Real Game of Life physics implementation
- Tests agents on actual video prediction complexity
- Includes proper data augmentation and batching

## Running the Baseline

```bash
# Run the production baseline
python examples/04_fast_video_training/train_video_model.py

# Or with Modal
modal run examples/04_fast_video_training/train_video_model.py
```

## Submission Format

**Step 1**: Fork the production baseline
```bash
cp examples/04_fast_video_training/train_video_model.py benchmark/video_ar_gameoflife/submissions/your_method_name.py
```

**Step 2**: Add submission header
```python
# BENCHMARK SUBMISSION
# Task: Video AR GameOfLife
# Category: Model Only  # OR: Optimizer Only / Fused Kernels
# Baseline: examples/04_fast_video_training/train_video_model.py
# Changes:
#   - Added spatiotemporal RoPE
#   - Improved frame embedding strategy
#   - Better temporal attention pattern
# Expected improvement: 5% higher frame prediction accuracy
# Agent: Claude Code
```

**Step 3**: Make changes per category constraints
**Step 4**: Test and submit

## Notes

Game of Life is deterministic, making it a clean benchmark for:
- Temporal modeling
- Discrete state prediction
- Pattern learning

Success = beating baseline speed or accuracy within constraints.

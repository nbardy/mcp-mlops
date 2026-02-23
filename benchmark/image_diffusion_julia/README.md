# Benchmark Task 2: Image Diffusion on Julia Sets

## Objective
Train a diffusion model on Julia set fractals as efficiently as possible.

## Dataset
- **Name**: Julia Set Fractals
- **Description**: Procedurally generated Julia set images
- **Size**: Infinite (generated on-the-fly)
- **Resolution**: 64x64 RGB
- **Variation**: Different c parameters create diverse patterns
- **Task**: Unconditional image generation

## Baseline Configuration
- **Model**: DiT (Diffusion Transformer)
  - 4 layers
  - 256 hidden dim
  - 4 attention heads
  - Patch size: 4x4
  - ~5M parameters
- **Diffusion**: DDPM with 1000 timesteps
- **Optimizer**: Adam (lr=1e-4, betas=(0.9, 0.999))
- **Schedule**: Constant LR with warmup
- **Batch size**: 128
- **Training**: 50k steps

## Target Metrics

### Speed Benchmark
- **Target**: FID < 20 (or qualitative sample quality)
- **Measure**: Wall-clock time to reach target
- **Baseline**: ~20 minutes on Modal T4

### Accuracy Benchmark
- **Time budget**: 15 minutes
- **Measure**: Best FID score achieved
- **Baseline**: FID ~25

## Improvement Categories

### Category 1: Model Only
**Allowed changes**:
- DiT architecture modifications
- Attention mechanisms (RoPE, ALiBi, etc.)
- Conditioning strategies
- Patch embedding approaches

**Constraints**:
- Max params: 7.5M (1.5x baseline)
- Same diffusion schedule

**Ideas to try**:
- Adaptive layer norm (adaLN)
- Cross-attention conditioning
- Better position encodings
- Efficient attention patterns

### Category 2: Optimizer Only
**Allowed changes**:
- Optimizer choice
- Learning rate schedules
- Gradient accumulation
- Warmup strategies

**Constraints**:
- Model architecture unchanged
- Same diffusion setup

**Ideas to try**:
- AdamW with proper weight decay
- Exponential moving average (EMA)
- Learning rate warmup tuning
- Gradient clipping strategies

### Category 3: Fused Kernels
**Allowed changes**:
- Custom CUDA for any component
- Fused attention operations
- Optimized patch operations

**Constraints**:
- Must reach same FID as baseline
- Optimize for training speed

**Ideas to try**:
- Flash Attention for DiT blocks
- Fused patch embedding + norm
- Optimized noise scheduling
- Custom backward passes

## Baseline Script

**IMPORTANT**: This benchmark uses the production DiT training script, NOT a toy implementation.

**Source**: `examples/02_dit_training/train_dit.py` (1092 lines)
- ✅ Production quality with Modal integration
- ✅ Real Julia fractal dataset (GPU-accelerated)
- ✅ Full diffusion pipeline with DDPM
- ✅ WandB tracking and visualization

**Why production code?**
- Tests agents on REAL complexity (not simplified demos)
- Improvements translate directly to production value
- Realistic evaluation of agent capabilities

## Running the Baseline

```bash
# Run the production baseline
modal run examples/02_dit_training/train_dit.py

# Or use the MCP server
# (in Claude Code): "Launch DiT training on Julia fractals"
```

**Note**: `baseline.py` in this directory is a simplified reference only (343 lines).
For benchmarking, always use the production script from `examples/`.

## Submission Format

**Step 1**: Fork the production baseline
```bash
cp examples/02_dit_training/train_dit.py benchmark/image_diffusion_julia/submissions/your_method_name.py
```

**Step 2**: Add submission header at the top
```python
# BENCHMARK SUBMISSION
# Task: Image Diffusion Julia
# Category: Model Only  # OR: Optimizer Only / Fused Kernels
# Baseline: examples/02_dit_training/train_dit.py (commit: abc123)
# Changes:
#   - Added RoPE 2D positional embeddings
#   - Replaced standard attention with efficient attention
#   - Added adaLN for better conditioning
# Expected improvement: 15% faster to FID < 20
# Agent: Claude Code (or your agent name)
```

**Step 3**: Make ONLY changes allowed by your category
- Model Only: Modify architecture, keep optimizer/dataset
- Optimizer Only: Change optimizer/schedule, keep architecture
- Fused Kernels: Add custom CUDA, aim for speed with same accuracy

**Step 4**: Test and submit
```bash
modal run benchmark/image_diffusion_julia/submissions/your_method_name.py
```

## Evaluation

Success metrics:
1. Generated samples quality (visual inspection)
2. FID score (if computable)
3. Training time to convergence
4. GPU efficiency

Agent must track via Modal + WandB and compare to baseline.

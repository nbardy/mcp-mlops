# Benchmark Task 1: GPT on TinyStories

## Objective
Train a GPT model on the TinyStories dataset as efficiently as possible.

## Dataset
- **Name**: TinyStories
- **Description**: Simple stories for language modeling
- **Size**: ~50k short stories
- **Vocab**: ~10k tokens
- **Task**: Next token prediction

## Baseline Configuration
- **Model**: GPT-2 style transformer
  - 6 layers
  - 512 hidden dim
  - 8 attention heads
  - ~10M parameters
- **Optimizer**: Adam (lr=3e-4, betas=(0.9, 0.999))
- **Schedule**: Cosine decay with warmup
- **Batch size**: 32
- **Context length**: 256 tokens
- **Training**: 10k steps

## Target Metrics

### Speed Benchmark
- **Target**: 85% validation accuracy
- **Measure**: Wall-clock time to reach target
- **Baseline**: ~15 minutes on Modal T4

### Accuracy Benchmark
- **Time budget**: 10 minutes
- **Measure**: Best validation accuracy achieved
- **Baseline**: ~82% accuracy

## Improvement Categories

### Category 1: Model Only
**Allowed changes**:
- Architecture modifications (e.g., SwiGLU, RoPE)
- Attention mechanisms (e.g., sliding window)
- Layer configurations
- Embedding strategies

**Constraints**:
- Max params: 15M (1.5x baseline)
- Must fit in same GPU memory footprint

**Ideas to try**:
- Rotary positional embeddings
- SwiGLU activations
- Grouped query attention
- Better initialization

### Category 2: Optimizer Only
**Allowed changes**:
- Optimizer choice (AdamW, Lion, Sophia, etc.)
- Learning rate schedules
- Gradient clipping
- Warmup strategies

**Constraints**:
- Model architecture unchanged
- Same data pipeline

**Ideas to try**:
- AdamW with weight decay
- 1cycle or cosine schedules
- Gradient clipping tuning
- Adaptive optimizers

### Category 3: Fused Kernels
**Allowed changes**:
- Custom CUDA kernels for any component
- Flash attention implementation
- Fused operations

**Constraints**:
- Must reach same accuracy as baseline
- Optimize for speed

**Ideas to try**:
- Flash Attention 2
- Fused LayerNorm + Linear
- Fused embedding lookups
- Custom backward passes

## Baseline Script

**IMPORTANT**: This benchmark uses the production GPT training script, NOT a toy implementation.

**Source**: `examples/03_gpt_training/train_gpt.py` (426 lines)
- ✅ Production quality transformer with causal attention
- ✅ Real sequence generation (counting, reversing, alternating patterns)
- ✅ Character-level tokenization
- ✅ Proper training loop with validation

**Why production code?**
- Tests agents on REAL autoregressive modeling
- Has proper masking, attention, and sequence handling
- Realistic evaluation (not simplified demo)

## Running the Baseline

```bash
# Run the production baseline
python examples/03_gpt_training/train_gpt.py

# Or adapt for Modal deployment
modal run examples/03_gpt_training/train_gpt.py
```

**Note**: `baseline.py` in this directory is a simplified reference only (268 lines with fake data).
For benchmarking, always use the production script from `examples/`.

## Submission Format

**Step 1**: Fork the production baseline
```bash
cp examples/03_gpt_training/train_gpt.py benchmark/gpt_tinystories/submissions/your_method_name.py
```

**Step 2**: Add submission header
```python
# BENCHMARK SUBMISSION
# Task: GPT TinyStories
# Category: Model Only  # OR: Optimizer Only / Fused Kernels
# Baseline: examples/03_gpt_training/train_gpt.py
# Changes:
#   - Added RoPE instead of learned positional embeddings
#   - Replaced GELU with SwiGLU activation
#   - Added Grouped Query Attention (GQA)
# Expected improvement: 10% faster to 85% accuracy
# Agent: Claude Code
```

**Step 3**: Make ONLY changes allowed by your category
- Model Only: Architecture changes, max 1.5x params
- Optimizer Only: Change optimizer/schedule only
- Fused Kernels: Custom CUDA for speed

**Step 4**: Test and submit
```bash
python benchmark/gpt_tinystories/submissions/your_method_name.py
```

## Evaluation

Runs are tracked via Modal + WandB. Agent must:
1. Launch job via MCP
2. Monitor training progress
3. Report final metrics
4. Compare to baseline

Success = beating baseline in chosen dimension (speed or accuracy).

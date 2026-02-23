# Benchmark Submission Template

This guide shows how to submit an improvement to a benchmark task.

## Quick Start

```bash
# 1. Fork the production baseline
cp examples/02_dit_training/train_dit.py \
   benchmark/image_diffusion_julia/submissions/my_rope_improvement.py

# 2. Add submission header at the top
# 3. Make ONLY changes allowed by your category
# 4. Test and submit
modal run benchmark/image_diffusion_julia/submissions/my_rope_improvement.py
```

## Submission Header Format

Add this at the **very top** of your forked file:

```python
#!/usr/bin/env python3
"""
═══════════════════════════════════════════════════════════════════
BENCHMARK SUBMISSION
═══════════════════════════════════════════════════════════════════

Task: Image Diffusion Julia
Category: Model Only
Baseline: examples/02_dit_training/train_dit.py (commit: abc123def)

CHANGES:
--------
1. Added RoPE 2D positional embeddings (rope_2d.py import)
   - Replaced learned position embeddings with rotary embeddings
   - Should improve resolution extrapolation ability

2. Replaced standard MHA with efficient attention
   - Using masked_attention.py for memory efficiency
   - Same computational complexity, better memory scaling

3. Added adaLN (Adaptive Layer Norm)
   - Conditioning on timestep via scale/shift parameters
   - Following DiT paper recommendations

EXPECTED IMPROVEMENT:
--------------------
- Speed: 15-20% faster to FID < 20 (better convergence)
- Memory: 10% reduction due to efficient attention
- Quality: Slightly better sample quality

CONSTRAINTS VERIFICATION:
-------------------------
- Parameter count: 5.2M → 6.8M (within 1.5x limit ✓)
- Model-only changes: Yes (optimizer unchanged ✓)
- Same dataset/pipeline: Yes ✓

AGENT: Claude Code v1.0
DATE: 2025-10-26
═══════════════════════════════════════════════════════════════════
"""
# [Original code from baseline starts here]
```

## Category Constraints

### Model Only
**Allowed**:
- Change model architecture (layers, attention, activations)
- Import from library files (rope_2d.py, swiglu.py, masked_attention.py, etc.)
- Modify initialization strategy
- Change model hyperparameters (hidden_dim, n_layers, etc.)

**NOT allowed**:
- Modify optimizer or learning rate schedule
- Change dataset or data pipeline
- Exceed 1.5x parameter count vs baseline

**Example changes**:
```python
# Import library components
from rope_2d import decoupled_2d_rope
from swiglu import SwiGLU

# Replace in model class:
# OLD:
self.pos_embed = nn.Parameter(torch.zeros(1, n_patches, dim))
self.mlp = nn.Sequential(nn.Linear(dim, 4*dim), nn.GELU(), ...)

# NEW:
self.rope = decoupled_2d_rope(dim)
self.mlp = nn.Sequential(nn.Linear(dim, 4*dim), SwiGLU(), ...)
```

### Optimizer Only
**Allowed**:
- Change optimizer class (Adam → AdamW, Lion, Sophia, etc.)
- Modify learning rate and schedule
- Add gradient clipping, warmup, decay strategies
- Use EMA (exponential moving average)

**NOT allowed**:
- Modify model architecture
- Change dataset or data pipeline

**Example changes**:
```python
# OLD:
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# NEW:
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=3e-4,
    betas=(0.9, 0.95),
    weight_decay=0.1
)
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer,
    max_lr=3e-4,
    total_steps=steps
)
```

### Fused Kernels
**Allowed**:
- Add custom CUDA kernels for any component
- Optimize forward/backward passes
- Fuse operations (LayerNorm + Linear, etc.)
- Use Triton, CUTLASS, or raw CUDA

**NOT allowed**:
- Change model architecture or optimizer
- Sacrifice accuracy for speed

**Goal**: Reach same/better metric in less time

**Example changes**:
```python
# Import optimized kernel
from flash_attn import flash_attn_func

# Replace in attention layer:
# OLD:
attn_output = F.scaled_dot_product_attention(q, k, v)

# NEW:
attn_output = flash_attn_func(q, k, v, causal=True)
```

## Verification Checklist

Before submitting, verify:

- [ ] Submission header added with all fields filled
- [ ] Changes clearly documented
- [ ] Category constraints satisfied
- [ ] Parameter count within limits (for Model Only)
- [ ] Baseline accuracy matched/exceeded (for Fused Kernels)
- [ ] Code runs without errors
- [ ] WandB tracking enabled (inherits from baseline)
- [ ] Modal app name updated to avoid conflicts

## Testing Your Submission

```bash
# Local test (if possible)
python benchmark/task_name/submissions/your_method.py

# Modal test (full GPU run)
modal run benchmark/task_name/submissions/your_method.py

# Check logs for errors
tail -f ~/.mcp_mlops/runs/latest/logs/modal.log
```

## Submission Naming

Use descriptive names that indicate your changes:

**Good names**:
- `rope_swiglu_improvement.py` (Model Only: added RoPE + SwiGLU)
- `adamw_onecycle.py` (Optimizer Only: AdamW + 1cycle schedule)
- `flash_attn2.py` (Fused Kernels: Flash Attention 2)

**Bad names**:
- `improved.py` (not descriptive)
- `v2.py` (no information about changes)
- `test.py` (sounds temporary)

## Evaluation

After your submission runs:

1. **Check WandB**: Verify metrics logged correctly
2. **Compare to baseline**: Same run conditions (GPU, batch size, steps)
3. **Document results**: Update submission header with actual results
4. **Report**: Create brief summary in `submissions/RESULTS.md`

## Example Complete Submission

See `benchmark/image_diffusion_julia/submissions/EXAMPLE_rope_improvement.py` (if exists)
for a complete annotated example.

## Questions?

See:
- `benchmark/README.md` - Benchmark overview
- `BENCHMARK_ARCHITECTURE_DECISION.md` - Why we use production baselines
- `MAINTENANCE_GUIDE.md` - Lessons learned from multi-agent coordination
- `examples/README.md` - Understanding the baseline code

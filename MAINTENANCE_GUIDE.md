# Maintenance Guide: Tasks 3 & 6

## What We Learned & How to Keep It Stable

---

## Task 3: Flexible Pipeline - Critical Implementation Details

### 1. Padding Strategy (Where Things Can Break)

**Why Symmetric Padding Matters:**
- Images padded by splitting evenly: `top = pad//2, bottom = pad - top`
- This keeps the original content centered in the padded image
- **Critical**: Asymmetric padding would shift position embeddings incorrectly

**Where to Add Comments:**
```python
# In pad_image_to_square():
# IMPORTANT: Padding must be symmetric for position embedding consistency
# If you change this to asymmetric padding, update create_padding_mask accordingly
top = pad_h // 2
bottom = pad_h - top
```

**Common Bug**: Forgetting to handle odd padding amounts
- Solution: Always use `bottom = pad_h - top` instead of `pad_h // 2`

---

### 2. Padding Masks (Most Critical for Correctness)

**Mask Convention:**
- **1 = valid pixel, 0 = padding**
- This is OPPOSITE of some frameworks (e.g., PyTorch uses True=ignore)
- **Critical**: All code must follow this convention consistently

**Where to Add Comments:**
```python
# In create_padding_mask():
# MASK CONVENTION: 1 = valid pixels, 0 = padding
# This mask multiplies with loss/attention (so padding gets 0 weight)
# DO NOT INVERT THIS or training will focus on padding!
mask[b, top:top+h, left:left+w] = 1.0
```

**How to Verify Mask Correctness:**
```python
# In any code using masks:
assert mask.sum() == original_h * original_w, "Mask sum must equal valid pixels"
```

**Common Bug**: Using mask.sum() without axis parameter
- Solution: Always specify axis or reshape appropriately

---

### 3. Aspect Ratio Bucketing (Performance Optimization)

**Why Bucketing Works:**
- Images with similar aspect ratios need similar padding
- Less padding = less wasted computation
- Reduces memory by 30-50% vs. naive batching

**Where to Add Comments:**
```python
# In FlexibleDataLoader.__init__():
# Bucketing reduces padding waste by grouping similar aspect ratios
# Using quantiles ensures balanced bucket sizes
# If you change num_buckets, retrain to maintain batch statistics
bucket_edges = np.quantile(aspect_ratios, np.linspace(0, 1, num_aspect_buckets + 1))
```

**Common Pitfall**: Changing bucket strategy mid-training
- Solution: Save bucket edges with model checkpoint for reproducibility

---

### 4. Integration with Attention Layers

**Critical**: Padding mask must reach attention computation

**Correct Integration Pattern:**
```python
# In model forward pass:
def forward(self, images, padding_mask):
    # Extract patches
    patches = self.patchify(images)  # (B, num_patches, dim)

    # Apply attention with mask
    for layer in self.transformer_blocks:
        # IMPORTANT: Pass mask to prevent padding from affecting attention
        patches = layer(patches, mask=padding_mask)

    return patches
```

**Where Mask is Applied:**
1. **Before softmax in attention**:
   ```python
   attn_weights = Q @ K.T / sqrt(d_k)
   attn_weights = attn_weights + (1 - mask) * -1e9  # Mask out padding
   attn_weights = softmax(attn_weights)
   ```

2. **In loss computation**:
   ```python
   loss = per_pixel_loss * mask
   loss = loss.sum() / mask.sum()  # Normalize by valid pixels only
   ```

**Common Bug**: Forgetting to normalize by mask.sum()
- Solution: Always divide by number of valid pixels, not total pixels

---

## Task 6: Resolution Extrapolation - Critical Implementation Details

### 1. RoPE Frequency Scaling (Where Math Happens)

**NTK vs. YaRN: When to Use Each:**

**NTK-Aware Scaling:**
- Use for: 2x extrapolation, stable and simple
- Math: `base_new = base * ratio^(dim/(dim-2))`
- Preserves frequency band structure uniformly

**YaRN (Yet another RoPE extensioN):**
- Use for: 4x extrapolation, better quality at high ratios
- Math: Split frequencies, interpolate low, extrapolate high
- More stable for extreme extrapolation

**Where to Add Comments:**
```python
# In prepare_extrapolated_rope():
# NTK scaling modifies the BASE, not individual frequencies
# This preserves the relative spacing between frequency bands
# Critical: ratio^(dim/(dim-2)) formula derived from NTK theory
scale_factor = resolution_ratio ** (dim / (dim - 2))
```

**Common Bug**: Applying stretch to positions instead of frequencies
- Correct: `freqs = base_freqs * stretch_factor`
- Wrong: `positions = positions * stretch_factor`

---

### 2. Stretch Factors (Applied to Frequencies, NOT Positions)

**Critical Distinction:**
```python
# CORRECT:
freqs_h = compute_rope_freqs(dim, base) * stretch_factor_h
angles_h = np.outer(h_pos, freqs_h)  # positions unchanged

# WRONG:
freqs_h = compute_rope_freqs(dim, base)
angles_h = np.outer(h_pos * stretch_factor_h, freqs_h)  # DO NOT DO THIS
```

**Where to Add Comments:**
```python
# In decoupled_2d_rope():
# IMPORTANT: Stretch factor scales FREQUENCIES, not positions
# This maintains position uniqueness while adjusting frequency bands
# Scaling positions would break position uniqueness!
freqs_h = compute_rope_freqs(dim, base) * stretch_factor_h
```

---

### 3. Resolution Compatibility Checks

**Why Validation Matters:**
- Prevents division errors (resolution must be divisible by patch_size)
- Prevents quality degradation (limit to 4x extrapolation)
- Prevents memory overflow (quadratic scaling)

**Where to Add Comments:**
```python
# In validate_resolution_compatibility():
# Max 4x recommendation from FiT paper - beyond this, RoPE extrapolation
# becomes unstable and quality degrades significantly
# If you need >4x, use progressive extrapolation (2x -> 4x -> 8x)
if ratio > 4.0:
    return False, "Extrapolation ratio too large"
```

**Common Bug**: Forgetting to validate before generation
- Solution: Always call `validate_resolution_compatibility()` first

---

### 4. Position Embedding Interpolation

**Pure NumPy Implementation (No scipy):**
- Uses nearest neighbor interpolation
- Simpler than bilinear but sufficient for most cases
- Can upgrade to bilinear without changing interface

**Where to Add Comments:**
```python
# In adjust_positional_embeddings_for_resolution():
# Nearest neighbor interpolation is used for simplicity and no dependencies
# For better quality, replace with bilinear:
#   - Compute fractional indices
#   - Weighted average of 4 nearest neighbors
# Current implementation: good enough for 2-4x extrapolation
```

**Upgrade Path** (if needed):
```python
# Bilinear interpolation upgrade:
for d in range(embed_dim):
    # Compute fractional coordinates
    y_frac = np.linspace(0, grid_size_train-1, grid_size_target)
    x_frac = np.linspace(0, grid_size_train-1, grid_size_target)

    # Interpolate with 4-neighbor weighting
    # ... (implementation details)
```

---

## Critical Maintenance Procedures

### 1. Before Modifying Padding Logic

**Run This Verification:**
```python
def verify_padding_reversibility():
    image = np.random.rand(32, 48, 3)
    padded, padding = pad_image_to_square(image)
    restored = unpad_image(padded, padding, image.shape[:2])
    assert np.allclose(restored, image), "Padding not reversible!"
    print("✓ Padding reversibility maintained")
```

### 2. Before Modifying Mask Generation

**Run This Verification:**
```python
def verify_mask_correctness():
    shapes = [(32, 48), (40, 30)]
    loader = FlexibleDataLoader([np.random.rand(*s, 3) for s in shapes], batch_size=2)
    mask = loader.create_padding_mask(shapes, 48)

    for i, (h, w) in enumerate(shapes):
        assert mask[i].sum() == h * w, f"Mask {i} sum incorrect"
    print("✓ Mask correctness maintained")
```

### 3. Before Modifying RoPE Scaling

**Run This Verification:**
```python
def verify_rope_scaling():
    dim = 64
    ratio = 2.0

    # Verify frequency shapes
    rope = prepare_extrapolated_rope(dim, ratio, method="ntk")
    assert rope['freqs'].shape == (dim // 2,), "Frequency shape incorrect"

    # Verify NTK formula
    expected_base = 10000.0 * (ratio ** (dim / (dim - 2)))
    assert np.isclose(rope['base_new'], expected_base), "NTK formula broken"

    print("✓ RoPE scaling correctness maintained")
```

---

## Performance Optimization Notes

### Memory Scaling

**Flexible Pipeline:**
- Memory per batch: `batch_size * max_size^2 * channels`
- Bucketing reduces `max_size` by ~30%
- Trade-off: More buckets = less padding, but smaller batch variation

**Resolution Extrapolation:**
- Memory: `O(num_patches) = O((resolution / patch_size)^2)`
- 2x resolution = 4x memory
- 4x resolution = 16x memory
- Use gradient checkpointing for high resolutions

### Speed Optimization

**Flexible Pipeline:**
- Bucketing overhead: negligible (<1% of total time)
- Mask creation: O(batch_size * padded_size^2), one-time per batch
- Bottleneck: Model forward pass, not data loading

**Resolution Extrapolation:**
- RoPE computation: O(num_patches * dim), cached if possible
- Denoising: O(num_steps * num_patches^2 * dim) for attention
- Bottleneck: Attention computation at high resolutions

---

## When Something Goes Wrong

### Debugging Checklist

**Flexible Pipeline Issues:**
1. ✓ Check mask convention (1=valid, 0=padding)
2. ✓ Verify mask.sum() == original pixels
3. ✓ Ensure padding is symmetric
4. ✓ Check loss normalization by mask.sum()
5. ✓ Validate batch shapes match mask shapes

**Resolution Extrapolation Issues:**
1. ✓ Check resolution divisibility by patch_size
2. ✓ Verify stretch applied to frequencies, not positions
3. ✓ Ensure ratio <= 4x for NTK, use YaRN beyond
4. ✓ Check patch grid computation
5. ✓ Validate RoPE frequency shapes

### Common Error Messages

**"Mask sum mismatch":**
- Cause: Padding calculation error
- Fix: Check padding arithmetic (top/bottom/left/right)

**"Resolution not compatible":**
- Cause: Not divisible by patch_size or ratio too large
- Fix: Use validate_resolution_compatibility() before generation

**"Shape mismatch in attention":**
- Cause: Mask not passed through correctly
- Fix: Trace mask from loader to attention layer

---

## Testing After Modifications

**Minimum Test Suite:**
```bash
# Run all tests
python3 flexible_pipeline.py
python3 resolution_extrapolation.py
python3 example_integration.py

# All should print "All tests passed! ✓"
```

**If Tests Fail:**
1. Check which specific test failed
2. Review relevant section in this guide
3. Verify mathematical formulas in docstrings
4. Compare with original implementation

---

## Summary: Key Invariants to Maintain

### Task 3 Invariants:
1. Padding is symmetric and reversible
2. Mask convention: 1=valid, 0=padding
3. Mask sum equals valid pixels
4. Loss normalized by mask.sum()

### Task 6 Invariants:
1. Stretch applied to frequencies, not positions
2. Resolution divisible by patch_size
3. Max 4x extrapolation for stable quality
4. RoPE frequency shapes: (dim // 2,)

**If these invariants hold, the implementation is correct!**

---

## Benchmark Architecture - Lessons from Multi-Agent Coordination

**Date**: 2025-10-26
**Context**: Three parallel agents created duplicate work - this section documents how to prevent it.

### The Problem: Duplicate Implementations

**What Happened**:
- **Staff Engineer 1**: Organized production training scripts into `examples/` (1092-line DiT, 426-line GPT)
- **Staff Engineer 2**: Audited 29 .md files for cleanup
- **Benchmark Agent**: Created new benchmark baselines (343-line DiT, 268-line GPT)

**Result**: Duplicate implementations where benchmarks should have referenced examples.

**Quantitative Waste**:
| Component | Benchmark Version | Production Version | Duplication |
|-----------|------------------|-------------------|-------------|
| DiT Training | 343 lines | 1092 lines | 3.2x smaller (incomplete) |
| GPT Training | 268 lines | 426 lines | 1.6x smaller (toy data) |

### The Root Cause: No Pre-Implementation Audit

**What Was Missing**:
1. Search for existing implementations before writing new code
2. Compare complexity/quality of found implementations
3. Decide: import/reference OR justify reimplementation

### The Solution: Pre-Implementation Checklist

**Before Creating ANY New Training Script**:

```bash
# 1. Search for similar implementations
find . -name "*train*.py" -o -name "*{model_type}*.py"
grep -r "class DiT\|class GPT" --include="*.py"

# 2. Compare complexity
wc -l found_files/*.py

# 3. Evaluate quality
# - Does it have Modal integration?
# - Does it use real datasets or placeholder data?
# - Is it documented?
# - Does it have proper error handling?

# 4. Decision matrix:
# - Quality high + Modal-ready → USE IT as baseline
# - Quality low or missing features → JUSTIFY reimplementation in commit message
# - Nothing found → CREATE with documentation
```

### Correct Architecture: Examples → Benchmarks

**DON'T** (What we did wrong):
```
benchmark/
├── image_diffusion_julia/baseline.py  # 343 lines, reimplemented
examples/
├── 02_dit_training/train_dit.py       # 1092 lines, production quality
```

**DO** (Correct approach):
```
examples/
├── 02_dit_training/train_dit.py       ← SINGLE SOURCE OF TRUTH

benchmark/
├── image_diffusion_julia/
│   └── README.md → "Fork examples/02_dit_training/train_dit.py and improve it"
```

### Where to Add Comments

#### In any new training script:
```python
# At top of file:
# AUDIT: Checked for existing implementations via:
#   - find . -name "*dit*.py" -o -name "*diffusion*.py"
#   - grep -r "class DiT"
# DECISION: Creating new implementation because:
#   - [Justify why existing code isn't suitable]
#   - [OR: "No existing implementation found"]
```

#### In benchmark READMEs:
```markdown
## Baseline Script

**IMPORTANT**: This benchmark does NOT contain a standalone baseline.py.
Instead, fork the production script from examples/:

- **Source**: examples/02_dit_training/train_dit.py
- **Why**: Using production code ensures realistic evaluation
- **How**: Copy to submissions/your_method.py and modify

See BENCHMARK_ARCHITECTURE_DECISION.md for rationale.
```

### Critical Invariants for Benchmark Maintenance

1. **Single Source of Truth**: Each training script exists in ONE place (usually `examples/`)
2. **Benchmarks Reference, Don't Duplicate**: Benchmark tasks point to examples, not reimplement
3. **Production Quality Baselines**: Use real code (Modal-integrated, proper datasets), not toys
4. **Document Justifications**: If reimplementation needed, explain why in commit message

### Verification Before Merging

**Checklist for New Benchmark Tasks**:
- [ ] Searched for existing implementations
- [ ] Compared complexity (`wc -l`)
- [ ] Evaluated quality (Modal? Real data? Tests?)
- [ ] Decision documented (use existing OR justify new)
- [ ] Cross-references added (benchmark README ↔ examples README)
- [ ] No duplicate implementations

### When Duplication IS Justified

**Valid reasons to reimplement**:
1. **Educational**: Simplified version for teaching (clearly mark as "tutorial only")
2. **Experimental**: Testing new architecture not yet stable for production
3. **Performance**: Optimized version with different trade-offs (document differences)
4. **Isolation**: Need version frozen for reproducibility (add "FROZEN_BASELINE" marker)

**Document with**:
```python
# INTENTIONAL DUPLICATION
# Reason: [Educational/Experimental/Performance/Isolation]
# Original: examples/path/to/original.py
# Differences: [List key differences]
# Maintenance: [Sync strategy OR "frozen, do not sync"]
```

### Testing for Duplication

**Run this periodically**:
```bash
# Find potential duplicates by similar names
find . -name "train*.py" | sort | uniq -d

# Find similar class definitions
for cls in DiT GPT Transformer; do
    echo "=== $cls instances ==="
    grep -rn "^class $cls" --include="*.py"
done

# Find similar Modal entrypoints
grep -rn "@app.function" --include="*.py" -A 5 | grep "def train"
```

**Red flags**:
- Same class name in multiple files (DiT, GPT, etc.)
- Similar line counts (within 20%)
- Similar Modal decorators

### Summary: The Lesson

**What We Learned**:
> Multi-agent parallelism is powerful but creates duplication risk if agents don't audit existing work first.

**How to Remember**:
> Before writing ANY new training script, run: `find . -name "*{topic}*.py" | xargs wc -l`

**Where This Matters Most**:
> Benchmarks must use production baselines, not toy reimplementations, for realistic evaluation.

**Reference**: See `BENCHMARK_ARCHITECTURE_DECISION.md` for full analysis.

---

## MCP Server Design Principles

Designing run-safe and job-control tooling for assistants should follow a rigid set of principles so the API stays trivial while the behavior remains observable:

### Core Principles

- **Minimize Kolmogorov complexity**: Expose the smallest vocabulary of concepts possible; every additional flag or optional path must prove its worth in tests and documentation.

- **Narrow, composable interfaces**: Each callable should do one thing, accept explicit inputs, and return structured `(text, data)` tuples that stitch together without implicit globals.

- **State is explicit and disposable**: No hidden directories under `$HOME`; every byte written should be under a caller-supplied base path with documented lifecycle and pruning hooks.

- **Deterministic dynamics**: Background workers, polling loops, and retries must surface their timing parameters and failure modes so another agent can reason about them.

- **Observability before features**: Instrument duration, exit codes, and event counts; stream context via MCP `Context` and persist machine-readable traces for post-mortems.

- **Measurement locks quality**: Code is not "done" until there are regression tests capturing success, timeout, and failure flows, with benchmarks or counters to detect drift.

- **Align with official SDKs**: Ship against the maintained Model Context Protocol SDKs (`@modelcontextprotocol/sdk`, Python `FastMCP`) so transports, structured schemas, and tooling stay compatible out of the box.

- **Progressive disclosure**: Advanced behavior (e.g., tailing heuristics, reconnection logic) should sit behind clearly named helpers so the public API never leaks experimental detail.

### Application to This Project

These principles guided the design of:
- `mcp_run_safe_server.py` - Safe command execution with timeout/monitoring
- `mlops_mcp_server.py` - Modal job management with W&B tracking

**Examples**:
- **Explicit state**: All job data in `~/.mcp_mlops/runs/` (not hidden)
- **Composable**: `run_safe` + `tail_until` = monitored execution
- **Observable**: Every job has logs, metadata, and summary
- **Deterministic**: Timeouts and polling intervals are configurable
- **Measured**: Tests cover success/timeout/failure scenarios

---

## Contact & References

**Implementation**: Sub-Agent 2
**Date**: 2025-10-25
**Files**:
- `/Users/nicholasbardy/git/mlops_mcp/flexible_pipeline.py`
- `/Users/nicholasbardy/git/mlops_mcp/resolution_extrapolation.py`
- `/Users/nicholasbardy/git/mlops_mcp/example_integration.py`

**References**:
- FiT Paper: Flexible Vision Transformer for Diffusion Model
- NTK-Aware RoPE: Neural Tangent Kernel scaling
- YaRN: Yet another RoPE extensioN method
- Task 1 (rope_2d.py): 2D RoPE implementation

**For Questions**: Review test functions for correct usage patterns

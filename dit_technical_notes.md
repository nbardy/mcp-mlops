# DiT Technical Architecture Notes

## 1. Alpha/Beta/Gamma Schedule Scaling

### Current Implementation
```python
# Cosine schedule (most stable for diffusion)
alpha_t = cos((t/T + 0.008) / 1.008 * π/2)²
beta_t = 1 - alpha_t / alpha_t-1  # Derived betas
alpha_bar_t = ∏(alpha_i)  # Cumulative product
```

### Issues with Current Scaling
- **Problem:** Our alpha schedule might be too aggressive
- **Evidence:** Variance collapse in generated samples (std: 0.783 → 0.087)
- **Fix:** Consider linear or sigmoid schedule for Julia fractals

### Better Schedule
```python
# Variance-preserving sigmoid schedule
s = 10  # Sigmoid steepness
alpha_bar_t = sigmoid(s * (2t/T - 1))
```

## 2. Projection to Inner Dimension

### How We Get Into DiT Space

#### Step 1: Patchify
```python
# Image (B, 3, 64, 64) → Patches (B, num_patches, patch_dim)
x = Conv2d(3, embed_dim, kernel=8, stride=8)  # Patch size = 8
# Result: (B, 768, 8, 8) → (B, 64, 768)
```

#### Step 2: Add Positional Encoding
```python
x = x + pos_embed  # Learned positional embeddings
# Shape stays: (B, 64, 768)
```

#### Step 3: Timestep Conditioning
```python
# Timestep → Sinusoidal → MLP projection
t_emb = sinusoidal_embedding(t, dim=768)
t_emb = MLP(t_emb)  # Project to conditioning space
```

#### Step 4: Transformer Processing
```python
for block in transformer_blocks:
    # Option A: AdaLN (what we use)
    scale, shift = t_emb.chunk(2)
    x = LayerNorm(x) * (1 + scale) + shift
    x = Attention(x)

    # Option B: Cross-attention (alternative)
    x = CrossAttention(x, t_emb)
```

#### Step 5: Unpatchify
```python
# (B, 64, 768) → (B, 768, 8, 8)
x = x.reshape(B, 8, 8, 768)
x = Linear(768, 8*8*3)  # Project to patch pixels
x = PixelShuffle(8)  # Rearrange to image
# Result: (B, 3, 64, 64)
```

## 3. Key Architecture Decisions

### Why Patches?
- **Efficiency:** 8x8 patches = 64x fewer tokens than pixels
- **Receptive field:** Each token sees 8x8 pixel region immediately
- **Comparable to:** ViT uses 16x16, but we need finer detail for generation

### Inner Dimension Choice
- **768 dims:** Standard for base transformers
- **Trade-off:** Larger = more capacity, smaller = faster
- **Scaling law:** dim ∝ sqrt(compute_budget)

### Timestep Injection Methods Ranked
1. **AdaLN-Zero** (best): Scale/shift with zero-init
2. **AdaLN**: Scale/shift normalization
3. **FiLM**: Feature-wise linear modulation
4. **Concat**: Simple but wastes capacity
5. **Add**: Too simple, poor conditioning

## 4. Problems in Our Current Implementation

### Issue 1: Weak Timestep Signal
```python
# Current: Single embedding for all layers
t_emb = self.time_embed(t)  # Same for all blocks

# Better: Per-layer embeddings
t_embs = [self.time_embed[i](t) for i in range(depth)]
```

### Issue 2: No Variance Scaling
```python
# Current: Fixed noise level
noise = randn_like(x)

# Better: Scaled by timestep
noise_level = sqrt(1 - alpha_bar_t)
signal_level = sqrt(alpha_bar_t)
```

### Issue 3: Output Not Zero-Initialized
```python
# Current: Random init
self.final_layer = Linear(768, patch_size**2 * 3)

# Better: Zero init for stability
nn.init.zeros_(self.final_layer.weight)
nn.init.zeros_(self.final_layer.bias)
```

## 5. Optimal DiT Configuration for Julia Fractals

```python
class OptimalJuliaDiT:
    # Architecture
    patch_size = 4      # Smaller patches for fine details
    embed_dim = 512     # Moderate dimension
    depth = 6           # Fewer but stronger layers
    heads = 8           # Standard attention heads

    # Training
    lr = 1e-3           # Higher LR with warmup
    batch_size = 128    # Larger batches
    ema_decay = 0.9999  # EMA for stability

    # Schedule
    schedule = "sigmoid"  # Better than cosine for fractals
    timesteps = 1000

    # Sampling
    sampler = "DDIM"    # Deterministic
    steps = 50          # Reasonable quality/speed
    cfg_scale = 3.0     # Classifier-free guidance
```

## 6. Performance Bottlenecks

1. **Attention computation:** O(n²) for n patches
2. **Patch embedding:** Large Conv2d is slow
3. **Timestep embedding:** Computed every forward pass
4. **Output projection:** Large linear layer

## 7. Solutions

1. **Flash Attention:** 2-3x speedup
2. **Grouped convolutions:** Faster patchify
3. **Cache timestep embeddings:** Precompute
4. **Factored output:** Two smaller linears

## Summary

The key insight is that DiT succeeds by:
1. **Spatial tokenization** via patches (not pixels)
2. **Strong conditioning** via AdaLN modulation
3. **Proper scaling** of signal vs noise
4. **Zero initialization** for stability

Our current issues stem from weak timestep conditioning and aggressive noise schedules.
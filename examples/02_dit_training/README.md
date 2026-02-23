# Example 2: Diffusion Transformer (DiT) Training

Train a vision transformer on GPU-generated Julia fractal images using diffusion model techniques.

## What This Example Demonstrates

- **Model**: Patch-based Diffusion Transformer (DiT)
- **Task**: Learn to denoise corrupted fractal images (diffusion training)
- **Dataset**: GPU-accelerated Julia set fractals with orbit trap rendering
- **Architecture Components**:
  - Patch embedding and unpatchifying
  - 2D learnable positional embeddings
  - Multi-head self-attention transformer
  - Denoising objective (predict added noise)

## Quick Start

```bash
# From the examples/02_dit_training directory
python train_dit.py
```

Expected output:
```
DiT Training on Julia Fractals
======================================================================
Model parameters: 1,234,567
Using device: cuda

Training...
Epoch 1/3, Batch 0: Loss = 0.856234
Epoch 1/3, Batch 10: Loss = 0.742156
...
Epoch 3/3 - Avg Loss: 0.234567

======================================================================
Training Complete!
======================================================================
Final Loss: 0.234567
```

## Architecture Overview

### DiT (Diffusion Transformer) Components

1. **Patchify**: Convert 64x64 image into 8x8 grid of patches (64 patches total)
2. **Patch Embedding**: Linear projection from patch dimension (192) to embedding dim (256)
3. **Positional Embeddings**: Learnable 2D embeddings added to each patch
4. **Transformer**: 4 layers of multi-head self-attention
5. **Unpatchify**: Reconstruct image from patch predictions

### Diffusion Training

The model learns to predict noise that was added to clean images:

```python
# Forward diffusion (add noise)
noisy_image = sqrt(alpha_bar_t) * clean_image + sqrt(1 - alpha_bar_t) * noise

# Model predicts the noise
noise_pred = model(noisy_image)

# Loss: MSE between predicted and actual noise
loss = MSE(noise_pred, noise)
```

## Fractal Dataset

The `fractal_dataset.py` module generates Julia set fractals on-the-fly using:

- **GPU-accelerated computation**: Fast parallel generation
- **Orbit trap rendering**: Tracks minimum distance to trap point (0.5, 0)
- **Anti-aliasing**: 2x supersampling with bicubic downsampling
- **JIT compilation**: `@torch.jit.script` for performance

### Julia Set Mathematics

For complex parameter `c`, iterate: `z = z² + c`

The orbit trap tracks `min(|z - trap_point|)` over all iterations, creating beautiful structured patterns.

## Code Structure

### Training Loop
```python
# 1. Generate clean fractals on GPU
clean_images = fractal_batch  # (B, 3, 64, 64)

# 2. Sample random timesteps
t = torch.randint(0, 1000, (B,))

# 3. Add noise using diffusion schedule
noisy_images, noise_target = add_noise(clean_images, t, schedule)

# 4. Model predicts noise
noise_pred = model(noisy_images)

# 5. Compute loss and update
loss = MSE(noise_pred, noise_target)
loss.backward()
optimizer.step()
```

## Parameters You Can Modify

```python
results = train_dit(
    num_epochs=3,          # More epochs = better convergence
    batch_size=32,         # Larger batch = more stable gradients
    learning_rate=1e-4,    # AdamW learning rate
    num_samples=1000,      # Virtual dataset size (for epoch length)
    device='cuda',         # Use GPU for speed
    use_wandb=False,       # Enable W&B logging
)
```

## Model Architecture Details

```python
SimpleDiT(
    image_size=64,        # Input image size
    patch_size=8,         # Patch size (8x8 = 64 pixels per patch)
    in_channels=3,        # RGB channels
    embed_dim=256,        # Transformer embedding dimension
    num_heads=4,          # Attention heads
    num_layers=4,         # Transformer layers
)
```

- **Total patches**: (64/8)² = 64 patches
- **Patch dimension**: 8 × 8 × 3 = 192
- **Sequence length**: 64 tokens (one per patch)

## Expected Results

- **Initial loss**: ~0.8-1.0 (random predictions)
- **After 3 epochs**: ~0.2-0.3 (learning to denoise)
- **Convergence**: Loss should steadily decrease

## Learning Objectives

This example teaches:

1. **Patch-based vision transformers**: How to convert images to sequences
2. **Diffusion models**: Forward/reverse diffusion process
3. **Positional embeddings**: Injecting spatial information
4. **GPU data generation**: Avoid I/O bottlenecks with on-the-fly generation
5. **Transformer architecture**: Self-attention for image modeling

## Comparing to Example 1

| Aspect | Example 1 (Linear) | Example 2 (DiT) |
|--------|-------------------|-----------------|
| Model | Single layer | Multi-layer transformer |
| Input | 1D vectors | 2D images (as patch sequences) |
| Task | Regression | Denoising (diffusion) |
| Architecture | Feed-forward | Self-attention |
| Complexity | ~2 parameters | ~1.2M parameters |

## Next Steps

- **Example 3** (GPT Training): Learn autoregressive sequence modeling
- **Example 4** (Video Training): Extend to temporal sequences with Game of Life

## References

- **DiT Paper**: "Scalable Diffusion Models with Transformers" (Peebles & Xie, 2023)
- **Diffusion Models**: DDPM (Ho et al., 2020)
- **Vision Transformers**: ViT (Dosovitskiy et al., 2021)

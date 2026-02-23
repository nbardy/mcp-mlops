# MLOps MCP Examples

A collection of progressively complex machine learning training examples, from simple linear regression to video prediction models.

## Overview

These examples demonstrate core ML concepts with complete, runnable code:

| Example | Model | Task | Complexity | Runtime |
|---------|-------|------|------------|---------|
| 01_linear_training | Linear Layer | Regression | Beginner | 10s |
| 02_dit_training | Diffusion Transformer | Denoising | Intermediate | 2-3 min |
| 03_gpt_training | GPT Transformer | Next-token prediction | Intermediate | 1-2 min |
| 04_fast_video_training | 3D CNN | Next-frame prediction | Advanced | 3-5 min |

Each example is self-contained and includes:
- Complete training code
- Detailed README with explanations
- Synthetic/generated datasets (no downloads required)
- Optional Weights & Biases integration

## Quick Start

### Prerequisites

```bash
# Install dependencies
pip install torch numpy

# Optional: For W&B logging
pip install wandb
```

### Running Examples

Each example can be run independently:

```bash
# Example 1: Linear Regression
cd 01_linear_training
python train_linear.py

# Example 2: Diffusion Transformer
cd 02_dit_training
python train_dit.py

# Example 3: GPT Transformer
cd 03_gpt_training
python train_gpt.py

# Example 4: Video Prediction
cd 04_fast_video_training
python train_video_model.py
```

All examples run on CPU by default. For GPU acceleration (recommended for Examples 2-4):

```python
# Edit the main() function to use CUDA
device = 'cuda'  # instead of 'cpu'
```

## Example Descriptions

### 01_linear_training: Linear Regression Basics

**What you'll learn:**
- PyTorch training loop fundamentals
- DataLoader and TensorDataset
- Gradient descent optimization
- Model evaluation

**Task:** Learn `y = 3x + 1.5` from noisy data

**Key concepts:**
- Forward pass, loss computation, backward pass
- SGD optimizer
- MSE loss function

**Files:**
- `train_linear.py` - Enhanced training script (with better logging)
- `linear_training.py` - Original simple version
- `README.md` - Detailed explanation

---

### 02_dit_training: Diffusion Transformer

**What you'll learn:**
- Vision transformers and patch embeddings
- Diffusion models (forward/reverse process)
- 2D positional embeddings
- GPU-accelerated data generation

**Task:** Denoise corrupted Julia set fractals

**Key concepts:**
- Patchify/unpatchify operations
- Multi-head self-attention
- Noise scheduling (linear beta schedule)
- Orbit trap fractal rendering

**Files:**
- `train_dit.py` - Full-featured DiT training script (37K, recommended)
- `train_flexible_dit.py` - Flexible architecture variant (21K)
- `train_dit_ultra_fast.py` - Speed-optimized version (32K)
- `fractal_dataset.py` - GPU-accelerated Julia set generator
- `generate_samples.py` - Sample generation utilities
- `visualize_training_data.py` - Dataset visualization tools
- `example_integration.py` - Integration examples
- `README.md` - Architecture and math explained

**Why Julia sets?**
- Beautiful, complex patterns
- GPU-native generation (no disk I/O)
- Infinite variations for training

---

### 03_gpt_training: GPT-style Transformer

**What you'll learn:**
- Autoregressive sequence modeling
- Causal (masked) self-attention
- Character-level tokenization
- Next-token prediction

**Task:** Learn to predict patterns in synthetic sequences

**Key concepts:**
- Causal masking (prevent future leakage)
- Token and positional embeddings
- Perplexity metric
- Autoregressive generation

**Files:**
- `train_gpt.py` - GPT training script
- `README.md` - Architecture and comparison to DiT

**Patterns learned:**
- Counting: `0123456789...`
- Palindromes: `abcdedcba`
- Alternating: `ababab...`

---

### 04_fast_video_training: Game of Life Prediction

**What you'll learn:**
- Spatiotemporal modeling with 3D CNNs
- Vectorized cellular automata simulation
- Video prediction and autoregressive forecasting
- Convolution-based neighbor counting

**Task:** Predict future frames in Conway's Game of Life

**Key concepts:**
- 3D convolutions (time + space)
- Vectorized simulation (GPU-optimized)
- Binary cross-entropy for binary data
- Deterministic dynamics learning

**Files:**
- `train_video_model.py` - 3D CNN training script
- `life_dataset.py` - Vectorized Game of Life simulator
- `README.md` - Cellular automata explained

**Why Game of Life?**
- Deterministic (perfect predictions possible)
- Complex emergent patterns from simple rules
- Fast GPU generation (1000x speedup)
- Well-understood benchmark

---

## Learning Path

### Recommended Order

1. **Start with Example 1** (Linear Regression)
   - Understand the basic training loop
   - Get comfortable with PyTorch syntax
   - Learn optimizer and loss function basics

2. **Move to Example 2 or 3** (your choice)
   - **Example 2 (DiT)** if you're interested in vision/images
   - **Example 3 (GPT)** if you're interested in sequences/text
   - Both teach transformers but with different attention patterns

3. **Complete Example 4** (Video Prediction)
   - Combines spatial (like DiT) and temporal (like GPT) modeling
   - Most complex but builds on previous concepts

### Concepts by Example

| Concept | Ex 1 | Ex 2 | Ex 3 | Ex 4 |
|---------|------|------|------|------|
| Training loop | ✓ | ✓ | ✓ | ✓ |
| Embeddings | - | ✓ | ✓ | - |
| Attention | - | ✓ | ✓ | - |
| Convolutions | - | - | - | ✓ |
| Transformers | - | ✓ | ✓ | - |
| Autoregressive | - | - | ✓ | ✓ |
| Causal masking | - | - | ✓ | - |
| Diffusion | - | ✓ | - | - |
| 3D data | - | - | - | ✓ |

## Architecture Comparison

### Data Dimensions

| Example | Input Shape | Description |
|---------|-------------|-------------|
| 1 (Linear) | `(B, 1)` | 1D scalars |
| 2 (DiT) | `(B, 3, 64, 64)` | 2D RGB images |
| 3 (GPT) | `(B, T)` | 1D token sequences |
| 4 (Video) | `(B, 1, T, 64, 64)` | 3D binary videos |

### Model Types

| Example | Architecture | Key Operation |
|---------|-------------|---------------|
| 1 (Linear) | Single layer | Matrix multiply |
| 2 (DiT) | Transformer encoder | Bidirectional attention |
| 3 (GPT) | Transformer decoder | Causal attention |
| 4 (Video) | 3D CNN | Spatiotemporal convolution |

### Training Tasks

| Example | Task Type | Loss Function |
|---------|-----------|---------------|
| 1 (Linear) | Regression | MSE |
| 2 (DiT) | Denoising | MSE |
| 3 (GPT) | Classification | Cross-entropy |
| 4 (Video) | Binary prediction | BCE |

## Common Patterns

### All examples follow this structure:

```python
# 1. Create dataset
dataset = create_dataset(...)
loader = DataLoader(dataset, batch_size=32)

# 2. Create model
model = Model(...).to(device)

# 3. Create optimizer and loss
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
criterion = nn.MSELoss()

# 4. Training loop
for epoch in range(num_epochs):
    for batch in loader:
        # Forward pass
        predictions = model(batch.input)
        loss = criterion(predictions, batch.target)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

### W&B Integration (Optional)

All examples support Weights & Biases logging:

```python
results = train_model(
    ...,
    use_wandb=True,  # Enable W&B logging
)
```

Before using W&B:
```bash
# Login to W&B
wandb login

# Or set API key
export WANDB_API_KEY=your_key_here
```

## Hardware Requirements

### Minimum (CPU-only)

All examples run on CPU, but will be slower (especially 2-4).

```
CPU: Any modern x86/ARM processor
RAM: 4GB minimum
Storage: < 1GB
```

### Recommended (GPU)

Examples 2-4 benefit significantly from GPU acceleration:

```
GPU: NVIDIA GPU with 4GB+ VRAM (GTX 1050 or better)
CUDA: 11.0+
RAM: 8GB+
```

### Performance (on RTX 3080)

| Example | CPU Time | GPU Time | Speedup |
|---------|----------|----------|---------|
| 1 (Linear) | 10s | 5s | 2x |
| 2 (DiT) | 15 min | 2 min | 7x |
| 3 (GPT) | 5 min | 1 min | 5x |
| 4 (Video) | 20 min | 3 min | 6x |

## Troubleshooting

### CUDA Out of Memory

Reduce batch size in the training script:

```python
results = train_model(
    batch_size=16,  # Try 16 instead of 32
    ...
)
```

### Slow Training (CPU)

Examples 2-4 are designed for GPU. Options:

1. Use a smaller model (reduce `embed_dim`, `num_layers`)
2. Use fewer training samples (`num_samples=100`)
3. Use GPU (Google Colab free tier works!)

### Import Errors

Make sure you're running from the correct directory:

```bash
cd examples/02_dit_training
python train_dit.py  # ✓ Correct

cd examples
python 02_dit_training/train_dit.py  # ✗ Wrong (import errors)
```

## Next Steps

After completing these examples:

1. **Modify hyperparameters**: Change learning rates, batch sizes, model sizes
2. **Try different datasets**: Replace synthetic data with real datasets
3. **Combine concepts**: Build a video diffusion model (DiT + Video)
4. **Scale up**: Train on larger grids, longer sequences, bigger models
5. **Deploy**: Use the MCP server to run training jobs on Modal

## Design Decisions and Maintenance

### Key Design Choices

1. **Synthetic datasets**: All examples generate data on-the-fly
   - No downloads or storage required
   - GPU-accelerated generation
   - Infinite variations for experimentation

2. **Progressive complexity**: Each example builds on previous concepts
   - Example 1: Foundation (training loop)
   - Examples 2-3: Transformers (attention mechanisms)
   - Example 4: Advanced (combines everything)

3. **Self-contained code**: No shared utilities between examples
   - Easier to understand each example in isolation
   - Copy-paste friendly for experimentation
   - No dependency hell

4. **Educational focus**: Code prioritizes clarity over performance
   - Explicit operations instead of magic abstractions
   - Comments explain the "why" not just the "what"
   - Simple architectures that train in minutes

### Maintenance Notes

**If training fails or diverges:**

- Check that noise schedules (Example 2) use correct ranges [0, 1]
- Verify causal masks (Example 3) prevent future information leakage
- Ensure 3D tensor dimensions (Example 4) are (B, C, T, H, W)
- Add gradient clipping if losses explode: `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`

**If datasets are too slow:**

- Examples 2-4 generate data on GPU - ensure CUDA is available
- Reduce `supersample` parameter in fractal generation
- Lower `max_iter` for Julia sets
- Decrease grid size for Game of Life

**If examples become outdated:**

- Core training patterns are stable (unlikely to need changes)
- PyTorch API changes: Check embedding and attention modules
- W&B API changes: Update `wandb.init()` and `wandb.log()` calls
- CUDA compatibility: Test on new PyTorch versions

**Adding comments in code:**

- Mark sections with `# IMPORTANT:` for critical implementation details
- Add `# NOTE:` for gotchas and common pitfalls
- Include `# See README.md` for concepts that need longer explanations

**Documentation locations:**

- Architecture diagrams: In individual example READMEs
- Math explanations: In example READMEs (e.g., diffusion forward process)
- Common issues: This main README (Troubleshooting section)
- Design rationale: This README (Design Decisions section)

## Contributing

These examples are educational references. If you find issues:

1. Verify the issue on both CPU and GPU
2. Check PyTorch version compatibility
3. Test with default hyperparameters
4. Document the fix in the appropriate README

## Resources

### PyTorch Documentation
- [PyTorch Tutorials](https://pytorch.org/tutorials/)
- [torch.nn API Reference](https://pytorch.org/docs/stable/nn.html)
- [DataLoader Guide](https://pytorch.org/tutorials/beginner/basics/data_tutorial.html)

### Papers
- **Transformers**: "Attention Is All You Need" (Vaswani et al., 2017)
- **ViT**: "An Image is Worth 16x16 Words" (Dosovitskiy et al., 2021)
- **DiT**: "Scalable Diffusion Models with Transformers" (Peebles & Xie, 2023)
- **GPT**: "Language Models are Unsupervised Multitask Learners" (Radford et al., 2019)
- **DDPM**: "Denoising Diffusion Probabilistic Models" (Ho et al., 2020)

### Cellular Automata
- [LifeWiki](https://conwaylife.com/wiki/) - Comprehensive Game of Life reference
- [Golly](http://golly.sourceforge.net/) - Fast CA simulator

---

**Ready to start learning? Begin with [Example 1: Linear Training](01_linear_training/README.md)!**

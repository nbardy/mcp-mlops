# Benchmark Task 5: 2D Gaussian Splat for Image Reconstruction

## Objective
Train a 2D Gaussian splatting model to memorize a single reference image with maximum PSNR.

## Dataset
- **Name**: Single Reference Image
- **Description**: One fixed test image (e.g., natural scene or texture)
- **Resolution**: 256x256 RGB
- **Task**: Reconstruct the image using learnable 2D Gaussians
- **Metric**: PSNR (Peak Signal-to-Noise Ratio)

## Baseline Configuration
- **Model**: 2D Gaussian Splat Representation
  - 1000 Gaussians
  - Each Gaussian: position (x, y), scale (sx, sy), rotation, RGB color, opacity
  - Splatting: differentiable rasterization
  - ~10k learnable parameters
- **Optimizer**: Adam (lr=0.01)
- **Schedule**: Exponential decay
- **Training**: 5k iterations

## Target Metrics

### Speed Benchmark
- **Target**: PSNR > 30 dB
- **Measure**: Wall-clock time to reach target
- **Baseline**: ~5 minutes on Modal T4

### Accuracy Benchmark
- **Time budget**: 5 minutes
- **Measure**: Best PSNR achieved
- **Baseline**: ~28 dB

## Improvement Categories

### Category 1: Model Only
**Allowed changes**:
- Number of Gaussians (within memory limits)
- Gaussian parameterization
- Splatting formulation
- Initialization strategy

**Constraints**:
- Must use Gaussian primitives
- Same differentiable rendering approach

**Ideas to try**:
- Adaptive Gaussian splitting
- Better initialization (k-means on image pixels)
- Hierarchical representations
- Anisotropic scaling strategies

### Category 2: Optimizer Only
**Allowed changes**:
- Optimizer choice (Adam, SGD, LBFGS, etc.)
- Learning rate schedules per parameter group
- Adaptive learning rates
- Regularization

**Constraints**:
- Model parameterization unchanged

**Ideas to try**:
- Per-Gaussian learning rates
- Position-specific LR scaling
- LBFGS for better convergence
- Momentum tuning

### Category 3: Fused Kernels
**Allowed changes**:
- Custom CUDA for splatting
- Fused forward + backward pass
- Optimized gradient computation
- Memory-efficient rendering

**Constraints**:
- Must reach same PSNR as baseline
- Optimize for speed

**Ideas to try**:
- Fused Gaussian splatting kernel
- Tile-based rendering in CUDA
- Gradient accumulation in shared memory
- Custom backward pass for splat derivatives

## Running the Baseline

```bash
modal run benchmark/gaussian_splat_2d/baseline.py
```

## Submission Format

Same as other tasks - clear comments, category declaration, metrics tracking.

## Evaluation

Success metrics:
1. PSNR on reference image
2. Time to convergence
3. Visual quality (logged images to WandB)
4. Memory efficiency

## Notes

This task is unique because:
- Single image overfitting (no generalization needed)
- Differentiable rendering
- Continuous optimization (not discrete steps)
- Direct visual metric (PSNR)

Perfect for testing:
- Optimizer effectiveness
- Convergence speed
- Kernel optimization impact

Success = faster convergence or higher PSNR within constraints.

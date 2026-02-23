# Example 4: Fast Video Prediction with Game of Life

Train a 3D convolutional neural network to predict future frames in Conway's Game of Life sequences.

## What This Example Demonstrates

- **Model**: 3D CNN for spatiotemporal modeling
- **Task**: Next-frame prediction (video forecasting)
- **Dataset**: GPU-accelerated Conway's Game of Life simulator
- **Key Concepts**:
  - Vectorized cellular automata with convolution
  - Spatiotemporal feature learning
  - Autoregressive video generation
  - Deterministic dynamics learning

## Quick Start

```bash
# From the examples/04_fast_video_training directory

# Test the Game of Life simulator
python life_dataset.py

# Train the video prediction model
python train_video_model.py
```

Expected output:
```
Video Prediction Training on Game of Life
======================================================================
Model parameters: 123,456

Training...
Epoch 1/10, Batch 0: Loss = 0.693147
Epoch 5/10, Batch 0: Loss = 0.234567
Epoch 10/10 - Avg Loss: 0.123456

======================================================================
Testing Autoregressive Prediction
======================================================================
Autoregressive prediction accuracy: 0.9234

======================================================================
Training Complete!
======================================================================
Final Loss: 0.123456
Prediction Accuracy: 0.9234
```

## Conway's Game of Life

The Game of Life is a cellular automaton with simple rules:

### Rules (B3/S23)

For each cell in a 2D grid:

1. **Birth (B3)**: A dead cell with exactly 3 live neighbors becomes alive
2. **Survival (S23)**: A live cell with 2 or 3 neighbors stays alive
3. **Death**: All other cells die (or stay dead)

### Example Patterns

```
Glider (moves diagonally):
  ·█·        ··█        █··
  ··█   →    █·█   →    ·██   →  ...
  ███        ·██        ·█·

Blinker (oscillates):
  ···        ·█·        ···
  ███   ↔    ·█·   ↔    ███
  ···        ·█·        ···
```

## Vectorized Implementation

The key innovation: **neighbor counting is a 2D convolution!**

### Traditional Implementation (Slow)
```python
# Loop over every cell
for i in range(height):
    for j in range(width):
        count = 0
        for di in [-1, 0, 1]:
            for dj in [-1, 0, 1]:
                if di == 0 and dj == 0: continue
                count += grid[i+di, j+dj]
        # Apply rules...
```

**Time complexity**: O(H × W × 9) per step

### Vectorized Implementation (Fast)
```python
# Single convolution for all cells in parallel
kernel = [[1, 1, 1],
          [1, 0, 1],
          [1, 1, 1]]

neighbor_count = conv2d(grid, kernel)  # O(H × W) on GPU

# Apply rules using boolean masks
birth = (~alive) & (neighbor_count == 3)
survive = alive & ((neighbor_count == 2) | (neighbor_count == 3))
next_state = birth | survive
```

**Time complexity**: O(H × W) on GPU (1000x+ faster!)

## Dataset Architecture

### GameOfLifeSimulator

```python
class GameOfLifeSimulator:
    def __init__(self, birth_rule=[3], survive_rule=[2, 3]):
        # Convolution kernel for neighbor counting
        self.kernel = [[1, 1, 1],
                       [1, 0, 1],
                       [1, 1, 1]]

        # Precompute rule masks
        self.birth_mask = [False]*9    # birth_mask[3] = True
        self.survive_mask = [False]*9  # survive_mask[2] = survive_mask[3] = True

    def step(self, grid):
        """Single update step using vectorized operations"""
        neighbor_count = conv2d(grid, self.kernel)
        birth = (~grid.bool()) & self.birth_mask[neighbor_count]
        survive = grid.bool() & self.survive_mask[neighbor_count]
        return (birth | survive).float()
```

### Output Format

- **Shape**: `[B, T, 1, H, W]`
- **B**: Batch size
- **T**: Temporal dimension (number of frames)
- **1**: Single channel (binary: alive/dead)
- **H, W**: Spatial dimensions (height, width)

## Video Prediction Model

### Architecture

```
Input: (B, 1, T, H, W) - context frames
    ↓
3D Conv Block 1 (T, H, W) → (T, H, W)
    ↓
3D Conv Block 2 (T, H, W) → (T, H, W)
    ↓
3D Conv Block 3 (T, H, W) → (T, H, W)
    ↓
Output Conv → (1, H, W) - next frame prediction
```

### 3D Convolutions

Unlike 2D convolutions (spatial only), 3D convolutions process:
- **Temporal dimension** (T): Time/frame axis
- **Spatial dimensions** (H, W): Height and width

```python
# 3D kernel operates on (time, height, width)
kernel_3d = torch.Size([3, 3, 3])  # (T_kernel, H_kernel, W_kernel)

# Captures spatiotemporal patterns
conv3d = nn.Conv3d(in_channels=1, out_channels=32, kernel_size=3)
```

### Training Objective

Given context frames `[0, 1, 2, ..., 7]`, predict frame `8`.

```python
# Split sequence
context = video[:, :, :8, :, :]    # First 8 frames
target = video[:, :, 8:9, :, :]    # 9th frame (target)

# Model predicts next frame
prediction = model(context)  # (B, 1, 1, H, W)

# Binary cross-entropy loss
loss = BCE(prediction, target)
```

### Autoregressive Prediction

To predict multiple future frames:

```python
predictions = []
current_context = initial_frames  # [0, 1, 2, ..., 7]

for _ in range(num_predictions):
    next_frame = model(current_context)  # Predict frame 8
    predictions.append(next_frame)

    # Shift context: drop frame 0, add prediction
    current_context = cat([current_context[:, :, 1:], next_frame], dim=2)
    # Now: [1, 2, 3, ..., 8] ready to predict frame 9
```

## Code Structure

### life_dataset.py

- `GameOfLifeSimulator`: Vectorized CA simulator
- `create_random_initial_state()`: Random starting grids
- `create_pattern_initial_state()`: Known patterns (glider, blinker, etc.)
- `GameOfLifeDataset`: PyTorch dataset
- `create_collate_fn()`: Batch generation function

### train_video_model.py

- `VideoConvBlock`: 3D conv + batch norm + ReLU
- `SimpleVideoPredictionModel`: 3D CNN encoder-decoder
- `train_video_model()`: Training loop with autoregressive evaluation

## Parameters You Can Modify

```python
results = train_video_model(
    num_samples=1000,       # Training sequences
    num_epochs=10,          # Training epochs
    batch_size=16,          # Batch size
    learning_rate=1e-3,     # Adam learning rate
    num_frames=16,          # Total frames per sequence
    context_frames=8,       # Context length for prediction
    height=64,              # Grid height
    width=64,               # Grid width
    device='cuda',          # GPU for speed
    use_wandb=False,        # W&B logging
)
```

### Custom Life-like Rules

Game of Life is part of a family of "Life-like" cellular automata.

```python
# Conway's Game of Life: B3/S23
dataset = GameOfLifeDataset(birth_rule=[3], survive_rule=[2, 3])

# HighLife: B36/S23 (includes replicators)
dataset = GameOfLifeDataset(birth_rule=[3, 6], survive_rule=[2, 3])

# Day & Night: B3678/S34678
dataset = GameOfLifeDataset(birth_rule=[3,6,7,8], survive_rule=[3,4,6,7,8])
```

## Expected Results

- **Initial loss**: ~0.69 (random binary predictions)
- **After 10 epochs**: ~0.10-0.15 (learned dynamics)
- **Prediction accuracy**: 90-95% (deterministic system, learnable)

The model should learn to predict:
- Static patterns (blocks, beehives)
- Oscillators (blinkers, toads)
- Gliders and spaceships (with some drift)

## Learning Objectives

This example teaches:

1. **Spatiotemporal modeling**: 3D CNNs for video
2. **Vectorized simulation**: GPU-accelerated cellular automata
3. **Convolution tricks**: Neighbor counting as convolution
4. **Autoregressive generation**: Multi-step prediction
5. **Deterministic dynamics**: Learning rules from observations

## Comparing to Previous Examples

| Aspect | Example 2 (DiT) | Example 3 (GPT) | Example 4 (Video) |
|--------|-----------------|-----------------|-------------------|
| Input | 2D images | 1D sequences | 3D videos (2D + time) |
| Architecture | 2D attention | 1D causal attention | 3D convolutions |
| Dimensions | Spatial (H, W) | Temporal (T) | Spatiotemporal (T, H, W) |
| Task | Denoising | Next-token | Next-frame |
| Prediction | Parallel (all patches) | Sequential (tokens) | Sequential (frames) |

## Why Game of Life?

Perfect benchmark for video prediction because:

1. **Deterministic**: Perfect accuracy is possible
2. **Complex patterns**: Emergent behavior from simple rules
3. **Fast to generate**: GPU-accelerated, no I/O
4. **Well-understood**: Known patterns to test generalization
5. **Scalable**: Trivially generates infinite data

## Extensions

Try these modifications:

1. **Larger grids**: Test on 128x128 or 256x256
2. **Longer context**: Use 16 frames to predict further ahead
3. **Stochastic rules**: Add noise to make prediction harder
4. **Custom rules**: Try other Life-like cellular automata
5. **Multi-step prediction**: Predict 16 frames instead of 1

## Next Steps

You've completed all 4 examples! You now understand:

- **Example 1**: Basic training loops (linear regression)
- **Example 2**: Vision transformers and diffusion (DiT)
- **Example 3**: Autoregressive modeling (GPT)
- **Example 4**: Video prediction (3D CNNs + Game of Life)

### Combining Concepts

Try building:
- **DiT for video**: Apply diffusion transformers to video denoising
- **GPT for Life**: Predict Game of Life as a sequence modeling task
- **Hybrid models**: Combine attention and convolution

## References

- **Conway's Game of Life**: Gardner, M. (1970). "Mathematical Games"
- **3D CNNs**: "Learning Spatiotemporal Features with 3D CNNs" (Tran et al., 2015)
- **Video Prediction**: "Deep Multi-Scale Video Prediction" (Mathieu et al., 2016)
- **Life-like CA**: "LifeWiki" - conwaylife.com/wiki

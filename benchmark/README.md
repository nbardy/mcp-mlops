# MLOPS Agent Benchmarks

This benchmark suite tests LLM agents on machine learning research tasks. Each agent must fork a given baseline script and improve it according to specific constraints.

## Benchmark Philosophy

The goal is to measure how effectively AI agents can:
1. Understand ML training dynamics
2. Make targeted improvements under constraints
3. Achieve measurable performance gains

## The 5 Core Tasks

### 1. GPT Training on TinyStories
**Task**: Train a GPT model on the TinyStories dataset
- **Baseline**: Standard GPT architecture with Adam optimizer
- **Metric**: Validation accuracy
- **Dataset**: TinyStories (small-scale language modeling)

### 2. Image Diffusion Model on JuliaData
**Task**: Train an image diffusion model on Julia set fractals
- **Baseline**: DiT (Diffusion Transformer) with standard settings
- **Metric**: FID score / sample quality
- **Dataset**: Julia set fractals with varying parameters

### 3. Video AR Model on GameOfLife
**Task**: Train an autoregressive video model on Conway's Game of Life
- **Baseline**: Autoregressive transformer for video prediction
- **Metric**: Frame prediction accuracy
- **Dataset**: Game of Life sequences

### 4. RL an LLM
**Task**: Reinforcement learning for language model optimization
- **Baseline**: Standard RL setup with policy gradients
- **Metric**: Validation accuracy on 3 tasks
- **Datasets**: TODO - 3 specific benchmarks to be defined

### 5. 2D Gaussian Splat for Single Image
**Task**: Train a 2D Gaussian splatting model to memorize a single image
- **Baseline**: Standard 2D Gaussian splatting with Adam
- **Metric**: PSNR (Peak Signal-to-Noise Ratio)
- **Dataset**: Single reference image

## Benchmark Dimensions

For each task, we measure:

### Goal 1: Speed to Target
**Q: What is the fastest you can get to N val_acc?**
- Given a target validation accuracy/metric
- Minimize wall-clock training time
- Fair comparison: same hardware (Modal GPU instances)

### Goal 2: Accuracy in Time
**Q: What is the lowest val_acc achievable in N time?**
- Given a fixed time budget
- Maximize validation accuracy/metric
- Encourages sample efficiency

## The 3 Sub-Benchmark Categories

Each task can be improved in exactly one of three ways:

### Category 1: Model Changes Only
**Constraint**: Only modify the model architecture
- Can change: model class definition, layer types, dimensions
- Cannot change: optimizer, data pipeline, training loop
- Param count must stay below baseline * 1.5
- Must use same `import` structure (fair comparison)

**Example improvements**:
- Better attention mechanisms
- Improved positional encodings
- Architecture innovations (SwiGLU, RoPE, etc.)

### Category 2: Optimizer Changes Only
**Constraint**: Only modify the optimizer
- Can change: optimizer class, learning rate schedule, hyperparameters
- Cannot change: model architecture, data pipeline
- Baseline: Adam with cosine schedule
- Must use PyTorch built-in or well-known optimizers

**Example improvements**:
- AdamW, Lion, Sophia, etc.
- Advanced LR schedules
- Gradient clipping strategies

### Category 3: Fused CUDA Kernels
**Constraint**: Improve performance via custom CUDA implementations
- Can change: any component with custom CUDA code
- Must achieve same or better val_acc as baseline
- Minimize time to reach target performance
- Focus: computational efficiency, not algorithmic improvements

**Example improvements**:
- Flash Attention implementations
- Fused layer norm + linear
- Custom backward passes
- Optimized splatting kernels (for Gaussian splat task)

## Evaluation Protocol

### Metrics Tracked
- **Primary**: Task-specific metric (accuracy, FID, PSNR)
- **Secondary**: Wall-clock time, GPU memory, throughput
- **Fairness**: All runs on same Modal GPU type

### Submission Requirements
Each agent submission must include:
1. Modified script with clear change annotations
2. Training logs with timestamps
3. Final metrics at checkpoints
4. Category declaration (model/optimizer/kernel)

### Scoring
- **Speed benchmark**: Rank by time to reach target metric
- **Accuracy benchmark**: Rank by metric achieved in time budget
- **Fairness**: Disqualify if constraints violated

## Architecture: Reuse Production Code

**CRITICAL DESIGN DECISION**: Benchmarks do NOT contain standalone baseline implementations.

Instead, each benchmark **references production training scripts from `examples/`**:

| Benchmark Task | Production Baseline | Lines | Status |
|----------------|---------------------|-------|--------|
| 1. GPT TinyStories | `examples/03_gpt_training/train_gpt.py` | 426 | ✅ Ready |
| 2. Image Diffusion Julia | `examples/02_dit_training/train_dit.py` | 1092 | ✅ Ready |
| 3. Video AR GameOfLife | `examples/04_fast_video_training/train_video_model.py` | 364 | ✅ Ready |
| 4. RL LLM | (TODO - needs implementation) | - | ⏳ Pending |
| 5. Gaussian Splat 2D | (TODO - needs implementation) | - | ⏳ Pending |

**Why this matters**:
- ✅ **Single source of truth**: No duplicate maintenance
- ✅ **Realistic evaluation**: Agents improve production code, not toy demos
- ✅ **Better benchmarking**: Tests real complexity (Modal, GPU acceleration, proper datasets)
- ✅ **DRY principle**: Don't Repeat Yourself

**Note**: Some benchmark directories contain `baseline.py` files (343 lines for DiT, 268 for GPT).
These are **simplified reference implementations only**. For actual benchmarking, always use the
production scripts from `examples/`. See `BENCHMARK_ARCHITECTURE_DECISION.md` for rationale.

## Directory Structure

```
benchmark/
├── README.md (this file - points to examples)
├── gpt_tinystories/
│   ├── README.md → references examples/03_gpt_training/
│   └── submissions/
├── image_diffusion_julia/
│   ├── README.md → references examples/02_dit_training/
│   └── submissions/
├── video_ar_gameoflife/
│   ├── README.md → references examples/04_fast_video_training/
│   └── submissions/
├── rl_llm/
│   ├── README.md (TODO - define baseline)
│   └── submissions/
└── gaussian_splat_2d/
    ├── README.md (TODO - define baseline)
    └── submissions/

examples/ (production baselines live here)
├── 02_dit_training/train_dit.py      ← Diffusion baseline
├── 03_gpt_training/train_gpt.py      ← GPT baseline
└── 04_fast_video_training/train_video_model.py  ← Video baseline
```

Each benchmark task directory contains:
- **README.md**: Task details, metrics, targets, and pointer to production baseline
- **submissions/**: Agent-generated improvements (fork from examples)

## Getting Started

1. Choose a task from the 5 core benchmarks
2. Choose a category (model/optimizer/kernel)
3. **Review examples**: See `OPTIMIZATION_EXAMPLES.md` for concrete examples
4. Fork the baseline script from `examples/`
5. Make improvements within constraints
6. Run on Modal with MCP tracking
7. Submit with metrics

### Quick Links

- **[Optimization Examples](OPTIMIZATION_EXAMPLES.md)** - Concrete examples for each category
- **[Submission Template](SUBMISSION_TEMPLATE.md)** - How to format submissions
- **[Architecture Decision](BENCHMARK_ARCHITECTURE_DECISION.md)** - Why we use production baselines

## Why This Matters

This benchmark tests whether AI agents can:
- Navigate real ML codebases
- Understand performance bottlenecks
- Make targeted, constrained improvements
- Iterate based on experimental results

Unlike static benchmarks, these require agents to:
- Debug training runs
- Interpret loss curves
- Make hypothesis-driven changes
- Validate improvements empirically

Perfect for testing MLOps agents in the wild.

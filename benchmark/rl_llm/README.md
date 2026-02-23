# Benchmark Task 4: RL an LLM

## Objective
Use reinforcement learning to optimize a language model on specific tasks.

## Dataset
**TODO**: Define 3 specific RL benchmarks for language models

Candidate datasets:
1. **Math reasoning**: Grade-school math problems with rewards for correct answers
2. **Code generation**: Programming problems with test-based rewards
3. **Summarization**: Summary quality with human preference rewards

Each benchmark should be self-contained and measurable.

## Baseline Configuration
- **Model**: Small transformer LM
  - 4 layers
  - 256 hidden dim
  - ~5M parameters
- **RL Algorithm**: REINFORCE with baseline
- **Optimizer**: Adam (lr=1e-4)
- **Batch size**: 32
- **Training**: 10k episodes

## Target Metrics

### Speed Benchmark
- **Target**: X% accuracy on validation set
- **Measure**: Wall-clock time to reach target
- **Baseline**: TBD per dataset

### Accuracy Benchmark
- **Time budget**: Y minutes
- **Measure**: Best validation accuracy
- **Baseline**: TBD per dataset

## Improvement Categories

1. **Model Only**: Architecture improvements to the LM
2. **Optimizer Only**: RL algorithm or optimizer changes (PPO, A2C, etc.)
3. **Fused Kernels**: CUDA optimizations for RL update or model forward pass

## Status

**TODO**: This task needs:
- Selection of 3 specific benchmarks
- Baseline implementation
- Reward function definitions
- Evaluation metrics

## Running the Baseline

```bash
# TODO: Implement baseline
modal run benchmark/rl_llm/baseline.py --dataset math
```

## Notes

RL for LLMs is an active research area. This benchmark tests:
- Credit assignment in long sequences
- Exploration vs exploitation
- Sample efficiency
- Reward shaping

Success = faster convergence or better final performance than baseline.

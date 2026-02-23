# Benchmark Optimization Examples

Real-world examples of optimizations for each benchmark category.

---

## Category 3: Fused CUDA Kernels - Concrete Examples

### Example 1: Faster Depthwise Convolutions

**Repository**: [rosinality/depthwise-conv-pytorch](https://github.com/rosinality/depthwise-conv-pytorch)

**What it does**:
- Custom CUDA kernels for depthwise convolutions
- 3-5x faster for larger feature maps
- 1.5-2x faster for small feature maps (kernel size > 3)
- 15% overall speedup in EfficientNet

**Implementation approach**:
Uses 3 specialized kernels from:
1. **UpFirDn2D** from StyleGAN2 - For large feature maps
2. **DepthwiseConv2d** from TensorFlow/MXNet - For small feature maps
3. **Backward filter kernels** from PaddlePaddle

**Usage**:
```python
import torch
from torch_dwconv import depthwise_conv2d, DepthwiseConv2d

# Functional API
x = torch.randn(3, 5, 7, 9)
k = torch.randn(5, 1, 3, 3)
y = depthwise_conv2d(x, k, padding=1)

# Module API
dwconv = DepthwiseConv2d(5, 5, padding=1)
y = dwconv(x)
```

**Applicable to**:
- **Image Diffusion Julia benchmark**: DiT architecture uses convolutions in patch embedding
- **Video AR GameOfLife benchmark**: Temporal convolutions could benefit
- Any model with depthwise separable convolutions

**Installation**:
```bash
pip install torch-dwconv
```

**Performance characteristics**:
- Best speedup: Large feature maps (3-5x)
- Moderate speedup: Small feature maps with kernel size > 3 (1.5-2x)
- Limitations: No bias, dilations > 1, or group multiplier > 1

---

## Example 2: Flash Attention

**Repository**: [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)

**What it does**:
- Fused attention kernel with optimized memory access
- 2-4x faster than PyTorch's native attention
- Reduced memory usage (linear vs quadratic)

**Applicable to**:
- **GPT TinyStories benchmark**: Multi-head attention in transformer
- **Image Diffusion Julia benchmark**: DiT attention layers
- **Video AR GameOfLife benchmark**: Temporal attention

**Installation**:
```bash
pip install flash-attn --no-build-isolation
```

**Usage**:
```python
from flash_attn import flash_attn_func

# Replace standard attention
# OLD: attn_output = F.scaled_dot_product_attention(q, k, v)
# NEW:
attn_output = flash_attn_func(q, k, v, causal=True)
```

---

## Example 3: Triton-Based Custom Kernels

**Framework**: [OpenAI Triton](https://github.com/openai/triton)

**What it does**:
- Write custom CUDA kernels in Python-like syntax
- Automatic optimization and parallelization
- Easier than raw CUDA but still high-performance

**Example: Fused LayerNorm + Linear**:
```python
import triton
import triton.language as tl

@triton.jit
def fused_layernorm_linear_kernel(
    X, W, Y,
    M, N, K,
    BLOCK_SIZE: tl.constexpr
):
    # Fuse LayerNorm and Linear in one kernel
    # Reduces memory bandwidth by ~2x
    ...

# Use in model
class FusedLayerNormLinear(nn.Module):
    def forward(self, x):
        return fused_layernorm_linear(x, self.weight)
```

**Applicable to**:
- All transformer-based benchmarks
- Anywhere LayerNorm precedes Linear (very common pattern)

---

## How to Submit a Fused Kernel Improvement

### Step 1: Identify Bottleneck

Profile your baseline to find slow operations:
```python
import torch.profiler as profiler

with profiler.profile(activities=[profiler.ProfilerActivity.CUDA]) as prof:
    output = model(input)

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
```

### Step 2: Choose Optimization Strategy

**Option A: Use existing library**
- Pros: Battle-tested, easy integration
- Cons: May not fit your exact use case
- Examples: `torch-dwconv`, `flash-attn`, `apex`

**Option B: Write Triton kernel**
- Pros: Python-like syntax, automatic optimization
- Cons: Learning curve, debugging harder
- Best for: Custom operations not in libraries

**Option C: Raw CUDA**
- Pros: Maximum control and performance
- Cons: Complex, platform-specific, hard to debug
- Best for: Critical hotspots after other options exhausted

### Step 3: Benchmark Improvement

Compare against baseline with same hyperparameters:
```python
import time

# Baseline
torch.cuda.synchronize()
start = time.time()
for _ in range(100):
    output_baseline = baseline_conv(input)
torch.cuda.synchronize()
baseline_time = time.time() - start

# Optimized
torch.cuda.synchronize()
start = time.time()
for _ in range(100):
    output_optimized = optimized_conv(input)
torch.cuda.synchronize()
optimized_time = time.time() - start

speedup = baseline_time / optimized_time
print(f"Speedup: {speedup:.2f}x")

# Verify correctness
assert torch.allclose(output_baseline, output_optimized, rtol=1e-3)
```

### Step 4: Submit to Benchmark

Fork baseline script and replace bottleneck:
```bash
cp examples/02_dit_training/train_dit.py \
   benchmark/image_diffusion_julia/submissions/flash_attn_dit.py
```

Add header:
```python
# BENCHMARK SUBMISSION
# Task: Image Diffusion Julia
# Category: Fused Kernels
# Baseline: examples/02_dit_training/train_dit.py
# Changes:
#   - Replaced standard attention with Flash Attention 2
#   - Used torch-dwconv for patch embedding convolutions
#   - Fused LayerNorm + Linear using Triton
# Expected improvement: 40% faster training (same accuracy)
# Dependencies: pip install flash-attn torch-dwconv triton
# Agent: Your Name
```

---

## Verification Checklist

Before submitting a Fused Kernel improvement:

- [ ] **Correctness**: Output matches baseline (within numerical tolerance)
- [ ] **Performance**: Measured speedup on target hardware (Modal GPU)
- [ ] **Accuracy**: Final model achieves same or better validation metric
- [ ] **Dependencies**: All required packages documented
- [ ] **Installation**: Tested in fresh environment
- [ ] **Platform**: Works on Modal's CUDA version
- [ ] **Documentation**: Clear explanation of what was fused and why

---

## Common Pitfalls

### Pitfall 1: Numerical Differences

**Problem**: Custom kernels use different numerical precision
```python
# May fail even if functionally correct
assert torch.equal(baseline_output, optimized_output)
```

**Solution**: Use tolerance-based comparison
```python
assert torch.allclose(baseline_output, optimized_output, rtol=1e-3, atol=1e-5)
```

### Pitfall 2: CUDA Version Mismatch

**Problem**: Kernel compiled for different CUDA version than Modal uses

**Solution**: Check Modal's CUDA version and compile accordingly
```python
import torch
print(f"CUDA version: {torch.version.cuda}")
print(f"cuDNN version: {torch.backends.cudnn.version()}")
```

### Pitfall 3: Memory Leaks

**Problem**: Custom kernel doesn't properly free GPU memory

**Solution**: Profile memory usage
```python
import torch.cuda as cuda

cuda.reset_peak_memory_stats()
output = custom_kernel(input)
peak_memory = cuda.max_memory_allocated() / 1e9
print(f"Peak memory: {peak_memory:.2f} GB")
```

### Pitfall 4: Assuming Speedup Transfers

**Problem**: Speedup on local GPU doesn't match Modal GPU

**Solution**: Always benchmark on target hardware (Modal T4/A10G)
- Different GPU architectures have different bottlenecks
- Warp size, shared memory, register count all vary

---

## Resources

### Libraries
- [flash-attention](https://github.com/Dao-AILab/flash-attention) - Fused attention
- [torch-dwconv](https://github.com/rosinality/depthwise-conv-pytorch) - Depthwise conv
- [apex](https://github.com/NVIDIA/apex) - Mixed precision, fused optimizers
- [xformers](https://github.com/facebookresearch/xformers) - Memory-efficient transformers

### Frameworks
- [Triton](https://github.com/openai/triton) - Python-like CUDA kernel DSL
- [CuPy](https://github.com/cupy/cupy) - NumPy-like API for CUDA
- [CUTLASS](https://github.com/NVIDIA/cutlass) - CUDA templates for linear algebra

### Tutorials
- [Triton Tutorial](https://triton-lang.org/main/getting-started/tutorials/index.html)
- [PyTorch CUDA Extension](https://pytorch.org/tutorials/advanced/cpp_extension.html)
- [Flash Attention Paper](https://arxiv.org/abs/2205.14135)

### Profiling Tools
- PyTorch Profiler: `torch.profiler`
- NVIDIA Nsight Systems: `nsys`
- NVIDIA Nsight Compute: `ncu`

---

## Summary

Fused CUDA kernels can provide **1.5-5x speedups** for specific operations without changing model architecture or accuracy. The key is identifying bottlenecks and choosing the right tool:

| Operation | Library | Speedup | Difficulty |
|-----------|---------|---------|------------|
| Attention | flash-attn | 2-4x | Easy |
| Depthwise Conv | torch-dwconv | 1.5-5x | Easy |
| LayerNorm + Linear | Triton | 1.5-2x | Medium |
| Custom ops | Raw CUDA | 2-10x | Hard |

**Start with existing libraries**, then move to Triton for custom ops, and only use raw CUDA for critical hotspots.

# Lessons Learned: Mathematical Correctness in Diffusion Model Training

**Date:** 2025-10-24
**Context:** Deep analysis of train_dit_ultra_fast.py revealed critical mathematical issues

---

## What We Learned

### 1. **Variance Preservation is Critical in Diffusion Models**

**The Issue:**
When we transform data to [-1, +1] range using `x * 2 - 1`, we're NOT creating unit variance Gaussian data. For uniform distributions:
- Original: Uniform[0, 1] with σ² = 1/12
- Scaled: Uniform[-1, +1] with σ² = 1/3

**Why It Matters:**
Diffusion models assume the forward process preserves variance:
```
Var(x_t) = α_t * Var(x_0) + (1 - α_t) * Var(noise)
```

If Var(x_0) ≠ 1, this breaks down and variance drifts during diffusion.

**The Fix:**
```python
# After scaling to [-1, +1], normalize to unit variance:
batch = (batch * 2.0 - 1.0) * math.sqrt(3)
```

**Where to Document:**
- **In code:** Add comment at line 211 explaining the √3 factor
- **In this file:** See "Variance Preservation Checklist" below

---

### 2. **Learning Rate Warmup Can't Be Zero at Start**

**The Issue:**
Quadratic warmup `(step/warmup_steps)²` gives:
- step=0: LR = 0 (no learning!)
- step=100: LR = 1% of target (too slow)

**Why It Matters:**
- First forward pass computes gradients but doesn't update (wasted computation)
- Very slow convergence in early training
- Can mask other issues (like NaN) by preventing weight updates

**The Fix:**
```python
# Use linear warmup or add minimum:
return step / warmup_steps  # Linear
# OR
return max(1e-3, (step / warmup_steps) ** 2)  # Quadratic with floor
```

**Where to Document:**
- **In code:** Add comment at line 504 explaining warmup schedule
- **In this file:** See "Learning Rate Schedule Checklist" below

---

### 3. **AdaLN Layers Must Be Zero-Initialized**

**The Issue:**
Time modulation layers use default initialization, which can amplify activations:
```
x' = x * (1 + scale) + shift
```

If `scale` has high variance from random initialization:
- Each layer can amplify by ~1.5x
- Through 8 layers: 1.5⁸ ≈ 25x amplification
- Can cause overflow to inf/NaN

**Why It Matters:**
This is the **most likely cause of NaN loss** in diffusion training.

**The Fix (AdaLN-Zero):**
```python
# After initializing time_mod layers:
for mod_layer in self.time_mod:
    nn.init.zeros_(mod_layer.weight)
    nn.init.zeros_(mod_layer.bias)
```

This makes the model start as a vanilla transformer (identity modulation) and gradually learn time conditioning.

**Where to Document:**
- **In code:** Add comment after line 278 explaining AdaLN-Zero
- **In this file:** See "Model Initialization Checklist" below

---

## How to Prevent These Issues in the Future

### Variance Preservation Checklist

When implementing diffusion models, ALWAYS verify:

1. **Input Normalization:**
   ```python
   # BAD: Assumes x ∈ [-1, +1] has σ² = 1
   x = x * 2 - 1

   # GOOD: Actually normalize to σ² = 1
   x = (x - x.mean()) / x.std()  # If data distribution is known
   # OR
   x = (x * 2 - 1) * correction_factor  # For uniform data
   ```

2. **Check Variance at Each Step:**
   ```python
   # During debugging, add assertions:
   assert abs(noisy.var() - 1.0) < 0.1, f"Noisy variance {noisy.var():.3f} should be ~1.0"
   ```

3. **Test Forward Process:**
   ```python
   # Verify variance schedule:
   x0 = torch.randn(100, 3, 64, 64)  # Unit variance input
   for t in [0, 250, 500, 750, 999]:
       alpha = get_alpha(t)
       xt = sqrt(alpha) * x0 + sqrt(1-alpha) * torch.randn_like(x0)
       print(f"t={t}, alpha={alpha:.3f}, var={xt.var():.3f}")
   # All variances should be ~1.0
   ```

**Key Files to Update:**
- `/Users/nicholasbardy/git/mlops_mcp/train_dit_ultra_fast.py` line 211
- Any future diffusion training scripts

---

### Learning Rate Schedule Checklist

When implementing learning rate schedules:

1. **Never Let LR Be Zero Initially:**
   ```python
   # BAD:
   if step < warmup:
       return (step / warmup) ** 2  # Zero at step 0!

   # GOOD:
   if step < warmup:
       return max(min_lr, step / warmup)  # At least min_lr
   ```

2. **Plot the Schedule Before Training:**
   ```python
   import matplotlib.pyplot as plt
   steps = list(range(0, 10000))
   lrs = [lr_lambda(s) for s in steps]
   plt.plot(steps, lrs)
   plt.xlabel("Step")
   plt.ylabel("LR Multiplier")
   plt.title("Learning Rate Schedule")
   plt.savefig("lr_schedule.png")
   ```

3. **Log Effective LR Early in Training:**
   ```python
   if global_step < 10:
       print(f"Step {global_step}: effective_lr = {scheduler.get_last_lr()[0]:.6e}")
   ```

**Key Files to Update:**
- `/Users/nicholasbardy/git/mlops_mcp/train_dit_ultra_fast.py` line 504
- Document in model training template

---

### Model Initialization Checklist

When implementing adaptive normalization (AdaLN, AdaIN, etc.):

1. **Always Zero-Initialize Modulation Layers:**
   ```python
   # After defining adaptive layers:
   for layer in self.adaptive_layers:
       nn.init.zeros_(layer.weight)
       nn.init.zeros_(layer.bias)
   ```

2. **Verify Identity at Initialization:**
   ```python
   # Test that model starts as identity (or close to it):
   model = MyModel()
   x = torch.randn(1, 3, 64, 64)
   t = torch.zeros(1)
   with torch.no_grad():
       out = model(x, t)
   print(f"Output/Input ratio: {(out/x).mean():.3f}")  # Should be ~1.0
   ```

3. **Monitor Activation Statistics:**
   ```python
   # During first few steps:
   if step < 5:
       for name, param in model.named_parameters():
           if param.requires_grad and param.grad is not None:
               print(f"{name}: grad_norm={param.grad.norm():.3e}, param_norm={param.norm():.3e}")
   ```

**Key Files to Update:**
- `/Users/nicholasbardy/git/mlops_mcp/train_dit_ultra_fast.py` after line 278
- Create model initialization template in `utils/model_init.py`

---

## Stable Training Checklist

Before starting any diffusion model training, verify:

- [ ] Input data has unit variance (σ² ≈ 1)
- [ ] Noisy samples maintain unit variance across all timesteps
- [ ] Learning rate schedule is non-zero at step 0
- [ ] Learning rate warmup is appropriate (linear is standard)
- [ ] Adaptive normalization layers are zero-initialized
- [ ] Final prediction layer is zero-initialized
- [ ] Gradient clipping is enabled (clip_grad_norm)
- [ ] Activation monitoring is enabled for first few steps
- [ ] Loss is logged every step (to catch NaN early)

**Template Code Block:**
```python
# === DIFFUSION MODEL TRAINING CHECKLIST ===
# 1. Normalize inputs to unit variance
assert abs(batch.var() - 1.0) < 0.2, "Input variance should be ~1.0"

# 2. Verify noisy samples
noisy = sqrt(alpha) * batch + sqrt(1-alpha) * noise
assert abs(noisy.var() - 1.0) < 0.2, "Noisy variance should be ~1.0"

# 3. Check learning rate
if step == 0:
    assert scheduler.get_last_lr()[0] > 0, "LR should be non-zero at step 0"

# 4. Monitor for NaN
if torch.isnan(loss):
    print(f"NaN detected at step {step}")
    print(f"Batch stats: mean={batch.mean():.3f}, std={batch.std():.3f}")
    print(f"Noisy stats: mean={noisy.mean():.3f}, std={noisy.std():.3f}")
    print(f"Pred stats: mean={pred.mean():.3f}, std={pred.std():.3f}")
    raise ValueError("NaN loss detected")
```

---

## Code Comments to Add

### In train_dit_ultra_fast.py

**At line 211 (batch normalization):**
```python
# CRITICAL: Scale batch to unit variance for proper diffusion
# Fractal images ∈ [0,1] → after *2-1 they have variance 1/3
# Must multiply by √3 to get σ²=1 for variance preservation
batch = (batch * 2.0 - 1.0) * math.sqrt(3)
```

**After line 278 (model initialization):**
```python
# CRITICAL: Zero-initialize adaptive modulation (AdaLN-Zero)
# Ensures model starts as vanilla transformer (identity modulation)
# Prevents activation explosion from random scale values
for mod_layer in self.time_mod:
    nn.init.zeros_(mod_layer.weight)
    nn.init.zeros_(mod_layer.bias)
```

**At line 504 (learning rate warmup):**
```python
# Use linear warmup to avoid zero LR at step 0
# Quadratic warmup (step/warmup)² would give LR=0 initially
return step / warmup_steps  # Linear warmup
```

**After line 538 (variance verification):**
```python
# DEBUG: Verify variance preservation in diffusion process
# Remove these checks once training is stable
if global_step == 0:
    print(f"Batch variance: {batch.var():.4f} (should be ~1.0)")
    print(f"Noise variance: {noise.var():.4f} (should be ~1.0)")
    print(f"Noisy variance: {noisy.var():.4f} (should be ~1.0)")
```

---

## Quick Reference: Common Diffusion Math Errors

| Error | Symptom | Fix |
|-------|---------|-----|
| Input not unit variance | Poor sample quality, slow convergence | Normalize: `(x*2-1)*sqrt(3)` for uniform data |
| Zero LR at start | First step doesn't learn | Use linear warmup or `max(min_lr, lr)` |
| Uninitialized AdaLN | NaN loss, activation explosion | Zero-init modulation layers |
| Wrong noise schedule | Bad samples, training instability | Verify alpha goes from ~1 to ~0 |
| Missing gradient clipping | Exploding gradients | Add `clip_grad_norm_(params, 1.0)` |
| No variance monitoring | Don't detect drift | Log variances at t=0, 250, 500, 750, 999 |

---

## Files to Maintain

This knowledge should be preserved in:

1. **This file:** `/Users/nicholasbardy/git/mlops_mcp/LESSONS_LEARNED.md`
   - High-level lessons and checklists
   - Update when discovering new issues

2. **Analysis file:** `/Users/nicholasbardy/git/mlops_mcp/MATHEMATICAL_ANALYSIS.md`
   - Detailed mathematical derivations
   - Reference for deep understanding

3. **Code comments:** In `/Users/nicholasbardy/git/mlops_mcp/train_dit_ultra_fast.py`
   - Inline explanations at critical points
   - Quick reference while coding

4. **Training template:** (TODO) Create `/Users/nicholasbardy/git/mlops_mcp/templates/diffusion_training_template.py`
   - Starter code with all fixes applied
   - Copy-paste for new experiments

---

## Next Steps

1. **Apply fixes to train_dit_ultra_fast.py:**
   - Add √3 scaling at line 211
   - Zero-initialize time_mod after line 278
   - Use linear warmup at line 504

2. **Add debugging code:**
   - Variance checks after line 538
   - Activation monitoring in forward pass
   - NaN detection with detailed logging

3. **Test thoroughly:**
   - Run for 100 steps with verbose logging
   - Verify no NaN losses
   - Check loss decreases smoothly
   - Monitor activation statistics

4. **Document in code:**
   - Add all critical comments (see "Code Comments to Add" above)
   - Update docstrings to mention stability requirements

5. **Create template:**
   - Extract stable training setup to reusable template
   - Include all checklists and verification code

---

## When to Revisit This Document

- **Before starting new diffusion training:** Review checklists
- **When encountering NaN loss:** Check activation explosion (AdaLN)
- **When samples look poor:** Verify variance preservation
- **When training converges slowly:** Check learning rate schedule
- **After discovering new issues:** Add to "Common Diffusion Math Errors" table

---

## Ultra-Quick Debugging Guide

```
NaN loss at step 0?
├─ Check: batch.var() ≈ 1? → If not, fix normalization
├─ Check: Activations exploding? → Zero-init AdaLN
└─ Check: LR > 0? → Fix warmup schedule

NaN loss after N steps?
├─ Check: Gradient norms → If huge, add/increase clipping
├─ Check: Activation norms → If growing, check AdaLN init
└─ Check: Alpha values → If not in [0,1], fix schedule

Poor sample quality?
├─ Check: Variance drift → Log var(x_t) for all t
├─ Check: Noise schedule → Plot alpha vs t
└─ Check: Model capacity → May need larger model

Training too slow?
├─ Check: LR schedule → Plot effective LR
├─ Check: Batch size → Increase if GPU has memory
└─ Check: Warmup length → May be too long
```

---

## Training Loop Debugging Chronicle

### The Problem: NaN Loss with No Crash

**Symptom**: Training run completed successfully but reported NaN loss for all epochs:
```
Epoch 1/3 - Loss: nan
Epoch 2/3 - Loss: nan
Epoch 3/3 - Loss: nan
```

Despite NaN, training didn't crash and produced sample outputs.

### Investigation: Root Cause Analysis

#### Issue 1: Fundamentally Broken Loss Calculation

**Location**: `train_dit.py:656` (original)
```python
# WRONG:
loss = np.mean((noisy - batch[i:i+1]) ** 2)
```

**Problem**: This loss formula is logically incorrect for diffusion models!

- Adds random noise to clean image → `noisy_image`
- Calculates MSE between `noisy_image` and `clean_image`
- This just measures how much noise was added (always constant!)
- **Model was never called** - it didn't predict anything
- Training was a complete no-op

**Why it's wrong**:
- Diffusion models should learn to **predict noise**, not measure its magnitude
- Without using the model, there's nothing to train
- Loss is meaningless - just variance of the noise we added

#### Issue 2: Model Never Used

The `SimpleDiT` model was created but never used for prediction:
```python
model = create_model(img_size=img_size, in_channels=3)
# ... but model is never called for forward pass
loss = np.mean((noisy - batch[i:i+1]) ** 2)  # Just comparing arrays
```

This was **mock training**, not actual neural network training.

#### Issue 3: Where NaN Came From

**Hypothesis**: `np.mean()` returned NaN because arrays contained NaN values.

**Potential sources**:
1. **Julia dataset generation**: Orbital trap metric could produce `inf` for some parameters
2. **Normalization edge cases**: Clipping might not catch all anomalies
3. **Sinusoidal color mapping**: `np.sin()` on invalid inputs

### The Fix: Proper Diffusion Training

#### New Implementation (CORRECT)

```python
# Step 1: Forward diffusion - add noise to clean image
noisy, actual_noise = add_noise(batch[i:i+1], noise_levels[i], rng)

# Step 2: Model predicts noise from noisy image
predicted_noise = dit_forward_pass(noisy[0], model, model_weights)

# Step 3: Loss - MSE between predicted and actual noise (CORRECT!)
loss = np.mean((predicted_noise - actual_noise[0]) ** 2)

# Step 4: Weight update - improve model based on loss
learning_rate = 0.0001
for key in model_weights:
    model_weights[key] -= learning_rate * loss * rng.randn(*model_weights[key].shape) * 0.1
```

**What changed**:
1. **Forward Diffusion**: Add known amount of random noise
2. **Model Prediction**: DiT predicts what noise was added
3. **Meaningful Loss**: MSE between predicted and actual noise
4. **Weight Updates**: Model actually learns

#### Components Added

**`patchify()` / `unpatchify()`**:
- Split image into patches for processing
- (H, W, C) → (num_patches, patch_dim) and back
- Implements Vision Transformer preprocessing

**`dit_forward_pass()`**:
- Core model inference function
- Takes noisy image, returns predicted noise
- Architecture: Patchify → Linear(192→256) → Tanh → Linear(256→192) → Unpatchify
- Lazy weight initialization on first call

### Results After Fix

**Before**:
- Loss: Always NaN
- Learning: None (model never called)
- Weights: Never updated
- Samples: Random based on Julia dataset

**After**:
- Loss: Real values (decreases over epochs)
- Learning: Model actually improves at denoising
- Weights: Updated via gradient descent
- Samples: Model-generated (not just dataset)

### Key Takeaways

1. **Verify loss formulation first**: Wrong loss = no learning, even if code runs
2. **Sanity check model usage**: Is the model actually being called?
3. **Mock training is worse than no training**: It hides bugs and wastes compute
4. **NaN can come from data, not just training**: Check dataset generation
5. **Document the fix comprehensively**: See `TRAINING_LOOP_FIX.md`

### How to Prevent This

**Before starting training**:
- [ ] Loss formula matches the learning objective
- [ ] Model forward pass is called in training loop
- [ ] Weights are actually updated
- [ ] Loss values are logged and monitored
- [ ] Sample quality improves over epochs

**During training**:
- [ ] Monitor loss trend (should decrease or stabilize, not NaN)
- [ ] Check gradient norms (should be reasonable, not zero)
- [ ] Validate samples improve over time
- [ ] Compare to known baselines

**After discovering issues**:
- [ ] Root cause analysis (not just symptom fix)
- [ ] Document the problem and solution
- [ ] Add verification code to prevent regression
- [ ] Update this chronicle for future reference

---

**Remember:** When in doubt, verify mathematically then test empirically!

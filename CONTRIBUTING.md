# Contributing to MLOps MCP

Thank you for contributing to MLOps MCP! This document provides guidelines to help you contribute effectively.

---

## ⚠️ CRITICAL: Before Adding Training Code

**STOP AND READ THIS SECTION FIRST** if you're adding:
- Training datasets
- Training loops
- Model architectures
- Benchmark tasks

### Required Reading (5 minutes)

1. **[Architecture Overview](docs/ARCHITECTURE.md)** - Understand the unified structure
2. **[Lessons Learned](/tmp/lessons_learned_and_maintenance_plan.md)** - Learn from past mistakes

**Why This Matters**: We recently discovered **1,351 lines of duplicate training code** that created:
- Maintenance nightmare (fix bugs in 3 places)
- Performance problems (10x speed difference between implementations)
- Onboarding confusion (which version is correct?)

**Prevention Rule**: Every training task has ONE canonical implementation.

---

## Quick Check: Avoid Code Duplication

Before adding ANY training code, run these commands:

```bash
# 1. Does this task already exist?
grep -r "class.*Dataset.*{YourTask}" --include="*.py"

# 2. Am I duplicating a training loop?
grep -r "def train" --include="*.py" | grep -i {your_task}

# 3. What's the canonical location for this task type?
cat docs/ARCHITECTURE.md | grep -A 10 "Task Inventory"
```

**If you find existing code**: IMPORT it, don't copy it!

---

## The Golden Rule: Never Duplicate, Always Import

### ❌ WRONG (Creates Duplication)

```python
# arena_localhost.py or any file
class MyDataset(Dataset):  # ❌ DON'T EMBED DATASETS!
    def __init__(self):
        # 100 lines of dataset code...
```

**Problem**: Code duplication, can't be tested independently, not reusable.

### ✅ RIGHT (Imports from Canonical Location)

```python
# train_examples/my_task.py - CANONICAL
class MyDataset(Dataset):  # ✅ Single source of truth
    def __init__(self):
        # 100 lines of dataset code...

# arena_localhost.py - IMPORTS
from train_examples.my_task import get_dataset  # ✅ Import, don't duplicate
```

**Benefits**: Single source of truth, testable, reusable, maintainable.

---

## Code Review Checklist

Before submitting a PR with training code, verify:

### Required
- [ ] I searched for existing implementations (see "Quick Check" above)
- [ ] I am NOT duplicating code from `arena_localhost.py` or `benchmark/`
- [ ] I am creating a NEW module in `train_examples/` OR importing from existing
- [ ] I added cross-reference comments linking to related files
- [ ] I updated `docs/ARCHITECTURE.md` task inventory
- [ ] I verified I'm using the fastest available implementation (GPU not CPU)

### Code Comments
- [ ] My dataset has a canonical location header (see docs/ARCHITECTURE.md)
- [ ] My training function has a cross-reference header
- [ ] I documented performance characteristics (samples/sec, time/epoch)

### Testing
- [ ] I tested my code locally
- [ ] If adding to arena, I tested Modal deployment
- [ ] I verified no duplicate code warnings from CI/CD

---

## Example: Adding "Image Classification" Task

### Step 1: Check for Existing Implementation

```bash
grep -r "ImageClassification" --include="*.py"
```

If found: Import it! If not found: Continue to Step 2.

### Step 2: Create Canonical Module

**CORRECT Approach**:

```python
# train_examples/image_classification_task/dataset.py

# ============================================================================
# CANONICAL DATASET: Image Classification
# OWNER: @your_github_username
# CREATED: 2025-10-26
# This is the SINGLE SOURCE OF TRUTH for Image Classification dataset.
# All other implementations should import from here.
# ============================================================================

class ImageClassificationDataset(Dataset):
    """Canonical implementation"""
    def __init__(self, ...):
        pass
```

### Step 3: Import in Arena (Don't Embed)

**CORRECT Approach**:

```python
# arena_localhost.py

from train_examples.image_classification_task import get_dataset, train_dynamic

@app.function(...)
def train_image_classification_model(model_code: str, model_name: str):
    """Just 15 lines - imports do the heavy lifting"""
    dataset = get_dataset(config)
    return train_dynamic(model_code, dataset)
```

**INCORRECT Approach** (DO NOT DO THIS):

```python
# arena_localhost.py

@app.function(...)
def train_image_classification_model(model_code: str, model_name: str):
    # ❌ WRONG: Embedding 100 lines of dataset code here
    class ImageClassificationDataset(Dataset):  # DON'T DO THIS!
        def __init__(self, ...):
            # 100 lines of code...
```

### Step 4: Update Documentation

Add task to `docs/ARCHITECTURE.md` task inventory table.

---

## Performance Gotchas

### Always Use the Fastest Implementation

Before implementing a dataset or training loop, check if a faster version exists:

| Task | Slow Version | Fast Version | Speedup |
|------|-------------|--------------|---------|
| **Julia Fractals** | NumPy CPU (arena, benchmark) | GPU JIT (examples) | **10x** |

**How to Check**: See `docs/ARCHITECTURE.md` Performance Notes section.

**Example**:
- ❌ Don't copy Julia generation from `arena_localhost.py` (300ms/fractal)
- ✅ Copy from `examples/02_dit_training/train_dit.py` (30ms/fractal - 10x faster!)

---

## Required Code Comment Templates

### For Training Functions

```python
# ============================================================================
# TRAINING TASK: {Task Name}
# CANONICAL LOCATION: train_examples/{task}/task.py
# PERFORMANCE: {samples/sec, time per epoch}
# MAINTAINER: @{your_github_username}
# LAST UPDATED: {YYYY-MM-DD}
#
# RELATED IMPLEMENTATIONS:
#   - Canonical: train_examples/{task}/task.py
#   - Arena: arena_localhost.py:line_start-line_end
#   - Example: examples/{task}/train_{task}.py
# ============================================================================
```

### For Datasets

```python
# ============================================================================
# CANONICAL DATASET: {Task Name}
# OWNER: @{your_github_username}
# CREATED: {YYYY-MM-DD}
# This is the SINGLE SOURCE OF TRUTH for {task} dataset.
# All other implementations should import from here.
#
# PERFORMANCE: {speed metrics}
# DEPENDENCIES: {key libraries}
# ============================================================================
```

---

## File Organization

### Where to Put Code

| Type | Location | Example |
|------|----------|---------|
| **Canonical Datasets** | `train_examples/{task}/dataset.py` | `train_examples/gpt_task.py` |
| **Task Configs** | `train_examples/{task}/task.py` | `train_examples/dit_task.py` |
| **Shared Training** | `training_harness/` | `training_harness/dynamic_trainer.py` |
| **Arena Integration** | `arena_localhost.py` (imports only) | Import from train_examples |
| **Examples/Tutorials** | `examples/{task}/` | `examples/03_gpt_training/` |
| **Benchmark Baselines** | ⚠️ DEPRECATED - Do not add | Use train_examples instead |

### What NOT to Do

- ❌ Don't embed datasets in `arena_localhost.py`
- ❌ Don't copy code from `benchmark/` (deprecated)
- ❌ Don't create duplicate implementations
- ❌ Don't use slow implementations when GPU versions exist
- ❌ Don't skip the architecture documentation

---

## Current Migration Status

We are migrating from duplicated code to a unified architecture:

### Phase 1: Immediate Protection (✅ COMPLETE - 2025-10-26)
- ✅ Deprecation warnings added to all old code
- ✅ `docs/ARCHITECTURE.md` created
- ✅ This `CONTRIBUTING.md` created

### What This Means for Contributors
- Old code in `arena_localhost.py` is marked DEPRECATED - don't copy it
- Benchmark baselines will be DELETED - don't use them
- New code should go in `train_examples/` (canonical location)

See `docs/ARCHITECTURE.md` for full migration status and timeline.

---

## CI/CD and Pre-Commit Hooks

### Automated Duplication Detection

Our CI/CD pipeline checks for code duplication automatically:
- Fails if > 50 duplicate lines detected
- Warns about missing cross-reference comments
- Checks performance (ensures GPU versions are used)

### Pre-Commit Hook (Coming Soon)

A pre-commit hook will block commits that:
- Add training code without cross-reference comments
- Duplicate existing datasets or training loops
- Use slow implementations when fast ones exist

---

## Getting Help

### Resources

1. **Architecture Questions**: See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
2. **Duplication Details**: See `/tmp/duplication_report.md`
3. **Prevention Guide**: See `/tmp/lessons_learned_and_maintenance_plan.md`
4. **Action Plan**: See `/tmp/immediate_action_plan.md`

### Questions?

- Check: `docs/ARCHITECTURE.md` first
- Read: `/tmp/lessons_learned_and_maintenance_plan.md`
- Ask: #ml-training Slack channel
- Tag: @ml_engineer for architecture questions

---

## Common Mistakes to Avoid

### Mistake 1: Copy-Paste from Arena

**Wrong**:
```python
# I'm going to copy CharDataset from arena_localhost.py
class CharDataset(Dataset):  # ❌ Copied from arena
    ...
```

**Right**:
```python
# Import from canonical location
from train_examples.gpt_task import get_gpt_dataset  # ✅
```

### Mistake 2: Using Deprecated Benchmark Code

**Wrong**:
```python
# I'll copy Julia generation from benchmark/image_diffusion_julia/baseline.py
def generate_julia(...):  # ❌ 10x SLOWER than production!
    # NumPy CPU code...
```

**Right**:
```python
# Use GPU version from examples
from train_examples.dit_task import get_dit_dataset  # ✅ 10x faster
```

### Mistake 3: Skipping Documentation Updates

**Wrong**:
```python
# Add new task, but don't update docs
# ❌ Now nobody knows this exists!
```

**Right**:
```python
# Add new task AND update docs/ARCHITECTURE.md
# ✅ Everyone can find and use it
```

---

## Summary: Three Rules

1. **Search Before Writing**: Check if code already exists
2. **Import, Don't Copy**: Use canonical implementations
3. **Document Everything**: Update docs/ARCHITECTURE.md

Following these rules prevents duplication, ensures performance, and makes maintenance easier.

---

**Questions?** Read [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) or ask in #ml-training Slack.

**Reporting Bugs?** Include:
- Steps to reproduce
- Expected vs actual behavior
- Modal logs (if applicable)
- W&B run URL (if applicable)

Thank you for contributing! 🚀

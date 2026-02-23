# MLOps MCP Architecture

**Last Updated**: 2025-10-26
**Owner**: @ml_engineer
**Status**: 🔄 Transitional - Migrating from duplicated code to unified architecture

---

## ⚠️ IMPORTANT: Current State

We are in the process of migrating from a duplicated code architecture to a unified structure.

**DO NOT**:
- Copy code from `arena_localhost.py` (embedded implementations marked DEPRECATED)
- Copy code from `benchmark/*/baseline.py` (marked for deletion)
- Use slow implementations when GPU versions exist

**DO**:
- Use production code from `examples/` for reference
- Wait for `train_examples/` module (coming soon)
- Read this document before adding any training code

---

## Current Structure (Temporary - Being Refactored)

```
mlops_mcp/
├── arena_localhost.py                 ⚠️ Being refactored
│   ├── train_gpt_model                (214 lines → will become 15 lines)
│   ├── train_dit_model                (223 lines → will become 15 lines)
│   └── train_gsplat_model             (328 lines → will become 15 lines)
│
├── benchmark/                         ⚠️ DEPRECATED - Will be deleted
│   ├── gpt_tinystories/baseline.py    (285 lines - DO NOT USE)
│   └── image_diffusion_julia/baseline.py (361 lines - 10x SLOWER than production!)
│
└── examples/                          ✅ Production quality - Use as reference
    ├── 03_gpt_training/train_gpt.py   (426 lines - production quality)
    └── 02_dit_training/train_dit.py   (1092 lines - GPU accelerated, 10x faster!)
```

**Problem**: Same training code duplicated 3x, quality divergence, no shared modules.

---

## Target Structure (After Refactoring)

```
mlops_mcp/
├── train_examples/                    ← NEW: Canonical task definitions
│   ├── __init__.py
│   ├── gpt_task.py                    Single source of truth for GPT
│   │   ├── CharDataset                (from arena, cleaned)
│   │   ├── get_gpt_dataset()          Dataset factory
│   │   └── train_dynamic()            Dynamic trainer integration
│   ├── dit_task.py                    Single source of truth for DiT
│   │   ├── JuliaDataset               (GPU version - 10x faster!)
│   │   ├── get_dit_dataset()          Dataset factory
│   │   └── train_dynamic()            Dynamic trainer integration
│   └── gsplat_task.py                 Single source of truth for GSplat
│       ├── DynamicGSplatDataset       Video + camera generation
│       ├── get_gsplat_dataset()       Dataset factory
│       └── train_dynamic()            Dynamic trainer integration
│
├── training_harness/                  ← NEW: Shared training infrastructure
│   ├── __init__.py
│   ├── dynamic_trainer.py             Unified train_with_exec() for all tasks
│   └── utils.py                       Shared utilities (W&B, device, model loading)
│
├── arena_localhost.py                 ← REFACTORED: Imports from train_examples
│   ├── train_gpt_model: 15 lines     (imports get_gpt_dataset, train_dynamic)
│   ├── train_dit_model: 15 lines     (imports get_dit_dataset, train_dynamic)
│   └── train_gsplat_model: 15 lines  (imports get_gsplat_dataset, train_dynamic)
│
├── examples/                          ← UPDATED: Imports from train_examples
│   ├── 03_gpt_training/               Educational focus, imports canonical dataset
│   └── 02_dit_training/               Educational focus, imports canonical dataset
│
└── benchmark/                         ← DELETED (baselines removed)
    ├── gpt_tinystories/README.md      "Use train_examples/gpt_task.py"
    └── image_diffusion_julia/README.md "Use train_examples/dit_task.py"
```

**Benefits**: Single source of truth, no duplication, 10x faster DiT, 44.7% code reduction.

---

## Rule: Never Duplicate, Always Import

### ❌ WRONG (Creates Duplication)

```python
# arena_localhost.py
class MyDataset(Dataset):  # ❌ DON'T DO THIS!
    def __init__(self):
        # 100 lines of dataset code embedded in arena...
```

**Problem**: Now we have dataset code embedded in arena that can't be:
- Tested independently
- Reused by examples or benchmarks
- Updated in one place
- Imported by other systems

### ✅ RIGHT (Imports from Canonical Location)

```python
# train_examples/my_task.py - CANONICAL IMPLEMENTATION
class MyDataset(Dataset):  # ✅ Single source of truth
    def __init__(self):
        # 100 lines of dataset code...

def get_dataset(config):
    """Factory function for dataset creation"""
    return MyDataset(...)

# arena_localhost.py - IMPORTS, DOESN'T DUPLICATE
from train_examples.my_task import get_dataset, train_dynamic

@app.function(...)
def train_my_model(model_code: str, model_name: str):
    """Just 15 lines - imports do the heavy lifting"""
    dataset = get_dataset(config)
    return train_dynamic(model_code, dataset)
```

**Benefits**:
- 100 lines → 15 lines in arena
- Dataset tested once, works everywhere
- Update in one place, propagates to all users
- Clear ownership and documentation

---

## Current Task Inventory

| Task | Status | Canonical Location | Arena | Example | Benchmark |
|------|--------|-------------------|-------|---------|-----------|
| **GPT TinyStories** | 🔄 Migrating | Will be: `train_examples/gpt_task.py` | `arena_localhost.py:41-254` ⚠️ | `examples/03_gpt_training/` ✅ | ⚠️ DEPRECATED |
| **DiT Julia** | 🔄 Migrating | Will be: `train_examples/dit_task.py` | `arena_localhost.py:262-484` 🐌 | `examples/02_dit_training/` ✅ | 🐌 10x SLOWER |
| **GSplat Bunny** | 🔄 Migrating | Will be: `train_examples/gsplat_task.py` | `arena_localhost.py:487-814` ⚠️ | *(pending)* | N/A |

**Legend**:
- ✅ = Production quality, use as reference
- ⚠️ = Embedded code, will be refactored
- 🐌 = Slow implementation, GPU version exists
- 🔄 = Refactoring in progress

---

## Performance Notes

### 🚨 Critical: Julia Fractal Generation Speed

| Implementation | Speed | Location | Status |
|----------------|-------|----------|--------|
| **NumPy CPU** (slow) | 300ms/fractal | `arena_localhost.py:317-343` | ⚠️ Will be replaced |
| **NumPy CPU** (slow) | 300ms/fractal | `benchmark/image_diffusion_julia/baseline.py` | 🐌 DEPRECATED |
| **GPU JIT** (fast) | **30ms/fractal** | `examples/02_dit_training/train_dit.py:26-253` | ✅ **10x FASTER!** |

**Action**: After refactoring, ALL systems will use the GPU version from `train_examples/dit_task.py`.

**Impact**: DiT training will be **10x faster** across arena, examples, and any future systems.

---

## Adding New Training Tasks

### Checklist Before Adding Code

**STOP**: Before writing ANY training code, complete this checklist:

- [ ] I searched for existing implementations: `grep -r "class.*{TaskName}" *.py`
- [ ] I checked this document's task inventory table
- [ ] I read `/tmp/lessons_learned_and_maintenance_plan.md`
- [ ] I am creating a NEW module in `train_examples/` (not duplicating in arena)
- [ ] I will add cross-reference comments linking to related files

### Step-by-Step: Adding a New Task

**Example**: Adding "Image Classification" task

#### Step 1: Create Task Module

```bash
mkdir train_examples/image_classification_task
touch train_examples/image_classification_task/__init__.py
touch train_examples/image_classification_task/dataset.py
touch train_examples/image_classification_task/task.py
```

#### Step 2: Implement Dataset (ONE canonical implementation)

```python
# train_examples/image_classification_task/dataset.py

# ============================================================================
# CANONICAL DATASET: Image Classification
# OWNER: @ml_engineer
# CREATED: 2025-10-26
# This is the SINGLE SOURCE OF TRUTH for Image Classification dataset.
# All other implementations (arena, examples) should import from here.
# ============================================================================

from torch.utils.data import Dataset

class ImageClassificationDataset(Dataset):
    """Canonical implementation - single source of truth"""
    def __init__(self, ...):
        # Implementation here
        pass
```

#### Step 3: Create Task Configuration

```python
# train_examples/image_classification_task/task.py

from dataclasses import dataclass
from .dataset import ImageClassificationDataset

@dataclass
class ImageClassificationConfig:
    """Configuration for image classification task"""
    batch_size: int = 32
    num_epochs: int = 10
    # ... other config

def get_dataset(config: ImageClassificationConfig):
    """Factory function - returns canonical dataset"""
    return ImageClassificationDataset(...)

def train_dynamic(model_code: str, config: ImageClassificationConfig):
    """
    Dynamic training - for arena use.
    Uses exec() to load user model and trains on canonical dataset.
    """
    from training_harness.dynamic_trainer import train_with_exec
    dataset = get_dataset(config)
    return train_with_exec(model_code, dataset, config)
```

#### Step 4: Update Arena (Import, Don't Duplicate)

```python
# arena_localhost.py

from train_examples.image_classification_task import get_dataset, train_dynamic

@app.function(...)
def train_image_classification_model(model_code: str, model_name: str):
    """Just 15 lines - imports do the heavy lifting"""
    config = ImageClassificationConfig()
    return train_dynamic(model_code, config)
```

#### Step 5: Update This Document

Add task to "Current Task Inventory" table above.

---

## Code Comment Requirements

### Every Training Function Needs This Header

**Template**:

```python
# ============================================================================
# TRAINING TASK: {Task Name}
# CANONICAL LOCATION: train_examples/{task}/task.py
# PERFORMANCE: {samples/sec, time per epoch, etc.}
# MAINTAINER: @{your_github_username}
# LAST UPDATED: {YYYY-MM-DD}
#
# RELATED IMPLEMENTATIONS:
#   - Canonical: train_examples/{task}/task.py
#   - Arena: arena_localhost.py:line_start-line_end
#   - Example: examples/{task}/train_{task}.py
# ============================================================================
```

### Every Dataset Needs This Header

**Template**:

```python
# ============================================================================
# CANONICAL DATASET: {Task Name}
# OWNER: @{your_github_username}
# CREATED: {YYYY-MM-DD}
# This is the SINGLE SOURCE OF TRUTH for {task} dataset.
# All other implementations (arena, examples) should import from here.
#
# PERFORMANCE: {speed metrics}
# DEPENDENCIES: {key libraries}
# ============================================================================
```

---

## Migration Status

### Phase 1: Immediate Protection (✅ COMPLETE - 2025-10-26)
- [x] Add deprecation warnings to `arena_localhost.py` (CharDataset, Julia, GSplat)
- [x] Add deprecation headers to benchmark baselines
- [x] Create `docs/ARCHITECTURE.md` (this file)
- [x] Document the problem and prevention strategy

**Status**: Code is now protected against copying during refactoring.

### Phase 2: Documentation (⏳ IN PROGRESS)
- [x] Create `docs/ARCHITECTURE.md`
- [ ] Update `CONTRIBUTING.md` with duplication prevention guidelines
- [ ] Update `README.md` to link to architecture docs
- [ ] Create `docs/QUICK_REFERENCE.md` for developers

**Target**: End of week 1

### Phase 3: Automation (⏳ PENDING)
- [ ] Create `.github/workflows/check_duplication.yml` (CI/CD)
- [ ] Create `.git/hooks/pre-commit` (local check)
- [ ] Test automation on sample PR

**Target**: End of week 1

### Phase 4: Extract Modules (⏳ PENDING)
- [ ] Create `train_examples/` directory structure
- [ ] Extract CharDataset → `train_examples/gpt_task.py`
- [ ] Extract GPU Julia → `train_examples/dit_task.py` (10x speedup!)
- [ ] Extract GSplat → `train_examples/gsplat_task.py`

**Target**: End of week 2

### Phase 5: Create Training Harness (⏳ PENDING)
- [ ] Create `training_harness/` directory
- [ ] Implement `dynamic_trainer.py` (unified `train_with_exec()`)
- [ ] Implement `utils.py` (shared utilities)
- [ ] Write tests

**Target**: End of week 2

### Phase 6: Refactor Arena (⏳ PENDING)
- [ ] Update `train_gpt_model` (214 → 15 lines)
- [ ] Update `train_dit_model` (223 → 15 lines, switch to GPU Julia!)
- [ ] Update `train_gsplat_model` (328 → 15 lines)
- [ ] Test Modal deployment end-to-end

**Target**: Week 3

### Phase 7: Clean Up (⏳ PENDING)
- [ ] Delete `benchmark/gpt_tinystories/baseline.py`
- [ ] Delete `benchmark/image_diffusion_julia/baseline.py`
- [ ] Update benchmark READMEs to reference `train_examples/`
- [ ] Final documentation update

**Target**: Week 3

---

## Expected Impact

| Metric | Before | After | Improvement |
|--------|--------|-------|-------------|
| **Total Lines of Code** | 3,072 | ~1,700 | **-44.7%** |
| **DiT Training Speed** | 300ms/fractal (CPU) | 30ms/fractal (GPU) | **10x faster** |
| **CharDataset Locations** | 3 copies | 1 canonical | **-66.7%** |
| **Julia Generation Locations** | 4 copies | 1 canonical (GPU) | **-75%** |
| **Maintenance Burden** | Fix bugs 3x | Fix once | **-66.7% effort** |
| **Lines per Arena Function** | 214-328 lines | 15 lines | **-94%** |

---

## Questions & Resources

### Where to Learn More

- **Duplication Analysis**: See `/tmp/duplication_report.md` for detailed breakdown
- **Architecture Design**: See `/tmp/architecture_analysis.md` for technical design
- **Prevention Guide**: See `/tmp/lessons_learned_and_maintenance_plan.md` for root cause + prevention
- **Action Plan**: See `/tmp/immediate_action_plan.md` for step-by-step tasks

### Common Questions

**Q: Can I copy code from `arena_localhost.py`?**
A: NO. It's marked DEPRECATED and will be refactored. Use `examples/` instead.

**Q: Which Julia generation should I use?**
A: Use the GPU version from `examples/02_dit_training/train_dit.py:26-253`. It's 10x faster.

**Q: Where should I put a new dataset?**
A: Create `train_examples/{task_name}/dataset.py` as the canonical location.

**Q: Why can't I just embed a dataset in arena?**
A: It creates duplication, can't be tested independently, and won't be reusable. See "Rule: Never Duplicate, Always Import" above.

**Q: When will the refactoring be done?**
A: Target is 3 weeks. See "Migration Status" section above for timeline.

### Need Help?

1. Check this document first
2. Read `/tmp/lessons_learned_and_maintenance_plan.md`
3. Ask in #ml-training Slack channel
4. Tag @ml_engineer for architecture questions

---

**Document Status**: ✅ Living Document - Updated as migration progresses
**Last Updated**: 2025-10-26
**Next Review**: After Phase 2 completion (documentation phase)
**Maintainer**: @ml_engineer

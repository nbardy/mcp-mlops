# Agent Notes - MLOps MCP Architecture

**Last Updated**: 2025-10-27
**For**: AI Agents, Future Developers, Code Reviewers

This document provides critical context about the MLOps MCP codebase architecture, design decisions, and maintenance guidelines.

---

## 🎯 Core Architecture Principle

**SINGLE SOURCE OF TRUTH**: Every reusable component lives in exactly ONE canonical location.

```
train_examples/          ← All task definitions (datasets, models, configs)
training_harness/        ← Shared training utilities (W&B, device, exec)
arena_localhost.py       ← Modal deployment (imports from modules above)
examples/                ← Tutorials and demonstrations (imports from train_examples)
benchmark/               ← Performance baselines (may be deprecated)
```

---

## 📦 Module Organization

### train_examples/ - Canonical Task Definitions

**Purpose**: Single source of truth for all ML training tasks

**Current Tasks** (5 modules, 2,074 lines):
1. **gpt_task.py** (142 lines) - Character-level GPT
2. **dit_task.py** (331 lines) - DiT with GPU Julia (10x faster!)
3. **gsplat_task.py** (294 lines) - 3D Gaussian splatting
4. **block_diffusion_task.py** (670 lines) - Masked discrete diffusion LM
5. **confidence_diffusion_task.py** (623 lines) - Continuous α diffusion LM

**Pattern Every Module MUST Follow**:

```python
# 1. Header with ownership
# ============================================================================
# CANONICAL TASK: [Task Name]
# OWNER: @ml_engineer
# CREATED: [Date]
#
# This is the SINGLE SOURCE OF TRUTH for [task description].
# ============================================================================

# 2. Configuration dataclass
@dataclass
class TaskConfig:
    dataset_name: str = "..."
    # ... task-specific parameters

# 3. Tokenizer/preprocessing setup (if needed)
def build_tokenizer_with_special_tokens(config):
    # ... setup
    return tokenizer, token_meta

# 4. Dataset class
class TaskDataset(Dataset):
    def __init__(self, config, ...):
        # ... load data

    def __getitem__(self, idx):
        return sample

# 5. Factory function (PUBLIC API - REQUIRED)
def get_task_dataset(config=None):
    """
    Factory function to get task dataset.

    This is the PUBLIC API that arena and examples import.

    Returns:
        dataset, tokenizer/metadata, additional_info
    """
    if config is None:
        config = TaskConfig()

    # ... build dataset
    return dataset, metadata, ...

# 6. Model classes (if task-specific)
class TaskModel(nn.Module):
    # ... model definition

# 7. Training utilities
def training_step(...):
    # ... compute loss, update weights

# 8. Sampling/generation utilities
def generate_sample(...):
    # ... produce outputs
```

**Critical Rules**:
- ✅ Every task MUST have a `get_*_dataset()` factory function
- ✅ Every task MUST have a `*Config` dataclass
- ✅ Header MUST declare "SINGLE SOURCE OF TRUTH"
- ✅ NEVER duplicate code - extract to module first
- ✅ Use lazy imports for heavy dependencies (torch, transformers)

### training_harness/ - Shared Utilities

**Purpose**: Code shared across ALL tasks

**Current Modules** (117 lines):
- **utils.py** (107 lines) - W&B, device, model loading

**What Belongs Here**:
- ✅ W&B initialization (`init_wandb_run`)
- ✅ Device management (`get_device`)
- ✅ Model code execution (`exec_model_code`)
- ✅ Metrics formatting (`create_metrics_dict`)
- ❌ Task-specific code (goes in train_examples)
- ❌ Arena deployment logic (stays in arena_localhost.py)

---

## 🚀 Performance Optimizations

### DiT: GPU Julia Generation (10x Speedup!)

**Location**: `train_examples/dit_task.py:145-197`

**Before** (Slow):
```python
# NumPy CPU loops - 300ms per 32x32 fractal
for x in range(width):
    for y in range(height):
        # Pure Python...
```

**After** (Fast):
```python
# GPU JIT kernel - 30ms per 32x32 fractal
@torch.jit.script
def julia_gpu_kernel_orbit_trap(...):
    # Parallel GPU execution
```

**Impact**: Generate 1000 fractals in 30 seconds (vs 5 minutes)

**Agent Action**: Always use `generate_julia_dataset_gpu()` for DiT training!

---

## 🛡️ Duplication Prevention System

### Protection Mechanisms

1. **Deprecation Warnings** in old code:
```python
# ⚠️ DEPRECATED: This will be removed.
#    Use: from train_examples.gpt_task import get_gpt_dataset
```

2. **Architecture Documentation**:
- `docs/ARCHITECTURE.md` (365 lines) - Complete architecture guide
- `CONTRIBUTING.md` (247 lines) - How to add new tasks

3. **Ownership Headers**:
```python
# CANONICAL TASK: GPT
# OWNER: @ml_engineer
# This is the SINGLE SOURCE OF TRUTH
```

### If You Find Duplication

**STOP! Don't copy code. Extract it:**

1. Check if it exists in `train_examples/` → Import it
2. Check if it exists in `training_harness/` → Import it
3. If neither, extract to appropriate module first
4. Then import from the canonical location

**Example**:
```python
# ❌ WRONG: Copying CharDataset into new file
class CharDataset(Dataset):
    # ... copy-paste from elsewhere

# ✅ CORRECT: Importing from canonical location
from train_examples.gpt_task import get_gpt_dataset

dataset, tokenizer, vocab_size = get_gpt_dataset()
```

---

## 📊 Task Inventory

### Computer Vision

| Task | Module | Lines | Description |
|------|--------|-------|-------------|
| DiT | dit_task.py | 331 | Fractal diffusion (GPU Julia) |
| GSplat | gsplat_task.py | 294 | 3D Gaussian splatting |

### Natural Language Processing

| Task | Module | Lines | Description |
|------|--------|-------|-------------|
| GPT | gpt_task.py | 142 | Character-level LM |
| Block Diffusion | block_diffusion_task.py | 670 | Masked discrete diffusion (Qwen) |
| Confidence Diffusion | confidence_diffusion_task.py | 623 | Continuous α diffusion |

---

## 🔧 Common Operations

### Adding a New Task

**Template**:
```bash
# 1. Create module
touch train_examples/new_task.py

# 2. Follow the pattern (see section above)
# - Add header with ownership
# - Create NewTaskConfig dataclass
# - Create dataset class
# - Create get_new_task_dataset() factory
# - Add model/training/sampling utilities

# 3. Update __init__.py
# Add to train_examples/__init__.py:
#   - Import in docstring
#   - Add to __all__ list

# 4. Test import
python3 -c "from train_examples.new_task import get_new_task_dataset"

# 5. Document in AGENT_NOTES.md
# Update the task inventory table
```

### Integrating into Arena

**CRITICAL RULE**: Arena functions MUST be orchestration only (<150 lines).
**NEVER** duplicate dataset/model/training logic - import from canonical modules!

**Example: Block Diffusion Integration** (see `train_block_diffusion_model` in arena_localhost.py):

```python
@app.function(
    image=training_image,
    gpu="any",
    timeout=3600,
    secrets=[modal.Secret.from_name("wandb-secret")]
)
def train_block_diffusion_model(model_code: str, model_name: str):
    """Train Block Diffusion - imports from canonical module"""

    # 1. Imports from canonical module (SINGLE SOURCE OF TRUTH)
    from train_examples.block_diffusion_task import (
        get_block_diffusion_dataset,
        BlockDiffusionConfig,
        BlockDiffusionWrapper,
        diffusion_loss_step,    # Training function
        sample_block,           # Generation function
        build_tokenizer_with_special_tokens
    )
    from training_harness.utils import init_wandb_run
    from transformers import AutoModelForCausalLM

    # 2. Configuration
    config = BlockDiffusionConfig(
        max_train_samples=5000,
        max_steps=1000,
        batch_size=4
    )

    # 3. W&B initialization
    run, run_id, run_url = init_wandb_run(
        project="rl-researcher-arena",
        model_name=model_name,
        task_name="block_diffusion",
        config=config.__dict__
    )

    # 4. Dataset from canonical source
    dataset, tokenizer, token_meta = get_block_diffusion_dataset(config)

    # 5. Model setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    qwen_model = AutoModelForCausalLM.from_pretrained(config.pretrained_model_name)
    qwen_model.resize_token_embeddings(token_meta["vocab_size"])
    model = BlockDiffusionWrapper(config, qwen_model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    # 6. Training (call imported function)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)
    for step, batch in enumerate(loader):
        if step >= config.max_steps:
            break
        loss = diffusion_loss_step(model, batch, config, token_meta, device)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # 7. Generate samples (call imported function)
    model.eval()
    with torch.no_grad():
        samples = []
        for i in range(5):
            generated_ids = sample_block(model, tokenizer, config, token_meta,
                                       seq_len=128, device=device)
            text = tokenizer.decode(generated_ids, skip_special_tokens=True)
            samples.append(text)

    # 8. Return structured metrics
    return {
        "wandb_run_id": run_id,
        "wandb_url": run_url,
        "metrics": {"final_train_loss": loss.item()},
        "samples": samples
    }
```

**What Makes This Good**:
- ✅ <150 lines of orchestration code
- ✅ All logic imported from `train_examples/block_diffusion_task.py`
- ✅ Uses shared utilities from `training_harness/`
- ✅ Training via imported `diffusion_loss_step()`
- ✅ Generation via imported `sample_block()`
- ✅ No dataset/tokenizer/model logic duplicated

**Anti-Pattern Example** (NEVER do this):
```python
# ❌ BAD: 368 lines of monolithic code in arena function
def train_diffusion_llm(model_code: str, model_name: str):
    # Tokenizer setup (50 lines) - should be in train_examples/
    def build_tokenizer():
        tok = AutoTokenizer.from_pretrained("gpt2")
        # ... 30 more lines

    # Dataset class (80 lines) - should be in train_examples/
    class TinyStoriesDataset(Dataset):
        # ... 70 more lines

    # Model class (100 lines) - should be in train_examples/
    class DiffusionTransformer(nn.Module):
        # ... 90 more lines

    # Training loop (100 lines) - should be in train_examples/
    # ... 100 more lines

    # Sampling logic (50 lines) - should be in train_examples/
    # ... 50 more lines
```

**Why This is Bad**:
- ❌ 368 lines (should be <150)
- ❌ Duplicates dataset/tokenizer/model/training logic
- ❌ Violates SINGLE SOURCE OF TRUTH
- ❌ Makes future changes require modifying arena
- ❌ Other tasks can't reuse this code

**See Also**:
- `arena_localhost.py` header comment for full pattern documentation
- `train_block_diffusion_model()` and `train_confidence_diffusion_model()` for reference implementations
- `train_diffusion_llm()` marked DEPRECATED as example of what NOT to do

---

## 🧪 Testing Guidelines

### Syntax Check
```bash
python3 -m py_compile train_examples/*.py
```

### Import Test
```bash
python3 -c "
from train_examples.gpt_task import get_gpt_dataset
from train_examples.dit_task import generate_julia_dataset_gpu
from train_examples.block_diffusion_task import get_block_diffusion_dataset
from train_examples.confidence_diffusion_task import get_confidence_diffusion_dataset
print('✓ All imports successful')
"
```

### Modal Deployment Test
```bash
modal serve arena_localhost.py
# Test each training function via Modal UI
```

---

## 🎓 Design Decisions

### Why Factory Functions?

**Pattern**: `get_*_dataset()` instead of direct imports

**Reason**:
- ✅ Handles default configuration
- ✅ Prints diagnostic info
- ✅ Returns multiple related objects (dataset, tokenizer, metadata)
- ✅ Easy to mock for testing
- ✅ Clear public API

### Why Dataclass Configs?

**Pattern**: `@dataclass class TaskConfig`

**Reason**:
- ✅ Type hints
- ✅ Default values
- ✅ Easy to serialize (W&B, checkpoints)
- ✅ IDE autocomplete
- ✅ Self-documenting

### Why Lazy Imports in Arena?

**Pattern**: Import torch inside function, not at top

**Reason**:
- ✅ Modal containers load faster
- ✅ Reduces cold start time
- ✅ Only load heavy deps when needed
- ✅ Arena file stays lightweight

### Why GPU Julia?

**Pattern**: JIT-compiled GPU kernel instead of NumPy

**Reason**:
- ✅ 10x faster (30ms vs 300ms per fractal)
- ✅ Scales with GPU size
- ✅ Parallel across batch
- ✅ Real-time training improvements

---

## 🚨 Common Pitfalls

### 1. Duplicating Code
**Problem**: Copying CharDataset/Julia/etc into new file
**Solution**: Import from `train_examples/`

### 2. Breaking Lazy Loading
**Problem**: `import torch` at top of arena_localhost.py
**Solution**: Import inside functions only

### 3. Missing Factory Function
**Problem**: Just exporting dataset class
**Solution**: Create `get_*_dataset()` wrapper

### 4. No Configuration
**Problem**: Hardcoded hyperparameters
**Solution**: Create `*Config` dataclass

### 5. Embedding Training Code in Arena
**Problem**: 300+ line training function in arena
**Solution**: Extract to `train_examples/`, import it

---

## 📝 Maintenance Checklist

When modifying the codebase:

- [ ] Is this code reusable? → Extract to `train_examples/`
- [ ] Is this code shared? → Extract to `training_harness/`
- [ ] Am I duplicating? → Import from canonical location
- [ ] Did I add a new task? → Update `__init__.py` and this file
- [ ] Did I modify a module? → Syntax check it
- [ ] Did I change arena? → Test Modal deployment
- [ ] Is documentation current? → Update ARCHITECTURE.md

---

## 🎯 Current Status (2025-10-27)

### Completed
- ✅ Extracted GPT, DiT, GSplat to canonical modules
- ✅ Applied 10x GPU Julia speedup
- ✅ Created protection system (warnings + docs)
- ✅ Extracted Block Diffusion (670 lines)
- ✅ Extracted Confidence Diffusion (623 lines)
- ✅ Updated train_examples/__init__.py
- ✅ Syntax checked all modules

### In Progress
- ⏳ None

### Optional Future Work
- 🔵 Add diffusion LMs to arena_localhost.py
- 🔵 Finish GSplat arena refactoring (328 → ~150 lines)
- 🔵 Create integration tests
- 🔵 Build comparison notebooks

---

## 🔗 Key Files Reference

| File | Purpose | Lines |
|------|---------|-------|
| `train_examples/__init__.py` | Public API exports | 59 |
| `train_examples/gpt_task.py` | Character-level GPT | 142 |
| `train_examples/dit_task.py` | DiT + GPU Julia | 331 |
| `train_examples/gsplat_task.py` | 3D Gaussian splatting | 294 |
| `train_examples/block_diffusion_task.py` | Masked diffusion LM | 670 |
| `train_examples/confidence_diffusion_task.py` | Continuous α diffusion | 623 |
| `training_harness/utils.py` | Shared utilities | 107 |
| `docs/ARCHITECTURE.md` | Architecture guide | 365 |
| `CONTRIBUTING.md` | Contribution guide | 247 |
| `arena_localhost.py` | Modal deployment | ~850 |

**Total Canonical Code**: 2,074 lines (train_examples) + 117 lines (training_harness) = **2,191 lines**

---

## 💡 Agent Quick Reference

### "I want to train GPT"
```python
from train_examples.gpt_task import get_gpt_dataset, GPTTaskConfig
dataset, tokenizer, vocab_size = get_gpt_dataset()
```

### "I want to train DiT (fast!)"
```python
from train_examples.dit_task import generate_julia_dataset_gpu
fractals = generate_julia_dataset_gpu(num_samples=5000, device='cuda')
# 10x faster than NumPy!
```

### "I want to train diffusion LM"
```python
# Masked discrete (Qwen-based)
from train_examples.block_diffusion_task import get_block_diffusion_dataset
dataset, tokenizer, token_meta = get_block_diffusion_dataset()

# Continuous α (from scratch)
from train_examples.confidence_diffusion_task import get_confidence_diffusion_dataset
dataset, tokenizer, token_meta = get_confidence_diffusion_dataset()
```

### "I found duplicated code"
**STOP! Extract to canonical module first, then import it.**

### "I want to add a new task"
**Follow the pattern in this document. All tasks must have the same structure.**

---

## 🎉 Bottom Line for Agents

**This codebase follows a STRICT pattern**:
1. One canonical location per component
2. Factory functions for datasets
3. Dataclass configurations
4. Lazy loading for Modal
5. Shared utilities extracted

**When in doubt**: Check existing modules and follow their pattern exactly!

---

**Last Updated**: 2025-10-27
**Maintainer**: @ml_engineer
**Version**: 1.1.0 (with diffusion LM modules)

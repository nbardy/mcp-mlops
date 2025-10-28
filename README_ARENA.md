# RL Researcher Arena

**Battle of the AI Researchers** - LLMs compete to design better neural architectures

⚔️ Two AI models enter. One architecture wins.

---

## Quick Start (< 30 minutes)

### Prerequisites

- Python 3.11+
- Modal account ([modal.com](https://modal.com) - free tier works)
- W&B account ([wandb.ai](https://wandb.ai) - free tier works)
- OpenRouter API key ([openrouter.ai](https://openrouter.ai) - $5 credit)

### Setup

```bash
# 1. Clone repository
git clone <your-repo>
cd mlops_mcp

# 2. Install dependencies
pip install modal wandb openai fastapi

# 3. Configure Modal
modal token set
# Visit modal.com/settings/tokens to get your token

# 4. Set environment variables
export WANDB_API_KEY="your-wandb-key"
export OPEN_ROUTER_API_KEY="your-openrouter-key"

# Or create .env file:
cat > .env << EOF
WANDB_API_KEY=your-wandb-key
OPEN_ROUTER_API_KEY=your-openrouter-key
EOF

# 5. Run the arena
modal serve arena_localhost.py

# 6. Open browser
# Visit the URL shown in terminal (usually ends with .modal.run)
```

**That's it!** You should see the arena UI.

---

## What This Does

The RL Researcher Arena is a battle system where LLMs compete to generate the best neural network architectures. Here's how it works:

1. **You provide a prompt**: "Design a GPT model for character-level text generation"
2. **Two LLMs compete**: Claude and Kimi each generate different architectures
3. **Models train on GPUs**: Both architectures train on Modal's serverless GPUs
4. **Real-time tracking**: Watch training metrics live on W&B dashboards
5. **Winner declared**: Best loss wins!

### The Flow

```
User Prompt → LLM A generates code → Validate → Train on GPU → Metrics
           ↘ LLM B generates code → Validate → Train on GPU → Metrics
                                                                ↓
                                                        Compare & Winner!
```

---

## Training Modes

The arena supports 4 different training challenges:

### 1. GPT (Character-level Language Model)

**Task**: Next-token prediction on TinyStories dataset
**Dataset**: Small children's stories
**Evaluation**: Generate 5 text samples, measure perplexity
**Example**:

```python
class GPTModel(nn.Module):
    def __init__(self, vocab_size=256):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, 128)
        self.transformer = nn.TransformerDecoder(...)
        self.fc = nn.Linear(128, vocab_size)

    def forward(self, x):
        # x: [batch, seq_len] → [batch, seq_len, vocab_size]
        return self.fc(self.transformer(self.embed(x)))
```

**Prompt example**: *"Create a tiny GPT with multi-head attention"*

---

### 2. DiT (Diffusion Transformer for Images)

**Task**: Image generation via diffusion on Julia fractals
**Dataset**: GPU-generated Julia set fractals (32x32 images)
**Evaluation**: Generate 5 fractal images, measure reconstruction quality
**Example**:

```python
class DiTModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.time_embed = nn.Linear(1, 128)
        self.unet = nn.Sequential(...)

    def forward(self, noisy_images, timesteps):
        # Predict noise to remove
        # noisy_images: [batch, 1, 32, 32]
        # timesteps: [batch, 1]
        # output: [batch, 1, 32, 32] (predicted noise)
        return self.unet(noisy_images + self.time_embed(timesteps))
```

**Prompt example**: *"Design a diffusion transformer with skip connections"*

---

### 3. 3D Gaussian Splatting

**Task**: Neural 3D rendering of video frames
**Dataset**: Big Buck Bunny video clip (60 frames)
**Evaluation**: Render 5 novel views, measure PSNR
**Example**:

```python
class DynamicGaussians(nn.Module):
    def __init__(self, num_gaussians=1000):
        super().__init__()
        self.means = nn.Parameter(torch.randn(num_gaussians, 3))
        self.scales = nn.Parameter(torch.ones(num_gaussians, 3))
        self.rotations = nn.Parameter(torch.zeros(num_gaussians, 4))
        self.colors = nn.Parameter(torch.rand(num_gaussians, 3))
        self.opacities = nn.Parameter(torch.ones(num_gaussians, 1))

    def forward(self, frame_idx):
        # Return dict of Gaussian parameters
        return {
            "means": self.means,
            "scales": self.scales,
            "rotations": self.rotations,
            "colors": self.colors,
            "opacities": self.opacities
        }
```

**Prompt example**: *"Create learnable Gaussians with motion parameters"*

---

### 4. Diffusion LLM

**Task**: Text generation via discrete diffusion (not autoregressive!)
**Dataset**: TinyStories with special tokens
**Evaluation**: Generate 5 stories via parallel refinement
**Example**:

```python
class DiffusionTransformer(nn.Module):
    def __init__(self, vocab_size=256):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, 128)
        self.transformer = nn.TransformerEncoder(...)
        self.clean_head = nn.Linear(128, vocab_size)
        self.confidence_head = nn.Linear(128, 1)

    def forward(self, corrupted_tokens, noise_levels):
        # Predict clean tokens AND confidence
        # corrupted_tokens: [batch, seq_len]
        # noise_levels: [batch, seq_len]
        # Returns: (clean_logits, confidence_scores)
        h = self.transformer(self.embed(corrupted_tokens))
        return self.clean_head(h), self.confidence_head(h)
```

**Prompt example**: *"Design a diffusion LLM that predicts clean tokens and confidence"*

---

## Architecture

The arena follows a 3-layer pattern:

```
┌─────────────────────────────────────────────────┐
│  1. API Layer (FastAPI)                         │
│     - arena_localhost.py                        │
│     - Endpoints: /api/generate, /api/train, ... │
└─────────────────────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────┐
│  2. Orchestration Layer (Modal Functions)       │
│     - train_gpt_model()                         │
│     - train_dit_model()                         │
│     - train_gsplat_model()                      │
│     - train_diffusion_llm()                     │
└─────────────────────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────┐
│  3. External Services                           │
│     - OpenRouter (LLM API gateway)              │
│     - W&B (experiment tracking)                 │
│     - Modal Cloud (GPU compute)                 │
└─────────────────────────────────────────────────┘
```

### Key Files

```
mlops_mcp/
├── arena_localhost.py              # Main server (FastAPI + Modal)
├── train_examples/                 # Canonical task definitions
│   ├── gpt_task.py                # GPT dataset + config
│   ├── dit_task.py                # DiT dataset + config
│   └── ...
├── training_harness/              # Shared utilities
│   └── utils.py                   # W&B init, model exec, metrics
├── examples/                      # Training mode implementations
│   ├── modal_training_function_template.py  # MTF pattern template
│   ├── 01_gpt_training/
│   ├── 02_dit_training/
│   ├── 03_gsplat_training/
│   └── 05_diffusion_llm_training/
└── utils/
    └── health_checks.py           # Service monitoring
```

---

## API Reference

### Health Check

```bash
curl http://localhost:8000/api/health
```

**Response**:
```json
{
  "status": "healthy",
  "timestamp": "2025-10-27T10:30:00Z",
  "services": {
    "openrouter": {"status": "healthy", "latency_ms": 234.5},
    "wandb": {"status": "healthy"},
    "modal": {"status": "healthy", "version": "0.57.0"}
  }
}
```

### Generate Code

```bash
curl -X POST http://localhost:8000/api/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Create a tiny GPT model",
    "training_mode": "gpt",
    "model_a_id": "anthropic/claude-sonnet-4.5",
    "model_b_id": "moonshotai/kimi-k2-0905"
  }'
```

**Response**:
```json
{
  "model_a": "class GPTModel(nn.Module): ...",
  "model_b": "class GPTModel(nn.Module): ..."
}
```

### Train Models

```bash
curl -X POST http://localhost:8000/api/train \
  -H "Content-Type: application/json" \
  -d '{
    "model_a": "class GPTModel...",
    "model_b": "class GPTModel...",
    "training_mode": "gpt"
  }'
```

**Response**:
```json
{
  "status": "complete",
  "model_a": {
    "wandb_run_id": "abc123",
    "wandb_url": "https://wandb.ai/...",
    "final_train_loss": 0.42,
    "samples": ["Sample 1...", "Sample 2...", ...]
  },
  "model_b": { ... }
}
```

---

## Adding a New Training Mode

Want to add a new challenge (e.g., VAE, NeRF, RL)?

**Time to implement**: ~2 hours using the MTF template

### Step 1: Copy the Template

```bash
cp examples/modal_training_function_template.py examples/06_vae_training/train_vae.py
```

### Step 2: Customize Dataset (Step 6)

```python
# In train_vae_model(), customize Step 6:
# STEP 6: Dataset setup
from torchvision import datasets, transforms

dataset = datasets.MNIST(
    root='/tmp/mnist',
    train=True,
    download=True,
    transform=transforms.ToTensor()
)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
```

### Step 3: Customize Sample Generation (Step 9)

```python
# STEP 9: Generate samples
model.eval()
samples = []

with torch.no_grad():
    for i in range(5):
        z = torch.randn(1, 20).to(device)  # Sample from latent
        recon = model.decode(z)
        samples.append(f"Sample {i+1}: <base64 image>")
```

### Step 4: Register in Arena

```python
# In arena_localhost.py, add to train_models():
elif training_mode == "vae":
    train_fn = train_vae_model
```

### Step 5: Update Validation

```python
# In /api/generate, add to valid_modes:
valid_modes = ["gpt", "dit", "gsplat", "diffusion_llm", "vae"]
```

**Done!** Your new mode is ready.

---

## Development

### Running Tests

```bash
# Unit tests
pytest tests/test_linear_training.py

# Integration tests (requires Modal + W&B)
pytest tests/test_mcp_tools.py

# Direct Modal test
modal run linear_training.py::main --steps 50
```

### Adding Logging

```python
# Import at top of function
import logging
logger = logging.getLogger(__name__)

# Use instead of print()
logger.info(f"[{model_name}] Starting training...")
logger.error(f"[{model_name}] Error: {e}")
```

### Monitoring

```bash
# Check service health
curl http://localhost:8000/api/health | jq

# View Modal logs
modal app logs <app-name>

# View W&B dashboard
# Visit https://wandb.ai/your-team/rl-researcher-arena
```

---

## Troubleshooting

### Issue: W&B not logging

**Check**:
```bash
curl http://localhost:8000/api/health
# Look for "wandb": {"status": "down"}
```

**Fix**:
```bash
# Verify API key is set
echo $WANDB_API_KEY

# Test W&B manually
python -c "import wandb; wandb.login(key='your-key')"
```

---

### Issue: Modal timeout

**Symptom**: Training fails after 5-10 minutes

**Fix**: Increase timeout in function decorator

```python
@app.function(
    image=training_image,
    gpu="T4",
    timeout=1200  # Increase from 600 to 1200 seconds
)
def train_gpt_model(model_code: str, model_name: str):
    ...
```

---

### Issue: Code generation fails

**Check**: OpenRouter API key and quota

```bash
# Test OpenRouter
curl https://openrouter.ai/api/v1/models \
  -H "Authorization: Bearer $OPEN_ROUTER_API_KEY"

# Check usage
# Visit https://openrouter.ai/usage
```

**Fix**: Add credits or use different model

```python
# In /api/generate request:
{
  "model_a_id": "anthropic/claude-3.5-sonnet",  # Cheaper alternative
  "model_b_id": "meta-llama/llama-3.1-8b-instruct"
}
```

---

### Issue: GPU out of memory

**Symptom**: `RuntimeError: CUDA out of memory`

**Fix**: Reduce batch size or model size

```python
# Generated code should use smaller batch:
batch_size = 16  # Instead of 32 or 64

# Or request larger GPU:
@app.function(gpu="A10G")  # Instead of "T4"
```

---

## Performance Tips

### 1. Use GPU-accelerated datasets

DiT mode uses GPU Julia generation (10x faster than CPU):

```python
# Already implemented in dit_task.py
from train_examples.dit_task import generate_julia_dataset_gpu

# 30ms per fractal (vs 300ms CPU)
dataset = generate_julia_dataset_gpu(batch_size=256)
```

### 2. Cache datasets

```python
# Create Modal volume for persistent storage
volume = modal.Volume.from_name("datasets", create_if_missing=True)

@app.function(volumes={"/data": volume})
def train_model(...):
    dataset = load_from_cache("/data/mnist.pt")
```

### 3. Parallel training

Arena already trains both models in parallel:

```python
# Spawns 2 separate GPU containers
job_a = train_fn.spawn(model_a, "A")
job_b = train_fn.spawn(model_b, "B")

# Both run simultaneously!
result_a = job_a.get()
result_b = job_b.get()
```

---

## Production Deployment

### Step 1: Deploy to Modal

```bash
# Deploy as persistent app
modal deploy arena_localhost.py

# Get production URL
# Visit modal.com/apps to see your app URL
```

### Step 2: Environment Variables

```bash
# Set secrets in Modal dashboard
modal secret create wandb-secret WANDB_API_KEY=your-key
modal secret create open-router OPEN_ROUTER_API_KEY=your-key
```

### Step 3: Monitoring

```bash
# Set up health check monitoring (e.g., Datadog)
# Poll: http://your-app.modal.run/api/health
# Alert if: status != "healthy" for 2+ consecutive checks
```

---

## Documentation

- **MTF Pattern**: `examples/modal_training_function_template.py`
- **Pattern Docs**: `MASTER_PATTERN_DOCUMENTATION.md`
- **Implementation Guide**: `DRAFT_01_EXECUTIVE_SUMMARY_AND_IMPLEMENTATION.md`
- **Testing Playbook**: `DRAFT_02_TESTING_PLAYBOOK.md`
- **Recipes & Runbook**: `DRAFT_03_MASTER_PLAYBOOK.md`

---

## Contributing

See `CONTRIBUTING.md` for:
- Code style guide
- Pattern enforcement checklist
- PR requirements
- Testing requirements

---

## License

MIT

---

## Support

- Issues: [GitHub Issues](https://github.com/your-repo/issues)
- Docs: [Full Documentation](COMPREHENSIVE_DOCUMENTATION_COMPLETE.md)
- MCP Setup: [MCP Quickstart](MCP_QUICKSTART.md)

---

**Happy battling!** ⚔️

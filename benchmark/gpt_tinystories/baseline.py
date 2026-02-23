"""
============================================================================
⚠️⚠️⚠️ DEPRECATED - THIS FILE WILL BE DELETED ⚠️⚠️⚠️
============================================================================

This baseline is being REPLACED by the unified training architecture:
  → train_examples/gpt_task.py (target canonical location)

For production code, use:
  → examples/03_gpt_training/train_gpt.py (426 lines - production quality)

For arena training:
  → arena_localhost.py:train_gpt_model (imports from train_examples)

WHY THIS FILE IS DEPRECATED:
- Creates code duplication (same CharDataset implemented 3x across codebase)
- Simplified reference implementation not suitable for benchmarking
- Will be deleted after train_examples/ refactoring completes

MIGRATION PLAN:
- This file will be DELETED after unified architecture is implemented
- See: /tmp/architecture_analysis.md for refactoring design
- See: /tmp/duplication_report.md for duplication analysis
- See: /tmp/lessons_learned_and_maintenance_plan.md for context

DO NOT COPY CODE FROM THIS FILE - Use examples/ or wait for train_examples/

============================================================================
⚠️ ORIGINAL DEPRECATION NOTICE (kept for historical context):
============================================================================

This file is a SIMPLIFIED reference implementation (268 lines) and should
NOT be used for actual benchmarking.

For benchmarking, use the PRODUCTION script:
  → examples/03_gpt_training/train_gpt.py (426 lines)

Why?
- Production script has real sequence generation (not fake data)
- Proper character-level tokenization
- Complete training loop with validation
- Realistic complexity for agent evaluation

This file remains as a simplified educational reference showing the
minimal GPT architecture. See BENCHMARK_ARCHITECTURE_DECISION.md.

---

SIMPLIFIED BASELINE: GPT on TinyStories
Architecture: Standard GPT-2 style transformer
Optimizer: Adam with cosine decay
Target: 85% validation accuracy in minimal time
"""

import modal
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import wandb
from dataclasses import dataclass
import math

# Modal setup
app = modal.App("benchmark-gpt-tinystories")
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch", "wandb", "datasets", "transformers"
)

@dataclass
class GPTConfig:
    """Baseline GPT configuration - ~10M parameters"""
    vocab_size: int = 10000
    context_length: int = 256
    n_layers: int = 6
    n_heads: int = 8
    hidden_dim: int = 512
    dropout: float = 0.1


class GPTBlock(nn.Module):
    """Standard transformer block"""
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.hidden_dim)
        self.attn = nn.MultiheadAttention(
            config.hidden_dim,
            config.n_heads,
            dropout=config.dropout,
            batch_first=True
        )
        self.ln2 = nn.LayerNorm(config.hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(config.hidden_dim, 4 * config.hidden_dim),
            nn.GELU(),
            nn.Linear(4 * config.hidden_dim, config.hidden_dim),
            nn.Dropout(config.dropout)
        )

    def forward(self, x):
        # Self-attention with residual
        x = x + self.attn(self.ln1(x), self.ln1(x), self.ln1(x), need_weights=False)[0]
        # MLP with residual
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    """Baseline GPT model"""
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        # Token + position embeddings
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_dim)
        self.position_embedding = nn.Embedding(config.context_length, config.hidden_dim)

        # Transformer blocks
        self.blocks = nn.ModuleList([GPTBlock(config) for _ in range(config.n_layers)])

        # Output head
        self.ln_f = nn.LayerNorm(config.hidden_dim)
        self.head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx):
        B, T = idx.shape

        # Embeddings
        tok_emb = self.token_embedding(idx)
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        pos_emb = self.position_embedding(pos)
        x = tok_emb + pos_emb

        # Transformer blocks
        for block in self.blocks:
            x = block(x)

        # Output projection
        x = self.ln_f(x)
        logits = self.head(x)

        return logits


class TinyStoriesDataset(Dataset):
    """Simple dataset wrapper for TinyStories"""
    def __init__(self, split='train', context_length=256):
        from datasets import load_dataset
        self.data = load_dataset('roneneldan/TinyStories', split=split)
        self.context_length = context_length
        # Simple character-level tokenization for baseline
        # TODO: Use better tokenizer in improved versions

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # Simplified tokenization
        text = self.data[idx]['text']
        # For baseline, just use simple encoding
        # Real implementation would use proper tokenizer
        tokens = torch.randint(0, 10000, (self.context_length,))  # Placeholder
        return tokens[:-1], tokens[1:]  # Input, target


@app.function(
    image=image,
    gpu="T4",
    timeout=3600,
    secrets=[modal.Secret.from_name("wandb-secret")]
)
def train_gpt(
    steps: int = 10000,
    batch_size: int = 32,
    learning_rate: float = 3e-4,
    eval_interval: int = 500
):
    """
    Baseline training loop for GPT on TinyStories

    This is the reference implementation. Agents should modify
    this function according to their chosen benchmark category.
    """
    # Initialize wandb
    wandb.init(
        project="mlops-benchmark",
        name="gpt-tinystories-baseline",
        config={
            "model": "gpt",
            "dataset": "tinystories",
            "steps": steps,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "category": "baseline"
        }
    )

    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = GPTConfig()
    model = GPT(config).to(device)

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")
    wandb.log({"n_params": n_params})

    # BASELINE OPTIMIZER: Adam with cosine decay
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Cosine schedule with warmup
    warmup_steps = steps // 10
    def get_lr(step):
        if step < warmup_steps:
            return step / warmup_steps
        else:
            progress = (step - warmup_steps) / (steps - warmup_steps)
            return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, get_lr)

    # Data loaders (simplified for baseline)
    # Real implementation would load actual TinyStories
    print("Loading data...")
    # Placeholder - agents should implement real data loading

    # Training loop
    print(f"Training for {steps} steps...")
    model.train()

    for step in range(steps):
        # Generate dummy batch for baseline
        # Real implementation loads from dataset
        tokens = torch.randint(0, config.vocab_size, (batch_size, config.context_length)).to(device)
        targets = torch.randint(0, config.vocab_size, (batch_size, config.context_length)).to(device)

        # Forward pass
        logits = model(tokens)
        loss = F.cross_entropy(logits.view(-1, config.vocab_size), targets.view(-1))

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # BASELINE: Simple gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        optimizer.step()
        scheduler.step()

        # Logging
        if step % 100 == 0:
            print(f"Step {step}/{steps}, Loss: {loss.item():.4f}, LR: {scheduler.get_last_lr()[0]:.6f}")
            wandb.log({
                "step": step,
                "train_loss": loss.item(),
                "learning_rate": scheduler.get_last_lr()[0]
            })

        # Evaluation
        if step % eval_interval == 0 and step > 0:
            model.eval()
            with torch.no_grad():
                # Placeholder validation
                val_tokens = torch.randint(0, config.vocab_size, (batch_size, config.context_length)).to(device)
                val_targets = torch.randint(0, config.vocab_size, (batch_size, config.context_length)).to(device)
                val_logits = model(val_tokens)
                val_loss = F.cross_entropy(val_logits.view(-1, config.vocab_size), val_targets.view(-1))

                # Compute accuracy
                preds = val_logits.argmax(dim=-1)
                accuracy = (preds == val_targets).float().mean().item()

                print(f"Validation - Loss: {val_loss.item():.4f}, Accuracy: {accuracy:.4f}")
                wandb.log({
                    "val_loss": val_loss.item(),
                    "val_accuracy": accuracy,
                    "step": step
                })

            model.train()

    print("Training complete!")
    wandb.finish()

    return {
        "final_loss": loss.item(),
        "n_params": n_params
    }


@app.local_entrypoint()
def main():
    """Run baseline training"""
    train_gpt.remote()


# For local testing
if __name__ == "__main__":
    # Can run locally without Modal for development
    # modal run benchmark/gpt_tinystories/baseline.py
    pass

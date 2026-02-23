"""
============================================================================
⚠️⚠️⚠️ DEPRECATED - THIS FILE WILL BE DELETED ⚠️⚠️⚠️
🐌🐌🐌 THIS VERSION IS 10x SLOWER THAN PRODUCTION! 🐌🐌🐌
============================================================================

This baseline is being REPLACED by the unified training architecture:
  → train_examples/dit_task.py (target canonical location with GPU Julia!)

For production code, use:
  → examples/02_dit_training/train_dit.py (1092 lines - GPU accelerated)

For arena training:
  → arena_localhost.py:train_dit_model (imports from train_examples)

CRITICAL PERFORMANCE ISSUE:
- This file uses NumPy CPU Julia generation: ~300ms per fractal
- Production uses GPU JIT Julia generation: ~30ms per fractal
- **YOU ARE LOSING 10x PERFORMANCE BY USING THIS FILE!**
- See: /tmp/duplication_report.md for detailed performance comparison

WHY THIS FILE IS DEPRECATED:
- Creates code duplication (Julia generation implemented 4x across codebase)
- Slow NumPy implementation while GPU version exists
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

This file is a SIMPLIFIED reference implementation (343 lines) and should
NOT be used for actual benchmarking.

For benchmarking, use the PRODUCTION script:
  → examples/02_dit_training/train_dit.py (1092 lines)

Why?
- Production script has GPU-accelerated Julia fractal generation
- Real orbital fractal rendering (not placeholder data)
- Complete DDPM diffusion pipeline
- Modal integration with WandB tracking
- 3.2x larger with production-quality code

This file remains as a simplified educational reference showing the
minimal DiT architecture. See BENCHMARK_ARCHITECTURE_DECISION.md.

---

SIMPLIFIED BASELINE: Image Diffusion on Julia Sets
Architecture: DiT (Diffusion Transformer)
Optimizer: Adam with warmup
Target: FID < 20 in minimal time
"""

import modal
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
from dataclasses import dataclass
import math
import numpy as np

# Modal setup
app = modal.App("benchmark-diffusion-julia")
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch", "wandb", "einops", "pillow"
)

@dataclass
class DiTConfig:
    """Baseline DiT configuration - ~5M parameters"""
    image_size: int = 64
    patch_size: int = 4
    in_channels: int = 3
    hidden_dim: int = 256
    n_layers: int = 4
    n_heads: int = 4
    mlp_ratio: int = 4
    dropout: float = 0.0


class PatchEmbed(nn.Module):
    """Convert image to patches"""
    def __init__(self, image_size=64, patch_size=4, in_channels=3, embed_dim=256):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.n_patches = (image_size // patch_size) ** 2

        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        # x: (B, C, H, W)
        x = self.proj(x)  # (B, embed_dim, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)  # (B, N, embed_dim)
        return x


class DiTBlock(nn.Module):
    """Baseline DiT transformer block"""
    def __init__(self, config: DiTConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_dim)
        self.attn = nn.MultiheadAttention(
            config.hidden_dim,
            config.n_heads,
            dropout=config.dropout,
            batch_first=True
        )
        self.norm2 = nn.LayerNorm(config.hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(config.hidden_dim, config.mlp_ratio * config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.mlp_ratio * config.hidden_dim, config.hidden_dim),
            nn.Dropout(config.dropout)
        )

    def forward(self, x, t=None):
        # Self-attention
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x), need_weights=False)[0]
        # MLP
        x = x + self.mlp(self.norm2(x))
        return x


class DiT(nn.Module):
    """Baseline Diffusion Transformer"""
    def __init__(self, config: DiTConfig):
        super().__init__()
        self.config = config

        # Patch embedding
        self.patch_embed = PatchEmbed(
            config.image_size,
            config.patch_size,
            config.in_channels,
            config.hidden_dim
        )

        # Timestep embedding (simple MLP)
        self.time_embed = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim * 4),
            nn.SiLU(),
            nn.Linear(config.hidden_dim * 4, config.hidden_dim)
        )

        # Position embedding
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.patch_embed.n_patches, config.hidden_dim)
        )

        # Transformer blocks
        self.blocks = nn.ModuleList([
            DiTBlock(config) for _ in range(config.n_layers)
        ])

        # Output projection
        self.norm_final = nn.LayerNorm(config.hidden_dim)
        self.head = nn.Linear(config.hidden_dim, config.patch_size ** 2 * config.in_channels)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)

    def unpatchify(self, x):
        """Convert patches back to image"""
        c = self.config.in_channels
        p = self.config.patch_size
        h = w = self.config.image_size // p

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        x = x.reshape(shape=(x.shape[0], c, h * p, w * p))
        return x

    def forward(self, x, t):
        """
        x: (B, C, H, W) noisy images
        t: (B,) timesteps
        """
        # Get timestep embeddings
        t_emb = self.time_embed(self._timestep_embedding(t, self.config.hidden_dim))

        # Patch embed
        x = self.patch_embed(x)
        x = x + self.pos_embed

        # Add time embedding (broadcast)
        x = x + t_emb.unsqueeze(1)

        # Transformer blocks
        for block in self.blocks:
            x = block(x)

        # Output
        x = self.norm_final(x)
        x = self.head(x)
        x = self.unpatchify(x)

        return x

    @staticmethod
    def _timestep_embedding(t, dim):
        """Sinusoidal timestep embeddings"""
        half_dim = dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        return emb


def generate_julia_set(c_real=-0.7, c_imag=0.27015, size=64, max_iter=100):
    """Generate a Julia set image"""
    x = np.linspace(-1.5, 1.5, size)
    y = np.linspace(-1.5, 1.5, size)
    X, Y = np.meshgrid(x, y)
    Z = X + 1j * Y

    img = np.zeros((size, size))
    for i in range(max_iter):
        mask = np.abs(Z) < 2
        Z[mask] = Z[mask]**2 + (c_real + 1j * c_imag)
        img += mask

    # Normalize to [0, 1]
    img = img / img.max()

    # Convert to RGB (colorize)
    img_rgb = np.stack([img, img * 0.5, 1 - img], axis=0)
    return torch.from_numpy(img_rgb).float()


def generate_batch(batch_size, size=64):
    """Generate batch of Julia set images"""
    images = []
    for _ in range(batch_size):
        # Random c parameter for variety
        c_real = np.random.uniform(-1, 0)
        c_imag = np.random.uniform(-0.5, 0.5)
        img = generate_julia_set(c_real, c_imag, size)
        images.append(img)
    return torch.stack(images)


@app.function(
    image=image,
    gpu="T4",
    timeout=3600,
    secrets=[modal.Secret.from_name("wandb-secret")]
)
def train_diffusion(
    steps: int = 50000,
    batch_size: int = 128,
    learning_rate: float = 1e-4,
    eval_interval: int = 5000
):
    """
    Baseline training loop for DiT on Julia sets

    Uses simple DDPM diffusion with fixed linear schedule
    """
    # Initialize wandb
    wandb.init(
        project="mlops-benchmark",
        name="diffusion-julia-baseline",
        config={
            "model": "dit",
            "dataset": "julia",
            "steps": steps,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "category": "baseline"
        }
    )

    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = DiTConfig()
    model = DiT(config).to(device)

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")
    wandb.log({"n_params": n_params})

    # BASELINE OPTIMIZER: Adam
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Simple warmup
    warmup_steps = 1000
    def get_lr(step):
        if step < warmup_steps:
            return step / warmup_steps
        return 1.0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, get_lr)

    # DDPM noise schedule (linear)
    timesteps = 1000
    beta_start = 0.0001
    beta_end = 0.02
    betas = torch.linspace(beta_start, beta_end, timesteps).to(device)
    alphas = 1 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)

    # Training loop
    print(f"Training for {steps} steps...")
    model.train()

    for step in range(steps):
        # Generate batch
        x0 = generate_batch(batch_size, size=config.image_size).to(device)

        # Sample random timesteps
        t = torch.randint(0, timesteps, (batch_size,), device=device)

        # Add noise
        noise = torch.randn_like(x0)
        alpha_t = alphas_cumprod[t][:, None, None, None]
        xt = torch.sqrt(alpha_t) * x0 + torch.sqrt(1 - alpha_t) * noise

        # Predict noise
        noise_pred = model(xt, t)

        # MSE loss
        loss = F.mse_loss(noise_pred, noise)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        # Logging
        if step % 100 == 0:
            print(f"Step {step}/{steps}, Loss: {loss.item():.6f}")
            wandb.log({
                "step": step,
                "train_loss": loss.item(),
                "learning_rate": scheduler.get_last_lr()[0]
            })

        # Evaluation (sample generation)
        if step % eval_interval == 0 and step > 0:
            print(f"Generating samples at step {step}...")
            model.eval()
            with torch.no_grad():
                # Simple DDPM sampling
                x = torch.randn(4, 3, config.image_size, config.image_size).to(device)
                for t_idx in reversed(range(timesteps)):
                    t_batch = torch.full((4,), t_idx, device=device)
                    noise_pred = model(x, t_batch)

                    # DDPM update
                    alpha_t = alphas_cumprod[t_idx]
                    alpha_t_prev = alphas_cumprod[t_idx - 1] if t_idx > 0 else torch.tensor(1.0)
                    beta_t = betas[t_idx]

                    x = (x - beta_t / torch.sqrt(1 - alpha_t) * noise_pred) / torch.sqrt(alphas[t_idx])
                    if t_idx > 0:
                        x = x + torch.sqrt(beta_t) * torch.randn_like(x)

                # Log samples
                wandb.log({"samples": [wandb.Image(img) for img in x]}, step=step)

            model.train()

    print("Training complete!")
    wandb.finish()

    return {"final_loss": loss.item(), "n_params": n_params}


@app.local_entrypoint()
def main():
    """Run baseline training"""
    train_diffusion.remote()


if __name__ == "__main__":
    pass

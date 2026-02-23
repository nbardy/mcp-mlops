#!/usr/bin/env python3
"""
Ultra-Fast DiT Training with GPU-Native Julia Generation
Clean modular architecture with separate fractal dataset module
"""

import modal

app = modal.App("dit-julia-ultra-fast")

image = modal.Image.debian_slim().pip_install(
    "torch", "numpy", "wandb", "einops", "Pillow"
)

volume = modal.Volume.from_name("dit-models", create_if_missing=True)

@app.function(
    image=image,
    gpu="A10G",
    volumes={"/models": volume},
    secrets=[modal.Secret.from_name("wandb-secret")],
    timeout=14400  # 4 hours for longer training runs
)
def train_dit_ultra_fast(
    epochs: int = 3,
    batch_size: int = 64,
    lr: float = 2e-5,
    img_size: int = 128,
    dataset_size: int = 800000
):
    """Ultra-fast DiT with GPU-native fractal generation"""

    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch.utils.data import DataLoader
    import wandb
    import math
    from einops import rearrange
    from enum import Enum

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # ========================================================================
    # Fractal Dataset Generation (from fractal_dataset.py)
    # ========================================================================

    # Hyperparameters
    HPARAMS = {
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "img_size": img_size,
        "dataset_size": dataset_size,
        "max_iter": 512,
        "supersample": 2,  # 4xAA
    }

    class RenderMode(Enum):
        """Julia set rendering modes for visual diversity"""
        ESCAPE = 0
        SMOOTH = 1
        DISTANCE = 2
        ORBIT_TRAP = 3
        STRIPE = 4

    def generate_julia_params(batch_size, device='cuda'):
        """Generate interesting Julia set parameters"""
        angle = torch.rand(batch_size, device=device) * 2 * 3.14159
        radius = 0.7 + 0.05 * torch.randn(batch_size, device=device)
        c_real = radius * torch.cos(angle)
        c_imag = radius * torch.sin(angle)
        return c_real, c_imag

    @torch.jit.script
    def complex_magnitude_sq(zr: torch.Tensor, zi: torch.Tensor) -> torch.Tensor:
        return zr * zr + zi * zi

    @torch.jit.script
    def complex_mul(ar: torch.Tensor, ai: torch.Tensor, br: torch.Tensor, bi: torch.Tensor):
        return ar * br - ai * bi, ar * bi + ai * br

    @torch.jit.script
    def render_mode_output(iterations: torch.Tensor, min_dist: torch.Tensor,
                           orbit_trap: torch.Tensor, stripe_avg: torch.Tensor,
                           zr: torch.Tensor, zi: torch.Tensor,
                           mode: int, max_iter: int, escape_sq: float, device: torch.device):
        """Apply rendering mode with proper normalization"""
        if mode == 0:  # ESCAPE - simple iteration count
            return (iterations / max_iter).clamp(0, 1)
        elif mode == 1:  # SMOOTH - enhanced smoothing
            mag_sq = complex_magnitude_sq(zr, zi)
            smooth = iterations.clone()
            diverged = mag_sq >= escape_sq
            if diverged.any():
                log_escape = torch.log2(torch.tensor(escape_sq, device=device))
                smooth_term = torch.log2(torch.log2(mag_sq[diverged]) / log_escape + 1e-10)
                smooth[diverged] = smooth[diverged] - smooth_term.clamp(-10, 10)
            # Use log scaling for better contrast across all iteration counts
            return (torch.log1p(smooth) / torch.log1p(torch.tensor(float(max_iter), device=device))).clamp(0, 1)
        elif mode == 2:  # DISTANCE
            # Replace inf with max possible distance; clamp min values to avoid sqrt(0) issues
            finite_min_dist = torch.where(torch.isinf(min_dist), torch.tensor(escape_sq, device=device), min_dist)
            finite_min_dist = torch.clamp(finite_min_dist, min=0.0, max=escape_sq)
            dist_norm = torch.sqrt(finite_min_dist) / torch.sqrt(torch.tensor(escape_sq, device=device))
            return dist_norm.clamp(0, 1)
        elif mode == 3:  # ORBIT_TRAP
            # Replace inf with max trap distance; clamp values to prevent NaN from sqrt
            max_trap_dist = (2.0 - 0.5) ** 2 + 2.0 ** 2
            finite_orbit = torch.where(torch.isinf(orbit_trap), torch.tensor(max_trap_dist, device=device), orbit_trap)
            finite_orbit = torch.clamp(finite_orbit, min=0.0, max=max_trap_dist)
            orbit_norm = torch.sqrt(finite_orbit) / torch.sqrt(torch.tensor(max_trap_dist, device=device))
            return orbit_norm.clamp(0, 1)
        elif mode == 4:  # STRIPE
            stripe_norm = (torch.sin(stripe_avg) + 1.0) / 2.0
            return stripe_norm.clamp(0, 1)
        else:
            return (iterations / max_iter).clamp(0, 1)

    @torch.jit.script
    def julia_gpu_kernel(c_real: torch.Tensor, c_imag: torch.Tensor, size: int,
                         max_iter: int = 256, escape_sq: float = 16.0, mode: int = 0,
                         jitter_x: float = 0.0, jitter_y: float = 0.0,
                         zoom: float = 1.0, center_x: float = 0.0, center_y: float = 0.0):
        """Warp-optimized Julia kernel"""
        batch_size = c_real.shape[0]
        device = c_real.device

        half_range = 2.0 / zoom
        x = torch.linspace(center_x - half_range, center_x + half_range, size, device=device) + jitter_x
        y = torch.linspace(center_y - half_range, center_y + half_range, size, device=device) + jitter_y
        X, Y = torch.meshgrid(x, y, indexing='xy')

        zr = X.unsqueeze(0).expand(batch_size, -1, -1).clone()
        zi = Y.unsqueeze(0).expand(batch_size, -1, -1).clone()

        c_r = c_real.view(batch_size, 1, 1)
        c_i = c_imag.view(batch_size, 1, 1)

        iterations = torch.zeros(batch_size, size, size, device=device)
        min_dist = torch.full((batch_size, size, size), float('inf'), device=device)
        orbit_trap = torch.full((batch_size, size, size), float('inf'), device=device)
        stripe_avg = torch.zeros(batch_size, size, size, device=device)

        for i in range(max_iter):
            zr_new, zi_new = complex_mul(zr, zi, zr, zi)
            zr = zr_new + c_r
            zi = zi_new + c_i

            mag_sq = complex_magnitude_sq(zr, zi)
            escaped = mag_sq > escape_sq

            iterations = torch.where(~escaped & (iterations == 0), i + 1.0, iterations)

            if mode == 2:
                min_dist = torch.minimum(min_dist, mag_sq)
            elif mode == 3:
                # Track orbit radius (how far from origin) - works better than fixed trap point for random params
                orbit_trap = torch.maximum(orbit_trap, mag_sq)
            elif mode == 4:
                stripe_avg = stripe_avg + torch.atan2(zi, zr)

            if escaped.all():
                break

        if mode == 4:
            stripe_avg = stripe_avg / (iterations + 1e-10)

        return render_mode_output(iterations, min_dist, orbit_trap, stripe_avg, zr, zi, mode, max_iter, escape_sq, device)

    def generate_julia_batch_gpu(batch_size, size=64, device='cuda', max_iter=512, supersample=2, jitter=True):
        """Generate high-quality Julia fractals with jittered AA"""
        c_real, c_imag = generate_julia_params(batch_size, device)
        render_size = size * supersample

        jitter_offset_x = 0.0
        jitter_offset_y = 0.0
        if jitter and supersample > 1:
            jitter_offset_x = (torch.rand(1, device=device).item() - 0.5) / render_size
            jitter_offset_y = (torch.rand(1, device=device).item() - 0.5) / render_size

        batch_images = []
        for i in range(batch_size):
            mode = torch.randint(0, 5, (1,)).item()

            fractal = julia_gpu_kernel(c_real[i:i+1], c_imag[i:i+1], render_size, max_iter=max_iter, mode=mode,
                                       jitter_x=jitter_offset_x, jitter_y=jitter_offset_y)

            # DEBUG: Check for remaining NaN/inf after fixes
            if torch.isnan(fractal).any() or torch.isinf(fractal).any():
                # This shouldn't happen anymore after render_mode_output fixes
                fractal = torch.nan_to_num(fractal, nan=0.5, posinf=1.0, neginf=0.0)

            # Apply mode-specific color palette
            if mode == 0:
                r, g, b = (fractal ** 0.5).clamp(0, 1), (fractal ** 0.8).clamp(0, 1), (fractal ** 1.2).clamp(0, 1)
            elif mode == 1:
                r, g, b = (fractal ** 1.5).clamp(0, 1), (fractal ** 0.7).clamp(0, 1), (fractal ** 0.4).clamp(0, 1)
            elif mode == 2:
                r, g, b = (fractal ** 0.6).clamp(0, 1), (fractal ** 0.4).clamp(0, 1), (fractal ** 1.0).clamp(0, 1)
            elif mode == 3:
                r = (torch.sin(fractal * 3.14159) ** 2).clamp(0, 1)
                g = (torch.sin(fractal * 3.14159 + 2.0) ** 2).clamp(0, 1)
                b = (torch.sin(fractal * 3.14159 + 4.0) ** 2).clamp(0, 1)
            else:
                r = (fractal * 2.0).clamp(0, 1)
                g = ((fractal * 3.0).clamp(0, 1) ** 0.5).clamp(0, 1)
                b = (fractal * 1.5).clamp(0, 1)

            rgb = torch.stack([r, g, b], dim=1)

            if supersample > 1:
                rgb = F.interpolate(rgb, size=(size, size), mode='bicubic', align_corners=False)
                # IMPORTANT: Clamp after bicubic to prevent overshoot beyond [0,1]
                # Bicubic interpolation can produce values ~[-0.1, 1.1] for sharp features
                # Without clamp, normalization (×2 - 1) gives [-1.2, +1.2] instead of [-1, +1]
                # This adds ~20% to activation amplification in model
                rgb = rgb.clamp(0, 1)

            batch_images.append(rgb.squeeze(0))

        batch = torch.stack(batch_images, dim=0)
        batch = batch * 2.0 - 1.0

        # Final validation: ensure clean batch
        if torch.isnan(batch).any() or torch.isinf(batch).any():
            print(f"    ⚠️  Warning: NaN/Inf in batch after normalization, applying recovery")
            batch = torch.nan_to_num(batch, nan=0.0, posinf=1.0, neginf=-1.0)

        return batch

    # ========================================================================
    # Resolution Scheduler for Multi-Resolution Training
    # ========================================================================

    class ResolutionScheduler:
        """Cycles through all 9 resolution pairs {32,64,128}x{32,64,128}"""
        def __init__(self):
            self.resolutions = [
                (32, 32), (32, 64), (32, 128),
                (64, 32), (64, 64), (64, 128),
                (128, 32), (128, 64), (128, 128),
            ]
            self.step = 0
            self.current_res_idx = 0

        def get_current_resolution(self):
            """Get resolution for current batch"""
            return self.resolutions[self.current_res_idx]

        def step_resolution(self):
            """Move to next resolution for next batch"""
            self.step += 1
            self.current_res_idx = self.step % len(self.resolutions)
            return self.get_current_resolution()

    resolution_scheduler = ResolutionScheduler()

    class StreamingJuliaDataset(torch.utils.data.Dataset):
        """Infinite dataset that generates fractals on-the-fly"""
        def __init__(self, size, img_size=64, device='cuda'):
            self.size = size
            self.img_size = img_size
            self.device = device

        def __len__(self):
            return self.size

        def __getitem__(self, idx):
            return idx

    def collate_fn_gpu(indices):
        """Custom collate that generates multi-resolution batches on GPU"""
        batch_size = len(indices)

        # Get current resolution from scheduler
        target_h, target_w = resolution_scheduler.get_current_resolution()

        print(f"  Generating batch of {batch_size} fractals at {target_h}x{target_w}...", flush=True)
        batch = generate_julia_batch_gpu(batch_size, size=target_h, device=device,
                                        max_iter=HPARAMS["max_iter"],
                                        supersample=HPARAMS["supersample"])

        # Resize to target width if different from height
        if target_w != target_h:
            batch = F.interpolate(batch, size=(128, 128), mode='bicubic', align_corners=False)

        # Pad/interpolate to standard 128x128 for model input
        if target_h != 128 or target_w != 128:
            batch = F.interpolate(batch, size=(128, 128), mode='bicubic', align_corners=False)
            batch = batch.clamp(-1, 1)  # Ensure valid range after interpolation

        # Step scheduler for next batch
        next_res = resolution_scheduler.step_resolution()

        print(f"  ✓ Batch generated ({target_h}x{target_w}), next: {next_res}", flush=True)
        return batch

    # ========================================================================
    # Model Architecture - Improved DiT with AdaLN-Zero
    # ========================================================================

    class ImprovedDiT(nn.Module):
        def __init__(self, img_size=64, patch_size=8, in_chans=3,
                     embed_dim=768, depth=8, num_heads=12):
            super().__init__()
            self.patch_size = patch_size
            self.num_patches = (img_size // patch_size) ** 2

            self.patch_embed = nn.Conv2d(in_chans, embed_dim,
                                        kernel_size=patch_size, stride=patch_size)
            self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))

            self.time_embed = nn.Sequential(
                nn.Linear(embed_dim, embed_dim * 4),
                nn.GELU(),
                nn.Linear(embed_dim * 4, embed_dim * 4),
                nn.GELU(),
                nn.Linear(embed_dim * 4, embed_dim)
            )

            self.blocks = nn.ModuleList([
                nn.TransformerEncoderLayer(
                    embed_dim, num_heads,
                    dim_feedforward=embed_dim * 4,
                    dropout=0.1,
                    batch_first=True
                )
                for _ in range(depth)
            ])

            self.time_mod = nn.ModuleList([
                nn.Linear(embed_dim, embed_dim * 2)
                for _ in range(depth)
            ])

            # CRITICAL: Zero-initialize time modulation layers for AdaLN-Zero pattern
            # Without this, default kaiming_uniform produces weights ∈ [-0.051, +0.051]
            # Output magnitudes: ~39, causing 40× activation amplification per block
            # Through 8 blocks: 40^4 ≈ 2.56M× amplification → overflow to inf/NaN
            # Zero init ensures: x = x * (1 + 0) + 0 = x (identity) at start
            for mod in self.time_mod:
                nn.init.zeros_(mod.weight)
                nn.init.zeros_(mod.bias)

            self.norm_final = nn.LayerNorm(embed_dim)
            self.pred = nn.Linear(embed_dim, patch_size ** 2 * in_chans)
            nn.init.zeros_(self.pred.weight)
            nn.init.zeros_(self.pred.bias)
            nn.init.normal_(self.pos_embed, std=0.02)

        def timestep_embedding(self, t, dim):
            half_dim = dim // 2
            emb = math.log(10000) / (half_dim - 1)
            emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
            emb = t[:, None] * emb[None, :]
            emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
            return emb

        def forward(self, x, t):
            B = x.shape[0]
            x = self.patch_embed(x)
            x = rearrange(x, 'b c h w -> b (h w) c')
            x = x + self.pos_embed

            t_emb = self.timestep_embedding(t, self.pos_embed.shape[-1])
            t_emb = self.time_embed(t_emb)

            for i, (block, mod) in enumerate(zip(self.blocks, self.time_mod)):
                scale_shift = mod(t_emb).unsqueeze(1)
                scale, shift = scale_shift.chunk(2, dim=-1)
                x = x * (1 + scale) + shift
                x = block(x)

                # Only check for NaN if it occurs (rare event)
                if torch.isnan(x).any():
                    print(f"    ❌ NaN in forward pass at block {i}")

            x = self.norm_final(x)
            x = self.pred(x)

            # Final check for NaN in output
            if torch.isnan(x).any():
                print(f"    ❌ NaN in model output")

            patches_per_side = int(self.num_patches ** 0.5)
            x = rearrange(x, 'b (h w) (p1 p2 c) -> b c (h p1) (w p2)',
                         h=patches_per_side, w=patches_per_side,
                         p1=self.patch_size, p2=self.patch_size, c=3)
            return x

    # ========================================================================
    # Training Setup
    # ========================================================================

    wandb.login()
    run = wandb.init(
        project="dit-julia-ultra-fast",
        config={
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "img_size": img_size,
            "dataset_size": dataset_size,
            "generation": "GPU-native streaming",
            "quality": f"HIGH ({HPARAMS['max_iter']} iter, {HPARAMS['supersample']*2}xAA bicubic, jittered)",
            "aa_method": "Stochastic jittered supersampling + bicubic",
            "max_iter": HPARAMS["max_iter"],
            "supersample": HPARAMS["supersample"],
            "render_modes": 5,
            "math_fixed": "Proper normalization in all modes, no NaN/inf",
            "training_mode": "Multi-Resolution Stratified Sampling",
            "resolutions": "9 pairs: {32,64,128}x{32,64,128}, cycled per batch",
            "padding_strategy": "Interpolate to 128x128 for model"
        }
    )

    print(f"Ultra-Fast DiT Training with HIGH-QUALITY GPU-Native Generation")
    print(f"Device: {device}")
    print(f"Image Size: {img_size}x{img_size}")
    print(f"Dataset: {dataset_size:,} samples (generated on-the-fly)")
    print(f"Quality: {HPARAMS['max_iter']} iter, {HPARAMS['supersample']*2}xAA jittered, bicubic, 5 rendering modes")

    # ========================================================================
    # Log AA Quality Comparison Tests
    # ========================================================================

    print("Generating AA quality comparison tests...")

    # Test fractal: famous "Douady's rabbit"
    test_c_real = torch.tensor([-0.745], device=device)
    test_c_imag = torch.tensor([0.186], device=device)

    aa_configs = [
        ("1xAA_no_jitter", 1, False, False),
        ("4xAA_no_jitter", 2, False, False),
        ("4xAA_jittered", 2, True, False),
        ("16xAA_no_jitter", 4, False, False),
        ("16xAA_jittered", 4, True, False),
        ("64xAA_jittered", 8, True, False),
        ("8xAA_gradient_aware", 2, False, True),  # Gradient-aware adaptive
    ]

    # Test each rendering mode with each AA config
    for mode_idx in range(5):
        mode_names = ["ESCAPE", "SMOOTH", "DISTANCE", "ORBIT_TRAP", "STRIPE"]
        print(f"  Testing mode {mode_idx} ({mode_names[mode_idx]})...")

        for aa_name, supersample_val, jitter_val, gradient_aware in aa_configs:
            # Render at specified resolution
            render_size = img_size * supersample_val
            jitter_x = 0.0
            jitter_y = 0.0
            if jitter_val:
                jitter_x = (torch.rand(1, device=device).item() - 0.5) / render_size
                jitter_y = (torch.rand(1, device=device).item() - 0.5) / render_size

            # Generate fractal with specific mode
            fractal = julia_gpu_kernel(
                test_c_real, test_c_imag, render_size,
                max_iter=512, mode=mode_idx,
                jitter_x=jitter_x, jitter_y=jitter_y
            )

            # Ensure no NaN/Inf in fractal
            if torch.isnan(fractal).any() or torch.isinf(fractal).any():
                fractal = torch.nan_to_num(fractal, nan=0.5, posinf=1.0, neginf=0.0)

            # Apply color palette for this mode
            if mode_idx == 0:  # ESCAPE
                r = (fractal ** 0.5).clamp(0, 1)
                g = (fractal ** 0.8).clamp(0, 1)
                b = (fractal ** 1.2).clamp(0, 1)
            elif mode_idx == 1:  # SMOOTH
                r = (fractal ** 1.5).clamp(0, 1)
                g = (fractal ** 0.7).clamp(0, 1)
                b = (fractal ** 0.4).clamp(0, 1)
            elif mode_idx == 2:  # DISTANCE
                r = (fractal ** 0.6).clamp(0, 1)
                g = (fractal ** 0.4).clamp(0, 1)
                b = (fractal ** 1.0).clamp(0, 1)
            elif mode_idx == 3:  # ORBIT_TRAP
                r = (torch.sin(fractal * 3.14159) ** 2).clamp(0, 1)
                g = (torch.sin(fractal * 3.14159 + 2.0) ** 2).clamp(0, 1)
                b = (torch.sin(fractal * 3.14159 + 4.0) ** 2).clamp(0, 1)
            else:  # STRIPE
                r = (fractal * 2.0).clamp(0, 1)
                g = ((fractal * 3.0).clamp(0, 1) ** 0.5).clamp(0, 1)
                b = (fractal * 1.5).clamp(0, 1)

            rgb = torch.stack([r, g, b], dim=1)  # (1, 3, H, W)

            # Downsample with appropriate method
            if supersample_val > 1:
                if gradient_aware:
                    # Simple gradient-aware: use area interpolation weighted by gradient
                    # Compute gradient magnitude
                    gray = 0.299 * r + 0.587 * g + 0.114 * b
                    sobel_x = F.conv2d(gray.unsqueeze(0),
                                      torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                                                  device=device, dtype=gray.dtype).view(1, 1, 3, 3),
                                      padding=1)
                    sobel_y = F.conv2d(gray.unsqueeze(0),
                                      torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                                                  device=device, dtype=gray.dtype).view(1, 1, 3, 3),
                                      padding=1)
                    grad_mag = torch.sqrt(sobel_x**2 + sobel_y**2 + 1e-8).squeeze()

                    # Weight by gradient (sharpen edges, smooth flats)
                    edge_weight = (grad_mag / grad_mag.max()).clamp(0.2, 1.0)
                    # Apply sharpening to high-gradient regions
                    # Blur kernel for sharpening (3 groups for RGB, each 1x3x3)
                    blur_kernel = torch.ones(3, 1, 3, 3, device=device) / 9.0
                    rgb_blurred = F.conv2d(rgb, blur_kernel, padding=1, groups=3)
                    rgb_sharp = rgb - 0.3 * (rgb - rgb_blurred)  # Unsharp mask
                    rgb = torch.where(edge_weight.unsqueeze(0).unsqueeze(0) > 0.5,
                                     rgb_sharp, rgb)

                # Standard bicubic downsample
                rgb = F.interpolate(rgb, size=(img_size, img_size),
                                   mode='bicubic', align_corners=False)
                rgb = rgb.clamp(0, 1)

            # Log to wandb (rgb is already in [0, 1], no conversion needed)
            img = rgb[0].cpu().numpy().transpose(1, 2, 0)
            img = np.clip(img, 0, 1)  # Ensure valid range for visualization
            wandb.log({f"dataset/render_tests/{mode_names[mode_idx]}_{aa_name}": wandb.Image(img)})

    # ========================================================================
    # Generate Training Samples
    # ========================================================================

    print(f"Generating training samples ({img_size}x{img_size}, {HPARAMS['max_iter']} iter, {HPARAMS['supersample']*2}xAA jittered)...")

    # Generate training samples
    for i in range(5):
        c_real, c_imag = generate_julia_params(1, device)
        mode = torch.randint(0, 5, (1,)).item()

        fractal = julia_gpu_kernel(
            c_real, c_imag, img_size * HPARAMS["supersample"],
            max_iter=HPARAMS["max_iter"], mode=mode, jitter_x=0, jitter_y=0
        )

        # Ensure no NaN/Inf
        if torch.isnan(fractal).any() or torch.isinf(fractal).any():
            fractal = torch.nan_to_num(fractal, nan=0.5, posinf=1.0, neginf=0.0)

        # Downsample with bicubic
        if HPARAMS["supersample"] > 1:
            # Use simple linear interpolation instead of bicubic to avoid clamping issues
            fractal_expanded = fractal.unsqueeze(1)  # (1, 1, H, W)
            fractal_ds = F.interpolate(fractal_expanded, size=(img_size, img_size),
                                       mode='bilinear', align_corners=False)
            fractal = fractal_ds.squeeze(1)

        # Print statistics on raw fractal
        print(f"\nSample {i} (mode={mode}):")
        print(f"  Raw fractal - Min: {fractal.min():.4f}, Max: {fractal.max():.4f}, Mean: {fractal.mean():.4f}, Std: {fractal.std():.4f}")

        # Apply mode-specific color palette for full visual diversity
        if mode == 0:  # ESCAPE
            r, g, b = (fractal ** 0.5).clamp(0, 1), (fractal ** 0.8).clamp(0, 1), (fractal ** 1.2).clamp(0, 1)
        elif mode == 1:  # SMOOTH
            r, g, b = (fractal ** 1.5).clamp(0, 1), (fractal ** 0.7).clamp(0, 1), (fractal ** 0.4).clamp(0, 1)
        elif mode == 2:  # DISTANCE
            r, g, b = (fractal ** 0.6).clamp(0, 1), (fractal ** 0.4).clamp(0, 1), (fractal ** 1.0).clamp(0, 1)
        elif mode == 3:  # ORBIT_TRAP
            r = (torch.sin(fractal * 3.14159) ** 2).clamp(0, 1)
            g = (torch.sin(fractal * 3.14159 + 2.0) ** 2).clamp(0, 1)
            b = (torch.sin(fractal * 3.14159 + 4.0) ** 2).clamp(0, 1)
        else:  # STRIPE
            r = (fractal * 2.0).clamp(0, 1)
            g = ((fractal * 3.0).clamp(0, 1) ** 0.5).clamp(0, 1)
            b = (fractal * 1.5).clamp(0, 1)

        rgb = torch.stack([r, g, b], dim=1)

        # Create RGB image
        img = rgb[0].cpu().numpy().transpose(1, 2, 0)
        img = np.clip(img, 0, 1)  # Ensure valid range
        print(f"  Image - Min: {img.min():.4f}, Max: {img.max():.4f}, Mean: {img.mean():.4f}")

        wandb.log({f"dataset/sample_{i}": wandb.Image(img)})

    # ========================================================================
    # Generate Zoom/Shift Examples
    # ========================================================================

    print("Generating zoom/shift examples into interesting regions...")
    # Famous "Douady's rabbit" for interesting structure
    test_c = torch.tensor([-0.745 + 0.186j], device=device)

    zoom_configs = [
        ("full_view", 1.0, 0.0, 0.0, "Full fractal view"),
        ("left_branch", 2.5, -0.7, 0.3, "Zoom into left branch"),
        ("right_spiral", 3.0, 0.5, -0.4, "Zoom into right spiral"),
        ("center_detail", 4.0, -0.1, 0.1, "4x zoom center detail"),
        ("deep_zoom", 8.0, -0.3, 0.2, "8x deep zoom"),
    ]

    for name, zoom, cx, cy, desc in zoom_configs:
        # Generate with high quality
        fractal = julia_gpu_kernel(
            test_c.real.view(1), test_c.imag.view(1),
            img_size * HPARAMS["supersample"],
            max_iter=HPARAMS["max_iter"], mode=0,  # ESCAPE mode
            zoom=zoom, center_x=cx, center_y=cy
        )

        # Ensure no NaN/Inf in fractal
        if torch.isnan(fractal).any() or torch.isinf(fractal).any():
            fractal = torch.nan_to_num(fractal, nan=0.5, posinf=1.0, neginf=0.0)

        # Apply color palette
        r = (fractal ** 0.5).clamp(0, 1)
        g = (fractal ** 0.8).clamp(0, 1)
        b = (fractal ** 1.2).clamp(0, 1)
        rgb = torch.stack([r, g, b], dim=1)

        # Downsample
        rgb = F.interpolate(rgb, size=(img_size, img_size),
                           mode='bicubic', align_corners=False).clamp(0, 1)

        # rgb is in [0, 1] range, no conversion needed
        img = rgb[0].cpu().numpy().transpose(1, 2, 0)
        img = np.clip(img, 0, 1)  # Ensure valid range for visualization
        wandb.log({f"dataset/zoom/{name}": wandb.Image(img, caption=desc)})

    # ========================================================================
    # Setup Model and Training
    # ========================================================================

    model = ImprovedDiT(img_size=img_size).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    # LR schedule
    def lr_lambda(step):
        warmup_steps = 1000
        total_steps = (dataset_size // batch_size) * epochs

        if step < warmup_steps:
            # CRITICAL: Use LINEAR warmup, not quadratic
            # Quadratic (step/warmup)² gives LR=0 at step 0, preventing weight updates
            # during critical initialization stabilization period.
            # Linear (step+1)/warmup ensures LR > 0 immediately, allowing gradients to update.
            return (step + 1) / warmup_steps
        else:
            progress = (step - warmup_steps) / (total_steps - warmup_steps)
            return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Streaming dataset
    dataset = StreamingJuliaDataset(dataset_size, img_size, device)
    train_loader = DataLoader(dataset, batch_size=batch_size,
                             shuffle=True, collate_fn=collate_fn_gpu,
                             num_workers=0)  # GPU generation, no CPU workers

    num_timesteps = 1000
    global_step = 0

    # ========================================================================
    # Training Loop
    # ========================================================================

    print("\nStarting training...")
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0

        for batch_idx, batch in enumerate(train_loader):
            # Batch already on GPU from collate_fn!
            B = batch.shape[0]

            t = torch.randint(0, num_timesteps, (B,), device=device)
            alpha = torch.cos((t.float() / num_timesteps + 0.008) / 1.008 * math.pi * 0.5) ** 2

            noise = torch.randn_like(batch)
            noisy = torch.sqrt(alpha)[:, None, None, None] * batch + \
                    torch.sqrt(1 - alpha)[:, None, None, None] * noise

            # DEBUG: Check input to model
            if torch.isnan(noisy).any() or torch.isinf(noisy).any():
                print(f"  ❌ NaN/Inf in noisy input to model")

            noise_pred = model(noisy, t.float())

            # DEBUG: Check model output
            if torch.isnan(noise_pred).any():
                print(f"  ❌ NaN in model output (noise_pred)")
            if torch.isinf(noise_pred).any():
                print(f"  ❌ Inf in model output (noise_pred)")

            loss = F.mse_loss(noise_pred, noise)

            # DEBUG: Check loss value
            if torch.isnan(loss):
                print(f"  ❌ Loss is NaN!")
                # Try to understand which part failed
                print(f"    noise_pred range: [{noise_pred.min():.4f}, {noise_pred.max():.4f}]")
                print(f"    noise range: [{noise.min():.4f}, {noise.max():.4f}]")

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()

            # Get current resolution (will be the one used for this batch)
            current_h, current_w = resolution_scheduler.get_current_resolution()

            wandb.log({
                "loss": loss.item(),
                "epoch": epoch,
                "step": global_step,
                "lr": scheduler.get_last_lr()[0],
                "resolution_h": current_h,
                "resolution_w": current_w,
                "resolution": f"{current_h}x{current_w}"
            })

            print(f"Step {global_step}: loss={loss.item():.4f}, lr={scheduler.get_last_lr()[0]:.2e}, res={current_h}x{current_w}", flush=True)

            global_step += 1

        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.6f}")

    print(f"\n✅ Training Complete!")
    print(f"Final Loss: {avg_loss:.4f}")
    print(f"W&B: {run.url}")

    wandb.finish()
    return avg_loss

if __name__ == "__main__":
    with app.run():
        final_loss = train_dit_ultra_fast.remote()
        print(f"Completed with loss: {final_loss}")

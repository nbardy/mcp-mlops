#!/usr/bin/env python3
"""
Simplified GPU-Native Julia Orbital Fractal Dataset
Single-mode orbit trap rendering for visual consistency
"""

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

# Hyperparameters
HPARAMS = {
    "epochs": 3,
    "batch_size": 64,
    "lr": 2e-5,
    "img_size": 128,
    "dataset_size": 800000,
    "max_iter": 512,
    "supersample": 2,  # 4xAA
}


def generate_julia_params(batch_size, device='cuda'):
    """
    Generate interesting Julia set parameters
    Focus on visually rich regions near the Mandelbrot boundary
    """
    # Sample from known interesting regions
    angle = torch.rand(batch_size, device=device) * 2 * 3.14159
    radius = 0.7 + 0.05 * torch.randn(batch_size, device=device)

    c_real = radius * torch.cos(angle)
    c_imag = radius * torch.sin(angle)

    return c_real, c_imag


@torch.jit.script
def complex_magnitude_sq(zr: torch.Tensor, zi: torch.Tensor) -> torch.Tensor:
    """Squared magnitude (avoids sqrt)"""
    return zr * zr + zi * zi


@torch.jit.script
def complex_mul(ar: torch.Tensor, ai: torch.Tensor,
                br: torch.Tensor, bi: torch.Tensor):
    """Complex multiplication"""
    return ar * br - ai * bi, ar * bi + ai * br


@torch.jit.script
def julia_gpu_kernel_orbit_trap(c_real: torch.Tensor, c_imag: torch.Tensor,
                                 size: int, max_iter: int = 256, escape_sq: float = 16.0,
                                 jitter_x: float = 0.0, jitter_y: float = 0.0,
                                 zoom: float = 1.0, center_x: float = 0.0, center_y: float = 0.0):
    """
    Orbital Julia fractal kernel - ORBIT_TRAP rendering only
    Tracks minimum distance from orbit to trap point (0.5, 0)

    Args:
        c_real, c_imag: Julia set parameter c
        size: Output image size
        max_iter: Maximum iterations
        escape_sq: Escape radius squared (16.0 = radius 4)
        jitter_x, jitter_y: Sub-pixel jitter for anti-aliasing
        zoom: Zoom factor
        center_x, center_y: Pan center point

    Returns:
        (batch_size, size, size) tensor with orbit trap distances in [0, 1]
    """
    batch_size = c_real.shape[0]
    device = c_real.device

    # Create coordinate grids with zoom and shift
    half_range = 2.0 / zoom
    x = torch.linspace(center_x - half_range, center_x + half_range, size, device=device) + jitter_x
    y = torch.linspace(center_y - half_range, center_y + half_range, size, device=device) + jitter_y
    X, Y = torch.meshgrid(x, y, indexing='xy')

    # Expand for batch
    zr = X.unsqueeze(0).expand(batch_size, -1, -1).clone()
    zi = Y.unsqueeze(0).expand(batch_size, -1, -1).clone()

    # Broadcast c values
    c_r = c_real.view(batch_size, 1, 1)
    c_i = c_imag.view(batch_size, 1, 1)

    # Track minimum distance to trap point (0.5, 0)
    orbit_trap = torch.full((batch_size, size, size), float('inf'), device=device)

    # Main iteration loop
    for i in range(max_iter):
        # z = z^2 + c
        zr_new, zi_new = complex_mul(zr, zi, zr, zi)
        zr = zr_new + c_r
        zi = zi_new + c_i

        # Track distance to trap point (0.5, 0)
        trap_dist_sq = (zr - 0.5) ** 2 + zi ** 2
        orbit_trap = torch.minimum(orbit_trap, trap_dist_sq)

        # Escape check (for efficiency, skip iteration if all escaped)
        mag_sq = complex_magnitude_sq(zr, zi)
        if (mag_sq > escape_sq).all():
            break

    # Normalize orbit trap to [0, 1]
    # Maximum possible distance is from center to corner of domain
    max_trap_dist = (2.0 - 0.5) ** 2 + 2.0 ** 2  # Distance to farthest corner
    finite_orbit = torch.where(torch.isinf(orbit_trap),
                               torch.tensor(max_trap_dist, device=device),
                               orbit_trap)
    orbit_norm = torch.sqrt(finite_orbit) / torch.sqrt(torch.tensor(max_trap_dist, device=device))

    return orbit_norm.clamp(0, 1)


def generate_julia_batch_gpu(batch_size, size=64, device='cuda',
                              max_iter=512, supersample=2, jitter=True):
    """
    Generate high-quality orbital Julia fractals with anti-aliasing

    Args:
        batch_size: Number of fractals to generate
        size: Output resolution
        device: 'cuda' or 'cpu'
        max_iter: Maximum iterations (256=fast, 512=quality, 1024=ultra)
        supersample: AA factor (1=none, 2=4xAA, 4=16xAA)
        jitter: Use stochastic jittered sampling

    Returns: (B, 3, H, W) tensor in [-1, 1]
    """
    # Generate parameters
    c_real, c_imag = generate_julia_params(batch_size, device)

    # Render at higher resolution for supersampling
    render_size = size * supersample

    # Sub-pixel jitter for better AA quality
    jitter_offset_x = 0.0
    jitter_offset_y = 0.0
    if jitter and supersample > 1:
        jitter_offset_x = (torch.rand(1, device=device).item() - 0.5) / render_size
        jitter_offset_y = (torch.rand(1, device=device).item() - 0.5) / render_size

    # Generate fractals
    batch_images = []
    for i in range(batch_size):
        # Generate orbital fractal at high resolution
        fractal = julia_gpu_kernel_orbit_trap(
            c_real[i:i+1], c_imag[i:i+1], render_size,
            max_iter=max_iter,
            jitter_x=jitter_offset_x, jitter_y=jitter_offset_y
        )

        # Orbit trap color palette - deep blues and purples
        # fractal is in [0, 1], use trigonometric functions for smooth gradients
        r = (torch.sin(fractal * 3.14159) ** 2).clamp(0, 1)
        g = (torch.sin(fractal * 3.14159 + 2.0) ** 2).clamp(0, 1)
        b = (torch.sin(fractal * 3.14159 + 4.0) ** 2).clamp(0, 1)

        rgb = torch.stack([r, g, b], dim=1)  # (1, 3, H, W)

        # Downsample with bicubic for best quality
        if supersample > 1:
            rgb = F.interpolate(rgb, size=(size, size),
                               mode='bicubic', align_corners=False)

        batch_images.append(rgb.squeeze(0))

    # Stack into batch
    batch = torch.stack(batch_images, dim=0)  # (B, 3, H, W)

    # Normalize to [-1, 1] for diffusion
    batch = batch * 2.0 - 1.0

    return batch


class StreamingJuliaDataset(Dataset):
    """
    Infinite dataset that generates orbital fractals on-the-fly
    No storage overhead, always fresh data
    """
    def __init__(self, size, img_size=64, device='cuda'):
        self.size = size
        self.img_size = img_size
        self.device = device

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return idx  # Dummy return, actual generation in collate_fn


def create_collate_fn(img_size, device):
    """Factory function to create collate_fn with proper closure"""
    def collate_fn_gpu(indices):
        """Custom collate that generates high-quality batch on GPU"""
        batch_size = len(indices)
        print(f"  Generating batch of {batch_size} orbital fractals...", flush=True)
        batch = generate_julia_batch_gpu(batch_size, img_size, device,
                                        max_iter=HPARAMS["max_iter"],
                                        supersample=HPARAMS["supersample"])
        print(f"  ✓ Batch generated", flush=True)
        return batch
    return collate_fn_gpu

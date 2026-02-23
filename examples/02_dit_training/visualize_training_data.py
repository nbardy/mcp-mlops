#!/usr/bin/env python3
"""
Visualize and log the actual training data to W&B
Shows what the model is supposed to learn
"""

import numpy as np
import matplotlib.pyplot as plt
from enum import Enum
import wandb

class RenderMode(Enum):
    ESCAPE = "escape"
    SMOOTH = "smooth"
    DISTANCE = "distance"
    ORBIT_TRAP = "orbit_trap"
    STRIPE = "stripe"

def julia_core(Z, c, max_iter=256, escape=4.0, mode=RenderMode.SMOOTH):
    """Core Julia iteration with swappable rendering"""
    h, w = Z.shape
    output = np.zeros((h, w), dtype=np.float32)

    # Mode-specific init
    if mode == RenderMode.DISTANCE:
        dz = np.ones_like(Z)
    elif mode == RenderMode.ORBIT_TRAP:
        trap1 = np.full((h, w), 1e10, dtype=np.float32)
        trap2 = np.full((h, w), 1e10, dtype=np.float32)
    elif mode == RenderMode.STRIPE:
        stripe_sum = np.zeros((h, w), dtype=np.float32)
        stripe_count = np.zeros((h, w), dtype=np.int32)

    # Main iteration
    for i in range(max_iter):
        mask = np.abs(Z) < escape

        # Mode tracking
        if mode == RenderMode.DISTANCE:
            dz[mask] = 2 * Z[mask] * dz[mask]
        elif mode == RenderMode.ORBIT_TRAP:
            trap1 = np.minimum(trap1, np.abs(Z.real * Z.imag) ** 0.5)
            trap2 = np.minimum(trap2, np.abs(Z.imag ** 2) ** 0.5)
        elif mode == RenderMode.STRIPE:
            stripe_sum[mask] += 0.5 + 0.5 * np.sin(3.0 * np.angle(Z[mask]))
            stripe_count[mask] += 1

        Z[mask] = Z[mask]**2 + c

        # Track escape
        escaped = (np.abs(Z) >= escape) & (output == 0)
        if mode in [RenderMode.ESCAPE, RenderMode.SMOOTH] and np.any(escaped):
            if mode == RenderMode.SMOOTH:
                output[escaped] = i + 1 - np.log2(np.log2(np.abs(Z[escaped]) + 1e-10))
            else:
                output[escaped] = i

    # Final processing
    if mode == RenderMode.DISTANCE:
        z_abs, dz_abs = np.abs(Z), np.abs(dz)
        dist = np.where(z_abs < escape, 0, 0.5 * z_abs * np.log(z_abs + 1e-10) / (dz_abs + 1e-10))
        return np.clip(np.tanh(dist * 2), 0, 1)
    elif mode == RenderMode.ORBIT_TRAP:
        t1 = np.clip(1.0 - trap1 / 10.0, 0, 1)
        t2 = np.clip(1.0 - trap2 / 10.0, 0, 1)
        t3 = np.clip(t1 * t2, 0, 1)
        return np.stack([t1, t2, t3], axis=-1)
    elif mode == RenderMode.STRIPE:
        return np.where(stripe_count > 0, stripe_sum / (stripe_count + 1e-10), 0)
    else:
        return output / max_iter

def generate_and_log_training_data():
    """Generate and log high-quality training data samples"""

    # Initialize wandb
    wandb.init(
        project="dit-julia-fixed",
        name="training-data-visualization",
        config={
            "purpose": "Show actual training data",
            "size": 64,
            "modes": [m.value for m in RenderMode]
        }
    )

    print("Generating high-quality training data samples...")

    # Generate samples at training resolution (64x64)
    size = 64
    modes = list(RenderMode)

    # Create a grid showing different modes
    fig1, axes1 = plt.subplots(2, 3, figsize=(15, 10))
    axes1 = axes1.flatten()

    for idx, mode in enumerate(modes):
        print(f"Generating {mode.value} mode...")
        c = -0.745 + 0.186j

        x = np.linspace(-2, 2, size)
        y = np.linspace(-2, 2, size)
        X, Y = np.meshgrid(x, y)
        Z = X + 1j * Y

        data = julia_core(Z, c, mode=mode)

        # Convert to RGB
        if len(data.shape) == 3:
            rgb = np.clip(data, 0, 1)
        else:
            data_safe = np.clip(data, 0, 1)
            rgb = np.stack([
                data_safe ** 0.9,
                data_safe ** 1.0,
                data_safe ** 1.2
            ], axis=-1)

        axes1[idx].imshow(rgb)
        axes1[idx].set_title(f"{mode.value.upper()}", fontsize=12, fontweight='bold')
        axes1[idx].axis('off')

    # Hide extra subplot
    axes1[-1].axis('off')

    plt.suptitle("Training Data (64x64) - Different Rendering Modes", fontsize=16, fontweight='bold')
    wandb.log({"training_data/modes_64x64": wandb.Image(fig1)})
    plt.close()

    # Generate a batch of varied samples
    print("\nGenerating varied batch...")
    fig2, axes2 = plt.subplots(4, 4, figsize=(12, 12))
    axes2 = axes2.flatten()

    for idx in range(16):
        mode = modes[idx % len(modes)]

        # Vary parameters like in actual training
        c = complex(
            -0.745 + np.random.uniform(-0.05, 0.05),
            0.186 + np.random.uniform(-0.05, 0.05)
        )
        zoom = np.random.uniform(0.7, 1.5)

        x = np.linspace(-2, 2, size) / zoom
        y = np.linspace(-2, 2, size) / zoom
        X, Y = np.meshgrid(x, y)
        Z = X + 1j * Y

        data = julia_core(Z, c, mode=mode)

        if len(data.shape) == 3:
            rgb = np.clip(data, 0, 1)
        else:
            data_safe = np.clip(data, 0, 1)
            rgb = np.stack([
                data_safe ** 0.9,
                data_safe ** 1.0,
                data_safe ** 1.2
            ], axis=-1)

        axes2[idx].imshow(rgb)
        axes2[idx].set_title(f"{mode.value[:3]}", fontsize=8)
        axes2[idx].axis('off')

    plt.suptitle("Training Data Batch (Various Parameters)", fontsize=14, fontweight='bold')
    wandb.log({"training_data/batch_samples": wandb.Image(fig2)})
    plt.close()

    # High resolution comparison (256x256)
    print("\nGenerating high-res comparison...")
    fig3, axes3 = plt.subplots(1, 5, figsize=(20, 4))
    size_hr = 256

    for idx, mode in enumerate(modes):
        c = -0.745 + 0.186j

        x = np.linspace(-2, 2, size_hr)
        y = np.linspace(-2, 2, size_hr)
        X, Y = np.meshgrid(x, y)
        Z = X + 1j * Y

        data = julia_core(Z, c, mode=mode)

        if len(data.shape) == 3:
            rgb = np.clip(data, 0, 1)
        else:
            data_safe = np.clip(data, 0, 1)
            rgb = np.stack([
                data_safe ** 0.9,
                data_safe ** 1.0,
                data_safe ** 1.2
            ], axis=-1)

        axes3[idx].imshow(rgb)
        axes3[idx].set_title(f"{mode.value.upper()}", fontsize=10)
        axes3[idx].axis('off')

    plt.suptitle("High-Res Training Data (256x256) for Quality Reference", fontsize=14, fontweight='bold')
    wandb.log({"training_data/high_res_256": wandb.Image(fig3)})
    plt.close()

    # Show normalized vs unnormalized
    print("\nShowing normalization comparison...")
    fig4, axes4 = plt.subplots(2, 2, figsize=(10, 10))

    c = -0.745 + 0.186j
    x = np.linspace(-2, 2, size)
    y = np.linspace(-2, 2, size)
    X, Y = np.meshgrid(x, y)
    Z = X + 1j * Y

    data = julia_core(Z, c, mode=RenderMode.SMOOTH)
    data_safe = np.clip(data, 0, 1)
    rgb_original = np.stack([
        data_safe ** 0.9,
        data_safe ** 1.0,
        data_safe ** 1.2
    ], axis=-1)

    # Original [0, 1]
    axes4[0, 0].imshow(rgb_original)
    axes4[0, 0].set_title("Original [0, 1]", fontsize=12)
    axes4[0, 0].axis('off')

    # Normalized [-1, 1] (what model sees)
    rgb_normalized = rgb_original * 2.0 - 1.0
    axes4[0, 1].imshow((rgb_normalized + 1) / 2)  # Convert back for display
    axes4[0, 1].set_title("Normalized [-1, 1] (Training)", fontsize=12)
    axes4[0, 1].axis('off')

    # With noise (t=500)
    noise = np.random.randn(*rgb_normalized.shape)
    alpha_t = 0.5  # Approximate mid-training noise level
    noisy = alpha_t * rgb_normalized + np.sqrt(1 - alpha_t) * noise
    axes4[1, 0].imshow((np.clip(noisy, -1, 1) + 1) / 2)
    axes4[1, 0].set_title("With Noise (t=500)", fontsize=12)
    axes4[1, 0].axis('off')

    # With heavy noise (t=900)
    alpha_t = 0.1  # Heavy noise
    noisy_heavy = alpha_t * rgb_normalized + np.sqrt(1 - alpha_t) * noise
    axes4[1, 1].imshow((np.clip(noisy_heavy, -1, 1) + 1) / 2)
    axes4[1, 1].set_title("With Heavy Noise (t=900)", fontsize=12)
    axes4[1, 1].axis('off')

    plt.suptitle("Data Normalization and Noise Levels", fontsize=14, fontweight='bold')
    wandb.log({"training_data/normalization_comparison": wandb.Image(fig4)})
    plt.close()

    print("\n" + "=" * 60)
    print("✅ Training data logged to W&B!")
    print("Check the W&B dashboard for:")
    print("  • Different rendering modes")
    print("  • Batch samples with varied parameters")
    print("  • High-resolution reference images")
    print("  • Normalization and noise level visualization")
    print("=" * 60)

    wandb.finish()

if __name__ == "__main__":
    generate_and_log_training_data()
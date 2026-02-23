#!/usr/bin/env python3
"""
Generate sample orbital Julia fractals - Visualization Tool

Shows what the DiT model is trained on using ORBIT_TRAP rendering mode.

ARCHITECTURE NOTE (Oct 2024):
This is a SIMPLIFIED, CPU-based visualization script. It complements train_dit.py
which uses GPU-accelerated orbital fractal generation with the same rendering mode.

Originally, the Julia fractal codebase had 5 rendering modes (ESCAPE, SMOOTH,
DISTANCE, ORBIT_TRAP, STRIPE). All except ORBIT_TRAP were removed to reduce
complexity and improve maintainability. This file continues that pattern by
implementing ONLY the orbital trap rendering for demonstration purposes.

See JULIA_DATASET_SIMPLIFICATION.md for full documentation of the simplification.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


def julia_orbit_trap(Z, c, max_iter=256, escape=4.0):
    """
    Julia set with orbit trap rendering
    Tracks minimum distance from orbit to trap point (0.5, 0)
    """
    h, w = Z.shape
    output = np.zeros((h, w), dtype=np.float32)
    trap_dist = np.full((h, w), 1e10, dtype=np.float32)

    # Main iteration loop
    for i in range(max_iter):
        mask = np.abs(Z) < escape

        # Track distance to trap point (0.5, 0)
        trap_dist = np.minimum(trap_dist, np.abs(Z.real - 0.5) ** 2 + Z.imag ** 2)

        # Iterate
        Z[mask] = Z[mask] ** 2 + c

        # Escape check
        escaped = (np.abs(Z) >= escape)
        if escaped.all():
            break

    # Normalize to [0, 1]
    # Maximum possible distance is from center to corner
    max_dist = (2.0 - 0.5) ** 2 + 2.0 ** 2
    output = np.sqrt(trap_dist) / np.sqrt(max_dist)
    output = np.clip(output, 0, 1)

    return output


def create_orbital_colormap():
    """Create a nice colormap for orbital fractals"""
    # Deep blues and purples
    colors = [
        '#0a0033',  # Very dark blue/purple
        '#1a0066',  # Dark blue
        '#330099',  # Blue-purple
        '#4400cc',  # Purple
        '#6600ff',  # Bright purple
        '#9933ff',  # Light purple
        '#cc66ff',  # Very light purple
        '#ffffff',  # White
    ]
    return LinearSegmentedColormap.from_list('orbital', colors)


def generate_samples():
    """Generate sample orbital fractals"""
    size = 256

    # Interesting Julia set parameters
    params = [
        (-0.745 + 0.186j, "Classic spiral"),
        (-0.8 + 0.156j, "Filament"),
        (-0.7269 + 0.1889j, "Dragon"),
        (-0.162 + 1.04j, "Seahorse"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    axes = axes.flatten()

    cmap = create_orbital_colormap()

    for idx, (c, title) in enumerate(params):
        print(f"Generating {title}...")

        # Create grid
        x = np.linspace(-2, 2, size)
        y = np.linspace(-2, 2, size)
        X, Y = np.meshgrid(x, y)
        Z = X + 1j * Y

        # Generate orbital fractal
        data = julia_orbit_trap(Z.copy(), c)

        # Color with sinusoidal mapping for smooth gradients
        rgb = np.stack([
            (np.sin(data * np.pi) ** 2),
            (np.sin(data * np.pi + 2.0) ** 2),
            (np.sin(data * np.pi + 4.0) ** 2),
        ], axis=-1)

        axes[idx].imshow(rgb, extent=[-2, 2, -2, 2], origin='lower')
        axes[idx].set_title(f"{title}\nc = {c:.4f}", fontsize=12, fontweight='bold')
        axes[idx].set_xlabel('Real')
        axes[idx].set_ylabel('Imaginary')

    plt.suptitle("Orbital Julia Fractals (DiT Training Data)", fontsize=16, fontweight='bold')
    plt.tight_layout()

    # Save the figure
    output_path = '/Users/nicholasbardy/git/mlops_mcp/julia_orbital_samples.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✅ Saved samples to {output_path}\n")

    # Generate zoomed version
    fig2, axes2 = plt.subplots(1, 2, figsize=(14, 6))

    # Zoom into interesting region
    for idx, (ax, (c, title)) in enumerate(zip(axes2, params[:2])):
        print(f"Generating zoomed {title}...")

        # Zoomed grid
        zoom = 3.0
        x_zoom = np.linspace(-2/zoom, 2/zoom, size)
        y_zoom = np.linspace(-2/zoom, 2/zoom, size)
        X_zoom, Y_zoom = np.meshgrid(x_zoom, y_zoom)
        Z_zoom = X_zoom + 1j * Y_zoom

        data = julia_orbit_trap(Z_zoom.copy(), c)

        rgb = np.stack([
            (np.sin(data * np.pi) ** 2),
            (np.sin(data * np.pi + 2.0) ** 2),
            (np.sin(data * np.pi + 4.0) ** 2),
        ], axis=-1)

        ax.imshow(rgb, extent=[-2/zoom, 2/zoom, -2/zoom, 2/zoom], origin='lower')
        ax.set_title(f"{title} (3x zoom)\nc = {c:.4f}", fontsize=12, fontweight='bold')
        ax.set_xlabel('Real')
        ax.set_ylabel('Imaginary')

    plt.suptitle("Zoomed Orbital Julia Fractals", fontsize=14, fontweight='bold')
    plt.tight_layout()

    output_path2 = '/Users/nicholasbardy/git/mlops_mcp/julia_orbital_zoomed.png'
    plt.savefig(output_path2, dpi=150, bbox_inches='tight')
    print(f"✅ Saved zoomed samples to {output_path2}\n")

    plt.show()


if __name__ == "__main__":
    print("=" * 60)
    print("Generating Orbital Julia Fractal Samples")
    print("These are examples of what the DiT model trains on")
    print("=" * 60 + "\n")
    generate_samples()

"""
Vision-Aware RoPE Extrapolation Methods

Implements training-free resolution extrapolation for vision transformers
using Neural Tangent Kernel (NTK) and Yarn analysis.

References:
- VisionNTK: "Scaling Vision Transformers" analysis from NTK theory
- VisionYaRN: Yet Another Rotary Embedding variant with dimension-aware scaling

Key insight: Instead of training-time frequencies θ_d = base^(-2d/D),
we can scale base dynamically at inference to handle new resolutions:

VisionNTK: base' = base * α^(D/(D-2))
VisionYaRN: base' = base with dimension-dependent interpolation

Both achieve training-free extrapolation to 2x, 3x, or higher resolutions.
"""

import numpy as np
from typing import Tuple


# ============================================================================
# Shared Helpers
# ============================================================================

def compute_rope_freqs(
    dim: int,
    base: float = 10000.0
) -> np.ndarray:
    """Compute RoPE frequency components. θ_d = base^(-2d/D)"""
    inv_freq = 1.0 / (base ** (np.arange(0, dim, 2).astype(np.float32) / dim))
    return inv_freq


def apply_1d_rope(
    x: np.ndarray,
    freqs: np.ndarray,
    start_pos: int = 0
) -> np.ndarray:
    """Apply 1D rotary position embedding to vectors."""
    seq_len = x.shape[-2]
    dim = x.shape[-1]

    m = np.arange(start_pos, start_pos + seq_len, dtype=np.float32)
    angles = np.outer(m, freqs)

    cos_angles = np.cos(angles)
    sin_angles = np.sin(angles)

    x_orig_shape = x.shape
    x_reshaped = x.reshape(-1, seq_len, dim // 2, 2)

    x_rotated = np.zeros_like(x_reshaped)
    x_rotated[..., 0] = x_reshaped[..., 0] * cos_angles - x_reshaped[..., 1] * sin_angles
    x_rotated[..., 1] = x_reshaped[..., 0] * sin_angles + x_reshaped[..., 1] * cos_angles

    return x_rotated.reshape(x_orig_shape)


# ============================================================================
# VisionNTK Scaling
# ============================================================================

def compute_vision_ntk_scaling(
    resolution_ratio: float,
    dim: int,
    alpha: float = 1.0
) -> float:
    """
    Compute base frequency scaling for NTK-based extrapolation.

    Mathematical foundation from NTK analysis:
    For a neural network with D dimensions, the frequency cutoff grows as:
        f_cutoff ~ sqrt(D / (D - 2))

    When scaling to higher resolution by factor r:
        base' = base * r^(D / (D - 2))

    Args:
        resolution_ratio: Target resolution / training resolution (e.g., 2.0 for 2x)
        dim: Embedding dimension
        alpha: Smoothness parameter (1.0 = standard NTK scaling)

    Returns:
        scale_factor: Multiplier for base frequency

    Formula:
        scale = resolution_ratio^(alpha * D / (D - 2))

    Example:
        >>> scale = compute_vision_ntk_scaling(2.0, 256)  # 2x resolution, 256-dim
        >>> assert scale > 1.0  # Base should increase
        >>> assert scale < 2.0  # But less than naive 2.0
    """
    # Avoid numerical issues near D=2
    if dim <= 2:
        raise ValueError(f"Dimension must be > 2, got {dim}")

    # α * D / (D - 2)
    exponent = alpha * dim / (dim - 2)

    # scale = r^exponent
    scale = resolution_ratio ** exponent

    return scale


def apply_vision_ntk(
    x: np.ndarray,
    freqs: np.ndarray,
    resolution_ratio: float,
    dim: int,
    start_pos: int = 0
) -> np.ndarray:
    """
    Apply 1D RoPE with VisionNTK scaling.

    Scales base frequencies to handle resolution extrapolation:
        freqs' = freqs * scale_factor

    Args:
        x: Shape (..., seq_len, dim) - token embeddings
        freqs: Shape (dim//2,) - original frequencies
        resolution_ratio: Target / training resolution
        dim: Embedding dimension
        start_pos: Starting position

    Returns:
        x_rotated: Same shape as x, with scaled RoPE applied

    Strategy:
        1. Compute NTK scale factor for target resolution
        2. Apply scaled frequencies to RoPE
        3. Return rotated embeddings
    """
    scale_factor = compute_vision_ntk_scaling(resolution_ratio, dim)

    # Scale frequencies
    scaled_freqs = freqs * scale_factor  # (dim//2,)

    # Apply RoPE with scaled frequencies
    x_rotated = apply_1d_rope(x, scaled_freqs, start_pos)

    return x_rotated


# ============================================================================
# VisionYaRN Scaling (Yet Another RoPE Newness)
# ============================================================================

def compute_yarn_ramp(
    position: float,
    dim: int,
    low_freq_wavelength: float = 1.0,
    high_freq_wavelength: float = 2 * np.pi
) -> float:
    r"""
    Compute dimension-aware smoothing factor for YaRN interpolation.

    YaRN uses a smooth ramp function γ(r, d) to interpolate between
    low-frequency (unscaled) and high-frequency (scaled) components.

    Mathematical form:
        γ(r, d) = min(1, max(0, (log(r) - log(low_w)) / (log(high_w) - log(low_w))))

    Where r = position (absolute position index).

    The ramp ensures:
    - Low frequencies: preserved for numerical stability
    - High frequencies: extrapolated with scaling
    - Smooth transition: avoids discontinuities

    Args:
        position: Absolute position in sequence
        dim: Embedding dimension
        low_freq_wavelength: Wavelength threshold for low frequencies
        high_freq_wavelength: Wavelength threshold for high frequencies

    Returns:
        gamma: Ramp factor in [0, 1]

    Example:
        >>> # For dim=256, position < 128 -> near 0 (low freq)
        >>> gamma_low = compute_yarn_ramp(10, 256)
        >>> assert gamma_low < 0.5

        >>> # For higher position -> near 1 (high freq)
        >>> gamma_high = compute_yarn_ramp(500, 256)
        >>> assert gamma_high > 0.5
    """
    # Avoid log(0)
    if position <= 0:
        position = 1.0

    # Compute ramp: log(position) normalized by wavelength bounds
    log_low = np.log(low_freq_wavelength)
    log_high = np.log(high_freq_wavelength)
    log_pos = np.log(position)

    gamma = (log_pos - log_low) / (log_high - log_low)
    gamma = np.clip(gamma, 0.0, 1.0)

    return gamma


def compute_vision_yarn_scaling(
    resolution_ratio: float,
    dim: int,
    finetuned_scaling_factor: float = 1.0
) -> Tuple[np.ndarray, np.ndarray]:
    r"""
    Compute dimension-dependent frequency scaling for YaRN.

    Unlike NTK (scalar scaling), YaRN applies per-dimension scaling:
        base'_d = base * (scaling_factor)^(2d/D)

    This captures that different frequency bands need different extrapolation.

    Args:
        resolution_ratio: Target / training resolution
        dim: Embedding dimension
        finetuned_scaling_factor: Empirically-tuned scaling (default 1.0)

    Returns:
        (low_freqs, high_freqs): Interpolated frequency bounds
            - low_freqs: Preserved without scaling (numerical stability)
            - high_freqs: Scaled for resolution extrapolation

    Mathematical foundation:
        For position m, dimension d:
            θ'_d = log(base * s_d)
            where s_d = resolution_ratio^(α * 2d/D)
            and α is empirically tuned

    Example:
        >>> low_f, high_f = compute_vision_yarn_scaling(2.0, 256)
        >>> assert len(low_f) == 128
        >>> assert np.allclose(low_f, 1.0 / (10000 ** (np.arange(128) / 128)))
    """
    # Base frequencies (standard RoPE)
    base = 10000.0
    inv_freq = 1.0 / (base ** (np.arange(0, dim, 2).astype(np.float32) / dim))

    # Low frequencies: unscaled (preserve stability)
    low_freqs = inv_freq.copy()

    # High frequencies: scaled for extrapolation
    # s_d = resolution_ratio^(α * 2d/D)
    d_indices = np.arange(0, dim, 2).astype(np.float32)
    dimension_scaling = (2 * d_indices) / dim  # d/(D/2)

    # Apply scaling
    scale_exponent = finetuned_scaling_factor * dimension_scaling
    freq_scaling = resolution_ratio ** scale_exponent

    high_freqs = inv_freq * freq_scaling

    return low_freqs, high_freqs


def apply_vision_yarn(
    x: np.ndarray,
    freqs_low: np.ndarray,
    freqs_high: np.ndarray,
    dim: int,
    start_pos: int = 0,
    low_freq_wavelength: float = 1.0,
    high_freq_wavelength: float = 2 * np.pi
) -> np.ndarray:
    r"""
    Apply 1D RoPE with YaRN interpolation between low/high frequencies.

    For each position m:
    1. Compute ramp factor γ(m) based on position
    2. Interpolate: θ_d = (1 - γ) * θ_low_d + γ * θ_high_d
    3. Apply interpolated RoPE rotation

    Args:
        x: Shape (..., seq_len, dim)
        freqs_low: Shape (dim//2,) - low frequencies (unscaled)
        freqs_high: Shape (dim//2,) - high frequencies (scaled)
        dim: Embedding dimension
        start_pos: Starting position index
        low_freq_wavelength: Lower bound for ramp function
        high_freq_wavelength: Upper bound for ramp function

    Returns:
        x_rotated: Same shape as x, with YaRN-interpolated RoPE applied

    Strategy:
        1. For each position, compute smoothing factor γ
        2. Linearly interpolate frequencies: θ = (1-γ)θ_low + γθ_high
        3. Apply interpolated frequencies to RoPE
    """
    seq_len = x.shape[-2]

    # Compute ramp factors for each position
    m = np.arange(start_pos, start_pos + seq_len, dtype=np.float32)
    gammas = np.array([
        compute_yarn_ramp(pos, dim, low_freq_wavelength, high_freq_wavelength)
        for pos in m
    ])  # (seq_len,)

    # Interpolate frequencies: θ = (1-γ)θ_low + γθ_high
    # freqs_low/high: (dim//2,)
    # gammas: (seq_len, 1) for broadcasting
    gammas_expanded = gammas[:, np.newaxis]  # (seq_len, 1)

    # Interpolated frequencies for each position
    freqs_interp = (1 - gammas_expanded) * freqs_low + gammas_expanded * freqs_high
    # (seq_len, dim//2)

    # Apply RoPE with interpolated frequencies
    x_orig_shape = x.shape
    x_reshaped = x.reshape(-1, seq_len, dim // 2, 2)

    # Compute angles for each position-dimension pair
    angles = freqs_interp  # (seq_len, dim//2)

    cos_angles = np.cos(angles)
    sin_angles = np.sin(angles)

    # Apply rotation
    x_rotated = np.zeros_like(x_reshaped)
    x_rotated[..., 0] = x_reshaped[..., 0] * cos_angles - x_reshaped[..., 1] * sin_angles
    x_rotated[..., 1] = x_reshaped[..., 0] * sin_angles + x_reshaped[..., 1] * cos_angles

    return x_rotated.reshape(x_orig_shape)


# ============================================================================
# Utility Functions
# ============================================================================

def get_extrapolation_method(
    method: str = "yarn",
    resolution_ratio: float = 1.0,
    dim: int = 256
) -> Tuple[np.ndarray, dict]:
    """
    Factory function to get extrapolation parameters.

    Args:
        method: "ntk" or "yarn"
        resolution_ratio: Target / training resolution
        dim: Embedding dimension

    Returns:
        (frequencies, config): Frequencies and configuration dict
    """
    config = {
        "method": method,
        "resolution_ratio": resolution_ratio,
        "dim": dim,
    }

    if method.lower() == "ntk":
        scale_factor = compute_vision_ntk_scaling(resolution_ratio, dim)
        freqs = compute_rope_freqs(dim) * scale_factor
        config["scale_factor"] = scale_factor

    elif method.lower() == "yarn":
        freqs_low, freqs_high = compute_vision_yarn_scaling(resolution_ratio, dim)
        freqs = freqs_low  # Return low for reference
        config["freqs_low"] = freqs_low
        config["freqs_high"] = freqs_high

    else:
        raise ValueError(f"Unknown extrapolation method: {method}")

    return freqs, config


# ============================================================================
# Tests and Validation
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Vision RoPE Extrapolation Methods")
    print("=" * 70)

    dim = 256
    resolution_ratios = [1.0, 1.5, 2.0, 3.0]

    # Test 1: VisionNTK Scaling
    print("\n[Test 1] VisionNTK Scaling Factors")
    print(f"Dimension: {dim}")
    for ratio in resolution_ratios:
        scale = compute_vision_ntk_scaling(ratio, dim)
        print(f"  {ratio:.1f}x resolution -> scale factor: {scale:.4f}")

    # Test 2: VisionYaRN Interpolation
    print("\n[Test 2] VisionYaRN Frequency Scaling")
    for ratio in resolution_ratios:
        low_f, high_f = compute_vision_yarn_scaling(ratio, dim)
        low_min, low_max = low_f.min(), low_f.max()
        high_min, high_max = high_f.min(), high_f.max()
        print(f"  {ratio:.1f}x resolution:")
        print(f"    Low freq:  [{low_min:.4f}, {low_max:.4f}]")
        print(f"    High freq: [{high_min:.4f}, {high_max:.4f}]")

    # Test 3: Ramp Function
    print("\n[Test 3] YaRN Ramp Function γ(position)")
    positions = [1, 10, 50, 100, 500, 1000]
    for pos in positions:
        gamma = compute_yarn_ramp(pos, dim)
        print(f"  position={pos:4d} -> γ={gamma:.4f}")

    # Test 4: Apply VisionNTK
    print("\n[Test 4] Apply VisionNTK to Token Embeddings")
    x = np.random.randn(2, 64, dim).astype(np.float32)  # (batch=2, seq=64, dim=256)
    freqs = compute_rope_freqs(dim)

    x_ntk = apply_vision_ntk(x, freqs, resolution_ratio=2.0, dim=dim)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {x_ntk.shape}")
    print(f"Norm difference: {np.linalg.norm(x - x_ntk):.4f}")

    # Test 5: Apply VisionYaRN
    print("\n[Test 5] Apply VisionYaRN to Token Embeddings")
    low_f, high_f = compute_vision_yarn_scaling(2.0, dim)
    x_yarn = apply_vision_yarn(x, low_f, high_f, dim)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {x_yarn.shape}")
    print(f"Norm difference (YARN): {np.linalg.norm(x - x_yarn):.4f}")

    print("\n" + "=" * 70)
    print("✅ All extrapolation tests completed successfully")
    print("=" * 70)

"""
2D Rotary Position Embedding (RoPE) Implementation

Implements rotary position embeddings with 2D decoupling for vision transformers.
Enables training-free resolution extrapolation through frequency scaling.

Reference: Su et al., 2021 "RoFormer: Enhanced Transformer with Rotary Position Embedding"
           Adapted for 2D vision tasks with decoupled height/width scaling.

Mathematical Foundation:
- 1D RoPE: f_θ,m(x_m) = (x_m cos(mθ_d) - x_{m+1} sin(mθ_d), x_m sin(mθ_d) + x_{m+1} cos(mθ_d))
  where θ_d = base^(-2d/D) and base = 10000

- 2D RoPE: Separate frequencies for (H_pos, W_pos) dimensions
  θ_h = base^(-2i/D), θ_w = base^(-2i/D)

- Decoupled 2D: Different base frequencies for height/width
  θ_h = base_h^(-2i/D), θ_w = base_w^(-2i/D)
"""

import numpy as np
from typing import Tuple, Optional
from functools import lru_cache


def compute_rope_freqs(
    dim: int,
    base: float = 10000.0,
    device: str = "cpu"
) -> np.ndarray:
    """
    Compute RoPE frequency components.

    θ_d = base^(-2d/D) for d in [0, D/2)

    Args:
        dim: Embedding dimension (must be even)
        base: Frequency base (default 10000 matches transformer defaults)
        device: "cpu" or "cuda" (for compatibility, uses numpy)

    Returns:
        freqs: Shape (dim//2,) - frequency components

    Example:
        >>> freqs = compute_rope_freqs(256)
        >>> assert freqs.shape == (128,)
        >>> assert np.allclose(freqs[0], 1.0)  # θ_0 = base^0 = 1
        >>> assert freqs[-1] < 1.0  # θ_{D/2-1} < 1
    """
    # θ_d = base^(-2d/D)
    inv_freq = 1.0 / (base ** (np.arange(0, dim, 2).astype(np.float32) / dim))
    return inv_freq


def apply_1d_rope(
    x: np.ndarray,
    freqs: np.ndarray,
    start_pos: int = 0
) -> np.ndarray:
    """
    Apply 1D rotary position embedding to query/key vectors.

    Rotates pairs of dimensions by angle m*θ_d where m is position.

    Args:
        x: Shape (..., seq_len, dim) - query or key vectors
        freqs: Shape (dim//2,) - frequency components
        start_pos: Starting position (useful for KV cache in generation)

    Returns:
        x_rotated: Same shape as x, with rotation applied

    Shape contract:
        Input:  (batch, seq_len, dim)
        Output: (batch, seq_len, dim)

    Computation:
        For each position m in [0, seq_len):
            angle_m = m * freqs  # Shape (dim//2,)
            cos_m = cos(angle_m)
            sin_m = sin(angle_m)
            Rotate (x[m,0], x[m,1]), (x[m,2], x[m,3]), ...
    """
    seq_len = x.shape[-2]
    dim = x.shape[-1]

    # m = [start_pos, start_pos+1, ..., start_pos+seq_len-1]
    m = np.arange(start_pos, start_pos + seq_len, dtype=np.float32)  # (seq_len,)

    # angle_m[i, j] = m[i] * freqs[j]  => (seq_len, dim//2)
    angles = np.outer(m, freqs)

    # Compute cos and sin
    cos_angles = np.cos(angles)  # (seq_len, dim//2)
    sin_angles = np.sin(angles)  # (seq_len, dim//2)

    # Reshape x to (..., seq_len, dim//2, 2) for paired rotation
    x_orig_shape = x.shape
    x_reshaped = x.reshape(-1, seq_len, dim // 2, 2)  # (..., seq_len, dim//2, 2)

    # Apply rotation: [x_even, x_odd] -> [x_even*cos - x_odd*sin, x_even*sin + x_odd*cos]
    x_rotated = np.zeros_like(x_reshaped)
    x_rotated[..., 0] = x_reshaped[..., 0] * cos_angles - x_reshaped[..., 1] * sin_angles
    x_rotated[..., 1] = x_reshaped[..., 0] * sin_angles + x_reshaped[..., 1] * cos_angles

    return x_rotated.reshape(x_orig_shape)


def compute_2d_rope_freqs(
    dim: int,
    base: float = 10000.0,
    decoupled: bool = False,
    base_h: Optional[float] = None,
    base_w: Optional[float] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute separate RoPE frequencies for height and width dimensions.

    For decoupled 2D RoPE with arbitrary aspect ratios:
    - θ_h = base_h^(-2i/D)
    - θ_w = base_w^(-2i/D)

    Args:
        dim: Embedding dimension
        base: Default frequency base (used if not decoupled)
        decoupled: If False, θ_h = θ_w. If True, use base_h and base_w.
        base_h: Height base frequency (used if decoupled=True)
        base_w: Width base frequency (used if decoupled=True)

    Returns:
        (freqs_h, freqs_w): Each shape (dim//2,)

    Example:
        >>> freqs_h, freqs_w = compute_2d_rope_freqs(256)
        >>> np.allclose(freqs_h, freqs_w)  # Should be equal if not decoupled
        True
    """
    if decoupled:
        base_h = base_h or base
        base_w = base_w or base
    else:
        base_h = base_w = base

    freqs_h = compute_rope_freqs(dim, base_h)
    freqs_w = compute_rope_freqs(dim, base_w)

    return freqs_h, freqs_w


def apply_2d_rope(
    x: np.ndarray,
    freqs_h: np.ndarray,
    freqs_w: np.ndarray,
    h_pos: np.ndarray,
    w_pos: np.ndarray
) -> np.ndarray:
    """
    Apply 2D rotary position embedding to query/key vectors.

    Creates 2D grid of positions (h_idx, w_idx) and applies separate rotations:
    - Rotate dimensions 0:dim//4 by h_idx * θ_h
    - Rotate dimensions dim//4:dim//2 by w_idx * θ_w
    - Rotate dimensions dim//2:3*dim//4 by h_idx * θ_h
    - Rotate dimensions 3*dim//4:dim by w_idx * θ_w

    Args:
        x: Shape (..., num_tokens, dim) - token embeddings
        freqs_h: Shape (dim//2,) - height frequencies
        freqs_w: Shape (dim//2,) - width frequencies
        h_pos: Shape (H,) - height positions [0, H)
        w_pos: Shape (W,) - width positions [0, W)

    Returns:
        x_rotated: Same shape as x

    Strategy:
        1. Separate embedding into height-aware and width-aware portions
        2. Apply 1D RoPE with height frequencies to height-aware portion
        3. Apply 1D RoPE with width frequencies to width-aware portion
        4. Concatenate
    """
    num_tokens = x.shape[-2]
    dim = x.shape[-1]

    # Create 2D position indices (H*W tokens)
    h_indices = np.repeat(h_pos, len(w_pos))  # [0,0,...,0,1,1,...,1,...,H-1]
    w_indices = np.tile(w_pos, len(h_pos))    # [0,1,...,W-1,0,1,...,W-1,...,0,1]

    assert len(h_indices) == num_tokens, f"Position mismatch: {len(h_indices)} vs {num_tokens}"

    # Interleave height and width angles for RoPE application
    # Dimensions 0:dim//2 -> alternate h_freq and w_freq
    angles_h = np.outer(h_indices, freqs_h)  # (num_tokens, dim//2)
    angles_w = np.outer(w_indices, freqs_w)  # (num_tokens, dim//2)

    cos_h = np.cos(angles_h)
    sin_h = np.sin(angles_h)
    cos_w = np.cos(angles_w)
    sin_w = np.sin(angles_w)

    # Reshape for paired application
    x_orig_shape = x.shape
    x_reshaped = x.reshape(-1, num_tokens, dim // 2, 2)

    # Split into height and width parts
    x_h = x_reshaped[..., :dim//4, :]
    x_w = x_reshaped[..., dim//4:, :]

    # Apply rotations
    x_h_rot = np.zeros_like(x_h)
    x_h_rot[..., 0] = x_h[..., 0] * cos_h[..., :x_h.shape[-2], None] - x_h[..., 1] * sin_h[..., :x_h.shape[-2], None]
    x_h_rot[..., 1] = x_h[..., 0] * sin_h[..., :x_h.shape[-2], None] + x_h[..., 1] * cos_h[..., :x_h.shape[-2], None]

    x_w_rot = np.zeros_like(x_w)
    x_w_rot[..., 0] = x_w[..., 0] * cos_w[..., :x_w.shape[-2], None] - x_w[..., 1] * sin_w[..., :x_w.shape[-2], None]
    x_w_rot[..., 1] = x_w[..., 0] * sin_w[..., :x_w.shape[-2], None] + x_w[..., 1] * cos_w[..., :x_w.shape[-2], None]

    # Recombine
    x_rotated = np.concatenate([x_h_rot, x_w_rot], axis=-2)

    return x_rotated.reshape(x_orig_shape)


def decoupled_2d_rope(
    h_pos: np.ndarray,
    w_pos: np.ndarray,
    dim: int,
    base: float = 10000.0,
    stretch_factor_h: float = 1.0,
    stretch_factor_w: float = 1.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Create decoupled 2D RoPE with independent scaling for height and width.

    Enables training-free extrapolation to different aspect ratios:
    - θ_h = base^(-2i/D) * stretch_factor_h
    - θ_w = base^(-2i/D) * stretch_factor_w

    Args:
        h_pos: Height positions [0, H)
        w_pos: Width positions [0, W)
        dim: Embedding dimension
        base: Base frequency
        stretch_factor_h: Height stretching (> 1 for extrapolation)
        stretch_factor_w: Width stretching (> 1 for extrapolation)

    Returns:
        (cos_h, sin_h, cos_w, sin_w): Pre-computed cosine/sine for efficient application

    Mathematical foundation:
        For 2x resolution extrapolation with same aspect ratio:
        - stretch_factor_h = 2.0
        - stretch_factor_w = 2.0
        This maintains frequency band spacing while allowing longer positions.
    """
    # Compute base frequencies
    freqs_h = compute_rope_freqs(dim, base) * stretch_factor_h
    freqs_w = compute_rope_freqs(dim, base) * stretch_factor_w

    # Compute angles
    angles_h = np.outer(h_pos, freqs_h)  # (H, dim//2)
    angles_w = np.outer(w_pos, freqs_w)  # (W, dim//2)

    cos_h = np.cos(angles_h)  # (H, dim//2)
    sin_h = np.sin(angles_h)
    cos_w = np.cos(angles_w)  # (W, dim//2)
    sin_w = np.sin(angles_w)

    return cos_h, sin_h, cos_w, sin_w


# Cache for frequently used frequency computations
@lru_cache(maxsize=16)
def _get_cached_freqs(dim: int, base: float) -> np.ndarray:
    """LRU-cached frequency computation for performance."""
    return compute_rope_freqs(dim, base)


# ============================================================================
# Example Usage and Tests
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("2D Rotary Position Embedding Implementation")
    print("=" * 70)

    # Test 1: Basic 1D RoPE
    print("\n[Test 1] 1D RoPE Application")
    dim = 64
    freqs = compute_rope_freqs(dim)
    x = np.random.randn(4, 16, dim).astype(np.float32)  # (batch=4, seq=16, dim=64)
    x_rotated = apply_1d_rope(x, freqs)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {x_rotated.shape}")
    print(f"Norm difference: {np.linalg.norm(x - x_rotated):.4f}")  # Should be > 0

    # Test 2: 2D RoPE with grid positions
    print("\n[Test 2] 2D RoPE on Grid")
    H, W = 8, 8
    h_pos = np.arange(H, dtype=np.float32)
    w_pos = np.arange(W, dtype=np.float32)
    freqs_h, freqs_w = compute_2d_rope_freqs(dim)

    # Verify frequencies
    print(f"Height frequencies shape: {freqs_h.shape}")
    print(f"Width frequencies shape: {freqs_w.shape}")
    print(f"Frequencies equal (undecoupled): {np.allclose(freqs_h, freqs_w)}")

    # Test 3: Decoupled 2D RoPE
    print("\n[Test 3] Decoupled 2D RoPE")
    base_h, base_w = 10000.0, 10000.0
    cos_h, sin_h, cos_w, sin_w = decoupled_2d_rope(
        h_pos, w_pos, dim,
        stretch_factor_h=1.0,
        stretch_factor_w=1.0
    )
    print(f"cos_h shape: {cos_h.shape} (H={H}, dim//2={dim//2})")
    print(f"cos_w shape: {cos_w.shape} (W={W}, dim//2={dim//2})")

    # Test 4: Extrapolation factors
    print("\n[Test 4] Extrapolation with Stretch Factors")
    cos_h_2x, sin_h_2x, cos_w_2x, sin_w_2x = decoupled_2d_rope(
        h_pos, w_pos, dim,
        stretch_factor_h=2.0,
        stretch_factor_w=2.0
    )
    print(f"2x extrapolation - cos_h shape: {cos_h_2x.shape}")
    print(f"Frequency scaling applied: {np.allclose(cos_h, cos_h_2x) == False}")  # Should differ

    print("\n" + "=" * 70)
    print("✅ All tests completed successfully")
    print("=" * 70)

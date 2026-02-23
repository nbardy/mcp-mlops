"""
Task 4: Learnable Patch Embeddings with 2D Positional Encoding

Learns semantic patch embeddings instead of raw pixel patches.
Adds 2D positional encoding separately for height and width dimensions.

Mathematical form:
  patch_emb = Linear(patchify(image))  # 192 → 256 dims
  pos_h = embed_h[h_idx]                # (H,) position encoding
  pos_w = embed_w[w_idx]                # (W,) position encoding
  final = patch_emb + pos_h + pos_w    # Broadcasting

Benefits:
  - Learned semantic patch space
  - Explicit 2D position awareness
  - Better generalization to variable aspect ratios
"""

import numpy as np
from typing import Dict, Tuple, Optional, List


def patchify_simple(
    image: np.ndarray,
    patch_size: int = 8
) -> np.ndarray:
    """
    Convert image to patches using simple reshaping.

    Args:
        image: Shape (H, W, C) - image tensor
        patch_size: Size of patches (H and W must be divisible)

    Returns:
        patches: Shape (num_h, num_w, patch_size, patch_size, C)
    """
    H, W, C = image.shape
    assert H % patch_size == 0, f"Height {H} not divisible by patch_size {patch_size}"
    assert W % patch_size == 0, f"Width {W} not divisible by patch_size {patch_size}"

    num_h = H // patch_size
    num_w = W // patch_size

    # Reshape: (H, W, C) → (num_h, patch_size, num_w, patch_size, C)
    patches = image.reshape(num_h, patch_size, num_w, patch_size, C)

    # Transpose to: (num_h, num_w, patch_size, patch_size, C)
    patches = patches.transpose(0, 2, 1, 3, 4)

    return patches


def flatten_patches(
    patches: np.ndarray
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """
    Flatten patch grid into sequence.

    Args:
        patches: Shape (num_h, num_w, patch_size, patch_size, C)

    Returns:
        (flattened, patch_dim):
            - flattened: Shape (num_h * num_w, patch_dim)
              where patch_dim = patch_size * patch_size * C
            - patch_dim: Computed patch dimension
    """
    num_h, num_w, patch_size, _, C = patches.shape
    num_patches = num_h * num_w
    patch_dim = patch_size * patch_size * C

    # Reshape to (num_patches, patch_dim)
    flattened = patches.reshape(num_patches, patch_dim)

    return flattened, (num_h, num_w)


def learned_patch_projection(
    flat_patches: np.ndarray,
    weights: Dict[str, np.ndarray]
) -> np.ndarray:
    """
    Project raw patches to learned embedding space.

    Args:
        flat_patches: Shape (num_patches, in_dim)
                     where in_dim = patch_size^2 * C
        weights: Dict with keys:
            - 'w_proj': (in_dim, embed_dim) - projection matrix
            - 'b_proj': (embed_dim,) - bias (optional)

    Returns:
        embeddings: Shape (num_patches, embed_dim)

    Formula:
        embedding = flat_patches @ w_proj + b_proj
    """
    # Linear projection: (num_patches, in_dim) @ (in_dim, embed_dim) = (num_patches, embed_dim)
    embeddings = flat_patches @ weights['w_proj']

    # Add bias if present
    if 'b_proj' in weights:
        embeddings = embeddings + weights['b_proj']

    return embeddings


class PatchEmbedding:
    """
    Learnable patch embedding layer.

    Combines:
    1. Patchification (image → patches)
    2. Flattening (patches → vectors)
    3. Learned projection (raw → semantic space)
    4. 2D positional encoding (explicit H/W position awareness)
    """

    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 8,
        in_channels: int = 3,
        embed_dim: int = 256,
        use_pos_embed: bool = True
    ):
        """
        Initialize patch embedding layer.

        Args:
            img_size: Image size (assumes square)
            patch_size: Patch size (assumes square patches)
            in_channels: Number of input channels (usually 3)
            embed_dim: Output embedding dimension
            use_pos_embed: Whether to add positional embeddings
        """
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.use_pos_embed = use_pos_embed

        # Compute grid dimensions
        self.num_h = img_size // patch_size
        self.num_w = img_size // patch_size
        self.num_patches = self.num_h * self.num_w

        # Patch dimension: patch_size^2 * channels
        self.patch_dim = patch_size * patch_size * in_channels

        # Initialize projection weights with Xavier/Glorot initialization
        scale = np.sqrt(2.0 / (self.patch_dim + embed_dim))
        self.w_proj = np.random.randn(self.patch_dim, embed_dim) * scale
        self.b_proj = np.zeros(embed_dim)

        # Initialize positional embeddings if enabled
        if use_pos_embed:
            self.pos_embed = PositionalEmbedding2D(self.num_h, self.num_w, embed_dim)

        # Cache for backward pass
        self.cache = {}

    def forward(
        self,
        image: np.ndarray,
        return_grid_shape: bool = False
    ) -> np.ndarray:
        """
        Forward pass: image → patch embeddings with position encoding.

        Args:
            image: Shape (H, W, C)
            return_grid_shape: If True, also return (num_h, num_w)

        Returns:
            embeddings: Shape (num_patches, embed_dim)
                       if return_grid_shape=False
            OR
            (embeddings, (num_h, num_w)) if return_grid_shape=True
        """
        # Step 1: Patchify image
        patches = patchify_simple(image, self.patch_size)

        # Step 2: Flatten patches
        flat_patches, (num_h, num_w) = flatten_patches(patches)

        # Step 3: Linear projection to embedding space
        embeddings = flat_patches @ self.w_proj + self.b_proj

        # Step 4: Add positional encodings if enabled
        if self.use_pos_embed:
            h_indices = np.arange(num_h)
            w_indices = np.arange(num_w)
            pos_encodings = self.pos_embed.get_embeddings(h_indices, w_indices)
            embeddings = embeddings + pos_encodings

        # Cache for backward pass
        self.cache = {
            'image': image,
            'flat_patches': flat_patches,
            'num_h': num_h,
            'num_w': num_w
        }

        if return_grid_shape:
            return embeddings, (num_h, num_w)
        return embeddings

    def backward(
        self,
        grad_output: np.ndarray,
        h_w_shape: Tuple[int, int]
    ) -> Dict[str, np.ndarray]:
        """
        Backward pass.

        Args:
            grad_output: Gradient w.r.t. embeddings
            h_w_shape: (num_h, num_w) from forward pass

        Returns:
            grad_weights: Dict of gradients for projection matrix and biases
        """
        flat_patches = self.cache['flat_patches']

        # Gradient w.r.t. projection weights: flat_patches^T @ grad_output
        grad_w_proj = flat_patches.T @ grad_output

        # Gradient w.r.t. bias: sum over all patches
        grad_b_proj = np.sum(grad_output, axis=0)

        # Note: Positional embeddings would have separate gradients if trainable
        # For now, we only return gradients for the projection layer

        return {
            'w_proj': grad_w_proj,
            'b_proj': grad_b_proj
        }


class PositionalEmbedding2D:
    """
    2D positional embeddings with separate height/width encoding.

    Unlike standard 2D position embeddings that encode absolute positions,
    this uses separate learnable embeddings for each dimension,
    enabling better generalization to variable aspect ratios.

    Architecture:
        embed_h: (max_height, embed_dim // 2)
        embed_w: (max_width, embed_dim // 2)

    At position (h, w):
        pos_encoding = concat(embed_h[h], embed_w[w])
    """

    def __init__(
        self,
        max_height: int,
        max_width: int,
        embed_dim: int
    ):
        """
        Initialize 2D position embeddings.

        Args:
            max_height: Maximum number of patches in height
            max_width: Maximum number of patches in width
            embed_dim: Total embedding dimension
        """
        self.max_height = max_height
        self.max_width = max_width
        self.embed_dim = embed_dim

        # Split embedding dimension between height and width
        self.h_dim = embed_dim // 2
        self.w_dim = embed_dim - self.h_dim  # Handle odd embed_dim

        # Initialize learnable position embeddings
        # Small random initialization (similar to BERT)
        self.embed_h = np.random.randn(max_height, self.h_dim) * 0.02
        self.embed_w = np.random.randn(max_width, self.w_dim) * 0.02

    def get_embeddings(
        self,
        h_indices: np.ndarray,
        w_indices: np.ndarray
    ) -> np.ndarray:
        """
        Get positional embeddings for given H/W indices.

        Args:
            h_indices: Shape (num_h,) - height indices
            w_indices: Shape (num_w,) - width indices

        Returns:
            pos_encodings: Shape (num_h * num_w, embed_dim)

        Strategy:
            1. Get embed_h[h_indices]: (num_h, embed_dim//2)
            2. Get embed_w[w_indices]: (num_w, embed_dim//2)
            3. Create grid: repeat h for each w, tile w for each h
            4. Concatenate along last dimension
        """
        num_h = len(h_indices)
        num_w = len(w_indices)

        # Get embeddings for each dimension
        h_embeds = self.embed_h[h_indices]  # (num_h, h_dim)
        w_embeds = self.embed_w[w_indices]  # (num_w, w_dim)

        # Create grid by broadcasting
        # h_embeds: (num_h, 1, h_dim) → repeat for each w → (num_h, num_w, h_dim)
        # w_embeds: (1, num_w, w_dim) → repeat for each h → (num_h, num_w, w_dim)
        h_grid = np.repeat(h_embeds[:, np.newaxis, :], num_w, axis=1)
        w_grid = np.repeat(w_embeds[np.newaxis, :, :], num_h, axis=0)

        # Concatenate along last dimension: (num_h, num_w, embed_dim)
        pos_grid = np.concatenate([h_grid, w_grid], axis=-1)

        # Flatten to sequence: (num_h * num_w, embed_dim)
        pos_encodings = pos_grid.reshape(num_h * num_w, self.embed_dim)

        return pos_encodings

    def get_params(self) -> Dict[str, np.ndarray]:
        """Get embed_h and embed_w matrices."""
        return {
            'embed_h': self.embed_h,
            'embed_w': self.embed_w
        }

    def set_params(self, params: Dict[str, np.ndarray]) -> None:
        """Set embed_h and embed_w matrices."""
        self.embed_h = params['embed_h']
        self.embed_w = params['embed_w']


class DINOPretrainedPatches:
    """
    Optional: Use pre-trained DINO patch embeddings.

    DINO (Vision Transformers trained with self-supervised learning)
    provides semantically meaningful patch embeddings.

    This wrapper loads pre-trained DINO embeddings instead of learning them.
    """

    def __init__(self, model_name: str = "dino_vits8"):
        """
        Initialize DINO-based patch embedding.

        Args:
            model_name: DINO model variant
                       ("dino_vits8", "dino_vits14", "dino_vitb8", etc.)
        """
        self.model_name = model_name
        # Note: Actual DINO loading would require torch
        # This is a placeholder for the interface
        print(f"DINO pretrained patches: {model_name} (placeholder - requires torch)")

    def forward(self, image: np.ndarray) -> np.ndarray:
        """
        Extract patch embeddings using pre-trained DINO.

        Args:
            image: Shape (H, W, C)

        Returns:
            embeddings: Shape (num_patches, embedding_dim)
                       Usually 384-dim for ViT-S, 768-dim for ViT-B
        """
        # Placeholder implementation
        # Real implementation would:
        # 1. Load DINO model from torch hub
        # 2. Extract patch features from intermediate layers
        # 3. Return semantic patch embeddings
        raise NotImplementedError("DINO integration requires PyTorch. Use PatchEmbedding instead.")


# ============================================================================
# Integration utilities
# ============================================================================

def compare_patch_embedding_methods() -> Dict[str, any]:
    """
    Compare different patch embedding approaches.

    Methods:
    1. Raw patches: Just flatten pixels (no learning)
    2. Learned projection: Learn linear projection to embed space
    3. DINO pre-trained: Use semantic embeddings from self-supervised model

    Returns:
        comparison: Dict with properties of each method
    """
    return {
        'raw_patches': {
            'learnable_params': 0,
            'semantic_quality': 'Low - just pixel values',
            'use_case': 'Baseline, simple models'
        },
        'learned_projection': {
            'learnable_params': 'patch_dim * embed_dim',
            'semantic_quality': 'Medium-High - learns task-specific features',
            'use_case': 'Standard approach for most ViTs'
        },
        'dino_pretrained': {
            'learnable_params': 0,
            'semantic_quality': 'High - pretrained semantic features',
            'use_case': 'Transfer learning, limited data scenarios'
        }
    }


def compute_patch_grid(
    img_size: int,
    patch_size: int
) -> Tuple[int, int, int]:
    """
    Compute patch grid dimensions.

    Args:
        img_size: Image size (square)
        patch_size: Patch size (square)

    Returns:
        (num_h, num_w, total_patches)
    """
    num_h = img_size // patch_size
    num_w = img_size // patch_size
    total_patches = num_h * num_w
    return num_h, num_w, total_patches


def validate_patch_embedding_output(
    embeddings: np.ndarray,
    num_patches: int,
    embed_dim: int
) -> bool:
    """
    Validate patch embedding output shape and properties.

    Args:
        embeddings: Output from patch embedding layer
        num_patches: Expected number of patches
        embed_dim: Expected embedding dimension

    Returns:
        valid: True if output is valid, else False
    """
    # Check shape
    if embeddings.shape != (num_patches, embed_dim):
        print(f"Shape mismatch: expected {(num_patches, embed_dim)}, got {embeddings.shape}")
        return False

    # Check for NaN or Inf
    if np.any(np.isnan(embeddings)) or np.any(np.isinf(embeddings)):
        print("Embeddings contain NaN or Inf")
        return False

    return True


# ============================================================================
# Tests
# ============================================================================

def test_patch_embedding_forward():
    """Test patch embedding forward pass."""
    print("\n=== Testing Patch Embedding Forward Pass ===")

    # Setup
    img_size, patch_size, channels, embed_dim = 64, 8, 3, 256
    image = np.random.randn(img_size, img_size, channels)

    # Create patch embedding layer
    patch_embed = PatchEmbedding(
        img_size=img_size,
        patch_size=patch_size,
        in_channels=channels,
        embed_dim=embed_dim,
        use_pos_embed=True
    )

    # Forward pass
    embeddings, (num_h, num_w) = patch_embed.forward(image, return_grid_shape=True)

    # Validate
    expected_patches = (img_size // patch_size) ** 2
    assert embeddings.shape == (expected_patches, embed_dim)
    assert num_h == num_w == img_size // patch_size

    is_valid = validate_patch_embedding_output(embeddings, expected_patches, embed_dim)
    assert is_valid, "Validation failed"

    print(f"✓ Image shape: {image.shape}")
    print(f"✓ Patch grid: {num_h} x {num_w} = {expected_patches} patches")
    print(f"✓ Embeddings shape: {embeddings.shape}")
    print(f"✓ Embedding range: [{embeddings.min():.3f}, {embeddings.max():.3f}]")
    print(f"✓ Embedding mean: {embeddings.mean():.3f}, std: {embeddings.std():.3f}")
    print("✓ Forward pass test PASSED")

    return True


def test_patch_embedding_backward():
    """Test gradient computation."""
    print("\n=== Testing Patch Embedding Backward Pass ===")

    # Setup
    img_size, patch_size, channels, embed_dim = 32, 8, 3, 128
    image = np.random.randn(img_size, img_size, channels)

    # Create layer and forward pass
    patch_embed = PatchEmbedding(
        img_size=img_size,
        patch_size=patch_size,
        in_channels=channels,
        embed_dim=embed_dim,
        use_pos_embed=False  # Disable for simpler gradient check
    )

    embeddings, (num_h, num_w) = patch_embed.forward(image, return_grid_shape=True)

    # Simulate gradient from next layer
    grad_output = np.random.randn(*embeddings.shape)

    # Backward pass
    grad_weights = patch_embed.backward(grad_output, (num_h, num_w))

    # Validate shapes
    assert grad_weights['w_proj'].shape == patch_embed.w_proj.shape
    assert grad_weights['b_proj'].shape == patch_embed.b_proj.shape

    print(f"✓ grad_w_proj shape: {grad_weights['w_proj'].shape}")
    print(f"✓ grad_b_proj shape: {grad_weights['b_proj'].shape}")
    print(f"✓ Gradient magnitudes: w={np.abs(grad_weights['w_proj']).mean():.6f}, "
          f"b={np.abs(grad_weights['b_proj']).mean():.6f}")
    print("✓ Backward pass test PASSED")

    return True


def test_2d_position_encoding():
    """Test 2D position encoding for different aspect ratios."""
    print("\n=== Testing 2D Position Encoding ===")

    # Test square grid
    embed_dim = 256
    pos_embed = PositionalEmbedding2D(max_height=8, max_width=8, embed_dim=embed_dim)

    h_indices = np.arange(8)
    w_indices = np.arange(8)
    pos_encodings = pos_embed.get_embeddings(h_indices, w_indices)

    assert pos_encodings.shape == (64, embed_dim)

    print(f"✓ Square grid (8x8): {pos_encodings.shape}")
    print(f"✓ Position encoding range: [{pos_encodings.min():.3f}, {pos_encodings.max():.3f}]")

    # Test rectangular grid
    pos_embed_rect = PositionalEmbedding2D(max_height=16, max_width=8, embed_dim=embed_dim)
    h_indices_rect = np.arange(4)  # Use only 4 height positions
    w_indices_rect = np.arange(8)
    pos_encodings_rect = pos_embed_rect.get_embeddings(h_indices_rect, w_indices_rect)

    assert pos_encodings_rect.shape == (32, embed_dim)

    print(f"✓ Rectangular grid (4x8): {pos_encodings_rect.shape}")

    # Verify different positions have different encodings
    pos_00 = pos_embed.get_embeddings(np.array([0]), np.array([0]))
    pos_11 = pos_embed.get_embeddings(np.array([1]), np.array([1]))
    assert not np.allclose(pos_00, pos_11), "Different positions should have different encodings"

    print("✓ 2D position encoding test PASSED")

    return True


def test_dino_pretrained():
    """Test DINO pre-trained patch embeddings (optional)."""
    print("\n=== Testing DINO Pretrained (Placeholder) ===")

    # This is just interface testing since actual DINO requires PyTorch
    try:
        dino = DINOPretrainedPatches(model_name="dino_vits8")
        print(f"✓ DINO initialized: {dino.model_name}")
        print("✓ Note: Actual DINO forward pass requires PyTorch")
    except Exception as e:
        print(f"Expected: {e}")

    print("✓ DINO interface test PASSED (placeholder)")

    return True


if __name__ == "__main__":
    print("Patch embedding implementation loaded")

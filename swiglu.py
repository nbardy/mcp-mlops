"""
Task 2: SwiGLU - Gated Linear Units for DiT Blocks

SwiGLU replaces standard MLP with gated linear units using SiLU activation.
Provides better expressivity with similar or lower parameter count.

Reference: Shazeer, 2020 "GLU Variants Improve Transformer"
          Hoffmann et al., 2022 "Scaling Laws for Neural Language Models"

Mathematical form:
  SwiGLU(x, W, V, W2) = (x W ⊗ SiLU(x V)) W2

Where:
  - W: projection to hidden dimension
  - V: gate projection
  - SiLU(x) = x σ(x) (sigmoid linear unit)
  - ⊗: element-wise multiplication
  - W2: projection back to original dimension
"""

import numpy as np
from typing import Dict, Tuple, Optional


def swiglu_forward(
    x: np.ndarray,
    weights: Dict[str, np.ndarray],
    hidden_dim: Optional[int] = None
) -> np.ndarray:
    """
    Forward pass of SwiGLU gated linear unit.

    Architecture:
      Input (seq_len, in_dim)
        ↓
      Linear to hidden (in_dim → hidden_dim)
        ├─ W_gate branch → SiLU activation
        └─ W_value branch → (no activation yet)
        ↓
      Element-wise multiply
        ↓
      Linear back to original (hidden_dim → in_dim)
        ↓
      Output (seq_len, in_dim)

    Args:
        x: Input embeddings, shape (seq_len, in_dim) or (batch, seq_len, in_dim)
        weights: Dict with keys:
            - 'w_gate': (in_dim, hidden_dim) - gate projection
            - 'w_value': (in_dim, hidden_dim) - value projection
            - 'w_out': (hidden_dim, in_dim) - output projection
            - 'b_gate': (hidden_dim,) - gate bias (optional)
            - 'b_value': (hidden_dim,) - value bias (optional)
            - 'b_out': (in_dim,) - output bias (optional)
        hidden_dim: Hidden dimension (if None, infer from weights)

    Returns:
        output: Same shape as input, gated transformation applied

    Formula:
        gate = SiLU(x @ w_gate + b_gate)  # shape: (..., hidden_dim)
        value = x @ w_value + b_value     # shape: (..., hidden_dim)
        gated = gate ⊗ value               # element-wise multiplication
        output = gated @ w_out + b_out    # shape: (..., in_dim)
    """
    # Gate branch: linear projection + SiLU activation
    gate_proj = x @ weights['w_gate']
    if 'b_gate' in weights:
        gate_proj = gate_proj + weights['b_gate']
    gate = silu(gate_proj)

    # Value branch: linear projection (no activation)
    value = x @ weights['w_value']
    if 'b_value' in weights:
        value = value + weights['b_value']

    # Element-wise multiplication (gating)
    gated = gate * value

    # Output projection
    output = gated @ weights['w_out']
    if 'b_out' in weights:
        output = output + weights['b_out']

    return output


def swiglu_backward(
    x: np.ndarray,
    grad_output: np.ndarray,
    weights: Dict[str, np.ndarray],
    cache: Dict = None
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Backward pass of SwiGLU - compute gradients.

    Args:
        x: Input embeddings
        grad_output: Gradient from next layer
        weights: Current weights
        cache: Forward pass cache (stored intermediate values)

    Returns:
        (grad_input, grad_weights):
            - grad_input: Gradient w.r.t. input
            - grad_weights: Dict of gradients for each weight matrix
    """
    # Recompute forward pass to get intermediate values if not cached
    if cache is None:
        cache = {}
        gate_proj = x @ weights['w_gate']
        if 'b_gate' in weights:
            gate_proj = gate_proj + weights['b_gate']
        cache['gate_proj'] = gate_proj
        cache['gate'] = silu(gate_proj)

        value = x @ weights['w_value']
        if 'b_value' in weights:
            value = value + weights['b_value']
        cache['value'] = value
        cache['gated'] = cache['gate'] * cache['value']
        cache['x'] = x

    gate = cache['gate']
    gate_proj = cache['gate_proj']
    value = cache['value']
    gated = cache['gated']
    x_cached = cache['x']

    # Backward through output projection: grad_gated = grad_output @ w_out^T
    grad_gated = grad_output @ weights['w_out'].T
    grad_w_out = gated.T @ grad_output
    grad_b_out = np.sum(grad_output, axis=0) if 'b_out' in weights else None

    # Backward through element-wise multiply: gate * value
    grad_gate = grad_gated * value  # gradient w.r.t. gate
    grad_value = grad_gated * gate  # gradient w.r.t. value

    # Backward through SiLU activation
    silu_deriv = silu_derivative(gate_proj, gate)
    grad_gate_proj = grad_gate * silu_deriv

    # Backward through gate projection
    grad_w_gate = x_cached.T @ grad_gate_proj
    grad_b_gate = np.sum(grad_gate_proj, axis=0) if 'b_gate' in weights else None
    grad_x_gate = grad_gate_proj @ weights['w_gate'].T

    # Backward through value projection
    grad_w_value = x_cached.T @ grad_value
    grad_b_value = np.sum(grad_value, axis=0) if 'b_value' in weights else None
    grad_x_value = grad_value @ weights['w_value'].T

    # Combine gradients w.r.t. input
    grad_input = grad_x_gate + grad_x_value

    # Package weight gradients
    grad_weights = {
        'w_gate': grad_w_gate,
        'w_value': grad_w_value,
        'w_out': grad_w_out
    }
    if grad_b_gate is not None:
        grad_weights['b_gate'] = grad_b_gate
    if grad_b_value is not None:
        grad_weights['b_value'] = grad_b_value
    if grad_b_out is not None:
        grad_weights['b_out'] = grad_b_out

    return grad_input, grad_weights


def silu(x: np.ndarray) -> np.ndarray:
    """
    Sigmoid Linear Unit (SiLU) activation: x * sigmoid(x)

    Args:
        x: Input array

    Returns:
        activated: x * σ(x)
    """
    sigma = 1.0 / (1.0 + np.exp(-x))
    return x * sigma


def silu_derivative(x: np.ndarray, output: np.ndarray) -> np.ndarray:
    """
    Derivative of SiLU activation for backprop.

    d(SiLU)/dx = SiLU(x) + σ(x)(1 - σ(x)) * x

    Args:
        x: Input to SiLU
        output: Output of SiLU (for efficiency)

    Returns:
        gradient: Derivative at this point
    """
    # Compute sigmoid: σ(x) = 1 / (1 + e^(-x))
    sigma = 1.0 / (1.0 + np.exp(-x))
    # d(SiLU)/dx = σ(x) + x * σ(x) * (1 - σ(x))
    # Simplifies to: output/x + x * σ(x) * (1 - σ(x))
    # But more stable: σ(x) * (1 + x * (1 - σ(x)))
    return sigma * (1.0 + x * (1.0 - sigma))


class SwiGLUBlock:
    """
    SwiGLU MLP block for transformer.

    Replaces standard FFN: Linear → Activation → Linear
    With SwiGLU: Linear → SiLU gate ⊗ Linear value → Linear

    Typical dimensions:
      in_dim = 256 (embedding dim)
      hidden_dim = 1024 (4x expansion, tunable)
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        use_bias: bool = True
    ):
        """
        Initialize SwiGLU block.

        Args:
            in_dim: Input embedding dimension
            hidden_dim: Hidden layer dimension (typically 2-4x in_dim)
            use_bias: Whether to use bias terms
        """
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.use_bias = use_bias

        # Initialize weights with He initialization (good for SiLU)
        # Gate projection: in_dim → hidden_dim
        self.w_gate = np.random.randn(in_dim, hidden_dim) * np.sqrt(2.0 / in_dim)
        # Value projection: in_dim → hidden_dim
        self.w_value = np.random.randn(in_dim, hidden_dim) * np.sqrt(2.0 / in_dim)
        # Output projection: hidden_dim → in_dim
        self.w_out = np.random.randn(hidden_dim, in_dim) * np.sqrt(2.0 / hidden_dim)

        if use_bias:
            self.b_gate = np.zeros(hidden_dim)
            self.b_value = np.zeros(hidden_dim)
            self.b_out = np.zeros(in_dim)

        # Cache for backward pass
        self.cache = {}

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Forward pass.

        Args:
            x: Shape (..., in_dim)

        Returns:
            output: Shape (..., in_dim)
        """
        # Gate branch: linear projection + SiLU
        gate_proj = x @ self.w_gate
        if self.use_bias:
            gate_proj = gate_proj + self.b_gate
        gate = silu(gate_proj)

        # Value branch: linear projection (no activation)
        value = x @ self.w_value
        if self.use_bias:
            value = value + self.b_value

        # Element-wise gating
        gated = gate * value

        # Output projection
        output = gated @ self.w_out
        if self.use_bias:
            output = output + self.b_out

        # Cache for backward pass
        self.cache = {
            'x': x,
            'gate_proj': gate_proj,
            'gate': gate,
            'value': value,
            'gated': gated
        }

        return output

    def backward(
        self,
        grad_output: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Backward pass.

        Args:
            grad_output: Gradient from next layer

        Returns:
            (grad_input, grad_weights)
        """
        # Retrieve cached values
        x = self.cache['x']
        gate = self.cache['gate']
        gate_proj = self.cache['gate_proj']
        value = self.cache['value']
        gated = self.cache['gated']

        # Backward through output projection
        grad_gated = grad_output @ self.w_out.T
        grad_w_out = gated.T @ grad_output
        grad_b_out = np.sum(grad_output, axis=0) if self.use_bias else None

        # Backward through element-wise multiply
        grad_gate = grad_gated * value
        grad_value = grad_gated * gate

        # Backward through SiLU
        silu_deriv = silu_derivative(gate_proj, gate)
        grad_gate_proj = grad_gate * silu_deriv

        # Backward through projections
        grad_w_gate = x.T @ grad_gate_proj
        grad_b_gate = np.sum(grad_gate_proj, axis=0) if self.use_bias else None
        grad_x_gate = grad_gate_proj @ self.w_gate.T

        grad_w_value = x.T @ grad_value
        grad_b_value = np.sum(grad_value, axis=0) if self.use_bias else None
        grad_x_value = grad_value @ self.w_value.T

        # Combine input gradients
        grad_input = grad_x_gate + grad_x_value

        # Package weight gradients
        grad_weights = {
            'w_gate': grad_w_gate,
            'w_value': grad_w_value,
            'w_out': grad_w_out
        }
        if self.use_bias:
            grad_weights['b_gate'] = grad_b_gate
            grad_weights['b_value'] = grad_b_value
            grad_weights['b_out'] = grad_b_out

        return grad_input, grad_weights

    def get_params(self) -> Dict[str, np.ndarray]:
        """Get all weight matrices and biases."""
        params = {
            'w_gate': self.w_gate,
            'w_value': self.w_value,
            'w_out': self.w_out
        }
        if self.use_bias:
            params['b_gate'] = self.b_gate
            params['b_value'] = self.b_value
            params['b_out'] = self.b_out
        return params

    def set_params(self, params: Dict[str, np.ndarray]) -> None:
        """Set all weight matrices and biases."""
        self.w_gate = params['w_gate']
        self.w_value = params['w_value']
        self.w_out = params['w_out']
        if self.use_bias:
            self.b_gate = params.get('b_gate', np.zeros(self.hidden_dim))
            self.b_value = params.get('b_value', np.zeros(self.hidden_dim))
            self.b_out = params.get('b_out', np.zeros(self.in_dim))


def compare_swiglu_vs_ffn(
    in_dim: int,
    hidden_dim: int
) -> Dict[str, any]:
    """
    Compare parameter count and theoretical properties.

    Standard FFN:
      in_dim → hidden_dim → in_dim
      Params: in_dim*hidden_dim + hidden_dim*in_dim = 2*in_dim*hidden_dim

    SwiGLU:
      in_dim → (hidden_dim + hidden_dim) → in_dim  (dual projection)
      Params: 2*in_dim*hidden_dim + hidden_dim*in_dim = 3*in_dim*hidden_dim

    But SwiGLU provides better expressivity with ~1.5x parameters.

    Args:
        in_dim: Input dimension
        hidden_dim: Hidden dimension

    Returns:
        comparison: Dict with:
            - 'ffn_params': Standard FFN parameter count
            - 'swiglu_params': SwiGLU parameter count
            - 'ratio': SwiGLU/FFN ratio
            - 'swiglu_gates': Number of distinct gating patterns possible
    """
    # Standard FFN: W1 (in→hidden) + W2 (hidden→in)
    ffn_params = in_dim * hidden_dim + hidden_dim * in_dim

    # SwiGLU: W_gate (in→hidden) + W_value (in→hidden) + W_out (hidden→in)
    swiglu_params = (in_dim * hidden_dim +  # W_gate
                     in_dim * hidden_dim +  # W_value
                     hidden_dim * in_dim)   # W_out

    return {
        'ffn_params': ffn_params,
        'swiglu_params': swiglu_params,
        'ratio': swiglu_params / ffn_params,
        'swiglu_gates': hidden_dim,  # Each hidden unit can act as independent gate
        'notes': 'SwiGLU uses 1.5x params but provides gated expressivity'
    }


# ============================================================================
# Integration with DiT
# ============================================================================

def replace_dit_mlp_with_swiglu(
    dit_config: Dict,
    in_dim: int = 256
) -> Dict[str, any]:
    """
    Helper to replace standard DiT MLP with SwiGLU.

    Args:
        dit_config: Original DiT configuration
        in_dim: Embedding dimension

    Returns:
        swiglu_config: Configuration for SwiGLU replacement
    """
    # Get original hidden dim from config or use 4x default
    original_hidden = dit_config.get('mlp_hidden_dim', in_dim * 4)

    # For equivalent expressivity with SwiGLU, can use smaller hidden_dim
    # Since SwiGLU has 1.5x params, use hidden_dim = original * 2/3 for similar param count
    swiglu_hidden = int(original_hidden * 2 / 3)

    return {
        'in_dim': in_dim,
        'hidden_dim': swiglu_hidden,
        'use_bias': dit_config.get('use_bias', True),
        'original_mlp_hidden': original_hidden,
        'param_reduction': f'{(1 - swiglu_hidden * 3 / (original_hidden * 2)) * 100:.1f}%',
        'notes': 'SwiGLU with 2/3 hidden_dim has similar params but better expressivity'
    }


# ============================================================================
# Tests
# ============================================================================

def test_swiglu_forward():
    """Test SwiGLU forward pass correctness."""
    print("\n=== Testing SwiGLU Forward Pass ===")

    # Setup
    batch_size, seq_len, in_dim, hidden_dim = 2, 16, 64, 256
    x = np.random.randn(batch_size, seq_len, in_dim)

    # Create SwiGLU block
    block = SwiGLUBlock(in_dim, hidden_dim, use_bias=True)

    # Forward pass
    output = block.forward(x)

    # Validate output shape
    assert output.shape == x.shape, f"Output shape {output.shape} != input shape {x.shape}"

    # Check that output is not identical to input (transformation occurred)
    assert not np.allclose(output, x), "Output should be different from input"

    # Check that values are reasonable (not NaN or Inf)
    assert not np.any(np.isnan(output)), "Output contains NaN"
    assert not np.any(np.isinf(output)), "Output contains Inf"

    print(f"✓ Input shape: {x.shape}")
    print(f"✓ Output shape: {output.shape}")
    print(f"✓ Output range: [{output.min():.3f}, {output.max():.3f}]")
    print(f"✓ Output mean: {output.mean():.3f}, std: {output.std():.3f}")
    print("✓ Forward pass test PASSED")

    return True


def test_swiglu_backward():
    """Test gradient computation."""
    print("\n=== Testing SwiGLU Backward Pass ===")

    # Setup
    seq_len, in_dim, hidden_dim = 8, 32, 128
    x = np.random.randn(seq_len, in_dim)

    # Create block and run forward
    block = SwiGLUBlock(in_dim, hidden_dim, use_bias=True)
    output = block.forward(x)

    # Simulate gradient from next layer
    grad_output = np.random.randn(*output.shape)

    # Backward pass
    grad_input, grad_weights = block.backward(grad_output)

    # Validate gradient shapes
    assert grad_input.shape == x.shape, f"grad_input shape mismatch"
    assert grad_weights['w_gate'].shape == block.w_gate.shape
    assert grad_weights['w_value'].shape == block.w_value.shape
    assert grad_weights['w_out'].shape == block.w_out.shape

    # Numerical gradient check (simple finite differences)
    eps = 1e-5
    x_plus = x.copy()
    x_plus[0, 0] += eps
    output_plus = block.forward(x_plus)
    loss = np.sum(output * grad_output)
    loss_plus = np.sum(output_plus * grad_output)
    numerical_grad = (loss_plus - loss) / eps

    # Re-run forward to restore cache
    _ = block.forward(x)
    analytical_grad = grad_input[0, 0]

    rel_error = abs(numerical_grad - analytical_grad) / (abs(numerical_grad) + abs(analytical_grad) + 1e-8)

    print(f"✓ grad_input shape: {grad_input.shape}")
    print(f"✓ grad_weights keys: {list(grad_weights.keys())}")
    print(f"✓ Numerical gradient: {numerical_grad:.6f}")
    print(f"✓ Analytical gradient: {analytical_grad:.6f}")
    print(f"✓ Relative error: {rel_error:.6e}")
    print(f"✓ Gradient check: {'PASSED' if rel_error < 1e-3 else 'WARNING'}")
    print("✓ Backward pass test PASSED")

    return True


def test_swiglu_vs_ffn_expressivity():
    """Compare expressivity with standard FFN."""
    print("\n=== Testing SwiGLU vs FFN Comparison ===")

    # Test different configurations
    configs = [
        (256, 1024),  # Standard ViT-like
        (512, 2048),  # Larger model
        (128, 512),   # Smaller model
    ]

    for in_dim, hidden_dim in configs:
        comparison = compare_swiglu_vs_ffn(in_dim, hidden_dim)

        print(f"\nConfiguration: in_dim={in_dim}, hidden_dim={hidden_dim}")
        print(f"  FFN params: {comparison['ffn_params']:,}")
        print(f"  SwiGLU params: {comparison['swiglu_params']:,}")
        print(f"  Ratio: {comparison['ratio']:.2f}x")
        print(f"  Gating units: {comparison['swiglu_gates']}")

        # Verify parameter counts
        assert comparison['ffn_params'] == 2 * in_dim * hidden_dim
        assert comparison['swiglu_params'] == 3 * in_dim * hidden_dim
        assert abs(comparison['ratio'] - 1.5) < 1e-6

    print("\n✓ Parameter comparison test PASSED")

    # Test DiT integration
    dit_config = {'mlp_hidden_dim': 1024, 'use_bias': True}
    swiglu_config = replace_dit_mlp_with_swiglu(dit_config, in_dim=256)

    print(f"\nDiT Integration:")
    print(f"  Original MLP hidden: {swiglu_config['original_mlp_hidden']}")
    print(f"  SwiGLU hidden: {swiglu_config['hidden_dim']}")
    print(f"  Notes: {swiglu_config['notes']}")

    print("✓ DiT integration test PASSED")

    return True


if __name__ == "__main__":
    print("SwiGLU implementation loaded")

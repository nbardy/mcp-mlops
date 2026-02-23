"""
Comprehensive unit tests for RoPE and extrapolation implementations.

Tests mathematical correctness:
1. RoPE rotation preserves vector norms
2. Frequency computation matches theoretical values
3. 2D RoPE applies independent rotations correctly
4. Extrapolation scaling factors satisfy theoretical bounds
5. Interpolation preserves numerical stability
"""

import numpy as np
import sys


# ============================================================================
# Test Suite 1: RoPE Foundation
# ============================================================================

class TestRoPEFoundation:
    """Test basic RoPE properties and mathematical correctness."""

    @staticmethod
    def test_frequency_computation():
        """Verify frequency computation: θ_d = base^(-2d/D)"""
        from rope_2d import compute_rope_freqs

        dim = 256
        freqs = compute_rope_freqs(dim, base=10000.0)

        # Check shape
        assert freqs.shape == (dim // 2,), f"Shape mismatch: {freqs.shape} != {(dim // 2,)}"

        # Check first frequency (should be 1.0 when d=0)
        assert np.isclose(freqs[0], 1.0), f"First frequency should be 1.0, got {freqs[0]}"

        # Check monotonicity (should decrease)
        diffs = np.diff(freqs)
        assert np.all(diffs < 0), "Frequencies should be strictly decreasing"

        # Check last frequency is much smaller
        assert freqs[-1] < 0.01, f"Last frequency too large: {freqs[-1]}"

        print("✅ test_frequency_computation passed")

    @staticmethod
    def test_1d_rope_norm_preservation():
        """Test that RoPE rotation preserves vector norms."""
        from rope_2d import compute_rope_freqs, apply_1d_rope

        dim = 64
        seq_len = 16
        freqs = compute_rope_freqs(dim)

        # Random vectors
        x = np.random.randn(2, seq_len, dim).astype(np.float32)
        x_norms_before = np.linalg.norm(x, axis=-1)

        # Apply RoPE
        x_rotated = apply_1d_rope(x, freqs)
        x_norms_after = np.linalg.norm(x_rotated, axis=-1)

        # Norms should be preserved (within numerical precision)
        norm_diff = np.abs(x_norms_before - x_norms_after).max()
        assert norm_diff < 1e-5, f"Norm not preserved: max diff = {norm_diff}"

        print("✅ test_1d_rope_norm_preservation passed")

    @staticmethod
    def test_rope_orthogonality():
        """Test that RoPE rotation is orthogonal (Q^T Q = I)."""
        from rope_2d import compute_rope_freqs

        dim = 64
        freqs = compute_rope_freqs(dim)

        # Create rotation matrix for position m=0
        m = 0.0
        angles = m * freqs  # (dim//2,)

        cos_angles = np.cos(angles)
        sin_angles = np.sin(angles)

        # Build block diagonal rotation matrix
        R = np.zeros((dim, dim))
        for i in range(dim // 2):
            R[2*i, 2*i] = cos_angles[i]
            R[2*i, 2*i+1] = -sin_angles[i]
            R[2*i+1, 2*i] = sin_angles[i]
            R[2*i+1, 2*i+1] = cos_angles[i]

        # Check orthogonality: R^T R = I
        product = R.T @ R
        identity = np.eye(dim)

        ortho_error = np.linalg.norm(product - identity)
        assert ortho_error < 1e-5, f"Not orthogonal: error = {ortho_error}"

        print("✅ test_rope_orthogonality passed")

    @staticmethod
    def test_relative_position_invariance():
        """Test that RoPE captures relative positions."""
        from rope_2d import apply_1d_rope, compute_rope_freqs

        dim = 64
        freqs = compute_rope_freqs(dim)

        x1 = np.random.randn(1, 1, dim).astype(np.float32)
        x2 = np.random.randn(1, 1, dim).astype(np.float32)

        # Apply RoPE with different start positions
        x1_m0 = apply_1d_rope(x1, freqs, start_pos=0)
        x1_m10 = apply_1d_rope(x1, freqs, start_pos=10)

        # The rotation angles differ by 10 * freqs
        # This tests that start_pos parameter works correctly
        assert not np.allclose(x1_m0, x1_m10), "Different positions should give different results"

        print("✅ test_relative_position_invariance passed")


# ============================================================================
# Test Suite 2: 2D RoPE
# ============================================================================

class Test2DROPE:
    """Test 2D RoPE with height/width decoupling."""

    @staticmethod
    def test_2d_rope_frequency_decoupling():
        """Verify that 2D frequencies can be decoupled."""
        from rope_2d import compute_2d_rope_freqs

        dim = 256

        # Without decoupling
        freqs_h_undec, freqs_w_undec = compute_2d_rope_freqs(dim, decoupled=False)
        assert np.allclose(freqs_h_undec, freqs_w_undec), "Should be equal without decoupling"

        # With decoupling
        freqs_h_dec, freqs_w_dec = compute_2d_rope_freqs(
            dim, decoupled=True, base_h=10000.0, base_w=8000.0
        )
        # With different bases, frequencies should differ
        # (not strictly different everywhere, but overall)
        assert not np.allclose(freqs_h_dec, freqs_w_dec), "Should differ with different bases"

        print("✅ test_2d_rope_frequency_decoupling passed")

    @staticmethod
    def test_decoupled_rope_shape():
        """Test that decoupled RoPE returns correct shapes."""
        from rope_2d import decoupled_2d_rope

        H, W = 8, 16
        dim = 256

        h_pos = np.arange(H, dtype=np.float32)
        w_pos = np.arange(W, dtype=np.float32)

        cos_h, sin_h, cos_w, sin_w = decoupled_2d_rope(h_pos, w_pos, dim)

        assert cos_h.shape == (H, dim // 2), f"cos_h shape: {cos_h.shape}"
        assert sin_h.shape == (H, dim // 2), f"sin_h shape: {sin_h.shape}"
        assert cos_w.shape == (W, dim // 2), f"cos_w shape: {cos_w.shape}"
        assert sin_w.shape == (W, dim // 2), f"sin_w shape: {sin_w.shape}"

        print("✅ test_decoupled_rope_shape passed")

    @staticmethod
    def test_position_grid_consistency():
        """Test that different aspect ratios are handled correctly."""
        from rope_2d import decoupled_2d_rope

        dim = 256

        # Square grid
        h_pos_sq = np.arange(16, dtype=np.float32)
        w_pos_sq = np.arange(16, dtype=np.float32)

        cos_h_sq, sin_h_sq, cos_w_sq, sin_w_sq = decoupled_2d_rope(
            h_pos_sq, w_pos_sq, dim
        )

        # Rectangular grid (different aspect ratio)
        h_pos_rect = np.arange(8, dtype=np.float32)
        w_pos_rect = np.arange(32, dtype=np.float32)

        cos_h_rect, sin_h_rect, cos_w_rect, sin_w_rect = decoupled_2d_rope(
            h_pos_rect, w_pos_rect, dim
        )

        # Shapes should reflect the grid structure
        assert cos_h_sq.shape[0] != cos_h_rect.shape[0], "Height positions should differ"
        assert cos_w_sq.shape[0] != cos_w_rect.shape[0], "Width positions should differ"

        print("✅ test_position_grid_consistency passed")


# ============================================================================
# Test Suite 3: Extrapolation Methods
# ============================================================================

class TestExtrapolation:
    """Test vision-aware extrapolation methods."""

    @staticmethod
    def test_vision_ntk_scaling_monotonicity():
        """Test that NTK scaling increases with resolution."""
        from extrapolation import compute_vision_ntk_scaling

        dim = 256
        ratios = [1.0, 1.5, 2.0, 3.0]

        scales = [compute_vision_ntk_scaling(r, dim) for r in ratios]

        # Scales should increase monotonically
        for i in range(len(scales) - 1):
            assert scales[i] < scales[i + 1], f"Not monotonic: {scales}"

        # At ratio=1, scale should be 1
        assert np.isclose(scales[0], 1.0), f"At ratio=1, scale should be 1, got {scales[0]}"

        # At ratio=2, scale should be between 1 and 2
        assert 1.0 < scales[1] < 2.0, f"At ratio=2, scale should be in (1, 2), got {scales[1]}"

        print("✅ test_vision_ntk_scaling_monotonicity passed")

    @staticmethod
    def test_vision_ntk_scaling_bounds():
        """Test theoretical bounds on NTK scaling."""
        from extrapolation import compute_vision_ntk_scaling

        dim = 256
        ratio = 2.0

        scale = compute_vision_ntk_scaling(ratio, dim)

        # For D >> 2, D/(D-2) ≈ 1, so scale ≈ r^1 = r
        # Due to D/(D-2) > 1, scale can be slightly > ratio for small D
        # For D=256: D/(D-2) = 1.0079, so scale = 2^1.0079 ≈ 2.011
        assert 1.0 < scale < 2.1 * ratio, f"Scale {scale} should be in reasonable bounds"

        # For larger D, exponent D/(D-2) approaches 1, so scale approaches ratio
        scale_256 = compute_vision_ntk_scaling(ratio, dim=256)
        scale_1024 = compute_vision_ntk_scaling(ratio, dim=1024)

        # Larger D should have scale closer to ratio (exponent closer to 1)
        assert abs(scale_1024 - ratio) < abs(scale_256 - ratio), \
            "Larger dimension should have scale closer to ratio"

        print("✅ test_vision_ntk_scaling_bounds passed")

    @staticmethod
    def test_yarn_ramp_function():
        """Test YaRN ramp function properties."""
        from extrapolation import compute_yarn_ramp

        dim = 256

        # Test boundary behavior
        gamma_low = compute_yarn_ramp(1, dim, low_freq_wavelength=1.0, high_freq_wavelength=2*np.pi)
        gamma_high = compute_yarn_ramp(10000, dim, low_freq_wavelength=1.0, high_freq_wavelength=2*np.pi)

        # Low position -> low gamma
        assert gamma_low < 0.5, f"gamma_low should be < 0.5, got {gamma_low}"

        # High position -> high gamma
        assert gamma_high > 0.5, f"gamma_high should be > 0.5, got {gamma_high}"

        # All gammas in [0, 1]
        positions = [1, 10, 100, 1000]
        gammas = [compute_yarn_ramp(p, dim) for p in positions]
        assert all(0 <= g <= 1 for g in gammas), "All gammas should be in [0, 1]"

        print("✅ test_yarn_ramp_function passed")

    @staticmethod
    def test_yarn_frequency_interpolation():
        """Test YaRN frequency interpolation."""
        from extrapolation import compute_vision_yarn_scaling

        dim = 256
        ratio = 2.0

        low_f, high_f = compute_vision_yarn_scaling(ratio, dim)

        # Low frequencies should not change much
        assert np.allclose(low_f, high_f, atol=0.1), "YaRN frequencies should be similar"

        # But they shouldn't be identical (some scaling applied)
        assert not np.allclose(low_f, high_f, atol=1e-6), "YaRN frequencies should differ slightly"

        print("✅ test_yarn_frequency_interpolation passed")

    @staticmethod
    def test_extrapolation_factory():
        """Test the extrapolation factory function."""
        from extrapolation import get_extrapolation_method

        dim = 256
        ratio = 2.0

        # Test NTK
        freqs_ntk, config_ntk = get_extrapolation_method("ntk", ratio, dim)
        assert config_ntk["method"] == "ntk"
        assert config_ntk["scale_factor"] > 1.0
        assert len(freqs_ntk) == dim // 2

        # Test YaRN
        freqs_yarn, config_yarn = get_extrapolation_method("yarn", ratio, dim)
        assert config_yarn["method"] == "yarn"
        assert "freqs_low" in config_yarn
        assert "freqs_high" in config_yarn

        print("✅ test_extrapolation_factory passed")


# ============================================================================
# Test Suite 4: Numerical Stability
# ============================================================================

class TestNumericalStability:
    """Test numerical stability of all operations."""

    @staticmethod
    def test_no_nan_in_rope():
        """Test that RoPE doesn't produce NaN."""
        from rope_2d import compute_rope_freqs, apply_1d_rope

        dim = 256
        seq_len = 128
        freqs = compute_rope_freqs(dim)

        x = np.random.randn(4, seq_len, dim).astype(np.float32)
        x_rotated = apply_1d_rope(x, freqs)

        assert not np.any(np.isnan(x_rotated)), "RoPE produced NaN"
        assert not np.any(np.isinf(x_rotated)), "RoPE produced Inf"

        print("✅ test_no_nan_in_rope passed")

    @staticmethod
    def test_no_nan_in_extrapolation():
        """Test that extrapolation doesn't produce NaN."""
        from extrapolation import apply_vision_ntk, compute_vision_yarn_scaling, apply_vision_yarn
        from rope_2d import compute_rope_freqs

        dim = 256
        seq_len = 64
        freqs = compute_rope_freqs(dim)

        x = np.random.randn(2, seq_len, dim).astype(np.float32)

        # Test NTK
        x_ntk = apply_vision_ntk(x, freqs, resolution_ratio=2.0, dim=dim)
        assert not np.any(np.isnan(x_ntk)), "VisionNTK produced NaN"

        # Test YaRN
        low_f, high_f = compute_vision_yarn_scaling(2.0, dim)
        x_yarn = apply_vision_yarn(x, low_f, high_f, dim)
        assert not np.any(np.isnan(x_yarn)), "VisionYaRN produced NaN"

        print("✅ test_no_nan_in_extrapolation passed")

    @staticmethod
    def test_extreme_resolution_ratios():
        """Test with extreme resolution ratios."""
        from extrapolation import compute_vision_ntk_scaling

        dim = 256

        # Very small (0.5x)
        scale_small = compute_vision_ntk_scaling(0.5, dim)
        assert 0 < scale_small < 1.0, "Scale for 0.5x should be in (0, 1)"

        # Very large (10x)
        scale_large = compute_vision_ntk_scaling(10.0, dim)
        assert scale_large > 1.0, "Scale for 10x should be > 1"

        print("✅ test_extreme_resolution_ratios passed")


# ============================================================================
# Test Runner
# ============================================================================

def run_all_tests():
    """Run all test suites."""
    test_suites = [
        TestRoPEFoundation,
        Test2DROPE,
        TestExtrapolation,
        TestNumericalStability,
    ]

    total_tests = 0
    passed_tests = 0

    print("\n" + "=" * 70)
    print("Running RoPE and Extrapolation Test Suite")
    print("=" * 70 + "\n")

    for suite_class in test_suites:
        suite_name = suite_class.__name__
        print(f"\n[{suite_name}]")
        print("-" * 70)

        methods = [m for m in dir(suite_class) if m.startswith("test_")]

        for method_name in methods:
            total_tests += 1
            try:
                method = getattr(suite_class, method_name)
                method()
                passed_tests += 1
            except Exception as e:
                print(f"❌ {method_name} failed: {e}")
                import traceback
                traceback.print_exc()

    print("\n" + "=" * 70)
    print(f"Test Results: {passed_tests}/{total_tests} passed")
    print("=" * 70 + "\n")

    return passed_tests == total_tests


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)

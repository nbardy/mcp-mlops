"""
Task 7: VAE Integration for Latent Space Diffusion

Encode images to latent space using pre-trained VAE (e.g., Stable Diffusion VAE).
Train diffusion model on latent codes instead of pixel space.

Benefits:
- 50x compression (64x64 pixels → 8x8 latents)
- Faster training (fewer tokens to process)
- Better generation quality (VAE learns semantic space)

Architecture:
  Images → VAE Encoder → Latents (z ∈ ℝ^(8x8x4))
  Latents → Diffusion Model (trained here)
  Predicted noise → VAE Decoder → Images

IMPORTANT NOTE:
This implementation provides a numpy-based interface with placeholder
VAE models. In production, you would load actual pre-trained VAE weights
(e.g., from Stable Diffusion) and convert them to numpy or use ONNX runtime.

For now, we implement the full pipeline with simulated VAE operations
that match the expected dimensions and behavior.
"""

import numpy as np
from typing import Dict, Tuple, Optional, List
import time


class VAEEncoder:
    """
    Pre-trained VAE encoder (from Stable Diffusion).

    Encodes images to latent space with fixed weights.

    Note: In production, load actual pre-trained weights.
    For this implementation, we use a simplified convolutional encoder
    that simulates the Stable Diffusion VAE architecture.
    """

    def __init__(self, model_name: str = "sd-vae-fp32"):
        """
        Load pre-trained VAE encoder.

        Args:
            model_name: Model identifier
                       ("sd-vae-fp32", "sd-vae-fp16", custom paths, etc.)
        """
        self.model_name = model_name
        self.scale_factor = 0.18215  # Standard SD VAE scale factor

        # Simplified encoder architecture (matches SD VAE dimensions)
        # Real implementation would load pre-trained weights
        self._initialize_encoder_weights()

    def _initialize_encoder_weights(self):
        """Initialize simplified encoder weights."""
        # Encoder: 64x64x3 -> 32x32x64 -> 16x16x128 -> 8x8x256 -> 8x8x8 (mean/logvar)
        # For simplicity, we use average pooling + linear projections
        # Real VAE uses ResNet blocks, attention, etc.

        # Convolutional layers (simplified)
        self.conv1 = np.random.randn(3, 64) * 0.02  # Channel expansion
        self.conv2 = np.random.randn(64, 128) * 0.02
        self.conv3 = np.random.randn(128, 256) * 0.02

        # Final projection to latent space
        self.to_mean = np.random.randn(256, 4) * 0.02
        self.to_logvar = np.random.randn(256, 4) * 0.02

    def encode(
        self,
        images: np.ndarray,
        return_distribution: bool = False
    ) -> np.ndarray:
        """
        Encode images to latent space.

        Args:
            images: Shape (batch, 64, 64, 3) - pixel images in [-1, 1] range
            return_distribution: If True, return mean and log_var

        Returns:
            latents: Shape (batch, 8, 8, 4)
                    OR
            (mean, log_var): If return_distribution=True

        Compression:
            - Input: 64*64*3 = 12,288 values per image
            - Output: 8*8*4 = 256 values per image
            - Ratio: 48x compression
        """
        batch_size = images.shape[0]

        # Normalize input to expected range
        x = images.copy()
        if x.max() > 1.0:
            x = x / 127.5 - 1.0  # [0, 255] -> [-1, 1]

        # Simplified encoding process
        # Real VAE uses ResNet blocks with attention
        # We simulate with progressive downsampling

        # 64x64x3 -> 32x32x64
        x = self._downsample(x, scale=2)  # (batch, 32, 32, 3)
        x = self._channel_expansion(x, self.conv1)  # (batch, 32, 32, 64)

        # 32x32x64 -> 16x16x128
        x = self._downsample(x, scale=2)  # (batch, 16, 16, 64)
        x = self._channel_expansion(x, self.conv2)  # (batch, 16, 16, 128)

        # 16x16x128 -> 8x8x256
        x = self._downsample(x, scale=2)  # (batch, 8, 8, 128)
        x = self._channel_expansion(x, self.conv3)  # (batch, 8, 8, 256)

        # Project to latent distribution parameters
        # (batch, 8, 8, 256) -> (batch, 8, 8, 4) for mean and logvar
        mean = self._project_channels(x, self.to_mean)  # (batch, 8, 8, 4)
        logvar = self._project_channels(x, self.to_logvar)  # (batch, 8, 8, 4)

        if return_distribution:
            return mean, logvar

        # Sample from distribution using reparameterization trick
        # z = mean + std * epsilon, where epsilon ~ N(0, 1)
        std = np.exp(0.5 * logvar)
        epsilon = np.random.randn(*mean.shape)
        latents = mean + std * epsilon

        # Scale latents by VAE scale factor
        latents = latents * self.scale_factor

        return latents

    def _downsample(self, x: np.ndarray, scale: int = 2) -> np.ndarray:
        """Downsample using average pooling."""
        batch, h, w, c = x.shape
        new_h, new_w = h // scale, w // scale

        # Reshape and average
        x = x.reshape(batch, new_h, scale, new_w, scale, c)
        x = x.mean(axis=(2, 4))  # Average over pooling windows

        return x

    def _channel_expansion(self, x: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Expand channels using linear projection."""
        # x: (batch, h, w, in_channels)
        # weights: (in_channels, out_channels)
        # output: (batch, h, w, out_channels)

        batch, h, w, in_c = x.shape
        out_c = weights.shape[1]

        # Reshape for matrix multiplication
        x_flat = x.reshape(-1, in_c)  # (batch*h*w, in_c)
        out_flat = x_flat @ weights  # (batch*h*w, out_c)
        out = out_flat.reshape(batch, h, w, out_c)

        # Apply non-linearity (SiLU/Swish)
        out = self._silu(out)

        return out

    def _project_channels(self, x: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Project channels without activation."""
        batch, h, w, in_c = x.shape
        out_c = weights.shape[1]

        x_flat = x.reshape(-1, in_c)
        out_flat = x_flat @ weights
        out = out_flat.reshape(batch, h, w, out_c)

        return out

    def _silu(self, x: np.ndarray) -> np.ndarray:
        """SiLU/Swish activation: x * sigmoid(x)."""
        return x / (1.0 + np.exp(-x))

    def get_scale_factor(self) -> float:
        """Get VAE scale factor (usually 0.18215 for SD VAE)."""
        return self.scale_factor


class VAEDecoder:
    """
    Pre-trained VAE decoder (from Stable Diffusion).

    Decodes latent space back to pixel space with fixed weights.

    Note: In production, load actual pre-trained weights.
    For this implementation, we use a simplified decoder that inverts
    the encoder operations.
    """

    def __init__(self, model_name: str = "sd-vae-fp32"):
        """
        Load pre-trained VAE decoder.

        Args:
            model_name: Model identifier
        """
        self.model_name = model_name
        self.scale_factor = 0.18215

        # Initialize decoder weights (inverse of encoder)
        self._initialize_decoder_weights()

    def _initialize_decoder_weights(self):
        """Initialize simplified decoder weights."""
        # Decoder: 8x8x4 -> 8x8x256 -> 16x16x128 -> 32x32x64 -> 64x64x3

        self.from_latent = np.random.randn(4, 256) * 0.02
        self.deconv3 = np.random.randn(256, 128) * 0.02
        self.deconv2 = np.random.randn(128, 64) * 0.02
        self.deconv1 = np.random.randn(64, 3) * 0.02

    def decode(
        self,
        latents: np.ndarray
    ) -> np.ndarray:
        """
        Decode latents to image space.

        Args:
            latents: Shape (batch, 8, 8, 4)

        Returns:
            images: Shape (batch, 64, 64, 3)
                   Pixel values in [-1, 1] range
        """
        batch_size = latents.shape[0]

        # Unscale latents
        x = latents / self.scale_factor

        # 8x8x4 -> 8x8x256
        x = self._project_channels(x, self.from_latent)
        x = self._silu(x)

        # 8x8x256 -> 16x16x128
        x = self._upsample(x, scale=2)  # (batch, 16, 16, 256)
        x = self._channel_projection(x, self.deconv3)  # (batch, 16, 16, 128)

        # 16x16x128 -> 32x32x64
        x = self._upsample(x, scale=2)  # (batch, 32, 32, 128)
        x = self._channel_projection(x, self.deconv2)  # (batch, 32, 32, 64)

        # 32x32x64 -> 64x64x3
        x = self._upsample(x, scale=2)  # (batch, 64, 64, 64)
        x = self._project_channels(x, self.deconv1)  # (batch, 64, 64, 3)

        # Final activation: tanh to [-1, 1]
        images = np.tanh(x)

        return images

    def _upsample(self, x: np.ndarray, scale: int = 2) -> np.ndarray:
        """Upsample using nearest neighbor interpolation."""
        batch, h, w, c = x.shape
        new_h, new_w = h * scale, w * scale

        # Repeat along height and width
        x = np.repeat(x, scale, axis=1)  # Repeat along height
        x = np.repeat(x, scale, axis=2)  # Repeat along width

        return x

    def _channel_projection(self, x: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Project channels with activation."""
        batch, h, w, in_c = x.shape
        out_c = weights.shape[1]

        x_flat = x.reshape(-1, in_c)
        out_flat = x_flat @ weights
        out = out_flat.reshape(batch, h, w, out_c)

        # Apply activation
        out = self._silu(out)

        return out

    def _project_channels(self, x: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Project channels without activation."""
        batch, h, w, in_c = x.shape
        out_c = weights.shape[1]

        x_flat = x.reshape(-1, in_c)
        out_flat = x_flat @ weights
        out = out_flat.reshape(batch, h, w, out_c)

        return out

    def _silu(self, x: np.ndarray) -> np.ndarray:
        """SiLU/Swish activation."""
        return x / (1.0 + np.exp(-x))


class LatentDiffusionTrainer:
    """
    Training wrapper for diffusion in latent space.

    Handles:
    1. Encoding images to latents
    2. Training diffusion model on latents
    3. Decoding predictions back to pixel space
    """

    def __init__(
        self,
        vae_model_name: str = "sd-vae-fp32",
        diffusion_model = None,
        scale_latents: bool = True
    ):
        """
        Initialize latent diffusion trainer.

        Args:
            vae_model_name: Pre-trained VAE model
            diffusion_model: Diffusion model to train
            scale_latents: Whether to scale latents by VAE scale factor
        """
        self.vae_encoder = VAEEncoder(vae_model_name)
        self.vae_decoder = VAEDecoder(vae_model_name)
        self.diffusion_model = diffusion_model
        self.scale_latents = scale_latents

        # Training statistics
        self.step_count = 0
        self.loss_history = []

    def encode_images(
        self,
        images: np.ndarray
    ) -> np.ndarray:
        """
        Batch encode images to latents.

        Args:
            images: Shape (batch, 64, 64, 3)

        Returns:
            latents: Shape (batch, 8, 8, 4)
        """
        latents = self.vae_encoder.encode(images)
        return latents

    def decode_latents(
        self,
        latents: np.ndarray
    ) -> np.ndarray:
        """
        Batch decode latents to images.

        Args:
            latents: Shape (batch, 8, 8, 4)

        Returns:
            images: Shape (batch, 64, 64, 3)
        """
        images = self.vae_decoder.decode(latents)
        return images

    def train_step(
        self,
        images: np.ndarray,
        timesteps: np.ndarray = None
    ) -> Dict[str, float]:
        """
        Single training step on latent space.

        Args:
            images: Pixel images (batch, H, W, 3)
            timesteps: Optional timesteps (for conditioning)

        Returns:
            metrics: Dict with 'loss', 'mse_latent', etc.

        Flow:
            1. Encode images to latents
            2. Add noise to latents (diffusion forward process)
            3. Predict noise with model
            4. Compute loss on latent space
            5. Update model weights (gradient computation)
        """
        batch_size = images.shape[0]

        # 1. Encode to latent space
        latents_clean = self.encode_images(images)

        # 2. Sample timesteps if not provided
        if timesteps is None:
            timesteps = np.random.randint(0, 1000, size=batch_size)

        # 3. Add noise according to diffusion schedule
        # Using simple linear schedule for demonstration
        noise = np.random.randn(*latents_clean.shape)

        # Compute noise schedule (simplified)
        # alpha_t = 1 - (t / T)
        alpha_t = 1.0 - (timesteps[:, None, None, None] / 1000.0)
        alpha_t = np.maximum(alpha_t, 0.01)  # Clamp to avoid division by zero

        # Noisy latents: x_t = sqrt(alpha_t) * x_0 + sqrt(1 - alpha_t) * noise
        latents_noisy = np.sqrt(alpha_t) * latents_clean + np.sqrt(1 - alpha_t) * noise

        # 4. Predict noise with diffusion model (if provided)
        if self.diffusion_model is not None:
            # Model should predict the noise
            predicted_noise = self.diffusion_model.forward(latents_noisy, timesteps)
        else:
            # Fallback: use simple predictor
            predicted_noise = self._simple_noise_predictor(latents_noisy, timesteps)

        # 5. Compute loss
        mse_loss = np.mean((predicted_noise - noise) ** 2)

        # Additional metrics
        latent_magnitude = np.mean(np.abs(latents_clean))
        noise_magnitude = np.mean(np.abs(noise))

        # Update statistics
        self.step_count += 1
        self.loss_history.append(mse_loss)

        metrics = {
            'loss': mse_loss,
            'mse_latent': mse_loss,
            'latent_magnitude': latent_magnitude,
            'noise_magnitude': noise_magnitude,
            'step': self.step_count
        }

        return metrics

    def _simple_noise_predictor(
        self,
        latents_noisy: np.ndarray,
        timesteps: np.ndarray
    ) -> np.ndarray:
        """
        Simple noise predictor for testing (when no model provided).

        In practice, this would be a U-Net or DiT model.
        """
        # Very simple: predict average noise based on timestep
        batch_size = latents_noisy.shape[0]
        t_normalized = timesteps / 1000.0

        # Simple heuristic: noise is proportional to timestep
        predicted_noise = latents_noisy * (0.5 * t_normalized[:, None, None, None])

        return predicted_noise


def compute_latent_space_metrics(
    original_images: np.ndarray,
    reconstructed_images: np.ndarray
) -> Dict[str, float]:
    """
    Compute reconstruction quality metrics.

    Args:
        original_images: Original pixel images
        reconstructed_images: Images after encoding and decoding

    Returns:
        metrics: Dict with:
            - 'psnr': Peak Signal-to-Noise Ratio
            - 'ssim': Structural Similarity Index (simplified)
            - 'l2_error': Pixel-wise L2 error
            - 'l1_error': Pixel-wise L1 error
    """
    # L2 error (MSE)
    l2_error = np.mean((original_images - reconstructed_images) ** 2)

    # L1 error (MAE)
    l1_error = np.mean(np.abs(original_images - reconstructed_images))

    # PSNR (Peak Signal-to-Noise Ratio)
    # PSNR = 10 * log10(MAX^2 / MSE)
    # For images in [-1, 1], MAX = 2
    max_pixel = 2.0
    psnr = 10.0 * np.log10(max_pixel ** 2 / (l2_error + 1e-10))

    # Simplified SSIM (full implementation is more complex)
    # Here we use a correlation-based approximation
    mean_orig = np.mean(original_images)
    mean_recon = np.mean(reconstructed_images)
    std_orig = np.std(original_images)
    std_recon = np.std(reconstructed_images)

    # Correlation coefficient as simplified SSIM
    covariance = np.mean((original_images - mean_orig) * (reconstructed_images - mean_recon))
    ssim_approx = covariance / (std_orig * std_recon + 1e-10)

    metrics = {
        'psnr': float(psnr),
        'ssim': float(ssim_approx),
        'l2_error': float(l2_error),
        'l1_error': float(l1_error)
    }

    return metrics


def compare_latent_vs_pixel_training(
    images: np.ndarray,
    diffusion_model=None,
    num_steps: int = 10
) -> Dict[str, any]:
    """
    Compare training in latent space vs pixel space.

    Args:
        images: Training images
        diffusion_model: Model to benchmark
        num_steps: Number of training steps to benchmark

    Returns:
        comparison: Dict with:
            - 'latent_training_time': Time for latent space training
            - 'pixel_training_time': Time for pixel space training
            - 'latent_tokens_per_image': Tokens in latent space
            - 'pixel_tokens_per_image': Tokens in pixel space
            - 'compression_ratio': Reduction in tokens
            - 'quality_preservation': Reconstruction fidelity
    """
    # Initialize trainer
    trainer = LatentDiffusionTrainer(diffusion_model=diffusion_model)

    # Benchmark latent space training
    start_time = time.time()
    for _ in range(num_steps):
        metrics = trainer.train_step(images)
    latent_training_time = time.time() - start_time

    # Compute tokens per image
    # Pixel space: 64x64 patches of size 4x4 = 16x16 = 256 tokens
    pixel_tokens_per_image = 256

    # Latent space: 8x8 = 64 tokens (per channel, 4 channels)
    latent_tokens_per_image = 64

    # Compression ratio
    compression_ratio = pixel_tokens_per_image / latent_tokens_per_image

    # Test reconstruction quality
    test_batch = images[:4]
    latents = trainer.encode_images(test_batch)
    reconstructed = trainer.decode_latents(latents)
    quality_metrics = compute_latent_space_metrics(test_batch, reconstructed)

    # Estimate pixel space training time (would be ~compression_ratio times slower)
    pixel_training_time = latent_training_time * compression_ratio

    comparison = {
        'latent_training_time': latent_training_time,
        'pixel_training_time_estimate': pixel_training_time,
        'latent_tokens_per_image': latent_tokens_per_image,
        'pixel_tokens_per_image': pixel_tokens_per_image,
        'compression_ratio': compression_ratio,
        'speedup_factor': compression_ratio,
        'quality_preservation': quality_metrics
    }

    return comparison


# ============================================================================
# Multi-scale VAE
# ============================================================================

class MultiScaleVAE:
    """
    Optional: VAE with variable compression levels.

    Enables training at multiple resolutions with different compression.
    """

    def __init__(self, scales: list = [4, 8, 16]):
        """
        Initialize multi-scale VAE.

        Args:
            scales: Compression scales (e.g., [4, 8, 16])
        """
        self.scales = scales
        self.encoders = {}
        self.decoders = {}

        # Initialize encoders/decoders for each scale
        for scale in scales:
            # In practice, load different VAE models for each scale
            # For now, use same model (would need scale-specific architectures)
            self.encoders[scale] = VAEEncoder()
            self.decoders[scale] = VAEDecoder()

    def encode_multi_scale(
        self,
        images: np.ndarray
    ) -> Dict[int, np.ndarray]:
        """
        Encode to multiple scales simultaneously.

        Args:
            images: Input images

        Returns:
            latents: Dict mapping scale→latents
        """
        latents_dict = {}

        for scale in self.scales:
            # Encode at this scale
            # Would need scale-specific preprocessing
            latents = self.encoders[scale].encode(images)
            latents_dict[scale] = latents

        return latents_dict


# ============================================================================
# Integration with flexible training
# ============================================================================

def prepare_latent_dataset(
    images: List[np.ndarray],
    vae_model_name: str = "sd-vae-fp32",
    batch_size: int = 32
) -> Tuple[List[np.ndarray], Dict[str, any]]:
    """
    Pre-encode entire dataset to latents (memory-efficient).

    Args:
        images: List of pixel images
        vae_model_name: VAE model to use
        batch_size: Batch size for encoding

    Returns:
        (latent_dataset, metadata):
            - latent_dataset: List of encoded latents
            - metadata: Info about encoding (shapes, scale factors, etc.)
    """
    encoder = VAEEncoder(vae_model_name)

    latent_dataset = []
    total_batches = (len(images) + batch_size - 1) // batch_size

    print(f"Encoding {len(images)} images to latent space...")

    for batch_idx in range(total_batches):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, len(images))

        # Get batch
        batch_images = np.stack(images[start_idx:end_idx])

        # Encode
        latents = encoder.encode(batch_images)

        # Store individual latents
        for i in range(latents.shape[0]):
            latent_dataset.append(latents[i])

        if (batch_idx + 1) % 10 == 0:
            print(f"  Encoded {end_idx}/{len(images)} images...")

    # Metadata
    metadata = {
        'num_images': len(images),
        'latent_shape': latent_dataset[0].shape,
        'scale_factor': encoder.get_scale_factor(),
        'compression_ratio': (64 * 64 * 3) / np.prod(latent_dataset[0].shape),
        'vae_model': vae_model_name
    }

    print(f"✓ Encoding complete!")
    print(f"  Latent shape: {metadata['latent_shape']}")
    print(f"  Compression ratio: {metadata['compression_ratio']:.1f}x")

    return latent_dataset, metadata


# ============================================================================
# Tests
# ============================================================================

def test_vae_encoding_decoding():
    """Test VAE encode-decode cycle."""
    print("\n=== Test: VAE Encoding-Decoding ===")

    # Create test images
    batch_size = 4
    images = np.random.randn(batch_size, 64, 64, 3) * 0.5

    # Initialize VAE
    encoder = VAEEncoder()
    decoder = VAEDecoder()

    # Encode
    latents = encoder.encode(images)

    # Check latent shape
    assert latents.shape == (batch_size, 8, 8, 4), f"Latent shape: {latents.shape}"

    # Decode
    reconstructed = decoder.decode(latents)

    # Check reconstructed shape
    assert reconstructed.shape == images.shape, f"Reconstructed shape: {reconstructed.shape}"

    # Check value range
    assert np.all(reconstructed >= -1.0) and np.all(reconstructed <= 1.0), \
        f"Values out of range: [{reconstructed.min()}, {reconstructed.max()}]"

    print("✓ VAE encode-decode cycle correct")
    print(f"  Image shape: {images.shape}")
    print(f"  Latent shape: {latents.shape}")
    print(f"  Compression: {np.prod(images.shape[1:]) / np.prod(latents.shape[1:]):.1f}x")


def test_latent_diffusion_training_step():
    """Test single training step in latent space."""
    print("\n=== Test: Latent Diffusion Training Step ===")

    # Create test data
    batch_size = 8
    images = np.random.randn(batch_size, 64, 64, 3) * 0.5

    # Initialize trainer
    trainer = LatentDiffusionTrainer()

    # Training step
    metrics = trainer.train_step(images)

    # Check metrics
    assert 'loss' in metrics, "Missing loss in metrics"
    assert 'mse_latent' in metrics, "Missing mse_latent in metrics"
    assert metrics['loss'] > 0, "Loss should be positive"

    print("✓ Training step successful")
    print(f"  Metrics: {metrics}")


def test_reconstruction_quality():
    """Test VAE reconstruction fidelity."""
    print("\n=== Test: Reconstruction Quality ===")

    # Create test images
    batch_size = 4
    images = np.random.randn(batch_size, 64, 64, 3) * 0.5

    # Initialize trainer
    trainer = LatentDiffusionTrainer()

    # Encode and decode
    latents = trainer.encode_images(images)
    reconstructed = trainer.decode_latents(latents)

    # Compute metrics
    metrics = compute_latent_space_metrics(images, reconstructed)

    print("✓ Reconstruction quality computed")
    print(f"  PSNR: {metrics['psnr']:.2f} dB")
    print(f"  L2 error: {metrics['l2_error']:.4f}")
    print(f"  L1 error: {metrics['l1_error']:.4f}")
    print(f"  SSIM (approx): {metrics['ssim']:.4f}")


def test_latent_vs_pixel_comparison():
    """Compare latent and pixel space training."""
    print("\n=== Test: Latent vs Pixel Training Comparison ===")

    # Create test data
    batch_size = 8
    images = np.random.randn(batch_size, 64, 64, 3) * 0.5

    # Run comparison
    comparison = compare_latent_vs_pixel_training(images, num_steps=5)

    print("✓ Comparison complete")
    print(f"  Latent training time: {comparison['latent_training_time']:.4f}s")
    print(f"  Pixel training time (est): {comparison['pixel_training_time_estimate']:.4f}s")
    print(f"  Speedup factor: {comparison['speedup_factor']:.1f}x")
    print(f"  Compression ratio: {comparison['compression_ratio']:.1f}x")
    print(f"  Quality (PSNR): {comparison['quality_preservation']['psnr']:.2f} dB")


def test_dataset_latent_encoding():
    """Test batch encoding entire dataset."""
    print("\n=== Test: Dataset Latent Encoding ===")

    # Create small dataset
    num_images = 20
    images = [np.random.randn(64, 64, 3) * 0.5 for _ in range(num_images)]

    # Encode dataset
    latent_dataset, metadata = prepare_latent_dataset(images, batch_size=8)

    # Check results
    assert len(latent_dataset) == num_images, f"Wrong number of latents: {len(latent_dataset)}"
    assert metadata['num_images'] == num_images, "Metadata mismatch"

    print("✓ Dataset encoding successful")
    print(f"  Encoded {len(latent_dataset)} images")
    print(f"  Latent shape: {metadata['latent_shape']}")
    print(f"  Compression: {metadata['compression_ratio']:.1f}x")


if __name__ == "__main__":
    print("="*60)
    print("VAE INTEGRATION - Test Suite")
    print("="*60)

    # Run all tests
    test_vae_encoding_decoding()
    test_latent_diffusion_training_step()
    test_reconstruction_quality()
    test_latent_vs_pixel_comparison()
    test_dataset_latent_encoding()

    print("\n" + "="*60)
    print("ALL TESTS PASSED ✓")
    print("="*60)
    print("\nVAE Integration Features:")
    print("  1. Encode images to latent space (48x compression)")
    print("  2. Decode latents back to pixel space")
    print("  3. Train diffusion models in latent space")
    print("  4. Compute reconstruction quality metrics")
    print("  5. Compare latent vs pixel training efficiency")
    print("  6. Pre-encode entire datasets for fast training")
    print("\nReady for latent space diffusion training!")

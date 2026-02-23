#!/usr/bin/env python3
"""
Video Prediction Model Training on Game of Life

This example demonstrates:
- Spatiotemporal modeling (3D convolutions)
- Video prediction (next-frame prediction)
- Recurrent inference (autoregressive video generation)
- Conway's Game of Life as a deterministic benchmark
- GPU-accelerated dataset generation
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np

# Import Game of Life dataset from same directory
from life_dataset import GameOfLifeDataset, create_collate_fn


class VideoConvBlock(nn.Module):
    """
    3D Convolutional block for video processing.

    Uses (T, H, W) convolutions to capture spatiotemporal patterns.
    """

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()

        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )
        self.norm = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        """
        Args:
            x: (B, C, T, H, W)

        Returns:
            (B, out_C, T', H', W')
        """
        x = self.conv(x)
        x = self.norm(x)
        x = self.relu(x)
        return x


class SimpleVideoPredictionModel(nn.Module):
    """
    Simple 3D CNN for video prediction.

    Architecture:
    - 3D convolution encoder (capture spatiotemporal features)
    - 3D convolution decoder (predict future frames)

    Task: Given frames [0, 1, ..., T-1], predict frame T
    """

    def __init__(self, in_channels=1, hidden_dim=32, num_layers=3):
        super().__init__()

        # Encoder: compress spatiotemporal information
        encoder_layers = []
        curr_dim = in_channels

        for i in range(num_layers):
            encoder_layers.append(
                VideoConvBlock(curr_dim, hidden_dim, kernel_size=3, padding=1)
            )
            curr_dim = hidden_dim

        self.encoder = nn.Sequential(*encoder_layers)

        # Decoder: predict next frame
        # Output: (B, 1, 1, H, W) - single frame prediction
        self.decoder = nn.Sequential(
            VideoConvBlock(hidden_dim, hidden_dim // 2, kernel_size=3, padding=1),
            nn.Conv3d(hidden_dim // 2, in_channels, kernel_size=3, padding=1),
        )

    def forward(self, x):
        """
        Predict next frame from input sequence.

        Args:
            x: Input video (B, C, T, H, W)

        Returns:
            Predicted next frame (B, C, 1, H, W)
        """
        # Encode spatiotemporal features
        features = self.encoder(x)  # (B, hidden_dim, T, H, W)

        # Decode to single frame
        # Take temporal features and compress to single time step
        prediction = self.decoder(features)  # (B, 1, T, H, W)

        # Take last temporal position as prediction
        next_frame = prediction[:, :, -1:, :, :]  # (B, 1, 1, H, W)

        return next_frame

    def predict_sequence(self, initial_frames, num_predictions):
        """
        Autoregressively predict multiple future frames.

        Args:
            initial_frames: (B, C, T, H, W) - context frames
            num_predictions: Number of frames to predict

        Returns:
            (B, C, num_predictions, H, W) - predicted frames
        """
        predictions = []
        current_sequence = initial_frames

        for _ in range(num_predictions):
            # Predict next frame
            next_frame = self.forward(current_sequence)  # (B, C, 1, H, W)
            predictions.append(next_frame)

            # Update sequence: drop oldest frame, add prediction
            current_sequence = torch.cat([
                current_sequence[:, :, 1:, :, :],  # Drop first frame
                next_frame  # Add prediction
            ], dim=2)

        # Stack predictions
        return torch.cat(predictions, dim=2)  # (B, C, num_predictions, H, W)


def train_video_model(
    num_samples=1000,
    num_epochs=10,
    batch_size=16,
    learning_rate=1e-3,
    num_frames=16,
    context_frames=8,
    height=64,
    width=64,
    device='cuda',
    use_wandb=False,
):
    """
    Train video prediction model on Game of Life.

    Args:
        num_samples: Number of training sequences
        num_epochs: Training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        num_frames: Total frames in dataset sequences
        context_frames: Number of frames to use as context
        height: Frame height
        width: Frame width
        device: Device
        use_wandb: W&B logging

    Returns:
        Training results dict
    """
    # Initialize W&B
    if use_wandb:
        import wandb
        wandb.init(
            project="mlops-mcp-video",
            name="game-of-life-prediction",
            config={
                "num_samples": num_samples,
                "num_epochs": num_epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "num_frames": num_frames,
                "context_frames": context_frames,
            }
        )

    print("=" * 70)
    print("Video Prediction Training on Game of Life")
    print("=" * 70)

    # Create dataset
    dataset = GameOfLifeDataset(
        num_samples=num_samples,
        num_frames=num_frames,
        height=height,
        width=width,
        density=0.3,
        use_patterns=False,
        device=device,
    )

    collate_fn = create_collate_fn(
        num_frames=num_frames,
        height=height,
        width=width,
        density=0.3,
        device=device,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,  # GPU generation
    )

    # Create model
    model = SimpleVideoPredictionModel(
        in_channels=1,
        hidden_dim=32,
        num_layers=3,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    # Optimizer and loss
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.BCEWithLogitsLoss()  # Binary cross-entropy for binary predictions

    # Training loop
    print("\nTraining...")
    all_losses = []

    for epoch in range(num_epochs):
        model.train()
        epoch_losses = []

        for batch_idx, video_batch in enumerate(loader):
            # video_batch: (B, T, 1, H, W)
            # Reshape to (B, C, T, H, W) for 3D conv
            video_batch = video_batch.transpose(1, 2)  # (B, 1, T, H, W)

            # Split into context and target
            context = video_batch[:, :, :context_frames, :, :]  # (B, 1, context_T, H, W)
            target = video_batch[:, :, context_frames:context_frames+1, :, :]  # (B, 1, 1, H, W)

            # Predict next frame
            prediction = model(context)  # (B, 1, 1, H, W)

            # Compute loss
            loss = criterion(prediction, target)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.item())

            # Log every 20 batches
            if batch_idx % 20 == 0:
                print(f"Epoch {epoch+1}/{num_epochs}, Batch {batch_idx}: Loss = {loss.item():.6f}")

            if use_wandb:
                wandb.log({
                    "loss": loss.item(),
                    "epoch": epoch,
                    "batch": batch_idx,
                })

        avg_loss = np.mean(epoch_losses)
        all_losses.append(avg_loss)
        print(f"\nEpoch {epoch+1}/{num_epochs} - Avg Loss: {avg_loss:.6f}")

        if use_wandb:
            wandb.log({"epoch_loss": avg_loss, "epoch": epoch})

    # Evaluation: test autoregressive prediction
    print("\n" + "=" * 70)
    print("Testing Autoregressive Prediction")
    print("=" * 70)

    model.eval()
    with torch.no_grad():
        # Get a test batch
        test_batch = next(iter(loader))  # (B, T, 1, H, W)
        test_batch = test_batch.transpose(1, 2)  # (B, 1, T, H, W)

        # Use first 8 frames as context
        test_context = test_batch[:, :, :context_frames, :, :]

        # Predict next 8 frames autoregressively
        predictions = model.predict_sequence(test_context, num_predictions=8)

        # Compare with ground truth
        ground_truth = test_batch[:, :, context_frames:, :, :]

        # Compute accuracy (binary)
        pred_binary = (torch.sigmoid(predictions) > 0.5).float()
        accuracy = (pred_binary == ground_truth).float().mean().item()

        print(f"Autoregressive prediction accuracy: {accuracy:.4f}")

        # Sample visualization data
        if use_wandb:
            import wandb

            # Log first sequence
            gt_frames = ground_truth[0, 0].cpu().numpy()  # (8, H, W)
            pred_frames = pred_binary[0, 0].cpu().numpy()  # (8, H, W)

            # Log as images
            images = []
            for t in range(min(8, ground_truth.shape[2])):
                gt_img = (gt_frames[t] * 255).astype(np.uint8)
                pred_img = (pred_frames[t] * 255).astype(np.uint8)

                images.append(wandb.Image(gt_img, caption=f"GT Frame {t}"))
                images.append(wandb.Image(pred_img, caption=f"Pred Frame {t}"))

            wandb.log({"predictions": images})

    print("\n" + "=" * 70)
    print("Training Complete!")
    print("=" * 70)
    print(f"Final Loss: {all_losses[-1]:.6f}")
    print(f"Prediction Accuracy: {accuracy:.4f}")

    if use_wandb:
        wandb.log({
            "final_loss": all_losses[-1],
            "final_accuracy": accuracy,
        })
        wandb.finish()

    return {
        "final_loss": float(all_losses[-1]),
        "all_losses": [float(l) for l in all_losses],
        "accuracy": float(accuracy),
        "num_epochs": num_epochs,
    }


if __name__ == "__main__":
    # Check for CUDA
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Run training
    results = train_video_model(
        num_samples=1000,
        num_epochs=10,
        batch_size=16,
        learning_rate=1e-3,
        num_frames=16,
        context_frames=8,
        height=64,
        width=64,
        device=device,
        use_wandb=False,
    )

    print("\nResults:", results)

#!/usr/bin/env python3
"""
Simple Linear Regression Training Example

This is the simplest possible training example to demonstrate:
- PyTorch DataLoader and training loop
- Basic gradient descent optimization
- Weights & Biases logging (in offline mode)
- Model evaluation

The task: Learn a linear function y = 3x + 1.5 from noisy data.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader


def generate_dataset(num_samples=128, seed=42):
    """
    Generate synthetic linear regression data.

    Ground truth: y = 3x + 1.5 + noise

    Args:
        num_samples: Number of training samples
        seed: Random seed for reproducibility

    Returns:
        TensorDataset with (x, y) pairs
    """
    generator = torch.Generator().manual_seed(seed)

    # Generate random x values
    x = torch.randn(num_samples, 1, generator=generator)

    # Generate y with linear relationship + noise
    noise = 0.05 * torch.randn(num_samples, 1, generator=generator)
    y = 3.0 * x + 1.5 + noise

    return TensorDataset(x, y)


def train_linear(
    num_samples=128,
    num_epochs=20,
    batch_size=32,
    learning_rate=0.1,
    device='cpu',
    use_wandb=False,
):
    """
    Train a simple linear regression model.

    Args:
        num_samples: Number of training samples
        num_epochs: Number of training epochs
        batch_size: Batch size for training
        learning_rate: Learning rate for SGD optimizer
        device: Device to train on ('cpu' or 'cuda')
        use_wandb: Whether to log to Weights & Biases

    Returns:
        Dictionary with training results
    """
    # Initialize W&B if requested
    if use_wandb:
        import wandb
        wandb.init(
            project="mlops-mcp-linear",
            name="linear-regression",
            config={
                "num_samples": num_samples,
                "num_epochs": num_epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
            }
        )

    print("=" * 60)
    print("Linear Regression Training")
    print("=" * 60)
    print(f"Samples: {num_samples}, Epochs: {num_epochs}, LR: {learning_rate}")
    print(f"Device: {device}")

    # Create dataset and dataloader
    dataset = generate_dataset(num_samples)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Create model: single linear layer (1 input -> 1 output)
    model = nn.Linear(1, 1).to(device)

    # Optimizer and loss function
    optimizer = optim.SGD(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    # Training loop
    print("\nTraining...")
    for epoch in range(num_epochs):
        epoch_losses = []

        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            # Forward pass
            predictions = model(batch_x)
            loss = criterion(predictions, batch_y)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.item())

        # Calculate average loss for this epoch
        avg_loss = sum(epoch_losses) / len(epoch_losses)

        # Log to W&B
        if use_wandb:
            wandb.log({"loss": avg_loss, "epoch": epoch})

        # Print progress every 5 epochs
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{num_epochs}: Loss = {avg_loss:.6f}")

    # Final evaluation
    model.eval()
    with torch.no_grad():
        x_test, y_test = dataset.tensors
        x_test = x_test.to(device)
        y_test = y_test.to(device)
        predictions = model(x_test)
        final_loss = criterion(predictions, y_test).item()

    # Extract learned parameters
    weight = model.weight.item()
    bias = model.bias.item()

    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Final Loss: {final_loss:.6f}")
    print(f"Learned Parameters:")
    print(f"  Weight (slope): {weight:.4f} (target: 3.0)")
    print(f"  Bias (intercept): {bias:.4f} (target: 1.5)")
    print()

    if use_wandb:
        wandb.log({
            "final_loss": final_loss,
            "learned_weight": weight,
            "learned_bias": bias,
        })
        wandb.finish()

    return {
        "final_loss": final_loss,
        "weight": weight,
        "bias": bias,
        "num_epochs": num_epochs,
    }


if __name__ == "__main__":
    # Run training
    results = train_linear(
        num_samples=128,
        num_epochs=20,
        batch_size=32,
        learning_rate=0.1,
        device='cpu',
        use_wandb=False,
    )

    print("Results:", results)

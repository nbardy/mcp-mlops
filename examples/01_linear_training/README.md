# Example 1: Linear Regression Training

The simplest possible training example to get started with PyTorch and the MLOps MCP framework.

## What This Example Demonstrates

- **Task**: Learn a linear function `y = 3x + 1.5` from noisy synthetic data
- **Model**: Single-layer linear model (`torch.nn.Linear`)
- **Optimization**: Stochastic Gradient Descent (SGD)
- **Logging**: Weights & Biases integration (optional)
- **Training Loop**: Basic PyTorch training pattern with DataLoader

## Quick Start

```bash
# From the examples/01_linear_training directory
python train_linear.py
```

Expected output:
```
Linear Regression Training
============================================================
Samples: 128, Epochs: 20, LR: 0.1
Device: cpu

Training...
Epoch 5/20: Loss = 0.003456
Epoch 10/20: Loss = 0.002891
Epoch 15/20: Loss = 0.002734
Epoch 20/20: Loss = 0.002678

============================================================
Training Complete!
============================================================
Final Loss: 0.002678
Learned Parameters:
  Weight (slope): 2.9987 (target: 3.0)
  Bias (intercept): 1.4956 (target: 1.5)
```

## Code Structure

```python
# 1. Generate synthetic data
dataset = generate_dataset(num_samples=128)

# 2. Create model and optimizer
model = nn.Linear(1, 1)
optimizer = optim.SGD(model.parameters(), lr=0.1)
criterion = nn.MSELoss()

# 3. Training loop
for epoch in range(num_epochs):
    for batch_x, batch_y in loader:
        predictions = model(batch_x)
        loss = criterion(predictions, batch_y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

## Parameters You Can Modify

Edit the `train_linear()` call in `__main__` to experiment:

```python
results = train_linear(
    num_samples=128,      # More samples = better fit
    num_epochs=20,        # More epochs = longer training
    batch_size=32,        # Larger batches = faster but less noisy gradients
    learning_rate=0.1,    # Higher LR = faster convergence (but can overshoot)
    device='cpu',         # Change to 'cuda' if GPU available
    use_wandb=False,      # Set to True to log to W&B
)
```

## Expected Results

The model should learn parameters very close to the ground truth:
- **Target slope**: 3.0
- **Target intercept**: 1.5
- **Typical final loss**: ~0.0025 (from noise)

## Learning Objectives

This example teaches:
1. How to create synthetic datasets with PyTorch
2. The basic training loop pattern (forward, loss, backward, step)
3. How to evaluate model performance
4. How to extract learned model parameters
5. Integration with W&B for experiment tracking

## Next Steps

Once you understand this example, move to:
- **Example 2** (DiT Training): Learn about diffusion transformers and patch-based models
- **Example 3** (GPT Training): Explore autoregressive sequence modeling
- **Example 4** (Video Training): Work with temporal data and the Game of Life

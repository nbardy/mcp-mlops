"""Utility helpers for a tiny linear regression smoke test with Torch, WandB, and Modal."""

from __future__ import annotations

import os
from typing import Dict, Optional


def _make_dataset(num_samples: int = 128):
    import torch
    generator = torch.Generator().manual_seed(42)
    x = torch.randn(num_samples, 1, generator=generator)
    noise = 0.05 * torch.randn(num_samples, 1, generator=generator)
    y = 3.0 * x + 1.5 + noise
    return torch.utils.data.TensorDataset(x, y)


def train_linear(
    steps: int = 200,
    lr: float = 0.1,
    device: Optional[str] = "cpu",
    project: str = "mlops-mcp-smoke",
) -> Dict[str, object]:
    """Train a linear layer and log to WandB in disabled mode.

    Defaults to CPU to avoid GPU costs. Pass `device="cuda"` (or any torch device string)
    when you explicitly want to target the GPU path.
    """
    import torch
    import wandb

    target_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    os.environ.setdefault("WANDB_MODE", "disabled")
    run = wandb.init(project=project, mode="disabled")

    dataset = _make_dataset()
    loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)

    model = torch.nn.Linear(1, 1).to(target_device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()

    step = 0
    for epoch in range(max(1, steps // len(loader) + 1)):
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(target_device)
            batch_y = batch_y.to(target_device)
            optimizer.zero_grad(set_to_none=True)
            preds = model(batch_x)
            loss = loss_fn(preds, batch_y)
            loss.backward()
            optimizer.step()
            wandb.log({"loss": float(loss.item()), "step": step})
            step += 1
            if step >= steps:
                break
        if step >= steps:
            break

    final_weights = {name: param.detach().cpu().clone() for name, param in model.named_parameters()}
    with torch.no_grad():
        preds = model(dataset.tensors[0].to(target_device))
        final_loss = float(loss_fn(preds, dataset.tensors[1].to(target_device)).item())

    wandb.finish()

    return {
        "loss": final_loss,
        "device": str(target_device),
        "weights": {name: tensor.tolist() for name, tensor in final_weights.items()},
        "steps": step,
        "wandb_run_id": run.id if run else None,
    }


try:
    import modal

    app = modal.App("mlops-mcp-linear-smoke")
    image = modal.Image.debian_slim().pip_install("torch", "wandb")

    @app.function(image=image, timeout=600)
    def train_linear_remote(steps: int = 200, lr: float = 0.1) -> Dict[str, object]:
        return train_linear(steps=steps, lr=lr)

    @app.local_entrypoint()
    def main(steps: int = 200, lr: float = 0.1) -> None:
        result = train_linear_remote.remote(steps=steps, lr=lr)
        print(result)
except Exception:
    # Modal not installed. Tests import train_linear without Modal dependency.
    pass

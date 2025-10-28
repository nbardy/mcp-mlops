#!/usr/bin/env python3
"""
Modal Training Function (MTF) Pattern Template

This file serves as the CANONICAL TEMPLATE for all training functions in the RL Researcher Arena.
ALL training modes MUST follow this 10-step structure for consistency and maintainability.

Pattern Reference: MASTER_PATTERN_DOCUMENTATION.md, Pattern 1
Documentation: DRAFT_03_MASTER_PLAYBOOK.md, Part 4 (Implementation Cookbook)

CRITICAL DESIGN PRINCIPLES:
1. Imports MUST be inside function (Modal requirement - container isolation)
2. W&B init MUST happen BEFORE training (UI needs run_id immediately)
3. exec() user code AFTER namespace prepared (security + isolation)
4. Training loop MUST log to W&B every N steps (real-time UI updates)
5. Return MUST be structured dict (not string, not None)

DO NOT modify this order without updating:
- MASTER_PATTERN_DOCUMENTATION.md
- All 4 existing training functions (gpt, dit, gsplat, diffusion_llm)
- Test suite expectations

Time to add new mode using this template: ~2 hours (was 8 hours without)
"""

import modal
from typing import Dict, Any

# This would be defined in your arena file
# app = modal.App("rl-researcher-arena")
# training_image = modal.Image.debian_slim(...).pip_install(...)

# @app.function(image=training_image, gpu="T4", timeout=600)
def train_MODE_model(model_code: str, model_name: str) -> Dict[str, Any]:
    """
    Train MODE model from LLM-generated code following 10-step MTF pattern.

    This function demonstrates the canonical structure that ALL training modes
    must follow. The 10-step pattern ensures:
    - Consistent behavior across all modes
    - Predictable error handling
    - Real-time W&B tracking for UI
    - Proper resource cleanup
    - Structured return values

    CRITICAL ORDER (DO NOT CHANGE):
    1. Imports (inside function for Modal container isolation)
    2. Configuration (hyperparameters, device setup)
    3. W&B initialization FIRST (UI needs run_id before training starts)
    4. Execute user code (dynamic class loading via exec())
    5. Dynamic class discovery (find the ModelClass in namespace)
    6. Dataset setup (load/create appropriate dataset)
    7. Model instantiation (create model instance on device)
    8. Training loop (with W&B logging every N steps)
    9. Generate samples (5 outputs for evaluation)
    10. Structured return (consistent dict format)

    Args:
        model_code (str): Python code defining MODEModel(nn.Module).
                         Must implement forward(x) -> output.
                         Example for GPT:
                             class GPTModel(nn.Module):
                                 def __init__(self, vocab_size=256):
                                     super().__init__()
                                     self.embed = nn.Embedding(vocab_size, 128)
                                     # ... rest of architecture

                                 def forward(self, x):
                                     return self.embed(x)
                                     # ... rest of forward pass

        model_name (str): User-provided name for W&B tracking.
                         Used as run name in W&B dashboard.
                         Example: "MyGPT_v1", "DiT_baseline", etc.

    Returns:
        dict: Training results with EXACTLY this structure:
            {
                "status": "success" | "error",
                "wandb_run_id": str | None,      # W&B run ID for tracking
                "wandb_url": str | None,          # Direct link to W&B dashboard
                "samples": list[str] | None,      # Always 5 elements if success
                "metrics": {                      # Final metrics dict
                    "final_train_loss": float,
                    "training_time_seconds": float,
                    "total_steps": int,
                    # ... mode-specific metrics
                },
                "error": str | None               # Error message if failed
            }

    Example Usage:
        # In arena_localhost.py:
        @app.function(image=training_image, gpu="T4", timeout=600)
        def train_gpt_model(model_code: str, model_name: str):
            # Follow this template exactly
            ...

    See Also:
        - MASTER_PATTERN_DOCUMENTATION.md: Complete pattern documentation
        - DRAFT_03_MASTER_PLAYBOOK.md: Implementation recipes
        - arena_localhost.py: Live examples of this pattern
    """

    # =========================================================================
    # STEP 1: Imports
    # =========================================================================
    # CRITICAL: Imports MUST be inside function for Modal container isolation
    # Modal runs each function in a separate container - imports at module level
    # fail because the Modal image hasn't been built yet at parse time.

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    import wandb
    import time
    from typing import Optional

    # =========================================================================
    # STEP 2: Configuration
    # =========================================================================
    # Define all hyperparameters and settings upfront for clarity

    # Training hyperparameters
    max_steps = 100              # Total training steps (adjust per mode)
    batch_size = 32              # Batch size
    learning_rate = 1e-3         # Learning rate
    log_interval = 10            # Log to W&B every N steps

    # Device setup
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Mode-specific config
    # Example for GPT: vocab_size, seq_length
    # Example for DiT: image_size, diffusion_steps
    # Example for GSplat: num_gaussians, scene_bounds

    train_start_time = time.time()

    # =========================================================================
    # STEP 3: W&B Initialization (CRITICAL - MUST BE FIRST)
    # =========================================================================
    # Initialize W&B BEFORE any training begins.
    # The UI polls for wandb_run_id immediately after training starts.
    # If W&B init happens later, the UI will show "waiting..." indefinitely.

    try:
        run = wandb.init(
            project="rl-researcher-arena",
            name=model_name,
            config={
                "mode": "MODE",                    # Replace with actual mode
                "max_steps": max_steps,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "device": device,
            }
        )
        run_id = run.id
        run_url = run.url
        wandb_available = True

        print(f"[{model_name}] W&B initialized: {run_url}")

    except Exception as e:
        # Graceful degradation if W&B is unavailable
        print(f"[{model_name}] W&B unavailable: {e}")
        print(f"[{model_name}] Training will continue without W&B tracking")
        run = None
        run_id = None
        run_url = None
        wandb_available = False

    # =========================================================================
    # STEP 4: Execute User Code
    # =========================================================================
    # Use exec() to dynamically load the LLM-generated model code.
    # Namespace isolation prevents malicious code from accessing globals.

    print(f"[{model_name}] Executing user-provided model code...")

    # Prepare namespace with only allowed modules
    namespace = {
        "__builtins__": __builtins__,
        "torch": torch,
        "nn": nn,
        "F": F,
        # Add other safe modules as needed
        # DO NOT include: os, sys, subprocess, eval, exec, open, file I/O
    }

    try:
        exec(model_code, namespace)
    except SyntaxError as e:
        error_msg = f"Syntax error in generated code: {e}"
        print(f"[{model_name}] ERROR: {error_msg}")

        if wandb_available:
            wandb.finish(exit_code=1)

        return {
            "status": "error",
            "wandb_run_id": run_id,
            "wandb_url": run_url,
            "samples": None,
            "metrics": None,
            "error": error_msg
        }

    except Exception as e:
        error_msg = f"Runtime error in generated code: {e}"
        print(f"[{model_name}] ERROR: {error_msg}")

        if wandb_available:
            wandb.finish(exit_code=1)

        return {
            "status": "error",
            "wandb_run_id": run_id,
            "wandb_url": run_url,
            "samples": None,
            "metrics": None,
            "error": error_msg
        }

    # =========================================================================
    # STEP 5: Dynamic Class Discovery
    # =========================================================================
    # Find the model class in the namespace.
    # Try mode-specific name first (e.g., "GPTModel"), then fallback to
    # finding any nn.Module subclass.

    print(f"[{model_name}] Discovering model class in namespace...")

    # Try mode-specific name first
    ModelClass = namespace.get("MODEModel")  # Replace MODE with actual name

    if ModelClass is None:
        # Fallback: Find any nn.Module subclass
        for name, obj in namespace.items():
            if isinstance(obj, type) and issubclass(obj, nn.Module) and obj != nn.Module:
                ModelClass = obj
                print(f"[{model_name}] Found model class: {name}")
                break

    if ModelClass is None:
        error_msg = "No valid nn.Module subclass found in generated code"
        print(f"[{model_name}] ERROR: {error_msg}")

        if wandb_available:
            wandb.finish(exit_code=1)

        return {
            "status": "error",
            "wandb_run_id": run_id,
            "wandb_url": run_url,
            "samples": None,
            "metrics": None,
            "error": error_msg
        }

    # =========================================================================
    # STEP 6: Dataset Setup
    # =========================================================================
    # Load or create the dataset appropriate for this training mode.
    # Examples:
    # - GPT: CharDataset with Shakespeare text
    # - DiT: MNIST or Julia fractals
    # - GSplat: Synthetic 3D scenes
    # - Diffusion LLM: Shakespeare text with discrete diffusion

    print(f"[{model_name}] Setting up dataset...")

    # Example: Simple synthetic dataset
    class DummyDataset(Dataset):
        def __init__(self, num_samples=1000):
            self.num_samples = num_samples

        def __len__(self):
            return self.num_samples

        def __getitem__(self, idx):
            # Replace with actual data loading
            return torch.randn(128)  # Example: random tensor

    dataset = DummyDataset(num_samples=1000)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # For real implementations, see:
    # - train_examples/gpt_task.py: get_hf_datasets()
    # - examples/02_dit_training/fractal_dataset.py: JuliaFractalDataset

    # =========================================================================
    # STEP 7: Model Instantiation
    # =========================================================================
    # Create model instance and move to device.
    # Handle both parameterized and non-parameterized constructors.

    print(f"[{model_name}] Instantiating model...")

    try:
        # Try with mode-specific parameters first
        # Example for GPT: model = ModelClass(vocab_size=vocab_size)
        # Example for DiT: model = ModelClass(image_size=32)
        model = ModelClass().to(device)
    except TypeError:
        # Fallback: Try without parameters
        try:
            model = ModelClass().to(device)
        except Exception as e:
            error_msg = f"Failed to instantiate model: {e}"
            print(f"[{model_name}] ERROR: {error_msg}")

            if wandb_available:
                wandb.finish(exit_code=1)

            return {
                "status": "error",
                "wandb_run_id": run_id,
                "wandb_url": run_url,
                "samples": None,
                "metrics": None,
                "error": error_msg
            }

    # Setup optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    print(f"[{model_name}] Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # =========================================================================
    # STEP 8: Training Loop (with W&B Logging)
    # =========================================================================
    # Train the model and log metrics to W&B every N steps.
    # CRITICAL: Must log regularly for real-time UI updates.

    print(f"[{model_name}] Starting training loop...")

    model.train()
    step = 0
    total_loss = 0.0

    for epoch in range((max_steps // len(dataloader)) + 1):
        for batch in dataloader:
            if step >= max_steps:
                break

            # Move batch to device
            batch = batch.to(device)

            # Forward pass (mode-specific logic here)
            # Example for GPT: logits = model(input_ids); loss = F.cross_entropy(...)
            # Example for DiT: pred_noise = model(noisy_images, timesteps); loss = F.mse_loss(...)

            # Dummy example:
            output = model(batch)
            loss = F.mse_loss(output, torch.zeros_like(output))

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            # Log to W&B
            if wandb_available and step % log_interval == 0:
                wandb.log({
                    "train_loss": loss.item(),
                    "step": step,
                    "epoch": epoch,
                })

            # Console logging
            if step % log_interval == 0:
                avg_loss = total_loss / (step + 1)
                print(f"[{model_name}] Step {step}/{max_steps} | Loss: {loss.item():.4f} | Avg: {avg_loss:.4f}")

            step += 1

    final_loss = total_loss / max_steps
    training_time_seconds = time.time() - train_start_time

    print(f"[{model_name}] Training complete! Final loss: {final_loss:.4f}")

    # =========================================================================
    # STEP 9: Generate Samples
    # =========================================================================
    # Generate exactly 5 samples for evaluation and display in UI.
    # All modes must return 5 samples (can be text, images, videos, etc.)

    print(f"[{model_name}] Generating 5 samples...")

    model.eval()
    samples = []

    with torch.no_grad():
        for i in range(5):
            # Mode-specific generation logic
            # Example for GPT: Generate text sequence
            # Example for DiT: Generate image from noise
            # Example for GSplat: Render 3D scene

            # Dummy example:
            sample_output = model(torch.randn(1, 128).to(device))
            sample_str = f"Sample {i+1}: {sample_output.mean().item():.4f}"
            samples.append(sample_str)

            print(f"[{model_name}] Generated sample {i+1}/5")

    # =========================================================================
    # STEP 10: Structured Return
    # =========================================================================
    # Return results in EXACTLY this format.
    # The UI depends on this structure - do not change field names!

    if wandb_available:
        wandb.finish()

    result = {
        "status": "success",
        "wandb_run_id": run_id,
        "wandb_url": run_url,
        "samples": samples,  # Must be list of 5 strings/objects
        "metrics": {
            "final_train_loss": final_loss,
            "training_time_seconds": training_time_seconds,
            "total_steps": max_steps,
            # Add mode-specific metrics here
            # Example: "final_val_loss", "gpu_memory_mb", etc.
        },
        "error": None
    }

    print(f"[{model_name}] Training function complete!")
    print(f"[{model_name}] W&B run: {run_url}")

    return result


# =============================================================================
# Usage Example
# =============================================================================

if __name__ == "__main__":
    # Example model code (what LLM would generate)
    example_model_code = """
import torch.nn as nn

class MODEModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(128, 128)

    def forward(self, x):
        return self.fc(x)
"""

    # Call the training function (in practice, this is called via Modal.remote())
    result = train_MODE_model(
        model_code=example_model_code,
        model_name="test_model_v1"
    )

    print("\nResult:")
    print(f"Status: {result['status']}")
    print(f"W&B URL: {result['wandb_url']}")
    print(f"Samples: {result['samples']}")
    print(f"Metrics: {result['metrics']}")

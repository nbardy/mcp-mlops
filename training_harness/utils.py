# ============================================================================
# SHARED UTILITIES: Training Infrastructure
# OWNER: @ml_engineer
# CREATED: 2025-10-26
#
# Shared utilities used across all training tasks:
# - W&B initialization
# - Device selection
# - Model class discovery from exec()
# - Common training helpers
#
# See docs/ARCHITECTURE.md for full context.
# ============================================================================

import time
from typing import Optional, Dict, Any


def init_wandb_run(project: str, model_name: str, task_name: str, config: Dict[str, Any] = None):
    """
    Initialize W&B run with standard naming and configuration.

    Args:
        project: W&B project name
        model_name: Model identifier
        task_name: Task name (gpt, dit, gsplat)
        config: Additional config dict

    Returns:
        Tuple of (run, run_id, run_url)
    """
    import wandb

    if config is None:
        config = {}

    run = wandb.init(
        project=project,
        name=f"{task_name}_{model_name}_{int(time.time())}",
        config={
            "model": model_name,
            "task": task_name,
            **config
        }
    )

    run_id = run.id
    run_url = run.url

    print(f"[{model_name}] W&B Run ID: {run_id}")
    print(f"[{model_name}] W&B URL: {run_url}")

    return run, run_id, run_url


def get_device():
    """
    Get best available device (CUDA > CPU).

    Returns:
        torch.device
    """
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    return device


def find_model_class(exec_globals: Dict[str, Any]):
    """
    Find nn.Module subclass in exec() globals.

    Args:
        exec_globals: Globals dict from exec()

    Returns:
        Model class or None if not found
    """
    import torch.nn as nn

    for name, obj in exec_globals.items():
        if isinstance(obj, type) and issubclass(obj, nn.Module) and obj != nn.Module:
            return obj
    return None


def exec_model_code(model_code: str, model_name: str):
    """
    Execute user-provided model code and find the model class.

    Args:
        model_code: Python code string defining nn.Module
        model_name: Model identifier for logging

    Returns:
        Model class or raises error if not found
    """
    import torch
    import torch.nn as nn

    print(f"[{model_name}] Executing model code...")
    exec_globals = {'torch': torch, 'nn': nn}
    exec(model_code, exec_globals)

    model_class = find_model_class(exec_globals)
    if not model_class:
        raise ValueError(f"No nn.Module subclass found in model code")

    print(f"[{model_name}] Model class found: {model_class.__name__}")
    return model_class


def create_metrics_dict(run_id: str, run_url: str, **kwargs) -> Dict[str, Any]:
    """
    Create standard metrics dictionary.

    Args:
        run_id: W&B run ID
        run_url: W&B run URL
        **kwargs: Additional metrics

    Returns:
        Metrics dictionary
    """
    metrics = {
        "wandb_run_id": run_id,
        "wandb_url": run_url,
    }
    metrics.update(kwargs)
    return metrics

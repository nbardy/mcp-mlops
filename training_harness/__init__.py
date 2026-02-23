"""
MLOps MCP Training Harness - Shared Training Infrastructure

This module provides unified training infrastructure used across all tasks.
Includes utilities for model loading, W&B integration, and device management.

Usage:
    from training_harness.utils import init_wandb_run, get_device, find_model_class
    from training_harness.dynamic_trainer import train_gpt, train_dit, train_gsplat
"""

__version__ = "1.0.0"

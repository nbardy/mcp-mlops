"""
MLOps MCP Training Examples - Canonical Task Definitions

This module contains the single source of truth for all training tasks.
Each task has its own submodule with:
- Dataset implementation
- Task configuration
- Training function (dynamic and/or static)

Available Tasks:
    - GPT: Character-level autoregressive language model
    - DiT: Diffusion image transformer (GPU-accelerated Julia fractals)
    - GSplat: 3D Gaussian splatting from video
    - Block Diffusion: Masked discrete diffusion LM (Qwen-based)
    - Confidence Diffusion: Continuous α-based diffusion LM

Usage:
    # Classic Tasks
    from train_examples.gpt_task import get_gpt_dataset, GPTTaskConfig
    from train_examples.dit_task import get_dit_dataset, DiTTaskConfig, generate_julia_dataset_gpu
    from train_examples.gsplat_task import get_gsplat_dataset, GSplatTaskConfig

    # Diffusion Language Models
    from train_examples.block_diffusion_task import (
        get_block_diffusion_dataset,
        BlockDiffusionConfig,
        BlockDiffusionWrapper
    )
    from train_examples.confidence_diffusion_task import (
        get_confidence_diffusion_dataset,
        ConfidenceDiffusionConfig,
        DiffusionTransformer
    )
"""

__version__ = "1.1.0"  # Updated with diffusion LM modules

# Re-export main interfaces for convenience
__all__ = [
    # GPT
    "get_gpt_dataset",
    "GPTTaskConfig",
    # DiT
    "get_dit_dataset",
    "DiTTaskConfig",
    "generate_julia_dataset_gpu",
    # GSplat
    "get_gsplat_dataset",
    "GSplatTaskConfig",
    # Block Diffusion
    "get_block_diffusion_dataset",
    "BlockDiffusionConfig",
    "BlockDiffusionWrapper",
    "diffusion_loss_step",  # Training function
    "sample_block",  # Generation function (block diffusion)
    # Confidence Diffusion
    "get_confidence_diffusion_dataset",
    "ConfidenceDiffusionConfig",
    "DiffusionTransformer",
    "training_step",  # Training function
    "sample_text",  # Generation function (confidence diffusion)
]

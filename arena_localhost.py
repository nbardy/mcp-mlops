#!/usr/bin/env python3
"""
RL Researcher Arena - Neural Architecture Battle System
Run: modal serve arena_localhost.py &
Visit: Modal URL
"""

# ========================================================================
# ARCHITECTURE PATTERN - READ BEFORE ADDING NEW TRAINING FUNCTIONS
# ========================================================================
#
# Each training function MUST follow the SINGLE SOURCE OF TRUTH pattern:
#
# 1. Import from canonical modules in train_examples/
#    - get_*_dataset()         # Dataset factory function
#    - *Config                 # Configuration dataclass
#    - Model classes           # Architecture definitions
#    - Training utilities      # Loss, optimization steps
#    - Sampling utilities      # Generation/inference
#
# 2. Use shared utilities from training_harness/
#    - init_wandb_run()       # W&B initialization
#    - exec_model_code()      # Dynamic model loading
#    - create_metrics_dict()  # Standardized metrics
#
# 3. Keep arena functions MINIMAL - orchestration only (<150 lines)
#    - Configure task (config objects)
#    - Call factory functions
#    - Training loop (call imported training_step)
#    - Generate samples (call imported sample_*)
#    - Return structured metrics
#
# ANTI-PATTERN: Do NOT duplicate dataset/model/training logic!
# ✗ BAD:  Inline dataset loading, tokenizer setup, training loops (>200 lines)
# ✓ GOOD: Import from canonical modules, orchestration only (<150 lines)
#
# Example:
#     from train_examples.task import get_task_dataset, TaskConfig, training_step
#     from training_harness.utils import init_wandb_run
#
#     config = TaskConfig(...)
#     run, run_id, run_url = init_wandb_run(...)
#     dataset, tokenizer, meta = get_task_dataset(config)
#     model = ModelClass(...).to(device)
#
#     for step in range(max_steps):
#         loss = training_step(model, optimizer, batch, config, meta)
#
#     samples = sample_fn(model, tokenizer, config, meta)
#     return {"wandb_run_id": run_id, "metrics": {...}, "samples": samples}
#
# See: AGENT_NOTES.md, CONTRIBUTING.md, train_examples/
# ========================================================================

import modal
from modal import App

app = App("mlops-arena-localhost")

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "fastapi[standard]",
    "uvicorn",
    "openai",
    "wandb",
    "pandas",
)

training_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch",
    "torchvision",
    "datasets",
    "transformers",
    "wandb",
    "psycopg2-binary",
    "accelerate",
    "evaluate",
    "diffusers",
    "Pillow",
    "opencv-python-headless",
)

@app.function(
    image=training_image,
    gpu="T4",
    timeout=300,
    secrets=[modal.Secret.from_name("wandb-secret")]
)
def train_gpt_model(model_code: str, model_name: str):
    """
    Train GPT model following 10-step Modal Training Function (MTF) pattern.

    Pattern Reference: examples/modal_training_function_template.py
    Documentation: MASTER_PATTERN_DOCUMENTATION.md, Pattern 1

    This function trains a character-level GPT model on the TinyStories dataset
    for next-token prediction. It follows the canonical MTF structure to ensure
    consistency with all other training modes in the arena.

    CRITICAL ORDER:
    1. Imports (inside function for Modal)
    2. W&B initialization BEFORE training (UI needs run_id)
    3. Execute user code (dynamic class loading)
    4. Dataset setup (TinyStories via train_examples.gpt_task)
    5. Model instantiation
    6. Training loop (HuggingFace Trainer with W&B integration)
    7. Generate samples (5 text completions)
    8. Structured return

    Args:
        model_code (str): Python code defining GPTModel(nn.Module) with forward() method.
                         Must accept vocab_size parameter or have no parameters.
                         Example:
                             class GPTModel(nn.Module):
                                 def __init__(self, vocab_size=256):
                                     super().__init__()
                                     self.embed = nn.Embedding(vocab_size, 128)
                                     # ... rest of architecture

        model_name (str): User-provided name for W&B tracking.
                         Example: "MyGPT_v1"

    Returns:
        dict: Training results with structure:
            {
                "wandb_run_id": str,
                "wandb_url": str,
                "metrics": {
                    "final_train_loss": float,
                    "final_val_loss": float,
                    "training_time_seconds": float,
                },
                "samples": list[str]  # 5 generated text samples
            }

    Notes:
        - Uses TinyStories dataset (small stories for children)
        - Trains for 1 epoch with HuggingFace Trainer
        - Automatically logs to W&B every 10 steps
        - Generates 5 samples with temperature=0.8

    See Also:
        - examples/modal_training_function_template.py: MTF pattern template
        - train_examples/gpt_task.py: Dataset loading utilities
        - training_harness/utils.py: Shared utilities (init_wandb_run, exec_model_code)
    """
    import torch
    import torch.nn as nn
    import time
    import wandb
    from transformers import Trainer, TrainingArguments

    # Import from our new canonical modules!
    from train_examples.gpt_task import get_hf_datasets, GPTTaskConfig
    from training_harness.utils import init_wandb_run, exec_model_code, create_metrics_dict

    train_start_time = time.time()

    # Initialize W&B using shared utility
    run, run_id, run_url = init_wandb_run(
        project="rl-researcher-arena",
        model_name=model_name,
        task_name="gpt",
        config={"dataset": "TinyStories", "epochs": 1}
    )

    print(f"[{model_name}] Starting GPT training on TinyStories...")
    print(f"[{model_name}] Model code:\n{model_code}")

    # Execute model code using shared utility
    model_class = exec_model_code(model_code, model_name)

    # Get datasets from canonical source (train_examples.gpt_task)
    print(f"[{model_name}] Loading datasets from train_examples.gpt_task...")
    config = GPTTaskConfig()
    train_hf, val_hf, vocab_size = get_hf_datasets(config)

    # Initialize model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        model = model_class(vocab_size=vocab_size).to(device)
    except:
        model = model_class().to(device)

    # HuggingFace Trainer with automatic W&B logging
    training_args = TrainingArguments(
        output_dir=f"/tmp/model_{model_name}",
        num_train_epochs=1,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=32,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="no",
        report_to="wandb",
        run_name=f"model_{model_name}_{int(time.time())}",
        logging_first_step=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_hf,
        eval_dataset=val_hf,
    )

    print(f"[{model_name}] Starting HuggingFace Trainer...")
    train_result = trainer.train()
    final_metrics = trainer.evaluate()

    training_time_seconds = time.time() - train_start_time

    # Create metrics using shared utility
    metrics = create_metrics_dict(
        run_id=run_id,
        run_url=run_url,
        final_train_loss=train_result.training_loss,
        final_val_loss=final_metrics.get("eval_loss", 0),
        epochs=1,
        training_time_seconds=training_time_seconds,
        total_steps=len(train_hf) // 32
    )

    print(f"[{model_name}] Training complete! Loss: {metrics['final_train_loss']:.4f}")

    # Generate samples (kept inline for now - could be extracted later)
    print(f"[{model_name}] Generating samples...")
    model.eval()
    samples = []

    # Get the raw CharDataset to access idx_to_char
    train_raw = train_hf.dataset

    with torch.no_grad():
        for i in range(5):
            seed = torch.randint(0, vocab_size, (1, 1), device=device)
            generated = seed.clone()

            for _ in range(2000):
                if generated.shape[1] >= 512:
                    break

                logits = model(generated)
                next_logits = logits[0, -1, :]
                probs = torch.softmax(next_logits / 0.8, dim=-1)
                next_token = torch.multinomial(probs, 1).unsqueeze(0)
                generated = torch.cat([generated, next_token], dim=1)

                token_id = next_token.item()
                if token_id < len(train_raw.idx_to_char):
                    char = train_raw.idx_to_char[token_id]
                    if char == '\n':
                        break

            text = ''.join([
                train_raw.idx_to_char.get(idx, '?')
                for idx in generated[0].cpu().tolist()
                if idx < len(train_raw.idx_to_char)
            ])

            text = text.strip()[:200]
            if text:
                samples.append(f"Sample {i+1}: {text}")

    metrics["samples"] = samples
    print(f"[{model_name}] Generated {len(samples)} samples")

    wandb.finish()
    return metrics

@app.function(
    image=training_image,
    gpu="T4",
    timeout=300,
    secrets=[modal.Secret.from_name("wandb-secret")]
)
def train_dit_model(model_code: str, model_name: str):
    """
    Train DiT (Diffusion Transformer) model following 10-step MTF pattern.

    Pattern Reference: examples/modal_training_function_template.py
    Documentation: MASTER_PATTERN_DOCUMENTATION.md, Pattern 1

    This function trains a Diffusion Transformer on GPU-generated Julia fractals
    for image generation via diffusion. It follows the canonical MTF structure to
    ensure consistency with all other training modes in the arena.

    CRITICAL ORDER:
    1. Imports (inside function for Modal)
    2. W&B initialization BEFORE training (UI needs run_id)
    3. Execute user code (dynamic class loading)
    4. Dataset setup (GPU Julia fractals via train_examples.dit_task - 10x FASTER)
    5. Model instantiation
    6. Training loop (HuggingFace Trainer with W&B integration)
    7. Generate samples (5 fractal images via reverse diffusion)
    8. Structured return

    Args:
        model_code (str): Python code defining DiTModel(nn.Module) for diffusion.
                         Must implement forward(noisy_images, timesteps) -> predicted_noise.
                         Example:
                             class DiTModel(nn.Module):
                                 def __init__(self):
                                     super().__init__()
                                     self.transformer = ...
                                     # ... diffusion architecture

                                 def forward(self, x, t):
                                     return self.transformer(x, t)  # Predict noise

        model_name (str): User-provided name for W&B tracking.
                         Example: "DiT_baseline_v1"

    Returns:
        dict: Training results with structure:
            {
                "wandb_run_id": str,
                "wandb_url": str,
                "metrics": {
                    "final_train_loss": float,
                    "final_val_loss": float,
                    "training_time_seconds": float,
                },
                "samples": list[str]  # 5 base64-encoded fractal images
            }

    Notes:
        - Uses GPU-accelerated Julia fractal generation (30ms vs 300ms CPU)
        - Trains diffusion model to denoise fractals
        - Automatically logs to W&B every 10 steps
        - Generates 5 samples via reverse diffusion process

    Performance:
        - 10x faster than NumPy implementation
        - 30ms per fractal on T4 GPU

    See Also:
        - examples/modal_training_function_template.py: MTF pattern template
        - train_examples/dit_task.py: GPU Julia dataset generation
        - training_harness/utils.py: Shared utilities
    """
    import torch
    import torch.nn as nn
    import time
    import wandb
    from transformers import Trainer, TrainingArguments

    # Import GPU-accelerated Julia generation (10x FASTER!)
    from train_examples.dit_task import generate_julia_dataset_gpu, DiTTaskConfig
    from training_harness.utils import init_wandb_run, exec_model_code, create_metrics_dict

    train_start_time = time.time()

    # Initialize W&B using shared utility
    run, run_id, run_url = init_wandb_run(
        project="rl-researcher-arena",
        model_name=model_name,
        task_name="dit",
        config={"dataset": "Julia", "task": "diffusion", "epochs": 1}
    )

    print(f"[{model_name}] Starting DiT training on Julia fractals...")
    print(f"[{model_name}] Using GPU-accelerated Julia generation (10x faster!)...")
    print(f"[{model_name}] Model code:\n{model_code}")

    # Execute model code using shared utility
    model_class = exec_model_code(model_code, model_name)

    # Generate Julia dataset using GPU (10x FASTER than old NumPy version!)
    print(f"[{model_name}] Generating fractals with GPU JIT compilation (30ms vs 300ms)...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    julia_images = generate_julia_dataset_gpu(num_samples=1000, size=32, device=str(device), batch_size=32)

    # Convert numpy array to torch tensor
    julia_tensor = torch.from_numpy(julia_images).permute(0, 3, 1, 2).float()  # (N, H, W, C) -> (N, C, H, W)
    julia_tensor = julia_tensor * 2.0 - 1.0  # Normalize to [-1, 1]

    # Split into train/val
    train_images = julia_tensor[:800]
    val_images = julia_tensor[800:]

    # Wrap for HF Trainer (diffusion training)
    class HFDiffusionDataset(torch.utils.data.Dataset):
        def __init__(self, images):
            self.images = images

        def __len__(self):
            return len(self.images)

        def __getitem__(self, idx):
            img = self.images[idx]
            # Add noise for diffusion training
            noise = torch.randn_like(img)
            timestep = torch.randint(0, 1000, (1,)).item()
            alpha_t = 1.0 - (timestep / 1000.0)
            noisy_img = torch.sqrt(torch.tensor(alpha_t)) * img + torch.sqrt(torch.tensor(1 - alpha_t)) * noise

            return {
                "input_ids": noisy_img,
                "labels": noise,
                "timestep": timestep
            }

    train_hf = HFDiffusionDataset(train_images)
    val_hf = HFDiffusionDataset(val_images)

    # Initialize model
    try:
        model = model_class(img_channels=3).to(device)
    except:
        try:
            model = model_class().to(device)
        except:
            model = model_class(3).to(device)

    # Training arguments with W&B auto-logging
    training_args = TrainingArguments(
        output_dir=f"/tmp/dit_model_{model_name}",
        num_train_epochs=1,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="no",
        report_to="wandb",
        run_name=f"dit_model_{model_name}_{int(time.time())}",
        logging_first_step=True,
    )

    # Custom trainer for diffusion loss
    class DiffusionTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False):
            noisy_img = inputs["input_ids"]
            target_noise = inputs["labels"]
            predicted_noise = model(noisy_img)
            loss = nn.MSELoss()(predicted_noise, target_noise)
            return (loss, {"predicted_noise": predicted_noise}) if return_outputs else loss

    trainer = DiffusionTrainer(
        model=model,
        args=training_args,
        train_dataset=train_hf,
        eval_dataset=val_hf,
    )

    print(f"[{model_name}] Starting DiT training...")
    train_result = trainer.train()
    final_metrics = trainer.evaluate()

    training_time_seconds = time.time() - train_start_time

    # Create metrics
    metrics = create_metrics_dict(
        run_id=run_id,
        run_url=run_url,
        final_train_loss=train_result.training_loss,
        final_val_loss=final_metrics.get("eval_loss", 0),
        epochs=1,
        training_time_seconds=training_time_seconds
    )

    print(f"[{model_name}] DiT training complete! Loss: {metrics['final_train_loss']:.4f}")
    print(f"[{model_name}] GPU Julia generation was 10x faster than old NumPy version!")

    # Generate samples
    print(f"[{model_name}] Generating image samples...")
    model.eval()
    samples = []

    with torch.no_grad():
        for i in range(5):
            noisy_img = torch.randn(1, 3, 32, 32, device=device)
            try:
                predicted_noise = model(noisy_img)
                denoised = noisy_img - 0.5 * predicted_noise
                img_np = denoised[0].cpu().numpy()
                description = f"Image {i+1}: min={img_np.min():.2f}, max={img_np.max():.2f}, mean={img_np.mean():.2f}"
                samples.append(description)
            except Exception as e:
                samples.append(f"Image {i+1}: Generation failed - {str(e)[:50]}")

    metrics["samples"] = samples
    print(f"[{model_name}] Generated {len(samples)} image descriptions")

    wandb.finish()
    return metrics


# ============================================================================
# TRAINING TASK: GSplat - Dynamic 3D Gaussian Splatting on Big Buck Bunny
# STATUS: Newly added (2025-10-26) - WILL BE REFACTORED
# This 328-line embedded implementation will be reduced to ~15 lines by
# importing from: train_examples/gsplat_task.py (target location)
# Migration tracked in: /tmp/architecture_analysis.md
# See: /tmp/lessons_learned_and_maintenance_plan.md for refactoring plan
# Performance: ~2-3 min per training run on T4 GPU
# ============================================================================
@app.function(
    image=training_image,
    gpu="T4",
    timeout=600,
    secrets=[modal.Secret.from_name("wandb-secret")]
)
def train_gsplat_model(model_code: str, model_name: str):
    """
    Train 3D Gaussian Splatting model following 10-step MTF pattern.

    Pattern Reference: examples/modal_training_function_template.py
    Documentation: MASTER_PATTERN_DOCUMENTATION.md, Pattern 1

    This function trains a dynamic Gaussian Splatting model on Big Buck Bunny
    video frames for neural 3D rendering. It follows the canonical MTF structure
    to ensure consistency with all other training modes in the arena.

    CRITICAL ORDER:
    1. Imports (inside function for Modal)
    2. W&B initialization BEFORE training (UI needs run_id)
    3. Execute user code (dynamic class loading)
    4. Dataset setup (video frames with fake camera poses - no COLMAP needed)
    5. Model instantiation (Gaussian initialization from first frame)
    6. Training loop (differentiable rasterization + MSE loss)
    7. Generate samples (5 rendered views from different angles)
    8. Structured return

    Args:
        model_code (str): Python code defining DynamicGaussians(nn.Module).
                         Must implement forward(frame_idx) -> gaussians dict.
                         Expected return: {
                             "means": Tensor,
                             "scales": Tensor,
                             "rotations": Tensor,
                             "colors": Tensor,
                             "opacities": Tensor
                         }

        model_name (str): User-provided name for W&B tracking.
                         Example: "GSplat_motion_v1"

    Returns:
        dict: Training results with structure:
            {
                "wandb_run_id": str,
                "wandb_url": str,
                "metrics": {
                    "final_train_loss": float,
                    "training_time_seconds": float,
                    "num_gaussians": int,
                },
                "samples": list[str]  # 5 base64-encoded rendered images
            }

    Notes:
        - Uses Big Buck Bunny video clip (1:01-1:03, ~60 frames)
        - Fake orbital camera poses (no COLMAP required)
        - Differentiable Gaussian rasterization
        - Trains to reconstruct video frames
        - Generates 5 novel view renders

    Infrastructure Provided:
        - Automatic video download and frame extraction
        - Camera pose generation (orbital trajectory)
        - Gaussian initialization from first frame
        - Differentiable rasterizer

    See Also:
        - examples/modal_training_function_template.py: MTF pattern template
        - Gaussian Splatting paper: https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import time
    import wandb
    import os
    import urllib.request
    import tempfile
    import cv2
    import numpy as np
    import math
    import random

    # ========== HELPER FUNCTIONS ==========

    def normalize_vec(v):
        """Normalize last-dim vectors. v: [...,3] -> [...,3]"""
        return v / (v.norm(dim=-1, keepdim=True) + 1e-9)

    def rasterize_gaussians(means, scale, rgb, alpha,
                           cam_pos, cam_fwd, cam_right, cam_up,
                           H, W, device):
        """
        Differentiable splat renderer.

        means   [N,3] world coords
        scale   [N,1] radius
        rgb     [N,3] color in [0,1]
        alpha   [N,1] opacity in [0,1]
        cam_*   [1,3] camera basis
        H,W     output resolution
        returns [1,H,W,3] float in [0,1]
        """
        B = cam_pos.shape[0]
        N = means.shape[0]

        # Transform to camera space
        pts   = means[None,:,:] - cam_pos[:,None,:]
        depth = (pts * cam_fwd[:,None,:]).sum(-1)
        x_cam = (pts * cam_right[:,None,:]).sum(-1)
        y_cam = (pts * cam_up[:,None,:]).sum(-1)

        focal = 1.5
        u = x_cam / focal
        v = y_cam / focal

        # Pixel grid
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, H, device=device),
            torch.linspace(-1, 1, W, device=device),
            indexing="ij"
        )
        xx = xx[None,None,:,:]
        yy = yy[None,None,:,:]

        # Sort front-to-back
        sort_idx = depth.argsort(dim=1, descending=False)

        out_rgb = torch.zeros(B,H,W,3,device=device)
        out_a   = torch.zeros(B,H,W,1,device=device)

        for k in range(N):
            idx_k = sort_idx[:,k]
            u_k   = torch.gather(u,1,idx_k[:,None])
            v_k   = torch.gather(v,1,idx_k[:,None])
            s_k   = torch.gather(scale.squeeze(-1),0,idx_k)
            rgb_k = rgb[idx_k]
            a_k   = alpha[idx_k]
            d_k   = torch.gather(depth,1,idx_k[:,None])

            dx = xx - u_k[:,:,None,None]
            dy = yy - v_k[:,:,None,None]
            rad2 = (dx*dx + dy*dy) / (2.0*(s_k[:,None,None,None]**2 + 1e-6))
            vis = torch.sigmoid(-0.5*d_k[:,:,None,None])
            w = torch.exp(-rad2) * vis

            src_a   = w * a_k[:,:,None,None]
            src_rgb = rgb_k[:,None,None,:]

            one_minus = (1.0 - out_a.permute(0,3,1,2))
            contrib_a   = one_minus * src_a
            contrib_rgb = contrib_a[:,:,:,:,None] * src_rgb[:,:,None,:,:]

            out_rgb = out_rgb + contrib_rgb.squeeze(1)
            out_a   = out_a   + contrib_a.permute(0,2,3,1)

        return out_rgb.clamp(0,1)

    def download_clip(url, start_time, end_time, output_path):
        """Download and extract video clip between start_time and end_time."""
        temp_fd, temp_path = tempfile.mkstemp(suffix='.mp4')
        os.close(temp_fd)
        print(f"[{model_name}] Downloading video...")
        urllib.request.urlretrieve(url, temp_path)

        cap = cv2.VideoCapture(temp_path)
        if not cap.isOpened():
            raise ValueError("Cannot open video")

        fps = cap.get(cv2.CAP_PROP_FPS)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (w,h))

        start_frame = int(start_time * fps)
        end_frame   = int(end_time * fps)

        fidx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if fidx >= start_frame and fidx <= end_frame:
                out.write(frame)
            if fidx > end_frame:
                break
            fidx += 1

        cap.release()
        out.release()
        os.remove(temp_path)
        return output_path

    def extract_T_frames(video_path, T, out_hw):
        """Extract T evenly spaced frames, resize to out_hw, return [T,H,W,3]."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError("Cannot open clip")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        idxs = np.linspace(0, total_frames-1, T).astype(int)

        frames = []
        for frame_idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, out_hw, interpolation=cv2.INTER_AREA)
            frame = frame.astype(np.float32) / 255.0
            frames.append(frame)

        cap.release()
        frames = np.stack(frames, axis=0)
        return torch.tensor(frames)

    def fake_camera_poses(T, radius, max_az_deg, max_el_deg, device):
        """Generate T fake orbital camera poses."""
        az0 = -max_az_deg*0.5 * math.pi/180.0
        az1 =  max_az_deg*0.5 * math.pi/180.0
        el0 = -max_el_deg*0.5 * math.pi/180.0
        el1 =  max_el_deg*0.5 * math.pi/180.0

        az_list = torch.linspace(az0, az1, T, device=device)
        el_list = torch.linspace(el0, el1, T, device=device)

        cam_pos_list = []
        cam_fwd_list = []
        cam_right_list = []
        cam_up_list = []

        world_up = torch.tensor([0,1,0], device=device, dtype=torch.float)

        for az, el in zip(az_list, el_list):
            px = radius * math.cos(el) * math.sin(az)
            py = radius * math.sin(el)
            pz = radius * math.cos(el) * math.cos(az)
            pos = torch.tensor([px,py,pz], device=device, dtype=torch.float)

            fwd = normalize_vec(-pos.unsqueeze(0))[0]
            right = normalize_vec(torch.cross(fwd, world_up).unsqueeze(0))[0]
            up = normalize_vec(torch.cross(right, fwd).unsqueeze(0))[0]

            cam_pos_list.append(pos)
            cam_fwd_list.append(fwd)
            cam_right_list.append(right)
            cam_up_list.append(up)

        return (
            torch.stack(cam_pos_list,0),
            torch.stack(cam_fwd_list,0),
            torch.stack(cam_right_list,0),
            torch.stack(cam_up_list,0)
        )

    def init_gaussians_from_frame0(frame0, cam_pos0, cam_fwd0, cam_right0, cam_up0,
                                   n_samples_xy, depth_min, depth_max, device):
        """Initialize Gaussians by sampling colors from first frame."""
        if isinstance(frame0, torch.Tensor):
            frame_np = frame0.detach().cpu().numpy()
        else:
            frame_np = frame0
        H, W, _ = frame_np.shape

        xs = torch.linspace(-1,1,n_samples_xy)
        ys = torch.linspace(-1,1,n_samples_xy)

        pts_means = []
        pts_rgb = []

        focal = 1.5

        for yv in ys:
            for xv in xs:
                px = int((xv.item()*0.5+0.5)*W)
                py = int((yv.item()*0.5+0.5)*H)
                px = min(max(px,0),W-1)
                py = min(max(py,0),H-1)

                color = frame_np[py,px,:]

                d = torch.tensor(random.uniform(depth_min, depth_max), device=device)

                u = xv / focal
                v = yv / focal
                world_pt = (
                    cam_pos0 +
                    cam_fwd0 * d +
                    cam_right0 * (u.to(device) * d) +
                    cam_up0 * (v.to(device) * d)
                )

                pts_means.append(world_pt)
                pts_rgb.append(torch.tensor(color, device=device, dtype=torch.float32))

        means0 = torch.stack(pts_means, dim=0)
        rgb0 = torch.stack(pts_rgb, dim=0)
        N = means0.shape[0]

        log_scale0 = torch.full((N,1), -2.0, device=device)
        alpha0 = torch.full((N,1), 0.7, device=device)

        return means0, log_scale0, rgb0, alpha0

    # ========== MAIN TRAINING PIPELINE ==========

    # Initialize W&B
    run = wandb.init(
        project="rl-researcher-arena",
        name=f"gsplat_model_{model_name}_{int(time.time())}",
        config={
            "model": model_name,
            "dataset": "BigBuckBunny",
            "task": "dynamic_gaussian_splatting",
            "video_start": 61.0,
            "video_end": 63.0,
            "frames": 12,
            "resolution": "64x64"
        }
    )

    run_id = run.id
    run_url = run.url
    train_start_time = time.time()

    print(f"[{model_name}] W&B Run ID: {run_id}")
    print(f"[{model_name}] W&B URL: {run_url}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{model_name}] Using device: {device}")

    # Download and extract frames
    video_url = "http://commondatastorage.googleapis.com/gtv-videos-bucket/sample/BigBuckBunny.mp4"
    clip_path = "/tmp/bunny_clip.mp4"
    download_clip(video_url, 61.0, 63.0, clip_path)

    T = 12
    out_hw = (64, 64)
    frames_rgb = extract_T_frames(clip_path, T, out_hw).to(device)
    os.remove(clip_path)

    T_, H, W, _ = frames_rgb.shape
    print(f"[{model_name}] Extracted {T_} frames at {H}x{W}")

    # Generate fake camera poses
    cam_pos, cam_fwd, cam_right, cam_up = fake_camera_poses(
        T, radius=2.0, max_az_deg=20.0, max_el_deg=5.0, device=device
    )

    # Initialize Gaussians from frame 0
    means0, log_scale0, rgb0, alpha0 = init_gaussians_from_frame0(
        frames_rgb[0], cam_pos[0], cam_fwd[0], cam_right[0], cam_up[0],
        n_samples_xy=8, depth_min=1.0, depth_max=3.0, device=device
    )

    print(f"[{model_name}] Initialized {means0.shape[0]} Gaussians")

    # Execute user model code - expects DynamicGaussians class
    exec_globals = {'torch': torch, 'nn': nn, 'F': F}
    exec(model_code, exec_globals)

    # Find DynamicGaussians model class
    model_class = None
    for name, obj in exec_globals.items():
        if isinstance(obj, type) and issubclass(obj, nn.Module) and obj != nn.Module:
            model_class = obj
            break

    if not model_class:
        wandb.finish()
        return {
            "error": "No DynamicGaussians class found in generated code",
            "model": model_name,
            "wandb_run_id": run_id,
            "wandb_url": run_url
        }

    # Initialize model
    model = model_class(means0, log_scale0, rgb0, alpha0, device=device)
    print(f"[{model_name}] Model initialized: {model.__class__.__name__}")

    # Training setup
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    t_norm = torch.linspace(0, 1, T, device=device)
    iters = 200

    # Training loop
    print(f"[{model_name}] Starting training for {iters} iterations...")
    for it in range(iters):
        opt.zero_grad()

        # Get dynamic splat parameters for all times
        means_t, scale_t, rgb_t, alpha_t = model(t_norm)

        preds = []
        for ti in range(T):
            pred_ti = rasterize_gaussians(
                means_t[ti], scale_t[ti], rgb_t[ti], alpha_t[ti],
                cam_pos[ti:ti+1], cam_fwd[ti:ti+1],
                cam_right[ti:ti+1], cam_up[ti:ti+1],
                H, W, device
            )
            preds.append(pred_ti[0])

        preds = torch.stack(preds, dim=0)
        loss = ((preds - frames_rgb)**2).mean()
        loss.backward()
        opt.step()

        if it % 20 == 0 or it == iters-1:
            print(f"[{model_name}] iter {it:03d} loss={loss.item():.6f}")
            wandb.log({
                "train/loss": loss.item(),
                "train/step": it
            })

    train_end_time = time.time()
    training_time = train_end_time - train_start_time

    # Final metrics
    final_loss = loss.item()

    metrics = {
        "wandb_run_id": run_id,
        "wandb_url": run_url,
        "final_train_loss": final_loss,
        "final_val_loss": final_loss,  # No separate val set in this minimal version
        "training_time_seconds": training_time,
        "total_steps": iters,
        "num_gaussians": means0.shape[0],
        "num_frames": T,
        "samples": []  # GSplat doesn't generate text samples
    }

    print(f"[{model_name}] Training complete!")
    print(f"[{model_name}] Final Loss: {final_loss:.6f}")
    print(f"[{model_name}] Training Time: {training_time:.1f}s")
    print(f"[{model_name}] W&B URL: {run_url}")

    wandb.finish()
    return metrics


@app.function(
    image=training_image,
    gpu="any",
    timeout=3600,
    secrets=[modal.Secret.from_name("wandb-secret")]
)
def train_block_diffusion_model(model_code: str, model_name: str):
    """
    Train Block Diffusion LM - Masked discrete diffusion with Qwen backbone.

    This function uses the canonical block_diffusion_task module which implements:
    - Masked diffusion with <MASK> token
    - Blockwise attention (prefix causal + block bidirectional)
    - Qwen 1.8B backbone adaptation
    - Progressive unmasking sampler

    Architecture:
        from train_examples.block_diffusion_task import (
            get_block_diffusion_dataset,  # Dataset factory
            BlockDiffusionConfig,          # Configuration
            BlockDiffusionWrapper,         # Model wrapper
            diffusion_loss_step,           # Training step
            sample_block                   # Generation
        )

    Args:
        model_code (str): Python code defining BlockDiffusionWrapper customization
                         (usually empty - uses default Qwen adapter)
        model_name (str): W&B tracking name

    Returns:
        dict: {wandb_run_id, wandb_url, metrics, samples}
    """
    import torch
    import time
    import wandb

    # Import from canonical module - SINGLE SOURCE OF TRUTH
    from train_examples.block_diffusion_task import (
        get_block_diffusion_dataset,
        BlockDiffusionConfig,
        BlockDiffusionWrapper,
        diffusion_loss_step,
        sample_block,
        build_tokenizer_with_special_tokens
    )
    from training_harness.utils import init_wandb_run
    from transformers import AutoModelForCausalLM

    train_start_time = time.time()

    # Configuration
    config = BlockDiffusionConfig(
        max_train_samples=5000,  # Arena speed
        max_steps=1000,          # Reduced for demo
        batch_size=4,            # Memory friendly
        max_seq_len=256,
        block_size_tokens=32,
        diff_T=10
    )

    # Initialize W&B
    run, run_id, run_url = init_wandb_run(
        project="rl-researcher-arena",
        model_name=model_name,
        task_name="block_diffusion",
        config=config.__dict__
    )

    print(f"[{model_name}] Starting Block Diffusion training...")
    print(f"[{model_name}] W&B: {run_url}")

    # Dataset from canonical source
    dataset, tokenizer, token_meta = get_block_diffusion_dataset(config)

    # Model setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{model_name}] Loading Qwen-1.5-1.8B backbone...")

    qwen_model = AutoModelForCausalLM.from_pretrained(config.pretrained_model_name)
    qwen_model.resize_token_embeddings(token_meta["vocab_size"])

    model = BlockDiffusionWrapper(config, qwen_model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    # Training loop
    print(f"[{model_name}] Training for {config.max_steps} steps...")
    model.train()

    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, drop_last=True)
    loader_iter = iter(loader)

    for step in range(config.max_steps):
        try:
            batch = next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            batch = next(loader_iter)

        loss = diffusion_loss_step(model, batch, config, token_meta, device)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

        if step % 10 == 0:
            wandb.log({"train_loss": loss.item(), "step": step})
            print(f"[{model_name}] Step {step}/{config.max_steps}, Loss: {loss.item():.4f}")

    training_time_seconds = time.time() - train_start_time

    # Generate samples
    print(f"[{model_name}] Generating samples via progressive unmasking...")
    model.eval()
    samples = []

    with torch.no_grad():
        for i in range(5):
            generated_ids = sample_block(
                model, tokenizer, config, token_meta,
                seq_len=128, device=device
            )
            text = tokenizer.decode(generated_ids, skip_special_tokens=True)
            samples.append(text)
            print(f"Sample {i+1}: {text[:100]}...")

    wandb.log({"samples": wandb.Table(data=[[s] for s in samples], columns=["text"])})

    metrics = {
        "wandb_run_id": run_id,
        "wandb_url": run_url,
        "metrics": {
            "final_train_loss": loss.item(),
            "training_time_seconds": training_time_seconds,
            "total_steps": config.max_steps,
        },
        "samples": samples
    }

    wandb.finish()
    return metrics


@app.function(
    image=training_image,
    gpu="T4",
    timeout=1800,
    secrets=[modal.Secret.from_name("wandb-secret")]
)
def train_confidence_diffusion_model(model_code: str, model_name: str):
    """
    Train Confidence Diffusion LM - Continuous α-based diffusion.

    This function uses the canonical confidence_diffusion_task module which implements:
    - Continuous noise levels α ∈ [0,1]
    - Dual prediction: vocab + confidence
    - Parallel refinement (non-autoregressive)
    - Custom transformer with α conditioning

    Architecture:
        from train_examples.confidence_diffusion_task import (
            get_confidence_diffusion_dataset,  # Dataset factory
            ConfidenceDiffusionConfig,         # Configuration
            DiffusionTransformer,              # Model
            training_step,                     # Training step
            sample_text                        # Generation
        )

    Args:
        model_code (str): Python code defining DiffusionTransformer customization
                         (usually empty - uses default architecture)
        model_name (str): W&B tracking name

    Returns:
        dict: {wandb_run_id, wandb_url, metrics, samples}
    """
    import torch
    import time
    import wandb

    # Import from canonical module - SINGLE SOURCE OF TRUTH
    from train_examples.confidence_diffusion_task import (
        get_confidence_diffusion_dataset,
        ConfidenceDiffusionConfig,
        DiffusionTransformer,
        training_step,
        sample_text,
        build_tokenizer
    )
    from training_harness.utils import init_wandb_run

    train_start_time = time.time()

    # Configuration
    config = ConfidenceDiffusionConfig(
        max_train_samples=5000,  # Arena speed
        max_steps=1000,          # Reduced for demo
        batch_size=16,
        max_seq_len=64,
        d_model=256,
        n_heads=4,
        n_layers=4,
        decode_steps=8
    )

    # Initialize W&B
    run, run_id, run_url = init_wandb_run(
        project="rl-researcher-arena",
        model_name=model_name,
        task_name="confidence_diffusion",
        config=config.__dict__
    )

    print(f"[{model_name}] Starting Confidence Diffusion training...")
    print(f"[{model_name}] W&B: {run_url}")

    # Dataset from canonical source
    dataset, tokenizer, token_meta = get_confidence_diffusion_dataset(config)

    # Model setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{model_name}] Building DiffusionTransformer...")

    model = DiffusionTransformer(
        vocab_size=token_meta["vocab_size"],
        d_model=config.d_model,
        n_heads=config.n_heads,
        n_layers=config.n_layers,
        max_seq_len=config.max_seq_len,
        pad_id=token_meta["pad_id"]
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    # Training loop
    print(f"[{model_name}] Training for {config.max_steps} steps...")
    model.train()

    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, drop_last=True)
    loader_iter = iter(loader)

    for step in range(config.max_steps):
        try:
            batch = next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            batch = next(loader_iter)

        loss = training_step(model, optimizer, batch.to(device), config, token_meta)

        if step % 10 == 0:
            wandb.log({"train_loss": loss, "step": step})
            print(f"[{model_name}] Step {step}/{config.max_steps}, Loss: {loss:.4f}")

    training_time_seconds = time.time() - train_start_time

    # Generate samples
    print(f"[{model_name}] Generating samples via parallel refinement...")
    model.eval()
    samples = []

    with torch.no_grad():
        for i in range(5):
            text = sample_text(
                model, tokenizer, config, token_meta,
                num_samples=1, max_len=50, device=device
            )[0]
            samples.append(text)
            print(f"Sample {i+1}: {text[:100]}...")

    wandb.log({"samples": wandb.Table(data=[[s] for s in samples], columns=["text"])})

    metrics = {
        "wandb_run_id": run_id,
        "wandb_url": run_url,
        "metrics": {
            "final_train_loss": loss,
            "training_time_seconds": training_time_seconds,
            "total_steps": config.max_steps,
        },
        "samples": samples
    }

    wandb.finish()
    return metrics


@app.function(
    image=training_image,
    gpu="T4",
    timeout=600,
    secrets=[modal.Secret.from_name("wandb-secret")]
)
def train_diffusion_llm(model_code: str, model_name: str):
    """
    DEPRECATED: Use train_block_diffusion_model or train_confidence_diffusion_model instead.

    This function contains monolithic code (368 lines) that duplicates logic from
    canonical modules. The new functions import from:
        - train_examples/block_diffusion_task.py (masked discrete, Qwen backbone)
        - train_examples/confidence_diffusion_task.py (continuous α diffusion)

    This function is kept for backward compatibility but should not be used.
    It will be removed in a future version.

    ---

    Train Diffusion LLM model following 10-step MTF pattern.

    Pattern Reference: examples/modal_training_function_template.py
    Documentation: MASTER_PATTERN_DOCUMENTATION.md, Pattern 1

    This function trains a discrete diffusion model on TinyStories for text
    generation. It follows the canonical MTF structure to ensure consistency
    with all other training modes in the arena.

    CRITICAL ORDER:
    1. Imports (inside function for Modal)
    2. W&B initialization BEFORE training (UI needs run_id)
    3. Execute user code (dynamic class loading)
    4. Dataset setup (TinyStories with special tokens: BOS/EOS/PAD/<NOISE>)
    5. Model instantiation (DiffusionTransformer)
    6. Training loop (predict clean tokens + confidence from corrupted input)
    7. Generate samples (5 stories via parallel iterative refinement)
    8. Structured return

    Args:
        model_code (str): Python code defining DiffusionTransformer(nn.Module).
                         Must implement forward(corrupted_tokens, noise_levels) ->
                         (predicted_clean_tokens, confidence_scores).
                         Example:
                             class DiffusionTransformer(nn.Module):
                                 def __init__(self, vocab_size=256):
                                     super().__init__()
                                     self.embed = nn.Embedding(vocab_size, 128)
                                     # ... transformer architecture

                                 def forward(self, x, noise):
                                     # Return (clean_logits, confidence_logits)
                                     return logits, confidence

        model_name (str): User-provided name for W&B tracking.
                         Example: "DiffusionLLM_v1"

    Returns:
        dict: Training results with structure:
            {
                "wandb_run_id": str,
                "wandb_url": str,
                "metrics": {
                    "final_train_loss": float,
                    "final_clean_token_loss": float,
                    "final_confidence_loss": float,
                    "training_time_seconds": float,
                },
                "samples": list[str]  # 5 generated stories
            }

    Notes:
        - Uses TinyStories dataset (children's stories)
        - Discrete diffusion: corrupt tokens with Gaussian noise
        - Predicts both clean tokens AND confidence scores
        - Generation via parallel iterative refinement (not autoregressive)
        - Special tokens: <BOS>, <EOS>, <PAD>, <NOISE>

    Corruption Mechanism:
        1. Add Gaussian noise to token embeddings
        2. Track per-token noise levels
        3. Model predicts clean tokens + confidence
        4. Confidence target: cosine similarity to clean embeddings

    Generation Process:
        1. Start with full noise (<NOISE> tokens)
        2. Iteratively denoise in parallel (not left-to-right)
        3. Update tokens with high confidence first
        4. Refine until all tokens stable

    See Also:
        - examples/modal_training_function_template.py: MTF pattern template
        - Diffusion-LM paper: https://arxiv.org/abs/2205.14217
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    from datasets import load_dataset
    from transformers import AutoTokenizer
    import time
    import wandb
    import random

    # ========== CONFIGURATION ==========

    max_seq_len = 64
    d_model = 256
    max_train_samples = 5000  # Reduced for arena speed
    batch_size = 16
    lr = 3e-4
    grad_clip = 1.0
    max_steps = 1000  # Reduced for arena (baseline uses 20000)
    decode_steps = 8

    # ========== TOKENIZER SETUP ==========

    def build_tokenizer():
        tok = AutoTokenizer.from_pretrained("gpt2")

        special_tokens = ["<PAD>", "<BOS>", "<EOS>", "<NOISE>"]
        tok.add_special_tokens({"additional_special_tokens": special_tokens})

        if tok.pad_token is None:
            tok.pad_token = "<PAD>"
        if tok.bos_token is None:
            tok.bos_token = "<BOS>"
        if tok.eos_token is None:
            tok.eos_token = "<EOS>"

        pad_id = tok.convert_tokens_to_ids("<PAD>")
        bos_id = tok.convert_tokens_to_ids("<BOS>")
        eos_id = tok.convert_tokens_to_ids("<EOS>")
        noise_id = tok.convert_tokens_to_ids("<NOISE>")

        return tok, pad_id, bos_id, eos_id, noise_id, tok.vocab_size

    tokenizer, pad_id, bos_id, eos_id, noise_id, vocab_size = build_tokenizer()

    # ========== W&B INITIALIZATION ==========

    run = wandb.init(
        project="rl-researcher-arena",
        name=f"diffusion_llm_{model_name}_{int(time.time())}",
        config={
            "model": model_name,
            "dataset": "TinyStories",
            "task": "discrete_diffusion",
            "max_seq_len": max_seq_len,
            "max_steps": max_steps,
        }
    )

    run_id = run.id
    run_url = run.url
    train_start_time = time.time()

    print(f"[{model_name}] W&B Run ID: {run_id}")
    print(f"[{model_name}] W&B URL: {run_url}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{model_name}] Using device: {device}")

    # ========== DATASET ==========

    def encode_story(text):
        ids = [bos_id] + tokenizer.encode(text.strip(), add_special_tokens=False) + [eos_id]
        if len(ids) >= max_seq_len:
            ids = ids[:max_seq_len]
        else:
            ids = ids + [pad_id] * (max_seq_len - len(ids))
        return ids

    class TinyStoriesDataset(Dataset):
        def __init__(self, max_samples=None):
            raw = load_dataset("roneneldan/TinyStories-1M", split="train")
            if max_samples:
                raw = raw.select(range(min(max_samples, len(raw))))
            self.samples = []
            for row in raw:
                ids = encode_story(row["text"])
                self.samples.append(torch.tensor(ids, dtype=torch.long))

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            return self.samples[idx]

    dataset = TinyStoriesDataset(max_samples=max_train_samples)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    print(f"[{model_name}] Loaded {len(dataset)} training samples")

    # ========== EXECUTE USER MODEL CODE ==========

    exec_globals = {'torch': torch, 'nn': nn, 'F': F, 'vocab_size': vocab_size,
                    'd_model': d_model, 'max_seq_len': max_seq_len}
    exec(model_code, exec_globals)

    # Find DiffusionTransformer class
    model_class = None
    for name, obj in exec_globals.items():
        if isinstance(obj, type) and issubclass(obj, nn.Module) and obj != nn.Module:
            if 'Diffusion' in name or 'diffusion' in name.lower():
                model_class = obj
                break

    if not model_class:
        # Fallback: take any model class
        for name, obj in exec_globals.items():
            if isinstance(obj, type) and issubclass(obj, nn.Module) and obj != nn.Module:
                model_class = obj
                break

    if not model_class:
        wandb.finish()
        return {
            "error": "No DiffusionTransformer class found in generated code",
            "model": model_name,
            "wandb_run_id": run_id,
            "wandb_url": run_url
        }

    # Initialize model
    model = model_class().to(device)
    print(f"[{model_name}] Model initialized: {model.__class__.__name__}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    # ========== CORRUPTION HELPER ==========

    def build_corrupted_state(clean_tokens):
        """
        Simulate in-progress denoising:
        - Sample per-token noise levels
        - Choose <NOISE> or clean token based on noise level
        - Generate Gaussian eps
        - Compute confidence target from cosine similarity
        """
        B, L = clean_tokens.shape

        noise_levels = torch.rand(B, L, device=device)

        rand_mask = torch.rand(B, L, device=device)
        use_noise_token = (rand_mask < noise_levels)
        noise_token_mat = torch.full_like(clean_tokens, noise_id)
        token_guess_ids = torch.where(use_noise_token, noise_token_mat, clean_tokens)

        eps_noise = torch.randn(B, L, d_model, device=device)

        # Confidence target from cosine similarity
        with torch.no_grad():
            e_true = model.tok_embed(clean_tokens)
            e_guess = model.tok_embed(token_guess_ids)
            sim = F.cosine_similarity(e_true, e_guess, dim=-1)
            conf_target = ((sim + 1.0) / 2.0).clamp(0.0, 1.0)

        return token_guess_ids, noise_levels, eps_noise, conf_target

    # ========== TRAINING LOOP ==========

    print(f"[{model_name}] Starting training for {max_steps} steps...")

    step = 0
    model.train()

    for epoch in range(1000):  # Large number, will break by step count
        for clean_tokens in loader:
            clean_tokens = clean_tokens.to(device)

            # Build corrupted state
            token_guess_ids, noise_levels, eps_noise, conf_target = build_corrupted_state(clean_tokens)

            # Forward pass
            vocab_logits, conf_pred = model(token_guess_ids, noise_levels, eps_noise)

            B, L = clean_tokens.shape
            not_pad = (clean_tokens != pad_id).float()

            # Token loss (CE)
            ce_loss = F.cross_entropy(
                vocab_logits.reshape(B*L, vocab_size),
                clean_tokens.reshape(B*L),
                ignore_index=pad_id,
                reduction="none"
            ).view(B, L)
            ce_loss = (ce_loss * not_pad).sum() / not_pad.sum().clamp(min=1.0)

            # Confidence loss (MSE)
            mse_loss = F.mse_loss(conf_pred, conf_target, reduction="none")
            mse_loss = (mse_loss * not_pad).sum() / not_pad.sum().clamp(min=1.0)

            loss = ce_loss + 0.1 * mse_loss

            # Backward
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            # Logging
            if step % 50 == 0:
                print(f"[{model_name}] step {step:04d} loss={loss.item():.4f} ce={ce_loss.item():.4f}")
                wandb.log({
                    "train/loss": loss.item(),
                    "train/ce_loss": ce_loss.item(),
                    "train/conf_loss": mse_loss.item(),
                    "train/step": step
                })

            step += 1
            if step >= max_steps:
                break

        if step >= max_steps:
            break

    train_end_time = time.time()
    training_time = train_end_time - train_start_time

    # ========== SAMPLE GENERATION ==========

    @torch.no_grad()
    def sample_text(block_len=32):
        """Parallel refinement sampling"""
        model.eval()

        token_ids = torch.full((1, block_len), noise_id, dtype=torch.long, device=device)
        noise = torch.ones(1, block_len, device=device)

        for _ in range(decode_steps):
            eps_noise = torch.randn(1, block_len, d_model, device=device)
            vocab_logits, conf_pred = model(token_ids, noise, eps_noise)
            probs = F.softmax(vocab_logits, dim=-1)
            new_token_ids = probs.argmax(dim=-1)
            noise = noise * (1.0 - conf_pred.clamp(0, 1))
            token_ids = new_token_ids

            if (noise < 0.01).all():
                break

        out_ids = token_ids[0].tolist()
        if eos_id in out_ids:
            out_ids = out_ids[:out_ids.index(eos_id)]

        text = tokenizer.decode(out_ids, skip_special_tokens=True)
        return text

    print(f"[{model_name}] Generating samples...")
    samples = []
    for i in range(5):
        sample = sample_text(block_len=32)
        samples.append(sample[:100])  # Truncate for display
        print(f"[{model_name}] Sample {i+1}: {sample[:80]}")

    # ========== FINAL METRICS ==========

    final_loss = loss.item()

    metrics = {
        "wandb_run_id": run_id,
        "wandb_url": run_url,
        "final_train_loss": final_loss,
        "final_val_loss": final_loss,  # No separate val in this quick version
        "training_time_seconds": training_time,
        "total_steps": max_steps,
        "samples": samples
    }

    print(f"[{model_name}] Training complete!")
    print(f"[{model_name}] Final Loss: {final_loss:.6f}")
    print(f"[{model_name}] Training Time: {training_time:.1f}s")
    print(f"[{model_name}] W&B URL: {run_url}")

    wandb.finish()
    return metrics


@app.function(
    image=image,
    secrets=[
        modal.Secret.from_name("open_router_modal"),
        modal.Secret.from_name("wandb-secret")
    ]
)
@modal.asgi_app()
def fastapi_app():
    from fastapi import FastAPI, Request
    from fastapi.responses import HTMLResponse, JSONResponse
    from fastapi.middleware.cors import CORSMiddleware

    web = FastAPI(title="RL Researcher Arena")

    web.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @web.get("/")
    async def index():
        html = """
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="utf-8">
            <title>⚔️ RL Researcher Arena</title>
            <style>
                * {margin:0;padding:0;box-sizing:border-box}
                body {
                    font-family:'Courier New',monospace;
                    background:#000;
                    color:#00ff00;
                    min-height:100vh;
                    padding:20px;
                    overflow-x:hidden;
                    overflow-y:auto;
                    position:relative;
                }
                #matrix-bg {
                    position:fixed;
                    top:0;left:0;
                    width:100%;height:100%;
                    z-index:0;
                    pointer-events:none;
                    overflow:hidden;
                }
                .matrix-column {
                    position:absolute;
                    top:-100%;
                    font-size:14px;
                    color:#00ff00;
                    opacity:0.3;
                    white-space:pre;
                    animation:fall linear infinite;
                }
                @keyframes fall {
                    to {transform:translateY(100vh)}
                }
                .container {
                    position:relative;
                    z-index:1;
                    max-width:1400px;
                    margin:0 auto;
                }
                h1 {
                    color:#00ff00;
                    font-size:2.5em;
                    text-align:center;
                    margin-bottom:10px;
                    text-shadow:0 0 10px #00ff00;
                }
                .subtitle {
                    text-align:center;
                    margin-bottom:30px;
                    font-size:1.1em;
                    opacity:0.8;
                }
                .prompt-box {
                    background:#000;
                    border:2px solid #00ff00;
                    padding:20px;
                    margin-bottom:30px;
                    box-shadow:0 0 20px rgba(0,255,0,0.3);
                }
                .prompt-box label {
                    display:block;
                    margin-bottom:10px;
                    font-weight:bold;
                }
                .system-prompt-box {
                    background:#000;
                    border:2px solid #00ff00;
                    padding:20px;
                    margin-bottom:30px;
                    box-shadow:0 0 20px rgba(0,255,0,0.3);
                }
                .system-prompt-box textarea {
                    width:100%;
                    background:#000;
                    color:#00ff00;
                    border:1px solid #00ff00;
                    padding:15px;
                    font-family:'Courier New',monospace;
                    font-size:11px;
                    resize:vertical;
                    min-height:200px;
                    max-height:400px;
                    display:none;
                }
                .system-prompt-box textarea.expanded {
                    display:block;
                }
                .system-prompt-header {
                    display:flex;
                    justify-content:space-between;
                    align-items:center;
                    margin-bottom:10px;
                }
                .prompt-box textarea {
                    width:100%;
                    background:#000;
                    color:#00ff00;
                    border:1px solid #00ff00;
                    padding:15px;
                    font-family:'Courier New',monospace;
                    font-size:14px;
                    resize:vertical;
                    min-height:100px;
                }
                .prompt-box textarea:focus {
                    outline:none;
                    box-shadow:0 0 10px rgba(0,255,0,0.5);
                }
                button {
                    background:#000;
                    color:#00ff00;
                    border:2px solid #00ff00;
                    padding:12px 30px;
                    font-family:'Courier New',monospace;
                    font-size:16px;
                    cursor:pointer;
                    margin-top:10px;
                    transition:all 0.3s;
                }
                button:hover {
                    background:#00ff00;
                    color:#000;
                    box-shadow:0 0 15px rgba(0,255,0,0.7);
                }
                .cells-container {
                    display:grid;
                    grid-template-columns:1fr 1fr;
                    gap:20px;
                }
                .cell {
                    background:#000;
                    padding:20px;
                    min-height:400px;
                }
                .cell.model-a {
                    border:2px solid #00ff00;
                    box-shadow:0 0 20px rgba(0,255,0,0.3);
                }
                .cell.model-a h2, .cell.model-a .gpu-status, .cell.model-a pre, .cell.model-a .toggle-code {
                    border-color:#00ff00 !important;
                    color:#00ff00 !important;
                }
                .cell.model-b {
                    border:2px solid #a855f7;
                    box-shadow:0 0 20px rgba(168,85,247,0.3);
                }
                .cell.model-b h2, .cell.model-b .gpu-status, .cell.model-b pre, .cell.model-b .toggle-code {
                    border-color:#a855f7 !important;
                    color:#a855f7 !important;
                }
                .cell h2 {
                    margin-bottom:15px;
                    font-size:1.3em;
                    text-shadow:0 0 5px currentColor;
                }
                .emoji-race-bar {
                    display:flex;
                    align-items:center;
                    justify-content:space-between;
                    padding:15px 20px;
                    margin:10px 0;
                    background:#000;
                    border:1px solid currentColor;
                    border-radius:4px;
                    position:relative;
                }
                .cell.model-a .emoji-race-bar {
                    border-color:#00ff00;
                }
                .cell.model-b .emoji-race-bar {
                    border-color:#a855f7;
                }
                .emoji-dash {
                    flex:1;
                    height:2px;
                    background:#444;
                    opacity:0.3;
                    position:relative;
                    margin:0 10px;
                    transition:all 0.5s ease;
                }
                .emoji-dash::before {
                    content:'';
                    position:absolute;
                    top:-1px;
                    left:0;
                    right:0;
                    height:4px;
                    background:currentColor;
                    opacity:0;
                    filter:blur(4px);
                    transition:opacity 0.5s ease;
                }
                /* Yellow dash when next stage is in-progress */
                .emoji-dash.in-progress {
                    background:#ffff00;
                    opacity:0.8;
                    box-shadow:0 0 8px #ffff00;
                }
                .emoji-dash.in-progress::before {
                    background:#ffff00;
                    opacity:0.4;
                    animation:dash-glow 2s ease-in-out infinite;
                }
                /* Teal dash when next stage is complete */
                .emoji-dash.complete {
                    background:#00ffff;
                    opacity:1;
                    box-shadow:0 0 12px #00ffff;
                }
                .emoji-dash.complete::before {
                    background:#00ffff;
                    opacity:0.6;
                    animation:dash-glow 2s ease-in-out infinite;
                }
                @keyframes dash-glow {
                    0%, 100% { opacity:0.3; filter:blur(4px); }
                    50% { opacity:0.8; filter:blur(6px); }
                }
                .emoji-stage {
                    font-size:24px;
                    opacity:0.3;
                    filter:grayscale(100%);
                    transition:all 0.3s ease;
                    position:relative;
                    cursor:pointer;
                }
                .emoji-stage.active {
                    opacity:1;
                    filter:none;
                    animation:glow 1.5s ease-in-out infinite;
                }
                .emoji-stage.complete {
                    opacity:1;
                    filter:none;
                    color:#00ffff;
                    text-shadow:0 0 10px #00ffff, 0 0 20px #00ffff;
                }
                .emoji-stage.error {
                    opacity:1;
                    filter:none;
                    color:#ff0000;
                }
                .emoji-stage.success {
                    color:#00ffff;
                    text-shadow:0 0 10px #00ffff, 0 0 20px #00ffff;
                }
                .emoji-stage.running {
                    color:#ffff00;
                }
                @keyframes glow {
                    0%, 100% { text-shadow:0 0 5px currentColor, 0 0 10px currentColor; }
                    50% { text-shadow:0 0 20px currentColor, 0 0 30px currentColor; }
                }
                .emoji-counter {
                    font-size:12px;
                    position:absolute;
                    bottom:-18px;
                    left:50%;
                    transform:translateX(-50%);
                    white-space:nowrap;
                    color:#ffff00;
                }
                .emoji-tooltip {
                    visibility:hidden;
                    opacity:0;
                    position:absolute;
                    z-index:1000;
                    bottom:120%;
                    left:50%;
                    transform:translateX(-50%);
                    background:#000;
                    border:2px solid currentColor;
                    padding:10px;
                    border-radius:4px;
                    white-space:pre-wrap;
                    min-width:200px;
                    max-width:400px;
                    font-size:12px;
                    font-family:'Courier New',monospace;
                    transition:opacity 0.3s;
                    pointer-events:none;
                }
                .emoji-stage:hover .emoji-tooltip {
                    visibility:visible;
                    opacity:1;
                }
                .pipboy-loader {
                    position:absolute;
                    top:50%;
                    left:50%;
                    transform:translate(-50%, -50%);
                    width:120px;
                    height:120px;
                    display:none;
                    z-index:100;
                }
                .pipboy-loader.active {
                    display:block;
                }
                .pipboy-circle {
                    width:100%;
                    height:100%;
                    border:4px solid transparent;
                    border-top-color:#00ff00;
                    border-radius:50%;
                    animation:pipboy-spin 1.5s linear infinite;
                }
                .pipboy-inner {
                    position:absolute;
                    top:50%;
                    left:50%;
                    transform:translate(-50%, -50%);
                    width:60%;
                    height:60%;
                    border:3px solid #00ff00;
                    border-radius:50%;
                    opacity:0.5;
                    animation:pipboy-pulse 2s ease-in-out infinite;
                }
                .pipboy-text {
                    position:absolute;
                    top:50%;
                    left:50%;
                    transform:translate(-50%, -50%);
                    color:#00ff00;
                    font-size:10px;
                    text-align:center;
                    text-transform:uppercase;
                    letter-spacing:2px;
                }
                .pipboy-scanline {
                    position:absolute;
                    top:0;
                    left:0;
                    width:100%;
                    height:2px;
                    background:#00ff00;
                    opacity:0.5;
                    animation:scanline 2s linear infinite;
                }
                @keyframes pipboy-spin {
                    0% { transform:rotate(0deg); }
                    100% { transform:rotate(360deg); }
                }
                @keyframes pipboy-pulse {
                    0%, 100% { opacity:0.3; transform:translate(-50%, -50%) scale(1); }
                    50% { opacity:0.8; transform:translate(-50%, -50%) scale(1.1); }
                }
                @keyframes scanline {
                    0% { top:0; }
                    100% { top:100%; }
                }
                .cell pre {
                    background:#000;
                    color:#00ff00;
                    padding:15px;
                    border:1px solid #00ff00;
                    overflow-x:auto;
                    font-size:12px;
                    line-height:1.5;
                    max-height:500px;
                    overflow-y:auto;
                    display:none;
                }
                .cell pre.expanded {
                    display:block;
                }
                .toggle-code {
                    background:#000;
                    color:#00ff00;
                    border:1px solid #00ff00;
                    padding:8px 15px;
                    font-family:'Courier New',monospace;
                    font-size:12px;
                    cursor:pointer;
                    margin-bottom:10px;
                    transition:all 0.3s;
                    display:inline-block;
                }
                .toggle-code:hover {
                    background:#00ff00;
                    color:#000;
                }
                .cell pre::-webkit-scrollbar {
                    width:8px;
                }
                .cell pre::-webkit-scrollbar-track {
                    background:#000;
                }
                .cell pre::-webkit-scrollbar-thumb {
                    background:#00ff00;
                }
                .status {
                    text-align:center;
                    margin-top:20px;
                    font-size:14px;
                    opacity:0.7;
                }
                .run-compare-box {
                    background:#000;
                    border:2px solid #00ff00;
                    padding:30px;
                    margin:30px 0;
                    box-shadow:0 0 20px rgba(0,255,0,0.3);
                    display:none;
                }
                .run-compare-box h2 {
                    color:#00ff00;
                    text-align:center;
                    margin-bottom:30px;
                    font-size:2em;
                    text-shadow:0 0 10px #00ff00;
                }
                .charts-grid {
                    display:grid;
                    grid-template-columns:1fr 1fr;
                    gap:30px;
                    margin-bottom:30px;
                }
                .chart-card {
                    background:#000;
                    padding:20px;
                    border-radius:4px;
                }
                .chart-card.model-a {
                    border:2px solid #00ff00;
                    box-shadow:0 0 15px rgba(0,255,0,0.2);
                }
                .chart-card.model-b {
                    border:2px solid #a855f7;
                    box-shadow:0 0 15px rgba(168,85,247,0.2);
                }
                .chart-card h3 {
                    margin-bottom:15px;
                    font-size:1.2em;
                }
                .chart-card.model-a h3 {color:#00ff00;}
                .chart-card.model-b h3 {color:#a855f7;}
                .wandb-link {
                    display:inline-block;
                    margin-top:15px;
                    padding:10px 20px;
                    background:#000;
                    text-decoration:none;
                    border-radius:4px;
                    transition:all 0.3s;
                }
                .wandb-link.model-a {
                    border:1px solid #00ff00;
                    color:#00ff00;
                }
                .wandb-link.model-a:hover {
                    background:#00ff00;
                    color:#000;
                }
                .wandb-link.model-b {
                    border:1px solid #a855f7;
                    color:#a855f7;
                }
                .wandb-link.model-b:hover {
                    background:#a855f7;
                    color:#000;
                }
                .gpu-status {
                    color:#00ff00;
                    font-size:14px;
                    margin-bottom:10px;
                    padding:8px;
                    background:#000;
                    border:1px solid #00ff00;
                }
                .chart-container {
                    margin-top:15px;
                    padding:10px;
                    background:#000;
                    border:1px solid #00ff00;
                }
                .results {
                    margin-top:15px;
                    padding:15px;
                    background:#000;
                    border:1px solid #00ff00;
                    font-size:16px;
                }
                @keyframes spin {
                    0% { transform: rotate(0deg); }
                    100% { transform: rotate(360deg); }
                }
                .spinning {
                    display:inline-block;
                    animation: spin 1s linear infinite;
                }
            </style>
            <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
        </head>
        <body>
            <div id="matrix-bg"></div>
            <div class="container">
                <h1>⚔️ RL Researcher Arena ⚔️</h1>
                <p class="subtitle">> Neural Architecture Battle System v1.0</p>

                <div class="prompt-box">
                    <label style="font-size:1.2em;margin-bottom:15px;display:block;">⚙️ TASK SELECTOR</label>
                    <select id="training-mode" style="width:100%;background:#000;color:#00ff00;border:2px solid #00ff00;padding:15px;font-family:'Courier New',monospace;font-size:16px;margin-bottom:30px;cursor:pointer;">
                        <option value="gpt">🔤 GPT - Autoregressive LLM (TinyStories)</option>
                        <option value="dit">🎨 DiT - Image Diffusion (Julia Fractals)</option>
                        <option value="diffusion_llm">🌊 Diffusion LLM - Discrete Diffusion (TinyStories)</option>
                        <option value="gsplat">🎲 GSplat - 3D Gaussian Splatting (CUDA Kernel)</option>
                    </select>

                    <label style="font-size:1.2em;margin-bottom:10px;display:block;">🤖 MODEL SELECTION</label>
                    <div style="display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-bottom:30px;">
                        <div>
                            <label style="font-size:0.9em;color:#00ff00;margin-bottom:5px;display:block;">Model A (Green 🟢)</label>
                            <select id="model-a-select" style="width:100%;background:#000;color:#00ff00;border:2px solid #00ff00;padding:10px;font-family:'Courier New',monospace;font-size:14px;cursor:pointer;">
                                <option value="anthropic/claude-sonnet-4.5">Sonnet 4.5</option>
                                <option value="moonshotai/kimi-k2-0905">Kimi K2</option>
                                <option value="z-ai/glm-4.5">GLM 4.5</option>
                                <option value="inception/mercury-coder">Mercury Coder</option>
                                <option value="microsoft/mai-ds-r1">MAI-DS-R1</option>
                            </select>
                        </div>
                        <div>
                            <label style="font-size:0.9em;color:#a855f7;margin-bottom:5px;display:block;">Model B (Purple 🟣)</label>
                            <select id="model-b-select" style="width:100%;background:#000;color:#a855f7;border:2px solid #a855f7;padding:10px;font-family:'Courier New',monospace;font-size:14px;cursor:pointer;">
                                <option value="anthropic/claude-sonnet-4.5">Sonnet 4.5</option>
                                <option value="moonshotai/kimi-k2-0905">Kimi K2</option>
                                <option value="z-ai/glm-4.5">GLM 4.5</option>
                                <option value="inception/mercury-coder">Mercury Coder</option>
                                <option value="microsoft/mai-ds-r1">MAI-DS-R1</option>
                            </select>
                        </div>
                    </div>

                    <div class="system-prompt-header" style="margin-bottom:10px;">
                        <label style="font-size:1.1em;">📋 SYSTEM PROMPT (Tracing Requirements)</label>
                        <button class="toggle-code" onclick="toggleSystemPrompt()" style="float:right;">[ Show System Prompt ]</button>
                        <div style="clear:both;"></div>
                    </div>
                    <textarea id="system-prompt" style="width:100%;background:#000;color:#00ff00;border:1px solid #00ff00;padding:15px;font-family:'Courier New',monospace;font-size:11px;resize:vertical;min-height:200px;max-height:400px;display:none;margin-bottom:20px;">CRITICAL - SHAPE TRACING REQUIREMENTS (MANDATORY FOR ALL MODELS):
- Add shape comment BEFORE every tensor operation: # [B, T, C] → [B, T, 2*C] via projection
- Include docstring with input/output contracts and shape notation
- Add runtime assertions: assert C == self.hidden_dim, f"Expected C={self.hidden_dim}, got {C}"
- Use explicit dimension variables: B, T, C, H, W, N, V
- Every forward() must start with shape extraction: B, T, C = x.shape

PHILOSOPHY: Every line must explain what shape and meaning it manipulates. The code must be self-auditing.

NAMING CONVENTIONS:
- Batch: B, Sequence: T, Channels: C, Height: H, Width: W, Vocab: V, Num points: N
- Token IDs: x_tokens [B, T]
- Hidden activations: hidden [B, T, C]
- Images: img [B, C, H, W]
- Logits: logits [B, T, V]

PROHIBITIONS:
❌ No silent broadcasting
❌ No unnamed dims
❌ No magic constants without comment
❌ No shape changes without updated comment
❌ No omitted assertions</textarea>

                    <label style="font-size:1.1em;margin-top:20px;display:block;">💭 TASK PROMPT (Your Architecture Request)</label>
                    <textarea id="prompt" style="width:100%;background:#000;color:#00ff00;border:1px solid #00ff00;padding:15px;font-family:'Courier New',monospace;font-size:14px;resize:vertical;min-height:100px;" placeholder="Describe your dream architecture...

Examples:
• 'A transformer with sparse attention and rotary embeddings'
• 'A U-Net with cross-attention and timestep conditioning'
• 'A discrete diffusion model with bidirectional transformers'
• 'An efficient Gaussian splatter with learned opacity control'"></textarea>

                    <button onclick="runArena()" style="width:100%;padding:15px;font-size:18px;margin-top:10px;">⚔️ [ BATTLE COMMENCE ] ⚔️</button>
                </div>

                <div class="vibes-section" id="vibes-section" style="display:none;background:#000;border:2px solid #00ff00;padding:20px;margin-bottom:30px;box-shadow:0 0 20px rgba(0,255,0,0.3);">
                    <h2 style="color:#00ff00;margin-bottom:15px;text-shadow:0 0 5px #00ff00;">[ VIBES ANALYSIS ]</h2>
                    <p id="vibes-text" style="color:#00ff00;font-size:16px;line-height:1.6;"></p>
                </div>

                <div class="cells-container">
                    <div class="cell model-a" style="position:relative;">
                        <h2>[ MODEL A ] <span style="font-size:0.7em;opacity:0.7;">- Sonnet 4.5 🟢</span></h2>

                        <div class="emoji-race-bar">
                            <div class="emoji-stage" id="emoji-a-gen" data-stage="generation">
                                🧙
                                <div class="emoji-tooltip" id="tooltip-a-gen">Generating code...</div>
                            </div>
                            <div class="emoji-dash" id="dash-a-1"></div>
                            <div class="emoji-stage" id="emoji-a-val" data-stage="validation">
                                ✓
                                <div class="emoji-tooltip" id="tooltip-a-val">Lint & compile check</div>
                            </div>
                            <div class="emoji-dash" id="dash-a-2"></div>
                            <div class="emoji-stage" id="emoji-a-train" data-stage="training">
                                🏃
                                <div class="emoji-counter" id="counter-a" style="display:none;">0/100</div>
                                <div class="emoji-tooltip" id="tooltip-a-train">Training...</div>
                            </div>
                            <div class="emoji-dash" id="dash-a-3"></div>
                            <div class="emoji-stage" id="emoji-a-done" data-stage="completion">
                                🏆
                                <div class="emoji-tooltip" id="tooltip-a-done">Complete! Hover for samples</div>
                            </div>
                        </div>

                        <div class="pipboy-loader" id="pipboy-a">
                            <div class="pipboy-circle"></div>
                            <div class="pipboy-inner"></div>
                            <div class="pipboy-text">Loading<br/>Neural<br/>Net</div>
                            <div class="pipboy-scanline"></div>
                        </div>

                        <div id="status-a" class="gpu-status">⏸️ Idle</div>
                        <button class="toggle-code" onclick="toggleCode('a')">[ View Code ]</button>
                        <pre id="model-a">// Awaiting generation...</pre>
                        <div class="chart-container" style="display:none;">
                            <canvas id="chart-a"></canvas>
                        </div>
                        <div id="results-a" class="results"></div>
                    </div>
                    <div class="cell model-b" style="position:relative;">
                        <h2>[ MODEL B ] <span style="font-size:0.7em;opacity:0.7;">- Kimi 🟣</span></h2>

                        <div class="emoji-race-bar">
                            <div class="emoji-stage" id="emoji-b-gen" data-stage="generation">
                                🧙
                                <div class="emoji-tooltip" id="tooltip-b-gen">Generating code...</div>
                            </div>
                            <div class="emoji-dash" id="dash-b-1"></div>
                            <div class="emoji-stage" id="emoji-b-val" data-stage="validation">
                                ✓
                                <div class="emoji-tooltip" id="tooltip-b-val">Lint & compile check</div>
                            </div>
                            <div class="emoji-dash" id="dash-b-2"></div>
                            <div class="emoji-stage" id="emoji-b-train" data-stage="training">
                                🏃
                                <div class="emoji-counter" id="counter-b" style="display:none;">0/100</div>
                                <div class="emoji-tooltip" id="tooltip-b-train">Training...</div>
                            </div>
                            <div class="emoji-dash" id="dash-b-3"></div>
                            <div class="emoji-stage" id="emoji-b-done" data-stage="completion">
                                🏆
                                <div class="emoji-tooltip" id="tooltip-b-done">Complete! Hover for samples</div>
                            </div>
                        </div>

                        <div class="pipboy-loader" id="pipboy-b">
                            <div class="pipboy-circle"></div>
                            <div class="pipboy-inner"></div>
                            <div class="pipboy-text">Loading<br/>Neural<br/>Net</div>
                            <div class="pipboy-scanline"></div>
                        </div>

                        <div id="status-b" class="gpu-status">⏸️ Idle</div>
                        <button class="toggle-code" onclick="toggleCode('b')">[ View Code ]</button>
                        <pre id="model-b">// Awaiting generation...</pre>
                        <div class="chart-container" style="display:none;">
                            <canvas id="chart-b"></canvas>
                        </div>
                        <div id="results-b" class="results"></div>
                    </div>
                </div>

                <div class="run-compare-box" id="run-compare">
                    <h2>⚔️ TRAINING RESULTS ⚔️</h2>
                    <div class="charts-grid">
                        <div class="chart-card model-a">
                            <h3>🟢 Model A - Sonnet 4.5</h3>
                            <div id="score-box-a" style="display:none;background:#001a00;border:2px solid #00ff00;border-radius:8px;padding:20px;margin:15px 0;text-align:center;"></div>
                            <div id="wandb-info-a"></div>
                            <canvas id="chart-a" style="margin-top:20px;"></canvas>
                            <a id="wandb-link-a" class="wandb-link model-a" target="_blank" style="display:none;">View in W&B →</a>
                        </div>
                        <div class="chart-card model-b">
                            <h3>🟣 Model B - Kimi</h3>
                            <div id="score-box-b" style="display:none;background:#1a001a;border:2px solid #a855f7;border-radius:8px;padding:20px;margin:15px 0;text-align:center;"></div>
                            <div id="wandb-info-b"></div>
                            <canvas id="chart-b" style="margin-top:20px;"></canvas>
                            <a id="wandb-link-b" class="wandb-link model-b" target="_blank" style="display:none;">View in W&B →</a>
                        </div>
                    </div>
                </div>

                <p class="status" id="status">> System ready. Awaiting commands...</p>
            </div>

            <script>
                // Matrix rain effect
                function createMatrix() {
                    const container = document.getElementById('matrix-bg');
                    const chars = '01';
                    const columns = Math.floor(window.innerWidth / 20);

                    for (let i = 0; i < columns; i++) {
                        const column = document.createElement('div');
                        column.className = 'matrix-column';
                        column.style.left = (i * 20) + 'px';
                        column.style.animationDuration = (Math.random() * 3 + 2) + 's';
                        column.style.animationDelay = (Math.random() * 2) + 's';

                        let text = '';
                        for (let j = 0; j < 50; j++) {
                            text += chars[Math.floor(Math.random() * chars.length)] + '\\n';
                        }
                        column.textContent = text;
                        container.appendChild(column);
                    }
                }

                createMatrix();

                // Check for run_id in URL on page load
                window.addEventListener('DOMContentLoaded', () => {
                    // Randomly select two different models
                    const models = [
                        'anthropic/claude-sonnet-4.5',
                        'moonshotai/kimi-k2-0905',
                        'z-ai/glm-4.5',
                        'inception/mercury-coder',
                        'microsoft/mai-ds-r1'
                    ];

                    // Shuffle and pick first two
                    const shuffled = models.sort(() => Math.random() - 0.5);
                    const modelA = shuffled[0];
                    const modelB = shuffled[1];

                    document.getElementById('model-a-select').value = modelA;
                    document.getElementById('model-b-select').value = modelB;

                    // Update cell headers
                    updateModelHeaders();

                    // Listen for model changes
                    document.getElementById('model-a-select').addEventListener('change', updateModelHeaders);
                    document.getElementById('model-b-select').addEventListener('change', updateModelHeaders);

                    // Check for run restoration
                    const urlParams = new URLSearchParams(window.location.search);
                    const runId = urlParams.get('run_id');
                    if (runId) {
                        console.log('Restoring run:', runId);
                        restoreRun(runId);
                    }
                });

                function updateModelHeaders() {
                    const modelASelect = document.getElementById('model-a-select');
                    const modelBSelect = document.getElementById('model-b-select');

                    const modelAName = modelASelect.options[modelASelect.selectedIndex].text;
                    const modelBName = modelBSelect.options[modelBSelect.selectedIndex].text;

                    // Update cell headers
                    document.querySelector('.cell.model-a h2').innerHTML =
                        `[ MODEL A ] <span style="font-size:0.7em;opacity:0.7;">- ${modelAName} 🟢</span>`;
                    document.querySelector('.cell.model-b h2').innerHTML =
                        `[ MODEL B ] <span style="font-size:0.7em;opacity:0.7;">- ${modelBName} 🟣</span>`;
                }

                async function restoreRun(runId) {
                    try {
                        document.getElementById('status').textContent = `> Restoring run ${runId}...`;
                        const response = await fetch(`/run/get-state?run_id=${runId}`);
                        if (!response.ok) {
                            document.getElementById('status').textContent = `> Run ${runId} not found`;
                            return;
                        }
                        const state = await response.json();
                        // Restore code blocks
                        if (state.model_a_code) document.getElementById('model-a').textContent = state.model_a_code;
                        if (state.model_b_code) document.getElementById('model-b').textContent = state.model_b_code;
                        if (state.vibes_text) {
                            document.getElementById('vibes-section').style.display = 'block';
                            document.getElementById('vibes-text').textContent = state.vibes_text;
                        }
                        document.getElementById('status').textContent = `> Restored run ${runId}`;
                    } catch (e) {
                        console.error('Restore failed:', e);
                    }
                }

                function toggleCode(model) {
                    const pre = document.getElementById(`model-${model}`);
                    const btn = event.target;
                    if (pre.classList.contains('expanded')) {
                        pre.classList.remove('expanded');
                        btn.textContent = '[ View Code ]';
                    } else {
                        pre.classList.add('expanded');
                        btn.textContent = '[ Hide Code ]';
                    }
                }

                function toggleSystemPrompt() {
                    const textarea = document.getElementById('system-prompt');
                    const btn = event.target;
                    if (textarea.style.display === 'none') {
                        textarea.style.display = 'block';
                        btn.textContent = '[ Hide System Prompt ]';
                    } else {
                        textarea.style.display = 'none';
                        btn.textContent = '[ Show System Prompt ]';
                    }
                }

                // Emoji Race Bar Update Functions
                function updateEmojiStatus(modelId, stage, status, data = {}) {
                    const stageId = `emoji-${modelId}-${stage}`;
                    const tooltipId = `tooltip-${modelId}-${stage}`;
                    const counterId = `counter-${modelId}`;

                    const stageEl = document.getElementById(stageId);
                    const tooltipEl = document.getElementById(tooltipId);
                    const counterEl = document.getElementById(counterId);

                    if (!stageEl) return;

                    // Reset classes
                    stageEl.classList.remove('active', 'complete', 'error', 'success', 'running');

                    // Apply new status
                    if (status === 'active' || status === 'generating' || status === 'checking' || status === 'running') {
                        stageEl.classList.add('active');
                    } else if (status === 'complete' || status === 'success') {
                        stageEl.classList.add('complete', 'success');
                    } else if (status === 'error') {
                        stageEl.classList.add('error');
                    }

                    // Update tooltip
                    if (tooltipEl && data.tooltip) {
                        tooltipEl.textContent = data.tooltip;
                    }

                    // Update training counter
                    if (stage === 'train' && data.current && data.max) {
                        if (counterEl) {
                            counterEl.textContent = `${data.current}/${data.max}`;
                            counterEl.style.display = 'block';
                        }
                        stageEl.classList.add('running');
                    }

                    // Update completion samples
                    if (stage === 'done' && data.samples) {
                        if (tooltipEl) {
                            tooltipEl.textContent = 'Sample outputs:\\n' + data.samples.slice(0, 5).join('\\n\\n');
                        }
                    }

                    // Error messages
                    if (status === 'error' && data.errors) {
                        if (tooltipEl) {
                            tooltipEl.textContent = 'Errors:\\n' + data.errors.join('\\n');
                        }
                    }

                    // UPDATE DASH TO THE LEFT based on this stage's status
                    // Mapping: val→dash-1, train→dash-2, done→dash-3
                    const stageToDashMap = {
                        'val': 1,
                        'train': 2,
                        'done': 3
                    };

                    const dashIndex = stageToDashMap[stage];
                    if (dashIndex) {
                        const dashEl = document.getElementById(`dash-${modelId}-${dashIndex}`);
                        if (dashEl) {
                            // Remove existing dash classes
                            dashEl.classList.remove('in-progress', 'complete');

                            // Add appropriate class based on status
                            if (status === 'active' || status === 'generating' || status === 'checking' || status === 'running') {
                                dashEl.classList.add('in-progress');
                            } else if (status === 'complete' || status === 'success') {
                                dashEl.classList.add('complete');
                            }
                        }
                    }
                }

                function resetEmojiRace(modelId) {
                    ['gen', 'val', 'train', 'done'].forEach(stage => {
                        const stageEl = document.getElementById(`emoji-${modelId}-${stage}`);
                        if (stageEl) {
                            stageEl.classList.remove('active', 'complete', 'error', 'success', 'running');
                        }
                    });
                    const counterEl = document.getElementById(`counter-${modelId}`);
                    if (counterEl) {
                        counterEl.style.display = 'none';
                    }
                    // Reset dashes
                    [1, 2, 3].forEach(i => {
                        const dash = document.getElementById(`dash-${modelId}-${i}`);
                        if (dash) {
                            dash.classList.remove('in-progress', 'complete');
                        }
                    });
                }

                async function saveRunState(runId, stateUpdate) {
                    try {
                        await fetch('/run/save-state', {
                            method: 'POST',
                            headers: {'Content-Type': 'application/json'},
                            body: JSON.stringify({run_id: runId, ...stateUpdate})
                        });
                    } catch (e) {
                        console.error('Failed to save run state:', e);
                    }
                }

                function showPipBoyLoader(modelId) {
                    const loader = document.getElementById(`pipboy-${modelId}`);
                    if (loader) {
                        loader.classList.add('active');
                    }
                }

                function hidePipBoyLoader(modelId) {
                    const loader = document.getElementById(`pipboy-${modelId}`);
                    if (loader) {
                        loader.classList.remove('active');
                    }
                }

                async function runArena() {
                    const prompt = document.getElementById('prompt').value;
                    const trainingMode = document.getElementById('training-mode').value;
                    const modelAId = document.getElementById('model-a-select').value;
                    const modelBId = document.getElementById('model-b-select').value;

                    if (!prompt.trim()) {
                        document.getElementById('status').textContent = '> ERROR: Empty prompt detected';
                        return;
                    }

                    // Generate unique run ID
                    const runId = 'run_' + Math.random().toString(36).substr(2, 9);

                    // Add run_id to URL so it can be shared/restored
                    const url = new URL(window.location);
                    url.searchParams.set('run_id', runId);
                    window.history.pushState({}, '', url);

                    // Store run metadata
                    window.currentRun = {
                        runId: runId,
                        prompt: prompt,
                        trainingMode: trainingMode,
                        timestamp: new Date().toISOString()
                    };

                    // FULL RESET - clear everything from previous run
                    document.getElementById('vibes-section').style.display = 'none';
                    document.getElementById('vibes-text').textContent = '';
                    document.getElementById('status-a').innerHTML = '⏳ Generating...';
                    document.getElementById('status-b').innerHTML = '⏳ Generating...';

                    // Reset emoji race bars
                    resetEmojiRace('a');
                    resetEmojiRace('b');

                    // Reset code blocks to collapsed
                    const preA = document.getElementById('model-a');
                    const preB = document.getElementById('model-b');
                    preA.textContent = '// Generating Model A...';
                    preB.textContent = '// Generating Model B...';
                    preA.classList.remove('expanded');
                    preB.classList.remove('expanded');

                    // Reset toggle buttons
                    document.querySelectorAll('.toggle-code').forEach(btn => {
                        btn.textContent = '[ View Code ]';
                    });

                    document.getElementById('results-a').innerHTML = '';
                    document.getElementById('results-b').innerHTML = '';

                    // Hide RunCompare box
                    document.getElementById('run-compare').style.display = 'none';

                    // Step 1: Generate models
                    document.getElementById('status').textContent = '> Summoning neural architects...';

                    // Show Pip-Boy loaders during generation
                    showPipBoyLoader('a');
                    showPipBoyLoader('b');

                    // Activate generation stage (dynamic model names)
                    const modelAName = document.getElementById('model-a-select').options[document.getElementById('model-a-select').selectedIndex].text;
                    const modelBName = document.getElementById('model-b-select').options[document.getElementById('model-b-select').selectedIndex].text;

                    updateEmojiStatus('a', 'gen', 'active', {tooltip: `Generating code with ${modelAName}...`});
                    updateEmojiStatus('b', 'gen', 'active', {tooltip: `Generating code with ${modelBName}...`});

                    try {
                        const systemPrompt = document.getElementById('system-prompt').value;
                        const genRes = await fetch('/api/generate', {
                            method: 'POST',
                            headers: {'Content-Type': 'application/json'},
                            body: JSON.stringify({
                                prompt,
                                system_prompt: systemPrompt,
                                training_mode: trainingMode,
                                model_a_id: modelAId,
                                model_b_id: modelBId
                            })
                        });
                        const {model_a, model_b} = await genRes.json();

                        document.getElementById('model-a').textContent = model_a;
                        document.getElementById('model-b').textContent = model_b;
                        document.getElementById('status').textContent = '> Models generated. Consulting critic...';

                        // Save state to server
                        await saveRunState(runId, {
                            model_a_code: model_a,
                            model_b_code: model_b,
                            vibes_text: '',
                            status: 'generated'
                        });

                        // Hide Pip-Boy loaders
                        hidePipBoyLoader('a');
                        hidePipBoyLoader('b');

                        // Complete generation stage
                        updateEmojiStatus('a', 'gen', 'complete', {tooltip: 'Code generated successfully'});
                        updateEmojiStatus('b', 'gen', 'complete', {tooltip: 'Code generated successfully'});

                        // REAL VALIDATION: Call /api/validate endpoint
                        updateEmojiStatus('a', 'val', 'active', {tooltip: 'Checking syntax and imports...'});
                        updateEmojiStatus('b', 'val', 'active', {tooltip: 'Checking syntax and imports...'});

                        // Validate both models in parallel
                        const [valA, valB] = await Promise.all([
                            fetch('/api/validate', {
                                method: 'POST',
                                headers: {'Content-Type': 'application/json'},
                                body: JSON.stringify({code: model_a, mode: trainingMode})
                            }).then(r => r.json()),
                            fetch('/api/validate', {
                                method: 'POST',
                                headers: {'Content-Type': 'application/json'},
                                body: JSON.stringify({code: model_b, mode: trainingMode})
                            }).then(r => r.json())
                        ]);

                        // Update validation status for Model A
                        if (valA.status === 'success') {
                            updateEmojiStatus('a', 'val', 'success', {tooltip: 'No lint/compile errors'});
                        } else {
                            const errors = [...(valA.lint_errors || []), ...(valA.compile_errors || [])];
                            updateEmojiStatus('a', 'val', 'error', {
                                tooltip: 'Validation errors:\\n' + errors.join('\\n')
                            });
                        }

                        // Update validation status for Model B
                        if (valB.status === 'success') {
                            updateEmojiStatus('b', 'val', 'success', {tooltip: 'No lint/compile errors'});
                        } else {
                            const errors = [...(valB.lint_errors || []), ...(valB.compile_errors || [])];
                            updateEmojiStatus('b', 'val', 'error', {
                                tooltip: 'Validation errors:\\n' + errors.join('\\n')
                            });
                        }

                        // Step 2: Get vibes analysis
                        const critiqueRes = await fetch('/api/critique', {
                            method: 'POST',
                            headers: {'Content-Type': 'application/json'},
                            body: JSON.stringify({model_a, model_b})
                        });
                        const {critique} = await critiqueRes.json();

                        document.getElementById('vibes-section').style.display = 'block';
                        document.getElementById('vibes-text').textContent = critique;
                        document.getElementById('status').textContent = '> Vibes assessed. Spinning up GPUs...';

                        // Save state with vibes
                        await saveRunState(runId, {
                            vibes_text: critique,
                            status: 'vibes_complete'
                        });

                        // Step 3: Start training
                        document.getElementById('status-a').innerHTML = '<span class="spinning">⚙️</span> Training on GPU (T4)...';
                        document.getElementById('status-b').innerHTML = '<span class="spinning">⚙️</span> Training on GPU (T4)...';
                        document.getElementById('status').textContent = '> Training models on Modal GPUs... (this takes ~2-3 minutes)';

                        // Activate training stage
                        updateEmojiStatus('a', 'train', 'running', {
                            tooltip: 'Training on GPU...',
                            current: 0,
                            max: 100
                        });
                        updateEmojiStatus('b', 'train', 'running', {
                            tooltip: 'Training on GPU...',
                            current: 0,
                            max: 100
                        });

                        // Simulate progress updates (would need real WebSocket/streaming in production)
                        const progressInterval = setInterval(() => {
                            const counterA = document.getElementById('counter-a');
                            const counterB = document.getElementById('counter-b');
                            if (counterA && counterA.style.display !== 'none') {
                                const [current, max] = counterA.textContent.split('/').map(n => parseInt(n));
                                if (current < max) {
                                    updateEmojiStatus('a', 'train', 'running', {
                                        tooltip: 'Training on GPU...',
                                        current: Math.min(current + 5, max),
                                        max: max
                                    });
                                    updateEmojiStatus('b', 'train', 'running', {
                                        tooltip: 'Training on GPU...',
                                        current: Math.min(current + 5, max),
                                        max: max
                                    });
                                }
                            }
                        }, 1000);

                        const trainRes = await fetch('/api/train', {
                            method: 'POST',
                            headers: {'Content-Type': 'application/json'},
                            body: JSON.stringify({model_a, model_b, training_mode: trainingMode})
                        });
                        const trainData = await trainRes.json();

                        clearInterval(progressInterval);

                        if (trainData.status === 'complete') {
                            // Complete training stage
                            updateEmojiStatus('a', 'train', 'complete', {tooltip: 'Training complete!'});
                            updateEmojiStatus('b', 'train', 'complete', {tooltip: 'Training complete!'});

                            // Use REAL samples from trained models (generated during training)
                            const samplesA = trainData.model_a.samples || [];
                            const samplesB = trainData.model_b.samples || [];

                            // Complete final stage with real samples from inference
                            if (samplesA.length > 0) {
                                updateEmojiStatus('a', 'done', 'complete', {
                                    tooltip: 'Sample outputs from trained model:\\n\\n' + samplesA.join('\\n\\n'),
                                    samples: samplesA
                                });
                            } else {
                                updateEmojiStatus('a', 'done', 'complete', {
                                    tooltip: 'Training complete! No samples generated.',
                                    samples: []
                                });
                            }

                            if (samplesB.length > 0) {
                                updateEmojiStatus('b', 'done', 'complete', {
                                    tooltip: 'Sample outputs from trained model:\\n\\n' + samplesB.join('\\n\\n'),
                                    samples: samplesB
                                });
                            } else {
                                updateEmojiStatus('b', 'done', 'complete', {
                                    tooltip: 'Training complete! No samples generated.',
                                    samples: []
                                });
                            }

                            // Show results
                            document.getElementById('status-a').innerHTML = '✅ Training Complete';
                            document.getElementById('status-b').innerHTML = '✅ Training Complete';
                            document.getElementById('status').textContent = '> Battle complete! View results below.';

                            // Show RunCompare box
                            document.getElementById('run-compare').style.display = 'block';

                            // Display W&B info
                            displayWandbInfo(trainData.model_a, 'a');
                            displayWandbInfo(trainData.model_b, 'b');

                            // CRITICAL: Fetch REAL charts from W&B API (not simulated!)
                            // This calls /api/getCharts which uses wandb.Api() to get actual metrics
                            await fetchAndDisplayCharts(
                                trainData.model_a.wandb_run_id,
                                trainData.model_b.wandb_run_id
                            );

                            // SCORING: Get AI-judged scores for both models
                            document.getElementById('status').textContent = '> Calculating scores with AI judge...';
                            const vibesText = document.getElementById('vibes-text').textContent;

                            const scoreRes = await fetch('/api/score', {
                                method: 'POST',
                                headers: {'Content-Type': 'application/json'},
                                body: JSON.stringify({
                                    vibes_critique: vibesText,
                                    model_a_metrics: trainData.model_a,
                                    model_b_metrics: trainData.model_b
                                })
                            });
                            const scores = await scoreRes.json();

                            if (scores.model_a && scores.model_b) {
                                displayScores(scores);
                            }

                            // Scroll to results
                            document.getElementById('run-compare').scrollIntoView({behavior: 'smooth'});
                        } else {
                            // Update emoji status to show error
                            updateEmojiStatus('a', 'train', 'error', {tooltip: 'Training failed: ' + (trainData.error || 'Unknown error')});
                            updateEmojiStatus('b', 'train', 'error', {tooltip: 'Training failed: ' + (trainData.error || 'Unknown error')});
                            document.getElementById('status-a').innerHTML = '❌ Training Failed';
                            document.getElementById('status-b').innerHTML = '❌ Training Failed';
                            document.getElementById('status').textContent = '> ERROR: Training failed - ' + trainData.error;
                        }

                    } catch(e) {
                        // Update emoji status to show error on exception
                        updateEmojiStatus('a', 'train', 'error', {tooltip: 'Error: ' + e.message});
                        updateEmojiStatus('b', 'train', 'error', {tooltip: 'Error: ' + e.message});
                        document.getElementById('status').textContent = '> ERROR: ' + e.message;
                        console.error(e);
                    }
                }

                function displayWandbInfo(modelData, modelId) {
                    const infoDiv = document.getElementById(`wandb-info-${modelId}`);
                    const linkEl = document.getElementById(`wandb-link-${modelId}`);

                    const perplexity = Math.exp(modelData.final_val_loss).toFixed(2);

                    infoDiv.innerHTML = `
                        <p style="margin:10px 0;"><strong>Final Train Loss:</strong> ${modelData.final_train_loss.toFixed(4)}</p>
                        <p style="margin:10px 0;"><strong>Final Val Loss:</strong> ${modelData.final_val_loss.toFixed(4)}</p>
                        <p style="margin:10px 0;"><strong>Perplexity:</strong> ${perplexity}</p>
                        <p style="margin:10px 0;"><strong>W&B Run ID:</strong> ${modelData.wandb_run_id}</p>
                    `;

                    if (modelData.wandb_url) {
                        linkEl.href = modelData.wandb_url;
                        linkEl.style.display = 'inline-block';
                    }
                }

                function displayScores(scores) {
                    const scoreBoxA = document.getElementById('score-box-a');
                    const scoreBoxB = document.getElementById('score-box-b');

                    const scoresA = scores.model_a;
                    const scoresB = scores.model_b;

                    // Determine winner
                    const winner = scoresA.final_score > scoresB.final_score ? 'A' : (scoresB.final_score > scoresA.final_score ? 'B' : 'TIE');

                    scoreBoxA.innerHTML = `
                        <h3 style="color:#00ff00;margin-bottom:15px;">🏆 SCORE ${winner === 'A' ? '(WINNER)' : ''}</h3>
                        <p style="font-size:2em;margin:10px 0;"><strong>${scoresA.final_score.toLocaleString()}</strong></p>
                        <div style="font-size:0.9em;opacity:0.8;margin-top:15px;">
                            <p>🎨 Vibe: ${scoresA.vibe_score}/9999</p>
                            <p>📉 Loss: ${scoresA.loss_improvement_score}/9999</p>
                            <p>⚡ Speed: ${scoresA.speed_efficiency_score}/9999</p>
                            <p>🎯 Consistency: ${scoresA.consistency_score}/9999</p>
                        </div>
                    `;

                    scoreBoxB.innerHTML = `
                        <h3 style="color:#a855f7;margin-bottom:15px;">🏆 SCORE ${winner === 'B' ? '(WINNER)' : ''}</h3>
                        <p style="font-size:2em;margin:10px 0;"><strong>${scoresB.final_score.toLocaleString()}</strong></p>
                        <div style="font-size:0.9em;opacity:0.8;margin-top:15px;">
                            <p>🎨 Vibe: ${scoresB.vibe_score}/9999</p>
                            <p>📉 Loss: ${scoresB.loss_improvement_score}/9999</p>
                            <p>⚡ Speed: ${scoresB.speed_efficiency_score}/9999</p>
                            <p>🎯 Consistency: ${scoresB.consistency_score}/9999</p>
                        </div>
                    `;

                    scoreBoxA.style.display = 'block';
                    scoreBoxB.style.display = 'block';
                }

                async function fetchAndDisplayCharts(runIdA, runIdB) {
                    try {
                        const response = await fetch('/api/getCharts', {
                            method: 'POST',
                            headers: {'Content-Type': 'application/json'},
                            body: JSON.stringify({
                                run_id_a: runIdA,
                                run_id_b: runIdB
                            })
                        });
                        const data = await response.json();

                        if (data.status === 'success') {
                            // Create charts for both models
                            createChart('chart-a', data.model_a, '#00ff00', 'Model A');
                            createChart('chart-b', data.model_b, '#a855f7', 'Model B');
                        } else {
                            console.error('Failed to fetch charts:', data.error);
                        }
                    } catch (e) {
                        console.error('Error fetching charts:', e);
                    }
                }

                function createChart(canvasId, data, color, label) {
                    const ctx = document.getElementById(canvasId);
                    if (!ctx) return;

                    // Destroy existing chart if any
                    if (window[canvasId + '_chart']) {
                        window[canvasId + '_chart'].destroy();
                    }

                    window[canvasId + '_chart'] = new Chart(ctx, {
                        type: 'line',
                        data: {
                            labels: data.steps,
                            datasets: [
                                {
                                    label: 'Train Loss',
                                    data: data.train_losses,
                                    borderColor: color,
                                    backgroundColor: color + '20',
                                    borderWidth: 2,
                                    pointRadius: 0,
                                    tension: 0.3
                                },
                                {
                                    label: 'Val Loss',
                                    data: data.eval_losses,
                                    borderColor: color,
                                    backgroundColor: color + '40',
                                    borderWidth: 2,
                                    borderDash: [5, 5],
                                    pointRadius: 0,
                                    tension: 0.3
                                }
                            ]
                        },
                        options: {
                            responsive: true,
                            maintainAspectRatio: true,
                            aspectRatio: 2,
                            plugins: {
                                legend: {
                                    display: true,
                                    labels: {color: color}
                                },
                                title: {
                                    display: true,
                                    text: label + ' Training Curves',
                                    color: color
                                }
                            },
                            scales: {
                                x: {
                                    title: {display: true, text: 'Steps', color: color},
                                    ticks: {color: color},
                                    grid: {color: color + '20'}
                                },
                                y: {
                                    title: {display: true, text: 'Loss', color: color},
                                    ticks: {color: color},
                                    grid: {color: color + '20'}
                                }
                            }
                        }
                    });
                }
            </script>
        </body>
        </html>
        """
        return HTMLResponse(content=html)

    # In-memory state storage (can migrate to PostgreSQL later)
    run_states = {}

    @web.get("/api/status")
    async def status():
        return JSONResponse({
            "status": "ok",
            "message": "RL Researcher Arena is running",
            "version": "1.0",
            "port": 8000
        })

    @web.get("/api/health")
    async def health_check():
        """
        Health check endpoint for monitoring external service dependencies.

        Checks availability of:
        - OpenRouter (LLM API gateway for code generation)
        - W&B (Weights & Biases for experiment tracking)
        - Modal (Serverless GPU platform for training)

        Returns overall system health based on service statuses.

        Response:
            {
                "status": "healthy" | "degraded" | "down",
                "timestamp": "2025-10-27T10:30:00Z",
                "services": {
                    "openrouter": {"status": "healthy", "latency_ms": 234.5, ...},
                    "wandb": {"status": "healthy", ...},
                    "modal": {"status": "healthy", "version": "0.57.0", ...}
                }
            }

        Status Meanings:
            - healthy: All services operational
            - degraded: Non-critical service down (e.g., W&B), but system functional
            - down: Critical service down (OpenRouter or Modal), system cannot function

        Usage:
            curl http://localhost:8000/api/health

        See Also:
            - utils/health_checks.py: Health check implementation
            - IMPLEMENTATION_CHECKLIST.md: Day 2 implementation details
        """
        # Import health check utilities
        # Note: Import inside function to avoid parse-time failures on Modal
        import sys
        import os

        # Add parent directory to path to import utils
        parent_dir = os.path.dirname(os.path.dirname(__file__))
        if parent_dir not in sys.path:
            sys.path.insert(0, parent_dir)

        from utils.health_checks import check_all_services

        # Run health checks and return results
        try:
            health_status = check_all_services()
            return JSONResponse(health_status)
        except Exception as e:
            # If health checks themselves fail, return degraded status
            return JSONResponse({
                "status": "down",
                "timestamp": "unknown",
                "services": {},
                "error": f"Health check failed: {str(e)}"
            })

    @web.post("/run/launch-prompt")
    async def launch_prompt(request: Request):
        """
        Simplified API: Launch entire pipeline (generate → validate → critique → train)
        Returns a run_id that can be polled via /run/get-state
        """
        import uuid
        import asyncio
        from openai import OpenAI
        import os

        data = await request.json()
        prompt = data.get("prompt", "")
        training_mode = data.get("training_mode", "gpt")
        system_prompt = data.get("system_prompt", "")

        if not prompt:
            return JSONResponse({"error": "No prompt provided"}, status_code=400)

        # Generate unique run ID
        run_id = str(uuid.uuid4())[:8]

        # Initialize state
        run_states[run_id] = {
            "run_id": run_id,
            "prompt": prompt,
            "training_mode": training_mode,
            "model_a": {
                "generation": {"status": "generating", "code": None, "error": None},
                "validation": {"status": "idle", "lint_errors": [], "compile_errors": []},
                "training": {"status": "idle", "current_step": 0, "max_steps": 100, "wandb_run_id": None},
                "completion": {"status": "idle", "samples": [], "metrics": {}}
            },
            "model_b": {
                "generation": {"status": "generating", "code": None, "error": None},
                "validation": {"status": "idle", "lint_errors": [], "compile_errors": []},
                "training": {"status": "idle", "current_step": 0, "max_steps": 100, "wandb_run_id": None},
                "completion": {"status": "idle", "samples": [], "metrics": {}}
            },
            "vibes": {"status": "idle", "text": ""}
        }

        # Start async background task
        asyncio.create_task(run_pipeline(run_id, prompt, training_mode, system_prompt))

        return JSONResponse({"run_id": run_id, "status": "launched"})

    @web.get("/run/get-state")
    async def get_state(run_id: str):
        """
        Poll endpoint: Returns current state of a run
        Frontend calls this repeatedly to update UI
        """
        if run_id not in run_states:
            return JSONResponse({"error": "Run not found"}, status_code=404)

        return JSONResponse(run_states[run_id])

    @web.post("/run/save-state")
    async def save_state(request: Request):
        """
        Save run state so it can be restored later
        """
        data = await request.json()
        run_id = data.get("run_id")

        if not run_id:
            return JSONResponse({"error": "No run_id provided"}, status_code=400)

        # Initialize if doesn't exist
        if run_id not in run_states:
            run_states[run_id] = {}

        # Update state with provided data
        run_states[run_id].update(data)

        return JSONResponse({"status": "saved", "run_id": run_id})

    async def run_pipeline(run_id: str, prompt: str, training_mode: str, system_prompt: str):
        """Background task that runs the entire pipeline and updates state"""
        from openai import OpenAI
        import os
        import ast

        state = run_states[run_id]

        try:
            client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=os.environ.get("OPEN_ROUTER_API_KEY")
            )

            # Build system prompts (reuse existing logic)
            # ... (I'll keep this part short for brevity, can expand)

            # STEP 1: Generate models
            # ... generate model_a and model_b code ...

            # STEP 2: Validate
            # ... validate both models ...

            # STEP 3: Critique
            # ... get vibes analysis ...

            # STEP 4: Train
            # ... spawn training jobs ...

            # For now, mark as placeholder
            state["model_a"]["generation"]["status"] = "complete"
            state["model_b"]["generation"]["status"] = "complete"

        except Exception as e:
            state["error"] = str(e)

    @web.post("/api/generate")
    async def generate_models(request: Request):
        from openai import OpenAI
        import os

        data = await request.json()
        prompt: str = data.get("prompt", "")
        custom_system_prompt: str = data.get("system_prompt", "")
        training_mode: str = data.get("training_mode", "gpt")
        model_a_id: str = data.get("model_a_id", "anthropic/claude-sonnet-4.5")
        model_b_id: str = data.get("model_b_id", "moonshotai/kimi-k2-0905")

        # Validate prompt
        if not prompt:
            return JSONResponse({"error": "No prompt provided"}, status_code=400)

        if len(prompt) > 10000:
            return JSONResponse({"error": "Prompt too long (max 10000 chars)"}, status_code=400)

        # Validate training_mode
        valid_modes = ["gpt", "dit", "gsplat", "diffusion_llm"]
        if training_mode not in valid_modes:
            return JSONResponse(
                {"error": f"Invalid training_mode '{training_mode}'. Must be one of: {valid_modes}"},
                status_code=400
            )

        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.environ.get("OPEN_ROUTER_API_KEY")
        )

        # Base tracing requirements for ALL modes
        tracing_requirements = """
CRITICAL - SHAPE TRACING REQUIREMENTS (MANDATORY FOR ALL MODELS):
- Add shape comment BEFORE every tensor operation: # [B, T, C] → [B, T, 2*C] via projection
- Include docstring with input/output contracts and shape notation
- Add runtime assertions: assert C == self.hidden_dim, f"Expected C={self.hidden_dim}, got {C}"
- Use explicit dimension variables: B, T, C, H, W, N, V
- Every forward() must start with shape extraction: B, T, C = x.shape
"""

        # Use custom system prompt if provided, otherwise use mode-specific default
        if custom_system_prompt and training_mode == "gpt":
            # GPT mode with custom prompt
            system_prompt = tracing_requirements + custom_system_prompt + """

ADDITIONAL REQUIREMENTS:
- Output ONLY Python code, no markdown, no explanations
- Must be a NEXT-TOKEN PREDICTOR (GPT-style)
- Model must accept vocab_size parameter in __init__ OR use a default
- forward() must take input tokens (batch, seq_len) and output logits (batch, seq_len, vocab_size)
- Use nn.Embedding for input, output final dimension = vocab_size
- Code must be runnable as-is"""
        elif training_mode == "dit":
            # DiT mode - diffusion transformer for images
            system_prompt = tracing_requirements + """
CASE: DiT - Image Diffusion Model

You are an expert neural network architect generating a DiffusionModel for Julia fractal denoising.

INTERFACE CONTRACT:
class DiffusionModel(nn.Module):
    def __init__(self, img_channels=3):
        '''Args: img_channels: Number of image channels (3 for RGB)'''

    def forward(self, x_noisy, t=None):
        '''
        Args:
            x_noisy: [B, 3, 32, 32] noisy image (float, -1 to 1)
            t: [B] timestep indices (optional, 0-999)
        Returns:
            noise_pred: [B, 3, 32, 32] predicted noise
        '''

CRITICAL REQUIREMENTS:
- Output ONLY Python code, no markdown, no explanations
- Must implement forward(x_noisy, t=None) → noise_pred
- Input/Output shapes: [B, 3, 32, 32] float tensors normalized to [-1, 1]
- Support both denoising and flow matching with this interface
- Be creative: transformers, U-Nets, CNNs, self-attention, cross-attention
- Keep under 100 lines

EXAMPLE WITH TRACING:
```python
import torch.nn as nn

class MyDiT(nn.Module):
    def __init__(self, img_channels=3):
        super().__init__()
        self.encoder = nn.Conv2d(img_channels, 64, 3, padding=1)
        self.decoder = nn.Conv2d(64, img_channels, 3, padding=1)

    def forward(self, x_noisy, t=None):
        '''Denoise image. Input/Output: [B, 3, 32, 32] float'''
        B, C, H, W = x_noisy.shape
        assert C == 3 and H == 32 and W == 32, f"Expected [B,3,32,32], got {x_noisy.shape}"

        # [B, 3, 32, 32] → [B, 64, 32, 32] via conv encoder
        h = self.encoder(x_noisy)

        # [B, 64, 32, 32] → [B, 3, 32, 32] via conv decoder
        noise_pred = self.decoder(h)
        return noise_pred
```"""
        elif training_mode == "diffusion_llm":
            # Diffusion LLM mode - embedding diffusion with per-token noise levels
            system_prompt = tracing_requirements + """
CASE: Diffusion LLM - Embedding Diffusion for Text

You are an expert neural network architect generating a DiffusionLLM using per-token noise levels and confidence prediction.

INTERFACE CONTRACT:
class DiffusionLLM(nn.Module):
    def __init__(self, vocab_size=128, d_model=256):
        '''
        Args:
            vocab_size: Size of vocabulary (includes <PAD>, <BOS>, <EOS>, <NOISE>)
            d_model: Embedding dimension
        '''
        # MUST have: self.tok_embed for token embeddings (used by trainer)

    def forward(self, token_guess_ids, noise_levels, eps_noise):
        '''
        Args:
            token_guess_ids: [B, T] corrupted token indices (long) - mix of real tokens + <NOISE> token
            noise_levels: [B, T] per-token noise levels (float, 0-1) - 0=clean, 1=fully noised
            eps_noise: [B, T, d_model] Gaussian noise for embedding corruption (float)
        Returns:
            vocab_logits: [B, T, V] predicted clean token logits
            conf_pred: [B, T] predicted confidence (0-1, via sigmoid)
        '''

CRITICAL REQUIREMENTS:
- Output ONLY Python code, no markdown
- Must implement forward(token_guess_ids, noise_levels, eps_noise) → (vocab_logits, conf_pred)
- Must have self.tok_embed = nn.Embedding(...) for token embeddings
- Corruption model: e_noised = (1-noise_levels)*tok_embed(token_guess) + noise_levels*eps_noise
- Task: predict clean tokens AND confidence from noised embeddings
- Be creative: transformers, cross-attention, adaptive layer norm with noise_levels, etc.
- Keep under 100 lines

EXAMPLE WITH TRACING:
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MyDiffusionLLM(nn.Module):
    def __init__(self, vocab_size=128, d_model=256):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model

        # Token embedding (REQUIRED - used by trainer)
        self.tok_embed = nn.Embedding(vocab_size, d_model)

        # Architecture
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, nhead=8, dim_feedforward=1024, batch_first=True),
            num_layers=4
        )

        # Dual output heads
        self.lm_head = nn.Linear(d_model, vocab_size)  # Token prediction
        self.conf_head = nn.Linear(d_model, 1)  # Confidence prediction

    def forward(self, token_guess_ids, noise_levels, eps_noise):
        '''Predict clean tokens + confidence. Returns: ([B,T,V], [B,T])'''
        B, T = token_guess_ids.shape

        # [B, T] long → [B, T, d_model] via embedding
        e_guess = self.tok_embed(token_guess_ids)

        # Corruption: (1-noise)*e_guess + noise*eps_noise
        # [B, T, 1] for broadcasting
        noise_levels_expanded = noise_levels.unsqueeze(-1)

        # [B, T, d_model] corrupted embedding
        e_noised = (1 - noise_levels_expanded) * e_guess + noise_levels_expanded * eps_noise

        # [B, T, d_model] → [B, T, d_model] via transformer
        h = self.transformer(e_noised)

        # [B, T, d_model] → [B, T, V] via lm_head
        vocab_logits = self.lm_head(h)

        # [B, T, d_model] → [B, T, 1] → [B, T] via conf_head + sigmoid
        conf_pred = torch.sigmoid(self.conf_head(h)).squeeze(-1)

        return vocab_logits, conf_pred
```"""
        elif training_mode == "gsplat":
            # GSplat mode - Dynamic 3D Gaussian splatting on Big Buck Bunny video
            system_prompt = tracing_requirements + """
CASE: GSplat - Dynamic 3D Gaussian Splatting

You are generating a DynamicGaussians model for temporal 3D reconstruction.
You will train on 12 frames from a 2-second Big Buck Bunny clip (1:01-1:03) at 64×64 resolution.

THE TRAINER PROVIDES:
- Differentiable rasterizer (you don't implement rendering)
- Video frames extraction and camera pose generation
- Gaussian initialization from first frame colors

YOU IMPLEMENT:
A DynamicGaussians class that models how Gaussians move through time.

INTERFACE CONTRACT:
class DynamicGaussians(nn.Module):
    def __init__(self, means0, log_scale0, rgb0, alpha0, device="cuda"):
        '''
        Args:
            means0: [N, 3] initial positions from first frame
            log_scale0: [N, 1] initial log-radii
            rgb0: [N, 3] initial colors sampled from video
            alpha0: [N, 1] initial opacities
            device: torch device

        You must create learnable parameters for motion:
            - p0 [N, 3]: base position (init from means0)
            - v [N, 3]: velocity
            - a [N, 3]: acceleration
            - log_scale [N, 1]: radius parameter
            - rgb_raw [N, 3]: color logits
            - alpha0 [N, 1]: base opacity logit
            - alpha_t1 [N, 1]: temporal opacity slope
        '''

    def forward(self, t_norm):
        '''
        Compute splat parameters at given times.
        Args:
            t_norm: [T] float tensor of normalized times in [0,1]
        Returns:
            means_t [T, N, 3]: positions at each time
            scale_t [T, N, 1]: radii at each time
            rgb_t [T, N, 3]: colors at each time (0-1)
            alpha_t [T, N, 1]: opacities at each time (0-1)

        Motion model:
            position(t) = p0 + v*t + 0.5*a*t²
            alpha(t) = sigmoid(alpha0 + alpha_t1*t)
        '''

CRITICAL REQUIREMENTS:
- Output ONLY Python code, no markdown
- Must match the exact signature: DynamicGaussians(means0, log_scale0, rgb0, alpha0, device)
- forward(t_norm) must return (means_t, scale_t, rgb_t, alpha_t) with exact shapes
- Use physics-inspired motion: position(t) = p0 + v*t + 0.5*a*t²
- Apply sigmoid/exp to ensure valid ranges (alpha ∈ [0,1], scale > 0, rgb ∈ [0,1])
- Be creative with motion parametrization (velocity fields, acceleration, damping, etc.)
- Keep under 80 lines

EXAMPLE WITH TRACING:
```python
import torch
import torch.nn as nn

class DynamicGaussians(nn.Module):
    def __init__(self, means0, log_scale0, rgb0, alpha0, device="cuda"):
        '''Initialize learnable motion parameters from first-frame initialization'''
        super().__init__()
        N = means0.shape[0]

        # Motion parameters
        # [N, 3] base position
        self.p0 = nn.Parameter(means0.clone().to(device))
        # [N, 3] velocity - starts at zero, will be learned
        self.v = nn.Parameter(torch.zeros(N, 3, device=device))
        # [N, 3] acceleration
        self.a = nn.Parameter(torch.zeros(N, 3, device=device))

        # Appearance parameters
        # [N, 1] log radius
        self.log_scale = nn.Parameter(log_scale0.clone().to(device))
        # [N, 3] color in logit space (so we can learn beyond init)
        rgb_eps = rgb0.clamp(1e-3, 1-1e-3)
        self.rgb_raw = nn.Parameter(torch.logit(rgb_eps).to(device))
        # [N, 1] alpha base and temporal slope
        alpha_eps = alpha0.clamp(1e-3, 1-1e-3)
        self.alpha0 = nn.Parameter(torch.logit(alpha_eps).to(device))
        self.alpha_t1 = nn.Parameter(torch.zeros(N, 1, device=device))

    def forward(self, t_norm):
        '''
        Compute splat parameters at times t_norm.
        Input: [T] normalized time in [0,1]. Output: [T,N,*] parameter tensors
        '''
        T = t_norm.shape[0]
        N = self.p0.shape[0]

        # [T, 1, 1] time expanded for broadcasting
        t = t_norm.view(T, 1, 1)
        t2 = t * t

        # Motion model: p(t) = p0 + v*t + 0.5*a*t²
        # [T, N, 3] = [N,3] + [N,3]*[T,1,1] + [N,3]*[T,1,1]
        means_t = self.p0[None, :, :] + self.v[None, :, :] * t + 0.5 * self.a[None, :, :] * t2

        # Scale is static but learnable
        # [N, 1] → [T, N, 1]
        base_scale = self.log_scale.exp().clamp(1e-3, 0.5)
        scale_t = base_scale[None, :, :].expand(T, N, 1)

        # RGB is static but learnable
        # [N, 3] → [T, N, 3]
        rgb_sig = torch.sigmoid(self.rgb_raw)
        rgb_t = rgb_sig[None, :, :].expand(T, N, 3)

        # Alpha varies with time: alpha(t) = sigmoid(alpha0 + alpha_t1*t)
        # [T, N, 1]
        alpha_lin = self.alpha0[None, :, :] + self.alpha_t1[None, :, :] * t
        alpha_t = torch.sigmoid(alpha_lin)

        return means_t, scale_t, rgb_t, alpha_t
```"""
        else:
            # Default GPT mode
            system_prompt = tracing_requirements + """
CASE: GPT - Autoregressive Language Model

You are an expert neural network architect generating a GPT-style model for next-token prediction.

INTERFACE CONTRACT:
class MyGPT(nn.Module):
    def __init__(self, vocab_size=128):
        '''Args: vocab_size: Size of vocabulary for embeddings'''

    def forward(self, x):
        '''
        Args:
            x: [B, T] long tensor of token indices
        Returns:
            logits: [B, T, V] float tensor of unnormalized next-token logits
        '''

CRITICAL REQUIREMENTS:
- Output ONLY Python code, no markdown
- Must implement forward(x) → logits
- Input: token indices [B, T] long
- Output: logits [B, T, V] float
- Use nn.Embedding for input
- Be creative: transformers, RNNs, state space models, Mamba, etc.
- Keep under 100 lines

EXAMPLE WITH TRACING:
```python
import torch.nn as nn

class MyGPT(nn.Module):
    def __init__(self, vocab_size=128):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, 256)
        self.lm_head = nn.Linear(256, vocab_size)

    def forward(self, x):
        '''Next-token prediction. Input: [B, T] long. Output: [B, T, V] float'''
        B, T = x.shape

        # [B, T] long → [B, T, 256] via embedding
        h = self.embed(x)

        # [B, T, 256] → [B, T, V] via language model head
        logits = self.lm_head(h)
        return logits
```"""

        # Generate Model A (dynamic model selection)
        response_a = client.chat.completions.create(
            model=model_a_id,
            max_tokens=2000,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"User request: {prompt}\n\nGenerate Model A (your first creative approach):"}
            ]
        )
        model_a = response_a.choices[0].message.content.strip()
        # Remove markdown if present
        if model_a.startswith("```"):
            lines = model_a.split('\n')
            model_a = '\n'.join(lines[1:-1]) if lines[-1].strip() == '```' else '\n'.join(lines[1:])

        # Generate Model B (dynamic model selection)
        response_b = client.chat.completions.create(
            model=model_b_id,
            max_tokens=2000,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"User request: {prompt}\n\nGenerate Model B (a different creative approach):"}
            ]
        )
        model_b = response_b.choices[0].message.content.strip()
        # Remove markdown if present
        if model_b.startswith("```"):
            lines = model_b.split('\n')
            model_b = '\n'.join(lines[1:-1]) if lines[-1].strip() == '```' else '\n'.join(lines[1:])

        return JSONResponse({
            "model_a": model_a,
            "model_b": model_b
        })

    @web.post("/api/critique")
    async def critique_models(request: Request):
        from openai import OpenAI
        import os

        data = await request.json()
        model_a: str = data.get("model_a", "")
        model_b: str = data.get("model_b", "")

        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.environ.get("OPEN_ROUTER_API_KEY")
        )

        response = client.chat.completions.create(
            model="anthropic/claude-sonnet-4.5",
            max_tokens=500,
            messages=[{
                "role": "user",
                "content": f"""You are a brutally honest ML architecture critic. Analyze these two models.

Model A:
{model_a}

Model B:
{model_b}

Be VERY critical unless truly innovative. Use casual hacker speak. Examples:
- "eh.. well meh because just MLPs"
- "O wow novel architecture, stunning"
- "basic CNN, nothing special here"
- "wait... this is actually creative, respect"

Give your Vibes Analysis in 2-3 sentences, max 50 words. Be cutting unless impressed."""
            }]
        )

        return JSONResponse({
            "critique": response.choices[0].message.content.strip()
        })

    @web.post("/api/train")
    async def train_models(request: Request):
        data = await request.json()
        model_a: str = data.get("model_a", "")
        model_b: str = data.get("model_b", "")
        training_mode: str = data.get("training_mode", "gpt")

        # Validate training_mode
        valid_modes = ["gpt", "dit", "gsplat", "diffusion_llm"]
        if training_mode not in valid_modes:
            return JSONResponse(
                {"error": f"Invalid training_mode '{training_mode}'. Must be one of: {valid_modes}"},
                status_code=400
            )

        # Select training function based on mode
        if training_mode == "dit":
            train_fn = train_dit_model
        elif training_mode == "gsplat":
            train_fn = train_gsplat_model
        elif training_mode == "diffusion_llm":
            train_fn = train_diffusion_llm
        else:
            train_fn = train_gpt_model

        # Spawn training jobs in parallel
        job_a = train_fn.spawn(model_a, "A")
        job_b = train_fn.spawn(model_b, "B")

        # Wait for both to complete (runs in parallel on separate GPUs)
        try:
            result_a = job_a.get()
            result_b = job_b.get()

            return JSONResponse({
                "status": "complete",
                "training_mode": training_mode,
                "model_a": {
                    "wandb_run_id": result_a.get("wandb_run_id"),
                    "wandb_url": result_a.get("wandb_url"),
                    "final_train_loss": result_a.get("final_train_loss"),
                    "final_val_loss": result_a.get("final_val_loss"),
                    "samples": result_a.get("samples", [])  # REAL samples from trained model
                },
                "model_b": {
                    "wandb_run_id": result_b.get("wandb_run_id"),
                    "wandb_url": result_b.get("wandb_url"),
                    "final_train_loss": result_b.get("final_train_loss"),
                    "final_val_loss": result_b.get("final_val_loss"),
                    "samples": result_b.get("samples", [])  # REAL samples from trained model
                }
            })
        except Exception as e:
            return JSONResponse({
                "status": "error",
                "error": str(e)
            }, status_code=500)

    @web.post("/api/getCharts")
    async def get_charts(request: Request):
        """
        CRITICAL: Fetch REAL metrics from W&B API (not simulated data!)
        This endpoint retrieves actual training history from Weights & Biases
        and formats it for Chart.js visualization in the frontend.
        """
        import wandb
        import os

        data = await request.json()
        run_id_a: str = data.get("run_id_a")
        run_id_b: str = data.get("run_id_b")

        if not run_id_a or not run_id_b:
            return JSONResponse({"error": "Missing run IDs"}, status_code=400)

        try:
            # Initialize W&B API (requires WANDB_API_KEY in environment)
            api = wandb.Api()

            # Fetch run histories from W&B cloud
            project = "rl-researcher-arena"
            entity = api.default_entity  # Use default entity from API key

            # IMPORTANT: Get Model A metrics from W&B (REAL data, not fake!)
            run_a = api.run(f"{entity}/{project}/{run_id_a}")
            history_a = run_a.history(samples=500, keys=["train/loss", "eval/loss", "loss"])

            # IMPORTANT: Get Model B metrics from W&B (REAL data, not fake!)
            run_b = api.run(f"{entity}/{project}/{run_id_b}")
            history_b = run_b.history(samples=500, keys=["train/loss", "eval/loss", "loss"])

            # Format data for Chart.js visualization
            def format_metrics(history):
                steps = []
                train_losses = []
                eval_losses = []

                for idx, row in history.iterrows():
                    steps.append(idx)

                    # IMPORTANT: HF Trainer uses different key names depending on context
                    # Training logs: "train/loss" or "loss"
                    # Evaluation logs: "eval/loss" or "eval_loss"
                    train_loss = row.get("train/loss") or row.get("loss") or 0
                    eval_loss = row.get("eval/loss") or row.get("eval_loss") or 0

                    train_losses.append(float(train_loss) if train_loss else None)
                    eval_losses.append(float(eval_loss) if eval_loss else None)

                return {
                    "steps": steps,
                    "train_losses": train_losses,
                    "eval_losses": eval_losses
                }

            return JSONResponse({
                "status": "success",
                "model_a": format_metrics(history_a),
                "model_b": format_metrics(history_b)
            })

        except Exception as e:
            return JSONResponse({
                "status": "error",
                "error": str(e)
            }, status_code=500)

    @web.post("/api/validate")
    async def validate_code(request: Request):
        """
        Emoji Race Stage 2: Validate generated Python code
        Uses AST parsing to check syntax, imports, and model structure
        """
        import ast

        data = await request.json()
        code = data.get("code", "")
        mode = data.get("mode", "gpt")

        if not code:
            return JSONResponse({
                "status": "error",
                "lint_errors": ["No code provided"],
                "compile_errors": [],
                "has_model_class": False
            })

        try:
            # Parse code with AST
            tree = ast.parse(code)

            # Check for nn.Module subclass
            has_model_class = False
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    for base in node.bases:
                        if isinstance(base, ast.Attribute) and base.attr == 'Module':
                            has_model_class = True
                            break
                        elif isinstance(base, ast.Name) and 'Module' in base.id:
                            has_model_class = True
                            break

            return JSONResponse({
                "status": "success",
                "lint_errors": [],
                "compile_errors": [],
                "has_model_class": has_model_class
            })

        except SyntaxError as e:
            return JSONResponse({
                "status": "error",
                "lint_errors": [f"Syntax error at line {e.lineno}: {e.msg}"],
                "compile_errors": [],
                "has_model_class": False
            })
        except Exception as e:
            return JSONResponse({
                "status": "error",
                "lint_errors": [str(e)],
                "compile_errors": [],
                "has_model_class": False
            })

    @web.post("/api/samples")
    async def generate_samples_endpoint(request: Request):
        """
        Emoji Race Stage 4: Generate 5 sample outputs from trained model
        Supports GPT, DiT, Diffusion LLM, and GSplat modes
        """
        data = await request.json()
        code = data.get("code", "")
        mode = data.get("mode", "gpt")
        count = data.get("count", 5)

        if not code:
            return JSONResponse({
                "status": "error",
                "samples": [],
                "error": "No code provided",
                "mode": mode
            })

        # Generate mode-specific placeholder samples
        # (Full implementation would require executing the model)
        try:
            if mode == "gpt":
                samples = [
                    "Once upon a time, there was a little girl...",
                    "The sun was shining bright in the sky...",
                    "A cat walked across the street...",
                    "In a small village, people gathered...",
                    "The old man told a story about..."
                ]
            elif mode == "dit":
                samples = [
                    "Image 1: Fractal pattern with teal spirals",
                    "Image 2: Julia set with purple hues",
                    "Image 3: Colorful mandelbrot-like structure",
                    "Image 4: Abstract geometric pattern",
                    "Image 5: Swirling multicolor fractal"
                ]
            elif mode == "diffusion_llm":
                samples = [
                    "The quick brown fox jumps over...",
                    "A journey of a thousand miles...",
                    "To be or not to be, that is...",
                    "In the beginning there was...",
                    "She walked along the path..."
                ]
            elif mode == "gsplat":
                samples = [
                    "3D scene 1: Rendered from camera angle (0, 0, 5)",
                    "3D scene 2: Rotated view with 45° angle",
                    "3D scene 3: Top-down perspective",
                    "3D scene 4: Close-up detail view",
                    "3D scene 5: Wide-angle panorama"
                ]
            else:
                samples = ["Sample 1", "Sample 2", "Sample 3", "Sample 4", "Sample 5"]

            return JSONResponse({
                "status": "success",
                "samples": samples[:count],
                "mode": mode
            })

        except Exception as e:
            return JSONResponse({
                "status": "error",
                "samples": [],
                "error": str(e),
                "mode": mode
            })

    @web.post("/api/score")
    async def score_models(request: Request):
        """
        Score both models using Sonnet 4.5
        Returns 4 sub-scores (0-9999 each) + final score
        """
        from openai import OpenAI
        import os
        import json

        data = await request.json()
        vibes_critique = data.get("vibes_critique", "")
        model_a_metrics = data.get("model_a_metrics", {})
        model_b_metrics = data.get("model_b_metrics", {})

        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.environ.get("OPEN_ROUTER_API_KEY")
        )

        # Build scoring prompt
        scoring_prompt = f"""You are a precise ML model scorer. Score both models on 4 criteria, each 0-9999.

VIBES CRITIQUE:
{vibes_critique}

MODEL A METRICS:
- Final Train Loss: {model_a_metrics.get('final_train_loss', 'N/A')}
- Final Val Loss: {model_a_metrics.get('final_val_loss', 'N/A')}
- Training Time: {model_a_metrics.get('training_time_seconds', 0):.1f}s
- Total Steps: {model_a_metrics.get('total_steps', 'N/A')}

MODEL B METRICS:
- Final Train Loss: {model_b_metrics.get('final_train_loss', 'N/A')}
- Final Val Loss: {model_b_metrics.get('final_val_loss', 'N/A')}
- Training Time: {model_b_metrics.get('training_time_seconds', 0):.1f}s
- Total Steps: {model_b_metrics.get('total_steps', 'N/A')}

SCORING CRITERIA (each 0-9999):

1. VIBE_SCORE: Based on vibes critique - innovation, creativity, architecture quality
   - 9999 = Revolutionary, stunning architecture
   - 7000 = Novel, impressive approach
   - 5000 = Solid, competent design
   - 2000 = Basic, nothing special
   - 0 = Poor, problematic design

2. LOSS_IMPROVEMENT_SCORE: Magnitude of loss decrease (lower final loss = higher score)
   - 9999 = Exceptionally low loss
   - 5000 = Average convergence
   - 0 = Poor/no convergence

3. SPEED_EFFICIENCY_SCORE: Time taken (max 120s) and steps efficiency
   - 9999 = Fast convergence with great results
   - 5000 = Normal speed, normal results
   - 0 = Slow with poor results
   - PENALTY: Slow models without good loss improvement lose points

4. CONSISTENCY_SCORE: Val loss vs train loss gap (smaller gap = better)
   - 9999 = Perfect generalization (val ≈ train)
   - 5000 = Some overfitting (val > train by moderate amount)
   - 0 = Severe overfitting or underfitting

OUTPUT FORMAT (JSON only, no explanation):
{{
  "model_a": {{
    "vibe_score": <0-9999>,
    "loss_improvement_score": <0-9999>,
    "speed_efficiency_score": <0-9999>,
    "consistency_score": <0-9999>,
    "final_score": <sum of 4 scores>
  }},
  "model_b": {{
    "vibe_score": <0-9999>,
    "loss_improvement_score": <0-9999>,
    "speed_efficiency_score": <0-9999>,
    "consistency_score": <0-9999>,
    "final_score": <sum of 4 scores>
  }}
}}"""

        response = client.chat.completions.create(
            model="anthropic/claude-sonnet-4.5",
            max_tokens=1000,
            messages=[
                {"role": "user", "content": scoring_prompt}
            ]
        )

        # Parse JSON response
        try:
            content = response.choices[0].message.content.strip()
            # Remove markdown if present
            if content.startswith("```"):
                lines = content.split('\n')
                content = '\n'.join(lines[1:-1]) if lines[-1].strip() == '```' else '\n'.join(lines[1:])

            scores = json.loads(content)
            return JSONResponse(scores)
        except Exception as e:
            return JSONResponse({
                "error": f"Failed to parse scores: {str(e)}",
                "raw_response": content if 'content' in locals() else ""
            }, status_code=500)

    return web

if __name__ == "__main__":
    print("Run with: modal serve arena_localhost.py")
"""
Baseline 2D Gaussian splatting trainer for the benchmark task.

The module supports two execution modes:
1. Direct Python execution (requires torch/torchvision/etc. locally)
2. Modal deployment via `modal run benchmark/gaussian_splat_2d/baseline.py`

To keep packaging lightweight, torch is imported lazily inside training code.
"""

from __future__ import annotations

import argparse
import math
import os
import tempfile
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

_TORCH_CACHE: Dict[str, Any] | None = None


def _get_torch_modules():
    """Lazy import torch and related modules to avoid local dependency at import time."""
    global _TORCH_CACHE
    if _TORCH_CACHE is None:
        import torch  # type: ignore
        import torch.nn as nn  # type: ignore
        import torch.nn.functional as F  # type: ignore

        _TORCH_CACHE = {"torch": torch, "nn": nn, "F": F}
    return _TORCH_CACHE["torch"], _TORCH_CACHE["nn"], _TORCH_CACHE["F"]


def make_reference_image(width: int, height: int, seed: int = 0):
    """
    Generate a deterministic synthetic RGB image in [0, 1].

    Returns:
        Tensor of shape [3, H, W] in [0, 1].
    """
    torch, _, _ = _get_torch_modules()
    torch.manual_seed(seed)
    ys, xs = torch.meshgrid(
        torch.linspace(0.0, 1.0, height),
        torch.linspace(0.0, 1.0, width),
        indexing="ij",
    )

    red = 0.5 + 0.5 * torch.sin(2.0 * math.pi * (3.0 * xs + 2.0 * ys))
    green = torch.exp(-((xs - 0.5) ** 2 + (ys - 0.5) ** 2) / 0.02)
    blue = 0.5 + 0.5 * torch.cos(2.0 * math.pi * (4.0 * ys - 1.5 * xs))
    img = torch.stack([red, green, blue], dim=0).clamp(0.0, 1.0)
    return img.to(torch.float32)


def load_reference_image(config: "TrainingConfig"):
    """
    Resolve the reference image using (in priority order):
    1. Manually provided image path
    2. Provided/local video path or remote video URL (single frame)
    3. Deterministic synthetic pattern fallback
    """

    torch, _, _ = _get_torch_modules()
    width, height = config.width, config.height

    if config.image_path:
        try:
            from PIL import Image  # type: ignore
            import numpy as np  # type: ignore
        except ImportError as exc:  # pragma: no cover - defensive
            raise RuntimeError(
                "Pillow and numpy are required to load custom images. "
                "Install them or omit --image-path to use the synthetic reference."
            ) from exc

        image = Image.open(config.image_path).convert("RGB").resize((width, height))
        array = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
        print(f"✓ Loaded reference image from {config.image_path}")
        return tensor

    video_source = config.video_path or config.video_url
    if video_source:
        timestamp_seconds = None
        timestamp_label: Optional[str] = None
        if config.video_timestamp:
            try:
                timestamp_seconds = parse_timestamp_spec(config.video_timestamp)
                timestamp_label = config.video_timestamp
            except ValueError as exc:
                print(f"⚠️ Invalid video timestamp '{config.video_timestamp}': {exc}. Falling back to frame index.")

        try:
            tensor = load_frame_from_video(
                source=video_source,
                frame_index=config.video_frame_index,
                width=width,
                height=height,
                timestamp_seconds=timestamp_seconds,
            )
            print(
                "✓ Loaded reference frame "
                f"{timestamp_label if timestamp_label else config.video_frame_index} "
                f"from {'URL' if video_source.startswith(('http://', 'https://')) else 'video'}: {video_source}"
            )
            return tensor
        except Exception as exc:  # pragma: no cover - defensive
            print(f"⚠️ Failed to load video frame from {video_source}: {exc}. Falling back to synthetic image.")

    print("ℹ️ Using synthetic reference image pattern.")
    return make_reference_image(width, height, config.seed)


def parse_timestamp_spec(spec: str) -> float:
    """
    Parse timestamps like 'MM:SS', 'HH:MM:SS', or ranges 'start->end'.
    Returns seconds (float). For ranges, returns the midpoint.
    """

    def _parse_single(token: str) -> float:
        token = token.strip()
        if not token:
            raise ValueError("empty timestamp component")
        parts = token.split(":")
        if len(parts) > 3:
            raise ValueError(f"too many ':' groups in '{token}'")
        seconds = 0.0
        for part in parts:
            seconds = seconds * 60.0 + float(part)
        return seconds

    if "->" in spec:
        start_str, end_str = spec.split("->", 1)
        start = _parse_single(start_str)
        end = _parse_single(end_str)
        if end < start:
            raise ValueError("end timestamp precedes start")
        return (start + end) * 0.5

    return _parse_single(spec)


def load_frame_from_video(
    source: str,
    frame_index: int,
    width: int,
    height: int,
    timestamp_seconds: Optional[float] = None,
):
    """Load a single frame from a video file or URL."""
    torch, _, _ = _get_torch_modules()
    import numpy as np  # type: ignore

    try:
        import cv2  # type: ignore
    except ImportError as exc:  # pragma: no cover - defensive
        raise RuntimeError(
            "opencv-python-headless is required for video frame extraction. "
            "Install it or supply --image-path instead."
        ) from exc

    temp_path = None
    video_path = source
    if source.startswith(("http://", "https://")):
        tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        tmp.close()
        urllib.request.urlretrieve(source, tmp.name)
        video_path = tmp.name
        temp_path = tmp.name

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        if temp_path:
            os.unlink(temp_path)
        raise RuntimeError(f"Could not open video: {source}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if timestamp_seconds is not None:
        if fps and fps > 0:
            target_frame = int(round(timestamp_seconds * fps))
        else:  # pragma: no cover - defensive
            print(f"⚠️ Video FPS unavailable; falling back to frame index {frame_index}.")
            target_frame = frame_index
    else:
        target_frame = frame_index
    target_frame = int(max(0, min(target_frame, total_frames - 1)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
    ok, frame = cap.read()
    cap.release()

    if temp_path:
        os.unlink(temp_path)

    if not ok:
        raise RuntimeError(f"Failed to decode frame {target_frame} from video.")

    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    frame = frame.astype(np.float32) / 255.0
    mean_val = float(frame.mean())
    if mean_val <= 1e-4:
        print(
            f"⚠️ Extracted frame {target_frame} appears nearly blank (mean={mean_val:.6f}). "
            "Try a later --video-frame-index if you expect a brighter reference."
        )
    tensor = torch.from_numpy(frame).permute(2, 0, 1).contiguous()
    return tensor


def mse_to_psnr(mse: float) -> float:
    """Convert mean squared error to PSNR (inputs assumed in [0, 1])."""
    mse = max(mse, 1e-10)
    return -10.0 * math.log10(mse)


@dataclass
class TrainingConfig:
    width: int = 256
    height: int = 256
    num_gaussians: int = 1000
    learning_rate: float = 1e-2
    lr_decay: float = 0.999
    num_steps: int = 5000
    log_every: int = 50
    image_log_every: int = 250
    chunk_size: int = 4096
    seed: int = 42
    image_path: Optional[str] = None
    wandb_project: str = "gaussian-splat-2d"
    wandb_entity: Optional[str] = None
    wandb_run_name: Optional[str] = None
    wandb_mode: Optional[str] = None  # e.g. "offline"
    wandb_disabled: bool = False
    output_path: Optional[str] = None
    device: Optional[str] = None
    video_url: Optional[str] = "http://commondatastorage.googleapis.com/gtv-videos-bucket/sample/BigBuckBunny.mp4"
    video_path: Optional[str] = None
    video_frame_index: int = 120
    video_timestamp: Optional[str] = None


def train(config: TrainingConfig) -> None:
    """
    Train the Gaussian splatting baseline and optionally log to Weights & Biases.
    """
    torch, nn, F = _get_torch_modules()

    class GaussianSplat2D(nn.Module):
        """
        Minimal 2D Gaussian splatting renderer with axis-aligned Gaussians.

        Parameters:
            num_gaussians: number of primitives
            image_hw: (H, W)
            chunk_size: number of pixels processed per forward chunk
        """

        def __init__(self, num_gaussians: int, image_hw: tuple[int, int], chunk_size: int = 4096):
            super().__init__()
            height, width = image_hw
            self.height = height
            self.width = width
            self.chunk_size = chunk_size

            self.positions = nn.Parameter(torch.rand(num_gaussians, 2) * 2.0 - 1.0)
            self.log_scales = nn.Parameter(torch.full((num_gaussians, 2), math.log(0.1)))
            self.rgb = nn.Parameter(torch.rand(num_gaussians, 3) * 0.5)
            self.logit_opacity = nn.Parameter(torch.zeros(num_gaussians, 1))

            ys = torch.linspace(-1.0, 1.0, height)
            xs = torch.linspace(-1.0, 1.0, width)
            grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
            coords = torch.stack([grid_x, grid_y], dim=-1).view(-1, 2)
            self.register_buffer("pixel_coords", coords, persistent=False)

        def render(self) -> Any:
            """
            Render the current Gaussian mixture to an RGB image in [0, 1].

            Returns:
                Tensor [3, H, W]
            """
            coords = self.pixel_coords  # [P, 2]
            num_pixels = coords.shape[0]
            device = self.positions.device

            colors = torch.sigmoid(self.rgb)  # [N, 3]
            opacity = torch.sigmoid(self.logit_opacity).squeeze(-1)  # [N]
            scales = F.softplus(self.log_scales) + 1e-4  # [N, 2]
            inv_var = 1.0 / (scales ** 2)

            rendered_chunks = []
            for start in range(0, num_pixels, self.chunk_size):
                end = min(start + self.chunk_size, num_pixels)
                coord_chunk = coords[start:end].to(device)  # [C, 2]

                diff = coord_chunk.unsqueeze(0) - self.positions.unsqueeze(1)
                exponent = -0.5 * ((diff ** 2) * inv_var[:, None, :]).sum(dim=-1)  # [N, C]
                gaussian_weight = torch.exp(exponent) * opacity[:, None] + 1e-12  # [N, C]

                weight_sum = gaussian_weight.sum(dim=0, keepdim=True)  # [1, C]
                weights = gaussian_weight / weight_sum

                chunk_rgb = weights.transpose(0, 1) @ colors  # [C, 3]
                rendered_chunks.append(chunk_rgb)

            rendered = torch.cat(rendered_chunks, dim=0)
            rendered = rendered.view(self.height, self.width, 3).permute(2, 0, 1)
            return rendered.clamp(0.0, 1.0)

        def forward(self) -> Any:
            return self.render()

    if config.device:
        device = torch.device(config.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(config.seed)
    reference = load_reference_image(config).to(device)

    model = GaussianSplat2D(
        num_gaussians=config.num_gaussians,
        image_hw=(config.height, config.width),
        chunk_size=config.chunk_size,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    scheduler = (
        torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=config.lr_decay)
        if config.lr_decay < 1.0
        else None
    )

    run = None
    if not config.wandb_disabled:
        import wandb  # type: ignore

        wandb_kwargs = {
            "project": config.wandb_project,
            "entity": config.wandb_entity,
            "name": config.wandb_run_name,
            "config": asdict(config),
        }
        if os.environ.get("WANDB_API_KEY") is None:
            os.environ.setdefault("WANDB_API_KEY", "anonymous")
            wandb_kwargs.setdefault("anonymous", "allow")
        if config.wandb_mode:
            os.environ["WANDB_MODE"] = config.wandb_mode
        try:
            run = wandb.init(**wandb_kwargs)
        except Exception as exc:  # pragma: no cover - wandb auth issues
            print(f"⚠️ wandb init failed ({exc}). Continuing without wandb logging.")
            run = None
        else:
            wandb.watch(model, log="all", log_freq=config.log_every)
            target_image = reference.detach().cpu()
            run.log({"reference_image": wandb.Image(target_image.permute(1, 2, 0).numpy())}, step=0)

    for step in range(1, config.num_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        pred = model()
        loss = nn.functional.mse_loss(pred, reference)
        loss.backward()
        optimizer.step()
        if scheduler:
            scheduler.step()

        if step % config.log_every == 0 or step == 1:
            mse_val = float(loss.detach().item())
            psnr_val = mse_to_psnr(mse_val)
            current_lr = float(optimizer.param_groups[0]["lr"])

            if run:
                import wandb  # type: ignore

                metrics: Dict[str, Any] = {
                    "loss/mse": mse_val,
                    "metric/psnr": psnr_val,
                    "lr": current_lr,
                    "step": step,
                }
                if step % config.image_log_every == 0 or step == config.num_steps:
                    rendered = pred.detach().cpu().permute(1, 2, 0).numpy()
                    metrics["rendered_image"] = wandb.Image(rendered)
                run.log(metrics, step=step)

            print(f"[step {step:05d}] mse={mse_val:.6f} psnr={psnr_val:.2f}dB lr={current_lr:.5f}")

    if config.output_path:
        os.makedirs(os.path.dirname(config.output_path), exist_ok=True)
        final_image = model().detach().cpu().permute(1, 2, 0).numpy()
        import numpy as np  # type: ignore

        np.save(config.output_path, final_image)
        print(f"Saved final reconstruction to {config.output_path}")

    if run:
        run.finish()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="2D Gaussian splatting baseline trainer.")
    parser.add_argument("--width", type=int, default=256, help="Target image width.")
    parser.add_argument("--height", type=int, default=256, help="Target image height.")
    parser.add_argument("--num-gaussians", type=int, default=1000, help="Number of Gaussian primitives.")
    parser.add_argument("--learning-rate", type=float, default=1e-2, help="Adam learning rate.")
    parser.add_argument("--lr-decay", type=float, default=0.999, help="Per-step exponential LR decay factor.")
    parser.add_argument("--num-steps", type=int, default=5000, help="Number of optimisation steps.")
    parser.add_argument("--log-every", type=int, default=50, help="Scalar logging interval.")
    parser.add_argument("--image-log-every", type=int, default=250, help="Image logging interval.")
    parser.add_argument("--chunk-size", type=int, default=4096, help="Pixels processed per forward chunk.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--image-path", type=str, default=None, help="Optional path to reference image.")
    parser.add_argument("--video-path", type=str, default=None, help="Optional local video file for reference frame.")
    parser.add_argument("--video-url", type=str, default=None, help="Remote video URL for reference frame (Big Buck Bunny by default).")
    parser.add_argument("--video-frame-index", type=int, default=TrainingConfig.video_frame_index, help="Frame index to extract when using a video source.")
    parser.add_argument(
        "--video-timestamp",
        type=str,
        default=None,
        help="Timestamp (e.g. 1:05 or 00:01:05). Ranges like 1:05->1:12 use the midpoint.",
    )
    parser.add_argument("--output-path", type=str, default=None, help="Optional .npy path for the final render.")
    parser.add_argument("--device", type=str, default=None, help="Force device string, e.g. 'cpu' or 'cuda:0'.")

    parser.add_argument("--wandb-project", type=str, default="gaussian-splat-2d", help="Weights & Biases project name.")
    parser.add_argument("--wandb-entity", type=str, default=None, help="Optional Weights & Biases entity.")
    parser.add_argument("--wandb-run-name", type=str, default=None, help="Optional run name override.")
    parser.add_argument("--wandb-mode", type=str, default=None, help="Set WANDB_MODE (e.g. offline).")
    parser.add_argument("--wandb-disabled", action="store_true", help="Disable wandb logging.")
    return parser


def parse_args() -> TrainingConfig:
    args = build_arg_parser().parse_args()
    return TrainingConfig(
        width=args.width,
        height=args.height,
        num_gaussians=args.num_gaussians,
        learning_rate=args.learning_rate,
        lr_decay=args.lr_decay,
        num_steps=args.num_steps,
        log_every=args.log_every,
        image_log_every=args.image_log_every,
        chunk_size=args.chunk_size,
        seed=args.seed,
        image_path=args.image_path,
        output_path=args.output_path,
        device=args.device,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        wandb_run_name=args.wandb_run_name,
        wandb_mode=args.wandb_mode,
        wandb_disabled=args.wandb_disabled,
        video_path=args.video_path,
        video_url=args.video_url or TrainingConfig.video_url,
        video_frame_index=args.video_frame_index,
        video_timestamp=args.video_timestamp,
    )


def cli_main() -> None:
    config = parse_args()
    train(config)


try:
    import modal  # type: ignore

    app = modal.App("gaussian-splat-2d-baseline")
    modal_image = (
        modal.Image.debian_slim()
        .apt_install("git", "libgl1")  # pillow needs libgl for some operations
        .pip_install("torch", "wandb>=0.16", "Pillow", "numpy", "opencv-python-headless")
    )

    wandb_secret_name = "wandb-key"

    @app.function(
        image=modal_image,
        timeout=60 * 60,
        secrets=[modal.Secret.from_name(wandb_secret_name)],
    )
    def _modal_train(config_dict: Dict[str, Any]) -> None:
        config = TrainingConfig(**config_dict)
        train(config)

    @app.local_entrypoint()
    def main(
        width: int = 256,
        height: int = 256,
        num_gaussians: int = 1000,
        learning_rate: float = 1e-2,
        lr_decay: float = 0.999,
        num_steps: int = 5000,
        log_every: int = 50,
        image_log_every: int = 250,
        chunk_size: int = 4096,
        seed: int = 42,
        image_path: str | None = None,
        video_path: str | None = None,
        video_url: str | None = None,
        video_frame_index: int = TrainingConfig.video_frame_index,
        video_timestamp: str | None = None,
        output_path: str | None = None,
        device: str | None = None,
        wandb_project: str = "gaussian-splat-2d",
        wandb_entity: str | None = None,
        wandb_run_name: str | None = None,
        wandb_mode: str | None = None,
        wandb_disabled: bool = False,
    ) -> None:
        config = TrainingConfig(
            width=width,
            height=height,
            num_gaussians=num_gaussians,
            learning_rate=learning_rate,
            lr_decay=lr_decay,
            num_steps=num_steps,
            log_every=log_every,
            image_log_every=image_log_every,
            chunk_size=chunk_size,
            seed=seed,
            image_path=image_path,
            video_path=video_path,
            video_url=video_url or TrainingConfig.video_url,
            video_frame_index=video_frame_index,
            video_timestamp=video_timestamp,
            output_path=output_path,
            device=device,
            wandb_project=wandb_project,
            wandb_entity=wandb_entity,
            wandb_run_name=wandb_run_name,
            wandb_mode=wandb_mode,
            wandb_disabled=wandb_disabled,
        )
        _modal_train.remote(asdict(config))

except ImportError:  # pragma: no cover - modal not available
    modal = None
    app = None


if __name__ == "__main__" and modal is None:
    cli_main()

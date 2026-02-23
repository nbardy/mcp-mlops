# ============================================================================
# CANONICAL TASK: GSplat - Dynamic 3D Gaussian Splatting on Big Buck Bunny
# OWNER: @ml_engineer
# CREATED: 2025-10-26
#
# This is the SINGLE SOURCE OF TRUTH for GSplat training on video data.
# All other implementations (arena, examples) should import from this module.
#
# USAGE:
#   Arena: Imports get_gsplat_dataset() and GSplatTaskConfig
#   Examples: Will import for tutorial purposes
#
# PERFORMANCE:
#   - Video download: ~5-10 seconds
#   - Frame extraction: ~1 second for 30 frames
#   - Training: ~2-3 min per run on T4 GPU
#   - Typical run: 30 frames, 500 steps
#
# DEPENDENCIES:
#   - torch
#   - opencv-python-headless (cv2)
#   - numpy
#
# See docs/ARCHITECTURE.md for full context.
# Extracted from: arena_localhost.py:522-770
# ============================================================================

from dataclasses import dataclass
from typing import Tuple
import urllib.request
import tempfile
import os
import numpy as np


@dataclass
class GSplatTaskConfig:
    """Configuration for GSplat dynamic Gaussian splatting task"""
    video_url: str = "http://commondatastorage.googleapis.com/gtv-videos-bucket/sample/BigBuckBunny.mp4"
    start_time: float = 61.0  # 1:01 in seconds
    end_time: float = 63.0    # 1:03 in seconds
    num_frames: int = 30
    frame_size: Tuple[int, int] = (128, 128)  # (width, height)
    num_samples_xy: int = 20  # Grid size for Gaussian initialization
    depth_min: float = 2.0
    depth_max: float = 3.5
    camera_radius: float = 4.0
    max_azimuth_deg: float = 30.0
    max_elevation_deg: float = 15.0
    learning_rate: float = 1e-2
    num_steps: int = 500
    log_interval: int = 50


def download_clip(url: str, start_time: float, end_time: float, output_path: str) -> str:
    """
    Download and extract video clip between start_time and end_time.

    Args:
        url: Video URL
        start_time: Start time in seconds
        end_time: End time in seconds
        output_path: Output file path

    Returns:
        Path to extracted clip
    """
    import cv2

    temp_fd, temp_path = tempfile.mkstemp(suffix='.mp4')
    os.close(temp_fd)
    print(f"Downloading video from {url}...")
    urllib.request.urlretrieve(url, temp_path)

    cap = cv2.VideoCapture(temp_path)
    if not cap.isOpened():
        raise ValueError("Cannot open video")

    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    start_frame = int(start_time * fps)
    end_frame = int(end_time * fps)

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
    print(f"✓ Clip extracted: {output_path}")
    return output_path


def extract_T_frames(video_path: str, T: int, out_hw: Tuple[int, int]):
    """
    Extract T evenly spaced frames from video, resize to out_hw.

    Args:
        video_path: Path to video file
        T: Number of frames to extract
        out_hw: Output size as (width, height)

    Returns:
        Tensor of shape [T, H, W, 3] with values in [0, 1]
    """
    import cv2
    import torch

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Cannot open clip")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = np.linspace(0, total_frames - 1, T).astype(int)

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
    print(f"✓ Extracted {len(frames)} frames at size {out_hw}")
    return torch.tensor(frames)


def fake_camera_poses(T: int, radius: float, max_az_deg: float, max_el_deg: float, device: str):
    """
    Generate T fake orbital camera poses (cheap initialization, no COLMAP).

    Args:
        T: Number of camera poses
        radius: Camera orbit radius
        max_az_deg: Max azimuth angle in degrees
        max_el_deg: Max elevation angle in degrees
        device: 'cuda' or 'cpu'

    Returns:
        Tuple of (positions, forwards, rights, ups) - each shape [T, 3]
    """
    import torch
    import math

    def normalize_vec(v):
        """Normalize last-dim vectors. v: [...,3] -> [...,3]"""
        return v / (v.norm(dim=-1, keepdim=True) + 1e-9)

    az0 = -max_az_deg * 0.5 * math.pi / 180.0
    az1 = max_az_deg * 0.5 * math.pi / 180.0
    el0 = -max_el_deg * 0.5 * math.pi / 180.0
    el1 = max_el_deg * 0.5 * math.pi / 180.0

    az_list = torch.linspace(az0, az1, T, device=device)
    el_list = torch.linspace(el0, el1, T, device=device)

    cam_pos_list = []
    cam_fwd_list = []
    cam_right_list = []
    cam_up_list = []

    world_up = torch.tensor([0, 1, 0], device=device, dtype=torch.float)

    for az, el in zip(az_list, el_list):
        px = radius * math.cos(el) * math.sin(az)
        py = radius * math.sin(el)
        pz = radius * math.cos(el) * math.cos(az)
        pos = torch.tensor([px, py, pz], device=device, dtype=torch.float)

        fwd = normalize_vec(-pos.unsqueeze(0))[0]
        right = normalize_vec(torch.cross(fwd, world_up).unsqueeze(0))[0]
        up = normalize_vec(torch.cross(right, fwd).unsqueeze(0))[0]

        cam_pos_list.append(pos)
        cam_fwd_list.append(fwd)
        cam_right_list.append(right)
        cam_up_list.append(up)

    return (
        torch.stack(cam_pos_list, 0),
        torch.stack(cam_fwd_list, 0),
        torch.stack(cam_right_list, 0),
        torch.stack(cam_up_list, 0)
    )


def init_gaussians_from_frame0(frame0, cam_pos0, cam_fwd0, cam_right0, cam_up0,
                               n_samples_xy: int, depth_min: float, depth_max: float, device: str):
    """
    Initialize Gaussians by sampling colors from first frame.

    Args:
        frame0: First frame [H, W, 3]
        cam_pos0, cam_fwd0, cam_right0, cam_up0: Camera basis vectors [3]
        n_samples_xy: Grid size for sampling
        depth_min, depth_max: Depth range for sampling
        device: 'cuda' or 'cpu'

    Returns:
        Tuple of (means, log_scale, rgb, alpha) for Gaussian initialization
    """
    import torch
    import random

    if isinstance(frame0, torch.Tensor):
        frame_np = frame0.detach().cpu().numpy()
    else:
        frame_np = frame0
    H, W, _ = frame_np.shape

    xs = torch.linspace(-1, 1, n_samples_xy)
    ys = torch.linspace(-1, 1, n_samples_xy)

    pts_means = []
    pts_rgb = []

    focal = 1.5

    for yv in ys:
        for xv in xs:
            px = int((xv.item() * 0.5 + 0.5) * W)
            py = int((yv.item() * 0.5 + 0.5) * H)
            px = min(max(px, 0), W - 1)
            py = min(max(py, 0), H - 1)

            color = frame_np[py, px, :]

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

    log_scale0 = torch.full((N, 1), -2.0, device=device)
    alpha0 = torch.full((N, 1), 0.7, device=device)

    print(f"✓ Initialized {N} Gaussians from first frame")
    return means0, log_scale0, rgb0, alpha0


def get_gsplat_dataset(config: GSplatTaskConfig = None):
    """
    Factory function to get GSplat video dataset and camera poses.

    Returns:
        Tuple of (frames, camera_poses, init_gaussians)
        - frames: torch.Tensor [T, H, W, 3] in [0, 1]
        - camera_poses: tuple of (positions, forwards, rights, ups)
        - init_gaussians: tuple of (means, log_scale, rgb, alpha)

    Usage:
        frames, cameras, init_gauss = get_gsplat_dataset()
    """
    if config is None:
        config = GSplatTaskConfig()

    import torch

    # Download and extract clip
    temp_fd, clip_path = tempfile.mkstemp(suffix='_clip.mp4')
    os.close(temp_fd)
    download_clip(config.video_url, config.start_time, config.end_time, clip_path)

    # Extract frames
    frames = extract_T_frames(clip_path, config.num_frames, config.frame_size)
    os.remove(clip_path)

    # Generate camera poses
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    camera_poses = fake_camera_poses(
        config.num_frames,
        config.camera_radius,
        config.max_azimuth_deg,
        config.max_elevation_deg,
        device
    )

    # Initialize Gaussians from first frame
    cam_pos0, cam_fwd0, cam_right0, cam_up0 = [c[0] for c in camera_poses]
    init_gaussians = init_gaussians_from_frame0(
        frames[0].cpu().numpy(),
        cam_pos0, cam_fwd0, cam_right0, cam_up0,
        config.num_samples_xy,
        config.depth_min,
        config.depth_max,
        device
    )

    print(f"✓ GSplat dataset ready:")
    print(f"  - Frames: {frames.shape}")
    print(f"  - Cameras: {config.num_frames} poses")
    print(f"  - Gaussians: {init_gaussians[0].shape[0]} initialized")

    return frames, camera_poses, init_gaussians

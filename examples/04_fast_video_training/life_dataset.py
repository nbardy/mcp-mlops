#!/usr/bin/env python3
"""
Vectorized PyTorch Game of Life Dataset

Ultra-fast GPU-accelerated Conway's Game of Life simulation using
convolution-based neighbor counting and rule application.

Key Features:
- Fully vectorized with PyTorch (no loops over cells)
- GPU-optimized with 3x3 convolution for neighbor counting
- Birth/Survive mask indexing for rule application
- Supports custom Life-like cellular automata rules
- Output shape: [B, T, 1, H, W] for video prediction models
"""

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


# Conway's Game of Life rules (B3/S23)
# B3 = Birth with exactly 3 neighbors
# S23 = Survive with 2 or 3 neighbors
CONWAY_BIRTH = [3]
CONWAY_SURVIVE = [2, 3]


class GameOfLifeSimulator:
    """
    Vectorized Conway's Game of Life simulator using convolution.

    The key insight: neighbor counting is a 2D convolution!

    Kernel:
        [1, 1, 1]
        [1, 0, 1]  ← Center is 0 (don't count self)
        [1, 1, 1]

    This counts the 8 neighbors of each cell in parallel.
    """

    def __init__(self, birth_rule=None, survive_rule=None, device='cuda'):
        """
        Args:
            birth_rule: List of neighbor counts for birth (default: [3])
            survive_rule: List of neighbor counts for survival (default: [2, 3])
            device: Device to run on
        """
        self.birth_rule = birth_rule or CONWAY_BIRTH
        self.survive_rule = survive_rule or CONWAY_SURVIVE
        self.device = device

        # Create convolution kernel for neighbor counting
        # Shape: (out_channels=1, in_channels=1, height=3, width=3)
        kernel = torch.tensor([
            [1, 1, 1],
            [1, 0, 1],
            [1, 1, 1]
        ], dtype=torch.float32, device=device).view(1, 1, 3, 3)

        self.kernel = kernel

        # Precompute birth and survive masks
        # These are boolean tensors of shape (9,) indicating which neighbor
        # counts trigger birth or survival
        self.birth_mask = torch.zeros(9, dtype=torch.bool, device=device)
        self.survive_mask = torch.zeros(9, dtype=torch.bool, device=device)

        for count in self.birth_rule:
            self.birth_mask[count] = True
        for count in self.survive_rule:
            self.survive_mask[count] = True

    def count_neighbors(self, grid):
        """
        Count neighbors for each cell using convolution.

        Args:
            grid: (B, 1, H, W) binary tensor (0 or 1)

        Returns:
            (B, 1, H, W) tensor with neighbor counts (0-8)
        """
        # Use padding=1 to handle edge cells (toroidal boundary)
        neighbor_count = F.conv2d(
            grid.float(),
            self.kernel,
            padding=1,
            stride=1
        )
        return neighbor_count

    def step(self, grid):
        """
        Perform one Game of Life update step.

        Args:
            grid: (B, 1, H, W) binary tensor (0 or 1)

        Returns:
            (B, 1, H, W) binary tensor (next state)
        """
        # Count neighbors
        neighbor_count = self.count_neighbors(grid)

        # Convert counts to long for indexing
        neighbor_count_int = neighbor_count.long().clamp(0, 8)

        # Apply birth rule: dead cells with birth_count neighbors become alive
        # Apply survive rule: alive cells with survive_count neighbors stay alive

        # Birth: currently dead AND neighbor count in birth_rule
        birth = (~grid.bool()) & self.birth_mask[neighbor_count_int]

        # Survive: currently alive AND neighbor count in survive_rule
        survive = grid.bool() & self.survive_mask[neighbor_count_int]

        # Next state: birth OR survive
        next_grid = (birth | survive).float()

        return next_grid

    def simulate(self, initial_state, num_steps):
        """
        Simulate multiple steps from initial state.

        Args:
            initial_state: (B, 1, H, W) binary tensor
            num_steps: Number of steps to simulate

        Returns:
            (B, T, 1, H, W) tensor with full trajectory
        """
        B, C, H, W = initial_state.shape
        trajectory = torch.zeros(B, num_steps, C, H, W, device=self.device)

        state = initial_state
        for t in range(num_steps):
            trajectory[:, t] = state
            state = self.step(state)

        return trajectory


def create_random_initial_state(batch_size, height, width, density=0.3, device='cuda'):
    """
    Create random initial Game of Life states.

    Args:
        batch_size: Number of initial states
        height: Grid height
        width: Grid width
        density: Probability of cell being alive (0.0 - 1.0)
        device: Device to create on

    Returns:
        (B, 1, H, W) binary tensor
    """
    grid = torch.rand(batch_size, 1, height, width, device=device)
    grid = (grid < density).float()
    return grid


def create_pattern_initial_state(batch_size, height, width, pattern='glider', device='cuda'):
    """
    Create initial states with known Game of Life patterns.

    Args:
        batch_size: Number of states
        height: Grid height
        width: Grid width
        pattern: Pattern name ('glider', 'blinker', 'toad', 'beacon')
        device: Device

    Returns:
        (B, 1, H, W) binary tensor
    """
    grid = torch.zeros(batch_size, 1, height, width, device=device)

    # Pattern definitions (relative coordinates)
    patterns = {
        'glider': [(0, 1), (1, 2), (2, 0), (2, 1), (2, 2)],
        'blinker': [(0, 0), (0, 1), (0, 2)],
        'toad': [(1, 1), (1, 2), (1, 3), (2, 0), (2, 1), (2, 2)],
        'beacon': [(0, 0), (0, 1), (1, 0), (2, 3), (3, 2), (3, 3)],
    }

    if pattern not in patterns:
        raise ValueError(f"Unknown pattern: {pattern}")

    coords = patterns[pattern]

    # Place pattern at random location for each batch item
    for b in range(batch_size):
        # Random offset
        offset_y = torch.randint(0, height - 5, (1,)).item()
        offset_x = torch.randint(0, width - 5, (1,)).item()

        for dy, dx in coords:
            y = offset_y + dy
            x = offset_x + dx
            if 0 <= y < height and 0 <= x < width:
                grid[b, 0, y, x] = 1.0

    return grid


class GameOfLifeDataset(Dataset):
    """
    Dataset that generates Game of Life video sequences on-the-fly.

    Each sample is a trajectory: [T, 1, H, W]
    - T: Temporal dimension (number of frames)
    - 1: Single channel (binary: alive/dead)
    - H, W: Spatial dimensions
    """

    def __init__(
        self,
        num_samples=1000,
        num_frames=16,
        height=64,
        width=64,
        density=0.3,
        use_patterns=False,
        birth_rule=None,
        survive_rule=None,
        device='cuda',
    ):
        """
        Args:
            num_samples: Number of sequences
            num_frames: Frames per sequence
            height: Grid height
            width: Grid width
            density: Initial alive probability (if not using patterns)
            use_patterns: Use known patterns instead of random
            birth_rule: Custom birth rule (default: Conway's [3])
            survive_rule: Custom survive rule (default: Conway's [2, 3])
            device: Device
        """
        self.num_samples = num_samples
        self.num_frames = num_frames
        self.height = height
        self.width = width
        self.density = density
        self.use_patterns = use_patterns
        self.device = device

        # Create simulator
        self.simulator = GameOfLifeSimulator(
            birth_rule=birth_rule,
            survive_rule=survive_rule,
            device=device
        )

        # Pattern options if using patterns
        self.patterns = ['glider', 'blinker', 'toad', 'beacon']

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        """
        Generate a single Game of Life sequence.

        Returns:
            Tensor of shape (T, 1, H, W) with binary values
        """
        # Create initial state
        if self.use_patterns:
            pattern = self.patterns[idx % len(self.patterns)]
            initial = create_pattern_initial_state(
                1, self.height, self.width, pattern, self.device
            )
        else:
            initial = create_random_initial_state(
                1, self.height, self.width, self.density, self.device
            )

        # Simulate
        trajectory = self.simulator.simulate(initial, self.num_frames)

        # Return single sequence: (T, 1, H, W)
        return trajectory.squeeze(0)


def create_collate_fn(num_frames=16, height=64, width=64, density=0.3, device='cuda'):
    """
    Factory for batch generation function.

    Generates batches on-the-fly for maximum GPU efficiency.

    Args:
        num_frames: Frames per sequence
        height: Grid height
        width: Grid width
        density: Initial density
        device: Device

    Returns:
        Collate function for DataLoader
    """
    simulator = GameOfLifeSimulator(device=device)

    def collate_fn(indices):
        """Generate batch of Game of Life sequences"""
        batch_size = len(indices)

        # Create random initial states
        initial = create_random_initial_state(
            batch_size, height, width, density, device
        )

        # Simulate all sequences in parallel
        trajectories = simulator.simulate(initial, num_frames)

        # Return: (B, T, 1, H, W)
        return trajectories

    return collate_fn


if __name__ == "__main__":
    """Quick test of the Game of Life simulator"""
    print("Testing Game of Life Simulator")
    print("=" * 60)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    # Create simulator
    sim = GameOfLifeSimulator(device=device)

    # Create glider pattern
    initial = create_pattern_initial_state(1, 32, 32, 'glider', device)

    print(f"\nInitial state shape: {initial.shape}")
    print("Initial state (top-left 10x10):")
    print(initial[0, 0, :10, :10].cpu().numpy().astype(int))

    # Simulate 4 steps
    trajectory = sim.simulate(initial, 4)

    print(f"\nTrajectory shape: {trajectory.shape}")
    print("\nAfter 4 steps (top-left 10x10):")
    print(trajectory[0, 3, 0, :10, :10].cpu().numpy().astype(int))

    # Test batch generation
    print("\n" + "=" * 60)
    print("Testing batch generation")
    batch = create_random_initial_state(4, 32, 32, density=0.3, device=device)
    trajectories = sim.simulate(batch, 8)
    print(f"Batch trajectories shape: {trajectories.shape}")

    print("\nTest complete!")

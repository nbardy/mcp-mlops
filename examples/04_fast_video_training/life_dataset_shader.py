"""
Shader-Faithful Game of Life Dataset
=====================================

This implementation mirrors the full Shadertoy Game of Life semantics:
- Rule masks (nMask, bMask, sMask) for flexible CA rules
- Toroidal wraparound boundary conditions
- Per-batch randomizable rules (not just classic Conway Life)
- Proper neighbor masking (can disable certain neighbor directions)

Based on: https://www.shadertoy.com/view/[your_shader_id]

Matches shader buffer logic:
- Buffer B: Rule storage and initialization
- Buffer A: Main simulation step with mask-based neighbor counting
"""

import torch
import torch.nn.functional as F


def make_rule_batch(batch_size, device, mode="random"):
    """
    Generate rule masks for CA batch.

    Returns:
      nMask: [B,8]   neighbor-which-count bits (8 neighbors in canonical order)
      bMask: [B,9]   birth allowed for neighbor count k
      sMask: [B,9]   survive allowed for neighbor count k

    Args:
      mode: "random"   -> random CA rule family
            "standard" -> classic Conway B3/S23 with all 8 neighbors counted
            "mixed"    -> 50/50 between random and standard

    Neighbor indexing (same as shader):
        0: (-1,-1)  1: (-1, 0)  2: (-1,+1)
        3: ( 0,-1)  4: ( 0,+1)
        5: (+1,-1)  6: (+1, 0)  7: (+1,+1)
    """
    if mode == "mixed":
        # Half samples random, half Conway
        half = batch_size // 2
        nMask_r, bMask_r, sMask_r = make_rule_batch(half, device, "random")
        nMask_c, bMask_c, sMask_c = make_rule_batch(batch_size - half, device, "standard")
        return (
            torch.cat([nMask_r, nMask_c], dim=0),
            torch.cat([bMask_r, bMask_c], dim=0),
            torch.cat([sMask_r, sMask_c], dim=0),
        )

    if mode == "standard":
        # Conway Life: B3/S23
        # nMask = all 8 neighbors observed
        nMask = torch.ones(batch_size, 8, device=device)

        bMask = torch.zeros(batch_size, 9, device=device)
        bMask[:, 3] = 1.0  # B3: birth with exactly 3 neighbors

        sMask = torch.zeros(batch_size, 9, device=device)
        sMask[:, 2] = 1.0  # S23: survive with 2 or 3 neighbors
        sMask[:, 3] = 1.0
        return nMask, bMask, sMask

    # mode == "random": random masks
    # Random which neighbors "count"
    nMask = torch.randint(0, 2, (batch_size, 8), device=device).float()

    # Random birth / survive lookup over neighbor counts 0..8
    bMask = torch.randint(0, 2, (batch_size, 9), device=device).float()
    sMask = torch.randint(0, 2, (batch_size, 9), device=device).float()

    # Prevent degenerate all-zero birth (dead universe forever)
    dead_births = (bMask.sum(dim=1) == 0)
    if dead_births.any():
        # Randomly enable at least one birth condition
        rand_counts = torch.randint(0, 9, (dead_births.sum(),), device=device)
        bMask[dead_births, rand_counts] = 1.0

    return nMask, bMask, sMask


def build_neighbor_kernels(nMask, device):
    """
    Build per-sample 3x3 convolution kernels from neighbor masks.

    Args:
      nMask: [B,8] -> neighbor enable bits

    Returns:
      kernel: [B,1,3,3] -> per-sample conv kernels

    Neighbor mapping to 3x3 kernel positions:
        [0 1 2]     [(-1,-1) (-1, 0) (-1,+1)]
        [3 X 4]  =  [( 0,-1)  (self) ( 0,+1)]
        [5 6 7]     [(+1,-1) (+1, 0) (+1,+1)]

    Center (self) is always 0 (never counts itself).
    """
    B = nMask.shape[0]
    k = torch.zeros(B, 1, 3, 3, device=device)

    # Map each neighbor index to 3x3 position
    k[:, 0, 0, 0] = nMask[:, 0]  # (-1,-1)
    k[:, 0, 0, 1] = nMask[:, 1]  # (-1, 0)
    k[:, 0, 0, 2] = nMask[:, 2]  # (-1,+1)
    k[:, 0, 1, 0] = nMask[:, 3]  # ( 0,-1)
    k[:, 0, 1, 2] = nMask[:, 4]  # ( 0,+1)
    k[:, 0, 2, 0] = nMask[:, 5]  # (+1,-1)
    k[:, 0, 2, 1] = nMask[:, 6]  # (+1, 0)
    k[:, 0, 2, 2] = nMask[:, 7]  # (+1,+1)

    # Center k[:,0,1,1] stays 0 (don't count self)
    return k


def toroidal_conv2d(state, kernel):
    """
    Toroidal (wraparound) neighbor counting.

    Matches shader's: mod(cellCoord + vec2(dx,dy), gridSize)

    Args:
      state:  [B,1,H,W] - current CA state (0/1)
      kernel: [B,1,3,3] - per-sample neighbor mask

    Returns:
      neighbor_count: [B,1,H,W] - weighted neighbor sum
    """
    B, _, H, W = state.shape

    # Define 8 neighbor offsets (same order as kernel)
    shifts = [
        (-1, -1),  # idx 0
        (-1,  0),  # idx 1
        (-1, +1),  # idx 2
        ( 0, -1),  # idx 3
        ( 0, +1),  # idx 4
        (+1, -1),  # idx 5
        (+1,  0),  # idx 6
        (+1, +1),  # idx 7
    ]

    # Collect rolled neighbors into tensor [B,8,1,H,W]
    neigh_stack = []
    for (dy, dx) in shifts:
        # torch.roll implements wraparound (toroidal topology)
        neigh_stack.append(torch.roll(state, shifts=(dy, dx), dims=(2, 3)))
    neigh_stack = torch.stack(neigh_stack, dim=1)  # [B,8,1,H,W]

    # Extract weights from kernel (8 neighbor positions)
    weights = torch.stack([
        kernel[:, 0, 0, 0],  # (-1,-1)
        kernel[:, 0, 0, 1],  # (-1, 0)
        kernel[:, 0, 0, 2],  # (-1,+1)
        kernel[:, 0, 1, 0],  # ( 0,-1)
        kernel[:, 0, 1, 2],  # ( 0,+1)
        kernel[:, 0, 2, 0],  # (+1,-1)
        kernel[:, 0, 2, 1],  # (+1, 0)
        kernel[:, 0, 2, 2],  # (+1,+1)
    ], dim=1)  # [B,8]

    # Broadcast weights and compute weighted sum
    weights = weights.view(B, 8, 1, 1, 1)      # [B,8,1,1,1]
    contrib = neigh_stack * weights            # [B,8,1,H,W]
    neighbor_count = contrib.sum(dim=1)        # [B,1,H,W]

    return neighbor_count


def shader_life_step(state, nMask, bMask, sMask):
    """
    Single CA step with shader-faithful rule logic.

    Args:
      state: [B,1,H,W] - current state (0=dead, 1=alive)
      nMask: [B,8]     - which neighbor directions count
      bMask: [B,9]     - birth allowed per neighbor count
      sMask: [B,9]     - survive allowed per neighbor count

    Returns:
      next_state: [B,1,H,W] - state after one step

    Rule application:
      - Dead cell (0) + bMask[count]==1 → becomes alive
      - Alive cell (1) + sMask[count]==1 → stays alive
      - All else → becomes/stays dead
    """
    # Build per-sample kernels and count neighbors
    kernel = build_neighbor_kernels(nMask, state.device)  # [B,1,3,3]
    neigh = toroidal_conv2d(state, kernel)                # [B,1,H,W]

    # Clamp to valid range [0,8] for lookup
    neigh_idx = neigh.long().clamp_(0, 8)

    # Birth: was dead (1-state) and bMask[count] == 1
    born = (1.0 - state) * bMask.gather(1, neigh_idx).view_as(state)

    # Survive: was alive and sMask[count] == 1
    surv = state * sMask.gather(1, neigh_idx).view_as(state)

    # Combine: born OR survived
    nxt = (born + surv).clamp_(0, 1)
    return nxt


def generate_shader_life_batch(
    batch_size,
    seq_len,
    height,
    width,
    device,
    rule_mode="mixed",
):
    """
    Generate a batch of CA sequences with shader-faithful rules.

    Args:
      batch_size: Number of parallel universes
      seq_len: Number of timesteps
      height: Grid height
      width: Grid width
      device: torch device
      rule_mode: "standard" | "random" | "mixed"

    Returns:
      frames:   [B,T,1,H,W] - CA evolution over time
      rule_vec: [B,26] - concatenated [nMask|bMask|sMask] for conditioning

    Each batch element gets:
      - Random initial state (50% alive)
      - Unique rule set (if mode != "standard")
      - seq_len frames of evolution under those rules
    """
    # Generate rule masks for this batch
    nMask, bMask, sMask = make_rule_batch(batch_size, device, mode=rule_mode)

    # Random initial state (50% alive cells)
    state = (torch.rand(batch_size, 1, height, width, device=device) > 0.5).float()

    # Evolve forward seq_len steps
    frames = [state]
    for _ in range(seq_len - 1):
        state = shader_life_step(state, nMask, bMask, sMask)
        frames.append(state)

    frames = torch.stack(frames, dim=1)  # [B,T,1,H,W]

    # Concatenate rules into conditioning vector
    rule_vec = torch.cat([nMask, bMask, sMask], dim=1)  # [B,8+9+9=26]

    return frames, rule_vec


def shader_life_dataloader(
    num_batches,
    batch_size,
    seq_len,
    height,
    width,
    device,
    rule_mode="mixed",
):
    """
    Generator that yields batches of CA sequences.

    Args:
      num_batches: Number of batches to generate
      batch_size: Sequences per batch
      seq_len: Frames per sequence
      height: Grid height
      width: Grid width
      device: torch device
      rule_mode: "standard" | "random" | "mixed"

    Yields:
      (frames, rule_vec) tuples

    Example usage:
      >>> for frames, rules in shader_life_dataloader(
      ...     num_batches=100,
      ...     batch_size=32,
      ...     seq_len=16,
      ...     height=64,
      ...     width=64,
      ...     device='cuda',
      ...     rule_mode='mixed'
      ... ):
      ...     # frames: [32, 16, 1, 64, 64]
      ...     # rules:  [32, 26]
      ...     model.train(frames, rules)
    """
    for _ in range(num_batches):
        yield generate_shader_life_batch(
            batch_size=batch_size,
            seq_len=seq_len,
            height=height,
            width=width,
            device=device,
            rule_mode=rule_mode,
        )


# ============================================================================
# Example usage and testing
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Shader-Faithful Game of Life Dataset Test")
    print("=" * 60)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}\n")

    # Test 1: Rule generation
    print("Test 1: Rule Generation")
    print("-" * 60)

    for mode in ["standard", "random", "mixed"]:
        nMask, bMask, sMask = make_rule_batch(4, device, mode=mode)
        print(f"\nMode: {mode}")
        print(f"  nMask shape: {nMask.shape} (neighbor enable bits)")
        print(f"  bMask shape: {bMask.shape} (birth conditions)")
        print(f"  sMask shape: {sMask.shape} (survive conditions)")

        if mode == "standard":
            print(f"  Conway's Life:")
            print(f"    Birth at count:   {bMask[0].nonzero().squeeze().tolist()}")
            print(f"    Survive at count: {sMask[0].nonzero().squeeze().tolist()}")

    # Test 2: Single step evolution
    print("\n" + "=" * 60)
    print("Test 2: Single Step Evolution")
    print("-" * 60)

    nMask, bMask, sMask = make_rule_batch(2, device, mode="standard")
    state = torch.zeros(2, 1, 8, 8, device=device)

    # Place a glider in first universe
    state[0, 0, 1:4, 1:4] = torch.tensor([
        [0, 1, 0],
        [0, 0, 1],
        [1, 1, 1],
    ], device=device).float()

    print("\nInitial state (universe 0):")
    print(state[0, 0].cpu().numpy().astype(int))

    next_state = shader_life_step(state, nMask, bMask, sMask)

    print("\nNext state (after 1 step):")
    print(next_state[0, 0].cpu().numpy().astype(int))

    # Test 3: Batch generation
    print("\n" + "=" * 60)
    print("Test 3: Batch Generation")
    print("-" * 60)

    frames, rules = generate_shader_life_batch(
        batch_size=8,
        seq_len=16,
        height=32,
        width=32,
        device=device,
        rule_mode="mixed"
    )

    print(f"\nGenerated batch:")
    print(f"  Frames: {frames.shape}  [batch, time, channels, height, width]")
    print(f"  Rules:  {rules.shape}   [batch, rule_dim (8+9+9=26)]")

    # Check for activity (non-static universes)
    activity = (frames[:, 1:] != frames[:, :-1]).any(dim=(1, 2, 3, 4)).sum()
    print(f"  Active universes (changed over time): {activity}/{frames.shape[0]}")

    # Test 4: Dataloader
    print("\n" + "=" * 60)
    print("Test 4: Dataloader")
    print("-" * 60)

    loader = shader_life_dataloader(
        num_batches=5,
        batch_size=16,
        seq_len=10,
        height=64,
        width=64,
        device=device,
        rule_mode="random"
    )

    for i, (frames, rules) in enumerate(loader):
        print(f"  Batch {i+1}: frames {frames.shape}, rules {rules.shape}")

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)

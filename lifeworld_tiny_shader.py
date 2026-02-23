# lifeworld_tiny_shader.py
# Complete integrated training script for Game-of-Life world model
# with shader-faithful dataloader (nMask, bMask, sMask, toroidal wrap)
# + depthwise spatiotemporal video transformer + gamma-tail curriculum

import math, random, torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# ============================================================
# Config
# ============================================================

DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE  = 16
HEIGHT      = 64
WIDTH       = 64
SEQ_MAX     = 16          # maximum horizon length (frames seen so far + target)
LR          = 1e-4
EPOCHS      = 20
GAMMA       = 0.3         # tail shape for long horizon sampling
BETA        = 0.15        # down-weight long-horizon losses exp(-BETA*(K-1))
PRINT_EVERY = 50          # steps per log


# ============================================================
# Shader-Faithful Game of Life data generation
# Includes: nMask (neighbor selection), bMask, sMask, toroidal wrap
# ============================================================

def make_rule_batch(batch_size, device, mode="random"):
    """
    Returns:
      nMask: [B,8]   neighbor-which-count bits (8 neighbors in canonical order)
      bMask: [B,9]   birth allowed for neighbor count k
      sMask: [B,9]   survive allowed for neighbor count k
    mode:
      "random"  -> random CA rule family
      "standard"-> classic Conway B3/S23 with all 8 neighbors counted
      "mixed"   -> 50/50 between random and standard
    """
    if mode == "mixed":
        # half samples random, half Conway
        half = batch_size // 2
        nMask_r, bMask_r, sMask_r = make_rule_batch(half, device, "random")
        nMask_c, bMask_c, sMask_c = make_rule_batch(batch_size - half, device, "standard")
        return (
            torch.cat([nMask_r, nMask_c], dim=0),
            torch.cat([bMask_r, bMask_c], dim=0),
            torch.cat([sMask_r, sMask_c], dim=0),
        )

    if mode == "standard":
        # Conway Life:
        # nMask = all 8 neighbors observed
        nMask = torch.ones(batch_size, 8, device=device)

        bMask = torch.zeros(batch_size, 9, device=device)
        bMask[:,3] = 1.0  # B3

        sMask = torch.zeros(batch_size, 9, device=device)
        sMask[:,2] = 1.0  # S23
        sMask[:,3] = 1.0
        return nMask, bMask, sMask

    # mode == "random": random masks
    # random which neighbors "count"
    nMask = torch.randint(0,2,(batch_size,8),device=device).float()

    # random birth / survive lookup over neighbor counts 0..8
    bMask = torch.randint(0,2,(batch_size,9),device=device).float()
    sMask = torch.randint(0,2,(batch_size,9),device=device).float()

    # small nudge: prevent degenerate all-zero (dead universe forever)
    dead_births = (bMask.sum(dim=1) == 0)
    if dead_births.any():
        bMask[dead_births, torch.randint(0,9,(dead_births.sum(),),device=device)] = 1.0

    return nMask, bMask, sMask


def build_neighbor_kernels(nMask, device):
    """
    nMask: [B,8] -> build per-sample 3x3 conv kernels [B,1,3,3]
    We assign neighbor offsets in fixed order:
        idx 0: (-1,-1)
        idx 1: (-1, 0)
        idx 2: (-1,+1)
        idx 3: ( 0,-1)
        idx 4: ( 0,+1)
        idx 5: (+1,-1)
        idx 6: (+1, 0)
        idx 7: (+1,+1)
    Center (0,0) must be 0 (never counts itself).
    """
    B = nMask.shape[0]
    k = torch.zeros(B, 1, 3, 3, device=device)

    # map each neighbor index into correct 3x3 spot
    k[:,0,0,0] = nMask[:,0]  # (-1,-1)
    k[:,0,0,1] = nMask[:,1]  # (-1, 0)
    k[:,0,0,2] = nMask[:,2]  # (-1,+1)
    k[:,0,1,0] = nMask[:,3]  # ( 0,-1)
    k[:,0,1,2] = nMask[:,4]  # ( 0,+1)
    k[:,0,2,0] = nMask[:,5]  # (+1,-1)
    k[:,0,2,1] = nMask[:,6]  # (+1, 0)
    k[:,0,2,2] = nMask[:,7]  # (+1,+1)

    # center k[:,0,1,1] stays 0
    return k


def toroidal_conv2d(state, kernel):
    """
    state:  [B,1,H,W]
    kernel: [B,1,3,3]   (different kernel per batch element)
    returns neighbor_count: [B,1,H,W]

    We do wraparound (toroidal) using torch.roll and weighted sum.
    """

    B,_,H,W = state.shape

    # precompute all 8 neighbor rolls in canonical order
    shifts = [
        (-1,-1),
        (-1, 0),
        (-1,+1),
        ( 0,-1),
        ( 0,+1),
        (+1,-1),
        (+1, 0),
        (+1,+1),
    ]

    # collect rolled neighbors into list, shape [B,8,1,H,W]
    neigh_stack = []
    for (dy,dx) in shifts:
        neigh_stack.append(torch.roll(state, shifts=(dy,dx), dims=(2,3)))
    neigh_stack = torch.stack(neigh_stack, dim=1)  # [B,8,1,H,W]

    # extract weights from kernel for each offset
    weights = torch.stack([
        kernel[:,0,0,0], # (-1,-1)
        kernel[:,0,0,1], # (-1, 0)
        kernel[:,0,0,2], # (-1,+1)
        kernel[:,0,1,0], # ( 0,-1)
        kernel[:,0,1,2], # ( 0,+1)
        kernel[:,0,2,0], # (+1,-1)
        kernel[:,0,2,1], # (+1, 0)
        kernel[:,0,2,2], # (+1,+1)
    ], dim=1)  # [B,8]

    # reshape weights for broadcast
    weights = weights.view(B,8,1,1,1)     # [B,8,1,1,1]
    contrib = neigh_stack * weights       # [B,8,1,H,W]
    neighbor_count = contrib.sum(dim=1)   # [B,1,H,W]

    return neighbor_count


def shader_life_step(state, nMask, bMask, sMask):
    """
    state: [B,1,H,W] float 0/1
    nMask: [B,8]     which neighbor directions count
    bMask: [B,9]     birth allowed per neighbor count
    sMask: [B,9]     survive allowed per neighbor count

    returns next_state: [B,1,H,W] float 0/1
    """
    kernel = build_neighbor_kernels(nMask, state.device)  # [B,1,3,3]
    neigh = toroidal_conv2d(state, kernel)                # [B,1,H,W]
    neigh_idx = neigh.long().clamp_(0,8)                  # neighbor count bucket 0..8

    # birth: was dead and bMask[count] == 1
    born = (1.0 - state) * bMask.gather(1, neigh_idx).view_as(state)

    # survive: was alive and sMask[count] == 1
    surv = state * sMask.gather(1, neigh_idx).view_as(state)

    nxt = (born + surv).clamp_(0,1)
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
    Fully shader-faithful CA:
    - random init state
    - per-batch rule sets (nMask, bMask, sMask)
    - toroidal wrapping neighbor lookup
    - step those rules forward seq_len frames
    returns:
      frames:   [B,T,1,H,W]
      rule_vec: [B,8+9+9=26] = [nMask|bMask|sMask] for model conditioning
    """
    nMask, bMask, sMask = make_rule_batch(batch_size, device, mode=rule_mode)

    state = (torch.rand(batch_size,1,height,width,device=device) > 0.5).float()
    frames = [state]
    for _ in range(seq_len-1):
        state = shader_life_step(state, nMask, bMask, sMask)
        frames.append(state)

    frames = torch.stack(frames, dim=1)  # [B,T,1,H,W]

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
    for _ in range(num_batches):
        yield generate_shader_life_batch(
            batch_size=batch_size,
            seq_len=seq_len,
            height=height,
            width=width,
            device=device,
            rule_mode=rule_mode,
        )


# ============================================================
# RoPE-style spatiotemporal positional encoding
# ============================================================

def build_rope_embedding(T, H, W, dim, device):
    """
    Return [1, dim, T, H, W] positional encoding.
    We split dim evenly across t,y,x sin/cos pairs.
    """
    per_axis = dim // 3
    per_axis = (per_axis // 2) * 2  # even
    usable_dim = per_axis * 3
    if usable_dim == 0:
        return torch.zeros(1, dim, T, H, W, device=device)

    def sinusoid(n, length):
        freqs = torch.exp(
            -torch.linspace(0, 1, per_axis//2, device=device) * math.log(10000.0)
        )  # [per_axis/2]
        angles = n[:,None] * freqs[None,:]  # [length, per_axis/2]
        sin = torch.sin(angles)
        cos = torch.cos(angles)
        return torch.cat([sin, cos], dim=1)  # [length, per_axis]

    t_grid = torch.arange(T, device=device)
    y_grid = torch.arange(H, device=device)
    x_grid = torch.arange(W, device=device)

    t_pos = sinusoid(t_grid, T)            # [T, per_axis]
    y_pos = sinusoid(y_grid, H)            # [H, per_axis]
    x_pos = sinusoid(x_grid, W)            # [W, per_axis]

    # broadcast-add in outer-sum style
    t_b = t_pos[:,None,None,:]             # [T,1,1,per_axis]
    y_b = y_pos[None,:,None,:]             # [1,H,1,per_axis]
    x_b = x_pos[None,None,:,:]             # [1,1,W,per_axis]
    pe   = torch.cat([t_b.expand(T,H,W,per_axis),
                      y_b.expand(T,H,W,per_axis),
                      x_b.expand(T,H,W,per_axis)], dim=-1)  # [T,H,W,per_axis*3]

    pe = pe.permute(3,0,1,2).unsqueeze(0)  # [1, usable_dim, T,H,W]

    # if dim > usable_dim, pad zeros
    if usable_dim < dim:
        pad = torch.zeros(1, dim-usable_dim, T, H, W, device=device)
        pe  = torch.cat([pe, pad], dim=1)  # [1,dim,T,H,W]
    elif usable_dim > dim:
        pe = pe[:, :dim]

    return pe


# ============================================================
# Depthwise Spacetime Block
# (MobileNet-style separable temporal & spatial mixing)
# ============================================================

class DepthwiseSpacetimeBlock(nn.Module):
    """
    Fast "video transformer-ish" block:
    - layernorm in channel-last form
    - depthwise spatial conv (1, k, k)
    - depthwise temporal conv (k, 1, 1)
    - pointwise MLP

    This gives local spacetime mixing like attention,
    but stays as O(n) conv cost.
    """
    def __init__(self, dim, k_spatial=7, k_time=3):
        super().__init__()
        self.norm = nn.LayerNorm(dim)

        self.dw_spatial = nn.Conv3d(
            dim, dim,
            kernel_size=(1, k_spatial, k_spatial),
            padding=(0, k_spatial//2, k_spatial//2),
            groups=dim
        )
        self.dw_time = nn.Conv3d(
            dim, dim,
            kernel_size=(k_time, 1, 1),
            padding=(k_time//2, 0, 0),
            groups=dim
        )
        self.pw_mlp = nn.Sequential(
            nn.Conv3d(dim, dim*4, 1),
            nn.GELU(),
            nn.Conv3d(dim*4, dim, 1)
        )

    def forward(self, x):
        # x: [B,C,T,H,W]
        B,C,T,H,W = x.shape

        # layernorm over channel-last
        x_ln = x.permute(0,2,3,4,1)          # [B,T,H,W,C]
        x_ln = self.norm(x_ln)
        x_ln = x_ln.permute(0,4,1,2,3)       # [B,C,T,H,W]

        # depthwise spatial + temporal mixing
        y = self.dw_spatial(x_ln)
        y = y + self.dw_time(x_ln)

        # residual 1
        x = x + y

        # MLP-style pointwise conv
        y2 = self.pw_mlp(x)

        # residual 2
        x = x + y2
        return x


# ============================================================
# LifeFormerTiny model
# - patch compress (T/2, H/4, W/4)
# - N spacetime blocks
# - upsample back
# - predict next frame
# - rule conditioning: concat broadcast rule bits as extra channels
# ============================================================

class LifeFormerTiny(nn.Module):
    def __init__(self, rule_dim=26, base_dim=64, depth=4):
        super().__init__()
        self.rule_dim = rule_dim
        in_ch = 1 + rule_dim  # frame channel + rule broadcast

        # Patchify / compress:
        # stride (2,4,4) → half time, quarter spatial
        self.patch = nn.Conv3d(
            in_ch, base_dim,
            kernel_size=(3,4,4),
            stride=(2,4,4),
            padding=(1,0,0)
        )

        self.blocks = nn.ModuleList([
            DepthwiseSpacetimeBlock(base_dim) for _ in range(depth)
        ])

        # Upsample back:
        self.up = nn.Sequential(
            nn.ConvTranspose3d(
                base_dim, base_dim//2,
                kernel_size=(3,4,4),
                stride=(2,4,4),
                padding=(1,0,0)
            ),
            nn.Conv3d(base_dim//2, 1, 1)
        )

    def forward(self, frames, rule_bits):
        """
        frames:   [B,K,1,H,W]      K = context length
        rule_bits:[B,rule_dim]     broadcast per frame (26 for shader rules)
        return: logits for next frame [B,1,H,W]
        """
        B,K,_,H,W = frames.shape
        # broadcast rule bits over time & space
        rb = rule_bits[:, :, None, None]             # [B,rule_dim,1,1]
        rb = rb.expand(B, self.rule_dim, K, H, W)    # [B,rule_dim,K,H,W]

        x = torch.cat([frames.permute(0,2,1,3,4), rb], dim=1)  # [B,1+rule_dim,K,H,W]
        # x is [B,C,T,H,W] with T=K

        # build / inject positional encoding
        pe = build_rope_embedding(
            T=K, H=H, W=W, dim=x.shape[1], device=x.device
        )
        x = x + pe  # [B,C,T,H,W] + [1,C,T,H,W]

        # patchify / compress
        x = self.patch(x)  # [B,base_dim,T',H',W']

        # spacetime mixing
        for blk in self.blocks:
            x = blk(x)

        # upsample / decode
        x = self.up(x)     # [B,1,T,H,W] after transpose conv
        # use last decoded timestep as next-frame prediction
        logits_next = x[:, :, -1]  # [B,1,H,W]
        return logits_next


# ============================================================
# γ-tail horizon sampler
# ============================================================

def sample_horizon(Kmax=SEQ_MAX, gamma=GAMMA):
    # 50% chance short horizon = 1
    if random.random() < 0.5:
        return 1
    # otherwise exponential tail up to Kmax
    u = random.random()
    k = 1 + int(-math.log(1 - u) / gamma)
    return min(k, Kmax)


# ============================================================
# Training loop
# ============================================================

def train():
    torch.set_float32_matmul_precision("medium")

    model = LifeFormerTiny(rule_dim=26, base_dim=64, depth=4).to(DEVICE)
    model = torch.compile(model)

    opt = torch.optim.AdamW(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        total_loss = 0.0
        for i, (seq, rule_bits) in enumerate(shader_life_dataloader(
                num_batches=100,
                batch_size=BATCH_SIZE,
                seq_len=SEQ_MAX+1,
                height=HEIGHT,
                width=WIDTH,
                device=DEVICE,
                rule_mode="mixed",
        )):
            # seq: [B,T,1,H,W], rule_bits: [B,26]

            K = sample_horizon()
            # context frames 0..K-1, target frame K
            ctx   = seq[:, :K]   # [B,K,1,H,W]
            target= seq[:, K]    # [B,1,H,W]

            w = math.exp(-BETA*(K-1))  # downweight very long K

            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=(DEVICE=='cuda')):
                pred_logits = model(ctx, rule_bits)
                loss = F.binary_cross_entropy_with_logits(pred_logits, target) * w

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            total_loss += loss.item()

            if i % PRINT_EVERY == 0:
                print(f"[epoch {epoch:02d} step {i:04d}] "
                      f"K={K:02d} loss={loss.item():.4f}")

        avg_loss = total_loss / (i+1)
        print(f"Epoch {epoch} avg loss {avg_loss:.4f}")

    torch.save(model.state_dict(), "lifeworld_tiny_shader.pt")
    return model


# ============================================================
# Streaming rollout (autoregressive sampling)
# ============================================================

@torch.no_grad()
def stream(model, steps=256, init_len=4):
    model.eval()

    # generate initial rollout + rule_bits from life generator
    seq, rule_bits = generate_shader_life_batch(
        batch_size=1,
        seq_len=init_len+1,
        height=HEIGHT,
        width=WIDTH,
        device=DEVICE,
        rule_mode="mixed",
    )
    # keep context buffer of most recent frames
    ctx = seq[:, :init_len]       # [1,init_len,1,H,W]
    rule_bits = rule_bits         # [1,26]

    for step_idx in range(steps):
        # predict next frame logits
        logits = model(ctx, rule_bits)        # [1,1,H,W]
        frame  = torch.sigmoid(logits)
        binary = (frame > 0.5).float()        # hard cell state

        # yield for visualization (cpu numpy)
        yield binary[0,0].detach().cpu().numpy()

        # slide window forward
        ctx = torch.cat([ctx, binary.unsqueeze(1)], dim=1)  # append new frame
        if ctx.shape[1] > SEQ_MAX:
            ctx = ctx[:, -SEQ_MAX:]


# ============================================================
# Demo main
# ============================================================

if __name__ == "__main__":
    print("Training LifeWorldTiny with shader-faithful CA rules...")
    model = train()

    print("\nStreaming rollout...")
    plt.ion()
    fig, ax = plt.subplots(figsize=(8, 8))
    img = ax.imshow(torch.zeros((HEIGHT, WIDTH)), cmap='gray', vmin=0, vmax=1)
    ax.set_title("LifeWorldTiny (shader rules) rollout")
    plt.show(block=False)

    for frame in stream(model, steps=300):
        img.set_data(frame)
        plt.pause(0.03)

# ============================================================================
# CANONICAL TASK: Block Diffusion - Discrete Masked Diffusion LM
# OWNER: @ml_engineer
# CREATED: 2025-10-26
#
# This is the SINGLE SOURCE OF TRUTH for block diffusion language modeling.
# Implements mainstream masked discrete diffusion with blockwise attention.
#
# APPROACH:
# - Uses <MASK> as absorbing noise token
# - Blockwise attention: prefix causal, current block bidirectional
# - Initialized from pretrained causal LM (Qwen or similar)
# - Training: timestep-conditioned block reconstruction
# - Sampling: progressive unmasking (planner-style fill)
#
# USAGE:
#   Arena: Imports get_block_diffusion_dataset() and BlockDiffusionConfig
#   Examples: Imports for tutorials
#
# PERFORMANCE:
#   - TinyStories-1M: ~10k samples for testing
#   - Training: ~2-3 min per 100 steps on T4 GPU
#   - Typical run: 20k steps
#
# DEPENDENCIES:
#   - transformers (HuggingFace)
#   - torch
#   - datasets
#
# See docs/ARCHITECTURE.md for full context.
# Based on: block_diffusion_baseline_qwen.py (literature-standard approach)
# ============================================================================

from dataclasses import dataclass
from typing import Tuple, List
import random
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


@dataclass
class BlockDiffusionConfig:
    """Configuration for block diffusion language model"""
    # Dataset
    dataset_name: str = "roneneldan/TinyStories-1M"
    split: str = "train"
    max_train_samples: int = 10000
    max_seq_len: int = 256
    block_size_tokens: int = 32

    # Diffusion schedule
    diff_T: int = 10                # number of denoising steps
    min_mask_prob: float = 0.05     # t~0 (almost clean)
    max_mask_prob: float = 0.6      # t~T-1 (heavily corrupted)

    # Pretrained model
    pretrained_model_name: str = "Qwen/Qwen1.5-1.8B"

    # Training
    batch_size: int = 8
    lr: float = 3e-5
    max_steps: int = 20000
    grad_clip: float = 1.0

    # Special tokens
    mask_token: str = "<MASK>"
    pad_token: str = "<PAD>"
    bos_token: str = "<BOS>"
    eos_token: str = "<EOS>"

    # Generation
    greedy_decode: bool = True


def build_tokenizer_with_special_tokens(config: BlockDiffusionConfig):
    """
    Build tokenizer with special tokens (<MASK>, <PAD>, <BOS>, <EOS>).

    Returns:
        tokenizer, token_meta dict with {pad_id, bos_id, eos_id, mask_id, vocab_size}
    """
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(config.pretrained_model_name, use_fast=True)

    new_specials = []
    if tok.pad_token is None:
        new_specials.append(config.pad_token)
    if tok.bos_token is None:
        new_specials.append(config.bos_token)
    if tok.eos_token is None:
        new_specials.append(config.eos_token)
    new_specials.append(config.mask_token)

    tok.add_special_tokens({"additional_special_tokens": list(set(new_specials))})

    if tok.pad_token is None:
        tok.pad_token = config.pad_token
    if tok.bos_token is None:
        tok.bos_token = config.bos_token
    if tok.eos_token is None:
        tok.eos_token = config.eos_token

    pad_id = tok.convert_tokens_to_ids(tok.pad_token)
    bos_id = tok.convert_tokens_to_ids(tok.bos_token)
    eos_id = tok.convert_tokens_to_ids(tok.eos_token)
    mask_id = tok.convert_tokens_to_ids(config.mask_token)

    meta = {
        "pad_id": pad_id,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "mask_id": mask_id,
        "vocab_size": tok.vocab_size,
    }
    return tok, meta


def encode_story(text: str, tokenizer, config: BlockDiffusionConfig, token_meta: dict):
    """Encode story with BOS/EOS, truncate/pad to max_seq_len"""
    bos_id = token_meta["bos_id"]
    eos_id = token_meta["eos_id"]
    pad_id = token_meta["pad_id"]

    ids = [bos_id] + tokenizer.encode(text.strip(), add_special_tokens=False) + [eos_id]

    if len(ids) >= config.max_seq_len:
        ids = ids[:config.max_seq_len]
    else:
        ids = ids + [pad_id] * (config.max_seq_len - len(ids))
    return ids


class TinyStoriesBlockDataset(Dataset):
    """
    Block diffusion dataset for TinyStories.

    Returns (past_ctx, curr_blk):
        past_ctx: prefix before the sampled block
        curr_blk: the clean block we will corrupt and train on

    Randomly samples a block boundary aligned to block_size_tokens.
    """
    def __init__(self, config: BlockDiffusionConfig, tokenizer, token_meta: dict, split="train", max_samples=None):
        from datasets import load_dataset

        self.config = config
        self.token_meta = token_meta

        raw = load_dataset(config.dataset_name, split=split)
        if max_samples is not None:
            raw = raw.select(range(min(max_samples, len(raw))))

        self.samples = []
        for row in raw:
            ids = encode_story(row["text"], tokenizer, config, token_meta)
            self.samples.append(torch.tensor(ids, dtype=torch.long))

        self.L = config.max_seq_len
        self.block = config.block_size_tokens

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x = self.samples[idx]  # (L,)

        # Choose random block boundary aligned to block_size_tokens
        max_start = self.L - self.block
        starts = list(range(0, max_start + 1, self.block))
        start = random.choice(starts)

        past_ctx = x[:start]                      # (P,)
        curr_blk = x[start:start + self.block]    # (Bsz,)
        return past_ctx, curr_blk


def collate_batch(batch, pad_id: int):
    """
    Collate batch of (past_ctx, curr_blk) tuples.
    Pad past_ctx sequences to common length.
    """
    past_list = [b[0] for b in batch]
    blk_list = [b[1] for b in batch]

    B = len(batch)
    Pmax = max(p.shape[0] for p in past_list)
    Bsz = blk_list[0].shape[0]

    past_ctx_batch = torch.full((B, Pmax), pad_id, dtype=torch.long)
    for i, p in enumerate(past_list):
        plen = p.shape[0]
        past_ctx_batch[i, :plen] = p

    curr_blk_batch = torch.stack(blk_list, dim=0)  # (B, Bsz)
    return past_ctx_batch, curr_blk_batch


def get_mask_schedule(config: BlockDiffusionConfig, device):
    """
    Linear mask schedule from min_mask_prob at t=0 to max_mask_prob at t=T-1.
    Returns: (T,) tensor of mask probabilities
    """
    probs = torch.linspace(
        config.min_mask_prob,
        config.max_mask_prob,
        steps=config.diff_T,
        device=device
    )
    return probs


def corrupt_block_discrete(
    curr_blk_clean: torch.Tensor,   # (B, Bsz)
    t_idx: torch.Tensor,            # (B,)
    mask_probs: torch.Tensor,       # (T,)
    mask_id: int
):
    """
    Corrupt clean block by replacing tokens with <MASK> independently with prob p(t).

    Returns:
        curr_blk_corrupt: (B, Bsz)
        corrupt_mask: (B, Bsz) bool, True where we masked
    """
    B, Bsz = curr_blk_clean.shape
    device = curr_blk_clean.device

    p = mask_probs[t_idx]                    # (B,)
    p = p.unsqueeze(1).expand(B, Bsz)        # broadcast

    rand = torch.rand_like(curr_blk_clean, dtype=torch.float32)
    corrupt_mask = rand < p                  # bool

    curr_blk_corrupt = torch.where(
        corrupt_mask,
        torch.full_like(curr_blk_clean, mask_id),
        curr_blk_clean
    )
    return curr_blk_corrupt, corrupt_mask


def get_block_diffusion_dataset(config: BlockDiffusionConfig = None):
    """
    Factory function to get block diffusion dataset.

    Returns:
        dataset, tokenizer, token_meta dict

    Usage:
        dataset, tokenizer, token_meta = get_block_diffusion_dataset()
    """
    if config is None:
        config = BlockDiffusionConfig()

    tokenizer, token_meta = build_tokenizer_with_special_tokens(config)
    dataset = TinyStoriesBlockDataset(
        config,
        tokenizer,
        token_meta,
        split=config.split,
        max_samples=config.max_train_samples
    )

    print(f"✓ Block diffusion dataset loaded:")
    print(f"  - Samples: {len(dataset)}")
    print(f"  - Vocab size: {token_meta['vocab_size']}")
    print(f"  - Block size: {config.block_size_tokens}")
    print(f"  - Sequence length: {config.max_seq_len}")

    return dataset, tokenizer, token_meta


# ============================================================================
# QWEN LAYER ADAPTERS - Model Wrappers
# ============================================================================

import torch.nn as nn


class QwenAttentionAdapter(nn.Module):
    """
    Adapt one Qwen attention layer to accept custom block mask.
    Supports blockwise attention: prefix causal, current block bidirectional.
    """
    def __init__(self, qwen_attn, n_heads, head_dim, attn_dropout=0.0):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.q_proj = qwen_attn.q_proj
        self.k_proj = qwen_attn.k_proj
        self.v_proj = qwen_attn.v_proj
        self.o_proj = qwen_attn.o_proj
        self.dropout = attn_dropout
        self.rotary_emb = getattr(qwen_attn, "rotary_emb", None)

    def apply_rope(self, q, k, position_ids):
        """Apply rotary position embeddings if available"""
        if self.rotary_emb is not None:
            return self.rotary_emb(q, k, position_ids)
        return q, k

    def forward(self, x, attn_mask_bool, position_ids):
        """
        x: (B,L,D)
        attn_mask_bool: (B,L,L) bool. True = allow attend, False = block
        position_ids: (B,L) positional indices for RoPE
        """
        B, L, D = x.shape
        nH = self.n_heads
        hd = self.head_dim

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        def split_heads(t):
            return t.view(B, L, nH, hd).transpose(1, 2)

        q = split_heads(q)
        k = split_heads(k)
        v = split_heads(v)

        q, k = self.apply_rope(q, k, position_ids)

        # Merge batch+heads for SDPA
        qh = q.reshape(B * nH, L, hd)
        kh = k.reshape(B * nH, L, hd)
        vh = v.reshape(B * nH, L, hd)

        # Broadcast mask
        full_mask = attn_mask_bool.unsqueeze(1).expand(B, nH, L, L)
        full_mask = full_mask.reshape(B * nH, L, L)

        attn_out = F.scaled_dot_product_attention(
            qh, kh, vh,
            attn_mask=full_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False
        )

        attn_out = attn_out.view(B, nH, L, hd).transpose(1, 2).reshape(B, L, D)
        out = self.o_proj(attn_out)
        return out


class QwenMLPAdapter(nn.Module):
    """Gated MLP from Qwen block"""
    def __init__(self, qwen_mlp):
        super().__init__()
        self.gate_proj = qwen_mlp.gate_proj
        self.up_proj = qwen_mlp.up_proj
        self.down_proj = qwen_mlp.down_proj
        self.act = nn.SiLU()

    def forward(self, x):
        hidden = self.act(self.gate_proj(x)) * self.up_proj(x)
        return self.down_proj(hidden)


class DiffusionBlock(nn.Module):
    """
    One transformer block in the diffusion LM.
    Reuses Qwen block weights with custom attention masking.
    """
    def __init__(self, qwen_block, n_heads, head_dim, attn_dropout=0.0):
        super().__init__()
        self.ln1 = qwen_block.input_layernorm
        self.ln2 = qwen_block.post_attention_layernorm
        self.attn = QwenAttentionAdapter(
            qwen_block.self_attn,
            n_heads=n_heads,
            head_dim=head_dim,
            attn_dropout=attn_dropout,
        )
        self.mlp = QwenMLPAdapter(qwen_block.mlp)

    def forward(self, x, attn_mask_bool, position_ids):
        x = x + self.attn(self.ln1(x), attn_mask_bool, position_ids)
        x = x + self.mlp(self.ln2(x))
        return x


class BlockDiffusionWrapper(nn.Module):
    """
    Wraps a Qwen-like causal LM into a block diffusion denoiser.

    Inputs:
        past_ctx_ids: (B,Pmax) prefix context
        curr_blk_corrupt: (B,Bsz) block tokens after <MASK> corruption
        t_idx: (B,) diffusion timestep index (0..T-1)

    Behavior:
        1. Build block attention mask (prefix causal, block bidirectional)
        2. Embed tokens + add timestep conditioning
        3. Run adapted Qwen layers with custom mask
        4. Predict logits ONLY for current block positions
    """
    def __init__(self, config: BlockDiffusionConfig, qwen_model):
        super().__init__()
        self.config = config

        hidden_size = qwen_model.config.hidden_size
        n_heads = qwen_model.config.num_attention_heads
        head_dim = hidden_size // n_heads

        self.hidden_size = hidden_size
        self.n_heads = n_heads
        self.head_dim = head_dim

        # Reuse Qwen embeddings + head
        self.tok_embed = qwen_model.model.embed_tokens
        self.lm_head = qwen_model.lm_head
        self.final_norm = qwen_model.model.norm

        # Timestep embedding for diffusion
        self.t_embed = nn.Embedding(config.diff_T, hidden_size)
        self.t_proj = nn.Linear(hidden_size, hidden_size)
        self.t_act = nn.SiLU()

        # Adapted blocks
        self.blocks = nn.ModuleList([
            DiffusionBlock(layer, n_heads, head_dim, attn_dropout=0.0)
            for layer in qwen_model.model.layers
        ])

        self.pad_id = None  # Will be set from token_meta
        self.mask_id = None

    def init_special_tokens(self, token_meta: dict):
        """Initialize special token IDs from token_meta"""
        self.pad_id = token_meta["pad_id"]
        self.mask_id = token_meta["mask_id"]

    @torch.no_grad()
    def init_new_special_tokens(self, old_vocab_size, new_vocab_size):
        """Initialize embeddings for newly added special tokens"""
        if new_vocab_size > old_vocab_size:
            nn.init.normal_(self.tok_embed.weight[old_vocab_size:], mean=0.0, std=0.02)
            nn.init.normal_(self.lm_head.weight[old_vocab_size:], mean=0.0, std=0.02)

    def build_block_mask(self, past_ctx_ids, block_size):
        """
        Build block diffusion attention mask.

        For each sample:
            - Past context: causal attention (can't see future)
            - Current block: bidirectional within block + can see all past

        Returns:
            attn_mask_bool: (B,Lmax,Lmax) bool
            past_lens: (B,)
            full_lens: (B,)
            Lmax: int
        """
        B, Pmax = past_ctx_ids.shape
        device = past_ctx_ids.device
        Bsz = block_size

        # Find effective past length (stop at last non-pad)
        past_lens = []
        for i in range(B):
            row = past_ctx_ids[i]
            nz = (row != self.pad_id).nonzero(as_tuple=False)
            if nz.numel() == 0:
                P_i = 0
            else:
                P_i = nz[-1].item() + 1
            past_lens.append(P_i)

        past_lens = torch.tensor(past_lens, device=device, dtype=torch.long)
        full_lens = past_lens + Bsz
        Lmax = int(full_lens.max().item())

        mask = torch.zeros(B, Lmax, Lmax, dtype=torch.bool, device=device)

        for i in range(B):
            P_i = int(past_lens[i].item())
            L_i = int(full_lens[i].item())

            # Prefix causal
            for r in range(P_i):
                mask[i, r, :r+1] = True

            # Block tokens can see everything in prefix+block
            mask[i, P_i:L_i, :L_i] = True

            # Prefix cannot see forward into block
            mask[i, :P_i, P_i:L_i] = False

        return mask, past_lens, full_lens, Lmax

    def forward(self, past_ctx_ids, curr_blk_corrupt, t_idx):
        """
        Returns logits (B,Bsz,V) for current block positions only.
        """
        device = past_ctx_ids.device
        B, Pmax = past_ctx_ids.shape
        _, Bsz = curr_blk_corrupt.shape

        attn_mask_bool, past_lens, full_lens, Lmax = self.build_block_mask(
            past_ctx_ids, Bsz
        )

        # Concat prefix + corrupted block
        full_batch = torch.full((B, Lmax), self.pad_id, dtype=torch.long, device=device)
        for i in range(B):
            P_i = past_lens[i].item()
            L_i = full_lens[i].item()
            full_batch[i, :P_i] = past_ctx_ids[i, :P_i]
            full_batch[i, P_i:L_i] = curr_blk_corrupt[i, :]

        # Position IDs for rotary
        pos_ids = torch.zeros((B, Lmax), dtype=torch.long, device=device)
        for i in range(B):
            L_i = full_lens[i].item()
            pos_ids[i, :L_i] = torch.arange(L_i, device=device)

        # Token embeddings
        h = self.tok_embed(full_batch)

        # Timestep conditioning
        t_e = self.t_embed(t_idx)
        t_e = self.t_act(self.t_proj(t_e))
        t_e = t_e.unsqueeze(1).expand(B, Lmax, self.hidden_size)
        h = h + t_e

        # Transformer stack
        for blk in self.blocks:
            h = blk(h, attn_mask_bool, pos_ids)

        h = self.final_norm(h)

        # Extract block span and project to vocab
        logits_block = torch.zeros(
            B, Bsz, self.tok_embed.weight.shape[0],
            device=device,
            dtype=h.dtype
        )

        for i in range(B):
            P_i = past_lens[i].item()
            block_slice = h[i, P_i:P_i+Bsz, :]
            logits_block[i] = self.lm_head(block_slice)

        return logits_block


# ============================================================================
# TRAINING UTILITIES
# ============================================================================

def diffusion_loss_step(
    model: BlockDiffusionWrapper,
    past_ctx_ids: torch.Tensor,
    curr_blk_clean: torch.Tensor,
    mask_probs: torch.Tensor,
    config: BlockDiffusionConfig,
    token_meta: dict
):
    """
    Compute diffusion training loss:
    1. Sample timestep t for each sample
    2. Corrupt block with <MASK> tokens
    3. Model predicts logits for entire block
    4. CE loss on ONLY masked tokens

    Returns:
        loss: scalar tensor
    """
    device = past_ctx_ids.device
    B, Bsz = curr_blk_clean.shape

    # Sample timestep
    t_idx = torch.randint(
        low=0, high=config.diff_T,
        size=(B,),
        device=device
    )

    # Corrupt block
    curr_blk_corrupt, corrupt_mask = corrupt_block_discrete(
        curr_blk_clean,
        t_idx,
        mask_probs,
        token_meta["mask_id"]
    )

    # Model prediction
    logits = model(past_ctx_ids, curr_blk_corrupt, t_idx)

    # CE loss only on masked positions
    ce = F.cross_entropy(
        logits.view(B * Bsz, token_meta["vocab_size"]),
        curr_blk_clean.view(B * Bsz),
        ignore_index=token_meta["pad_id"],
        reduction="none"
    ).view(B, Bsz)

    mask_float = corrupt_mask.float()
    denom = mask_float.sum().clamp(min=1.0)
    loss = (ce * mask_float).sum() / denom

    return loss


# ============================================================================
# SAMPLING UTILITIES
# ============================================================================

@torch.no_grad()
def sample_block(
    model: BlockDiffusionWrapper,
    config: BlockDiffusionConfig,
    token_meta: dict,
    past_ctx_ids: torch.Tensor,
    block_len: int
):
    """
    Block-level iterative fill using progressive unmasking.

    Algorithm:
        1. Start with all <MASK> tokens
        2. For t in reversed(range(T)):
            - Run model at timestep t
            - Fill currently-masked positions with predicted tokens
        3. Return filled block

    Args:
        model: BlockDiffusionWrapper
        config: BlockDiffusionConfig
        token_meta: dict with special token IDs
        past_ctx_ids: (1,P) prefix context
        block_len: size of block to generate

    Returns:
        sampled_block: (1,block_len) token IDs
    """
    device = config.device if hasattr(config, 'device') else past_ctx_ids.device
    T = config.diff_T
    mask_id = token_meta["mask_id"]

    # Start fully masked
    curr_blk = torch.full(
        (1, block_len),
        mask_id,
        dtype=torch.long,
        device=device
    )

    # Iterative fill from high t -> low t
    for t in reversed(range(T)):
        t_idx = torch.full((1,), t, dtype=torch.long, device=device)

        logits_block = model(past_ctx_ids.to(device), curr_blk, t_idx)

        probs = F.softmax(logits_block, dim=-1)
        if config.greedy_decode:
            new_tokens = probs.argmax(dim=-1)
        else:
            new_tokens = torch.multinomial(
                probs[0], num_samples=1
            ).squeeze(-1).unsqueeze(0)

        # Fill only positions still masked
        still_masked = (curr_blk == mask_id)
        curr_blk = torch.where(still_masked, new_tokens, curr_blk)

    return curr_blk

# ============================================================================
# CANONICAL TASK: Confidence Diffusion - Continuous Token-Gaussian LM
# OWNER: @ml_engineer
# CREATED: 2025-10-27
#
# This is the SINGLE SOURCE OF TRUTH for confidence/alpha diffusion LM.
# Implements novel continuous per-token confidence-based diffusion.
#
# APPROACH:
# - Corruption: e_noised = (1-α)*E[token_guess] + α*gaussian_noise
# - α ∈ [0,1] is per-token confidence/noise level
# - Model predicts: (vocab_logits, confidence_pred)
# - Training: CE (tokens) + MSE (confidence vs cosine similarity)
# - Sampling: Parallel refinement with confidence-based noise annealing
#
# USAGE:
#   Arena: Imports get_confidence_diffusion_dataset() and ConfidenceDiffusionConfig
#   Examples: Imports for tutorials
#
# PERFORMANCE:
#   - TinyStories-1M: ~10k samples for testing
#   - Training: ~1-2 min per 100 steps on T4 GPU
#   - Typical run: 20k steps
#
# DEPENDENCIES:
#   - transformers (HuggingFace)
#   - torch
#   - datasets
#
# See docs/ARCHITECTURE.md for full context.
# Based on: train_confidence_diffusion_baseline.py (novel continuous approach)
# ============================================================================

from dataclasses import dataclass
from typing import Tuple
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


@dataclass
class ConfidenceDiffusionConfig:
    """Configuration for confidence/alpha diffusion language model"""
    # Dataset
    dataset_name: str = "roneneldan/TinyStories-1M"
    split: str = "train"
    max_train_samples: int = 10000
    max_seq_len: int = 64

    # Model architecture
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 4
    ff_mult: int = 4
    dropout: float = 0.0

    # Special tokens
    pad_token: str = "<PAD>"
    bos_token: str = "<BOS>"
    eos_token: str = "<EOS>"
    noise_token: str = "<NOISE>"

    # Training
    batch_size: int = 16
    lr: float = 3e-4
    grad_clip: float = 1.0
    max_steps: int = 20000
    use_bf16: bool = False

    # Generation
    decode_steps: int = 8


# ============================================================================
# TOKENIZER SETUP
# ============================================================================

def build_tokenizer_with_special_tokens(config: ConfidenceDiffusionConfig, model_name: str = "gpt2"):
    """
    Build tokenizer with special tokens (<PAD>, <BOS>, <EOS>, <NOISE>).

    Args:
        config: ConfidenceDiffusionConfig
        model_name: Pretrained model for tokenizer (default: gpt2)

    Returns:
        tokenizer, token_meta dict with {pad_id, bos_id, eos_id, noise_id, vocab_size}
    """
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)

    new_specials = []
    if tok.pad_token is None:
        new_specials.append(config.pad_token)
    if tok.bos_token is None:
        new_specials.append(config.bos_token)
    if tok.eos_token is None:
        new_specials.append(config.eos_token)
    new_specials.append(config.noise_token)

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
    noise_id = tok.convert_tokens_to_ids(config.noise_token)

    meta = {
        "pad_id": pad_id,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "noise_id": noise_id,
        "vocab_size": tok.vocab_size,
    }
    return tok, meta


def encode_story(text: str, tokenizer, config: ConfidenceDiffusionConfig, token_meta: dict):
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


# ============================================================================
# DATASET
# ============================================================================

class TinyStoriesConfidenceDataset(Dataset):
    """
    Confidence diffusion dataset for TinyStories.

    Returns clean token sequences (no corruption at dataset level).
    Corruption happens in build_corrupted_state() during training.
    """
    def __init__(self, config: ConfidenceDiffusionConfig, tokenizer, token_meta: dict, split="train", max_samples=None):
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

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]  # (L,)


def collate_batch(batch):
    """Simple collate - stack sequences"""
    return torch.stack(batch, dim=0)  # (B,L)


def get_confidence_diffusion_dataset(config: ConfidenceDiffusionConfig = None, model_name: str = "gpt2"):
    """
    Factory function to get confidence diffusion dataset.

    Returns:
        dataset, tokenizer, token_meta dict

    Usage:
        dataset, tokenizer, token_meta = get_confidence_diffusion_dataset()
    """
    if config is None:
        config = ConfidenceDiffusionConfig()

    tokenizer, token_meta = build_tokenizer_with_special_tokens(config, model_name)
    dataset = TinyStoriesConfidenceDataset(
        config,
        tokenizer,
        token_meta,
        split=config.split,
        max_samples=config.max_train_samples
    )

    print(f"✓ Confidence diffusion dataset loaded:")
    print(f"  - Samples: {len(dataset)}")
    print(f"  - Vocab size: {token_meta['vocab_size']}")
    print(f"  - Sequence length: {config.max_seq_len}")

    return dataset, tokenizer, token_meta


# ============================================================================
# TRANSFORMER MODEL
# ============================================================================

class AttentionBlock(nn.Module):
    """
    Bidirectional self-attention block with fused scaled_dot_product_attention.
    No causal mask - this is a DiT-style denoiser.
    """
    def __init__(self, dim, n_heads, dropout=0.0):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, dim*3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.dropout = dropout

    def forward(self, x):
        # x: (B,L,D)
        B, L, D = x.shape
        nH = self.n_heads
        hd = self.head_dim

        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        def pack(t):
            # (B,L,D) -> (B*nH,L,hd)
            return t.view(B, L, nH, hd).transpose(1, 2).reshape(B*nH, L, hd)

        qh, kh, vh = pack(q), pack(k), pack(v)

        attn_out = F.scaled_dot_product_attention(
            qh, kh, vh,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False
        )

        # Merge heads back -> (B,L,D)
        attn_out = attn_out.view(B, nH, L, hd).transpose(1, 2).reshape(B, L, D)
        return self.proj(attn_out)


class FeedForward(nn.Module):
    """Standard feed-forward network with GELU activation"""
    def __init__(self, dim, mult):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim*mult),
            nn.GELU(),
            nn.Linear(dim*mult, dim),
        )

    def forward(self, x):
        return self.net(x)


class DiTBlock(nn.Module):
    """
    Pre-LN transformer block:
        x = x + Attn(LN(x))
        x = x + MLP(LN(x))
    """
    def __init__(self, dim, n_heads, ff_mult, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = AttentionBlock(dim, n_heads, dropout)
        self.ln2 = nn.LayerNorm(dim)
        self.ff = FeedForward(dim, ff_mult)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class DiffusionTransformer(nn.Module):
    """
    Confidence-based diffusion text denoiser.

    Input corruption model:
        - token_guess_ids: (B,L) current guess tokens (may be <NOISE> or real)
        - noise_levels: (B,L) scalar α ∈ [0,1] (how noisy/unreliable each slot is)
        - eps_noise: (B,L,D) gaussian noise vectors

    Corrupted embedding construction:
        e_noised = (1-α)*E[token_guess] + α*eps

    Output:
        - vocab_logits: (B,L,V) predicted clean tokens
        - conf_pred: (B,L) predicted confidence ∈ [0,1]

    Training:
        - CE loss vs clean tokens
        - MSE loss: conf_pred vs cosine_similarity(E[guess], E[true])
    """
    def __init__(self, config: ConfidenceDiffusionConfig, vocab_size: int):
        super().__init__()
        self.config = config
        self.d_model = config.d_model

        self.tok_embed = nn.Embedding(vocab_size, config.d_model)

        # Map scalar noise level -> vector
        self.noise_mlp = nn.Sequential(
            nn.Linear(1, config.d_model),
            nn.SiLU(),
            nn.Linear(config.d_model, config.d_model),
        )

        # Learned absolute positions
        self.pos_embed = nn.Embedding(config.max_seq_len, config.d_model)

        # Transformer stack
        self.blocks = nn.ModuleList([
            DiTBlock(config.d_model, config.n_heads, config.ff_mult, config.dropout)
            for _ in range(config.n_layers)
        ])
        self.ln_f = nn.LayerNorm(config.d_model)

        # Dual heads
        self.vocab_head = nn.Linear(config.d_model, vocab_size, bias=False)
        self.conf_head = nn.Linear(config.d_model, 1, bias=True)

    def forward(self, token_guess_ids, noise_levels, eps_noise):
        """
        token_guess_ids: (B,L) long
        noise_levels: (B,L) float in [0,1]
        eps_noise: (B,L,D) gaussian ~ N(0,I)
        """
        B, L = token_guess_ids.shape
        dev = token_guess_ids.device

        # Embeddings of guessed tokens
        e_guess = self.tok_embed(token_guess_ids)  # (B,L,D)

        # Build corrupted embedding: e_noised = (1-α)*e_guess + α*eps
        nl = noise_levels.unsqueeze(-1)  # (B,L,1)
        e_noised = (1.0 - nl) * e_guess + nl * eps_noise  # (B,L,D)

        # Encode noise level and add (conditioning)
        noise_vec = self.noise_mlp(nl)  # (B,L,D)
        h = e_noised + noise_vec

        # Add positional embedding
        pos_ids = torch.arange(L, device=dev).unsqueeze(0).expand(B, L)
        h = h + self.pos_embed(pos_ids)

        # Transformer layers
        for blk in self.blocks:
            h = blk(h)
        h = self.ln_f(h)

        vocab_logits = self.vocab_head(h)  # (B,L,V)
        conf_pred = torch.sigmoid(self.conf_head(h)).squeeze(-1)  # (B,L) in [0,1]

        return vocab_logits, conf_pred


# ============================================================================
# CORRUPTION / TRAINING STATE SYNTHESIS
# ============================================================================

def build_corrupted_state(clean_tokens, config: ConfidenceDiffusionConfig, model: DiffusionTransformer):
    """
    Simulate an in-progress denoising state:
        - Sample noise_levels α ~ U(0,1)
        - With prob α, use <NOISE> token; with prob (1-α), use clean token
        - Build eps ~ N(0,I)
        - Compute confidence target from cosine(E[guess], E[true])

    Args:
        clean_tokens: (B,L) clean token IDs
        config: ConfidenceDiffusionConfig
        model: DiffusionTransformer

    Returns:
        token_guess_ids: (B,L) current guess
        noise_levels: (B,L) α values
        eps_noise: (B,L,D) gaussian noise
        conf_target: (B,L) target confidence
    """
    B, L = clean_tokens.shape
    dev = clean_tokens.device
    D = config.d_model

    # Per-position noise α ~ U(0,1)
    noise_levels = torch.rand(B, L, device=dev)

    # Choose current guess token IDs
    # With prob α -> guess = <NOISE>, else guess = clean
    rand_mask = torch.rand(B, L, device=dev)
    use_noise_token = (rand_mask < noise_levels)  # bool

    # Get noise token ID from model's embedding (assumes it was set)
    # We'll need to pass this from token_meta
    # For now, create a placeholder - will be set properly when called
    noise_id = 0  # Will be overridden

    noise_token_mat = torch.full_like(clean_tokens, noise_id)
    token_guess_ids = torch.where(
        use_noise_token,
        noise_token_mat,
        clean_tokens
    )

    # Gaussian eps for mixing
    eps_noise = torch.randn(B, L, D, device=dev)

    # Confidence target: cosine similarity mapped to [0,1]
    with torch.no_grad():
        e_true = model.tok_embed(clean_tokens)  # (B,L,D)
        e_guess = model.tok_embed(token_guess_ids)  # (B,L,D)
        sim = F.cosine_similarity(e_true, e_guess, dim=-1)  # [-1,1]
        conf_target = ((sim + 1.0) / 2.0).clamp(0.0, 1.0)  # -> [0,1]

    return token_guess_ids, noise_levels, eps_noise, conf_target


def build_corrupted_state_with_noise_id(clean_tokens, config: ConfidenceDiffusionConfig,
                                         model: DiffusionTransformer, noise_id: int):
    """
    Simulate corrupted state with explicit noise_id.

    This is a helper that wraps build_corrupted_state with noise_id injection.
    """
    B, L = clean_tokens.shape
    dev = clean_tokens.device
    D = config.d_model

    # Per-position noise α ~ U(0,1)
    noise_levels = torch.rand(B, L, device=dev)

    # Choose current guess token IDs
    rand_mask = torch.rand(B, L, device=dev)
    use_noise_token = (rand_mask < noise_levels)
    noise_token_mat = torch.full_like(clean_tokens, noise_id)
    token_guess_ids = torch.where(
        use_noise_token,
        noise_token_mat,
        clean_tokens
    )

    # Gaussian eps
    eps_noise = torch.randn(B, L, D, device=dev)

    # Confidence target
    with torch.no_grad():
        e_true = model.tok_embed(clean_tokens)
        e_guess = model.tok_embed(token_guess_ids)
        sim = F.cosine_similarity(e_true, e_guess, dim=-1)
        conf_target = ((sim + 1.0) / 2.0).clamp(0.0, 1.0)

    return token_guess_ids, noise_levels, eps_noise, conf_target


# ============================================================================
# TRAINING UTILITIES
# ============================================================================

def training_step(model, optimizer, clean_tokens, config: ConfidenceDiffusionConfig, token_meta: dict):
    """
    One supervised denoising step:
        - Synthesize noisy mid-state
        - Predict clean tokens + confidence
        - CE loss on tokens, MSE loss on confidence

    Args:
        model: DiffusionTransformer
        optimizer: torch optimizer
        clean_tokens: (B,L) clean token IDs
        config: ConfidenceDiffusionConfig
        token_meta: dict with special token IDs

    Returns:
        loss: total loss scalar
        ce_loss: token reconstruction loss
        mse_loss: confidence regression loss
    """
    device = clean_tokens.device
    B, L = clean_tokens.shape

    token_guess_ids, noise_levels, eps_noise, conf_target = build_corrupted_state_with_noise_id(
        clean_tokens, config, model, token_meta["noise_id"]
    )

    vocab_logits, conf_pred = model(token_guess_ids, noise_levels, eps_noise)

    not_pad = (clean_tokens != token_meta["pad_id"]).float()

    # Token reconstruction loss
    ce_loss = F.cross_entropy(
        vocab_logits.reshape(B*L, token_meta["vocab_size"]),
        clean_tokens.reshape(B*L),
        ignore_index=token_meta["pad_id"],
        reduction="none"
    ).view(B, L)
    ce_loss = (ce_loss * not_pad).sum() / not_pad.sum().clamp(min=1.0)

    # Confidence regression loss
    mse_loss = F.mse_loss(
        conf_pred, conf_target,
        reduction="none"
    )
    mse_loss = (mse_loss * not_pad).sum() / not_pad.sum().clamp(min=1.0)

    loss = ce_loss + 0.1 * mse_loss

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
    optimizer.step()

    return loss.item(), ce_loss.item(), mse_loss.item()


# ============================================================================
# SAMPLING UTILITIES - Parallel Refinement
# ============================================================================

@torch.no_grad()
def sample_block(model, config: ConfidenceDiffusionConfig, token_meta: dict, block_len: int, device=None):
    """
    Parallel refinement decode loop:
        - Maintain: token_ids (current guess), noise (per-position α level)
        - Start fully noisy: token_ids = <NOISE>, α=1 everywhere
        - Each iteration:
            1. Build noisy embeddings from token_ids + α
            2. Model predicts vocab logits + confidence
            3. token_ids <- argmax predicted tokens
            4. α <- α * (1 - confidence)  # Anneal noise
            5. Stop when α ~0 everywhere

    Args:
        model: DiffusionTransformer
        config: ConfidenceDiffusionConfig
        token_meta: dict with special token IDs
        block_len: length of sequence to generate
        device: device to run on

    Returns:
        decoded_text: str (generated text)
    """
    if device is None:
        device = next(model.parameters()).device

    D = config.d_model
    noise_id = token_meta["noise_id"]
    eos_id = token_meta["eos_id"]

    # Init state: all <NOISE>, max noise
    token_ids = torch.full(
        (1, block_len),
        noise_id,
        dtype=torch.long,
        device=device
    )
    noise = torch.ones(1, block_len, device=device)  # α=1

    eps_stop = 0.01

    for step in range(config.decode_steps):
        eps_noise = torch.randn(1, block_len, D, device=device)

        vocab_logits, conf_pred = model(token_ids, noise, eps_noise)
        probs = F.softmax(vocab_logits, dim=-1)
        new_token_ids = probs.argmax(dim=-1)  # greedy

        # Anneal noise using confidence: α_next = α * (1 - conf)
        noise = noise * (1.0 - conf_pred.clamp(0, 1))

        token_ids = new_token_ids

        # Early stop if nearly all settled
        if (noise < eps_stop).all():
            break

    out_ids = token_ids[0].tolist()

    # Truncate at EOS if exists
    if eos_id in out_ids:
        cut = out_ids.index(eos_id)
        out_ids = out_ids[:cut]

    # Need tokenizer to decode - return IDs for now
    # In practice, caller should provide tokenizer
    return out_ids


def sample_text(model, tokenizer, config: ConfidenceDiffusionConfig, token_meta: dict,
                block_len: int = None, device=None):
    """
    Sample text with tokenizer decoding.

    Args:
        model: DiffusionTransformer
        tokenizer: HuggingFace tokenizer
        config: ConfidenceDiffusionConfig
        token_meta: dict with special token IDs
        block_len: length to generate (default: max_seq_len//2)
        device: device to run on

    Returns:
        text: str (decoded text)
    """
    if block_len is None:
        block_len = config.max_seq_len // 2

    token_ids = sample_block(model, config, token_meta, block_len, device)
    text = tokenizer.decode(token_ids, skip_special_tokens=True)
    return text

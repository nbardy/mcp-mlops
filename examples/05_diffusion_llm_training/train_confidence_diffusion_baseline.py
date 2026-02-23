#!/usr/bin/env python3
"""
Diffusion LLM Baseline - Token-Gaussian Corruption

This is the reference implementation for discrete diffusion on TinyStories.
Uses per-token noise levels and Gaussian noise mixing for corruption.

Training approach:
- Corruption: e_noised = (1-noise)*E[token_guess] + noise*eps_gaussian
- Model predicts: vocab logits + confidence
- Loss: CrossEntropy (tokens) + MSE (confidence vs cosine similarity)
- Sampling: Parallel refinement with confidence-based noise annealing

Interface:
    forward(token_guess_ids, noise_levels, eps_noise) -> (vocab_logits, conf_pred)

To run:
    python train_diffusion_llm_baseline.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer


# ============================================================
# CONFIG
# ============================================================

class CFG:
    # data / tokenizer
    model_name = "gpt2"                  # for tokenizer only
    dataset_name = "roneneldan/TinyStories-1M"
    max_train_samples = 10000            # set None for full train split
    max_seq_len = 64                     # keep short for toy training
    pad_token = "<PAD>"
    bos_token = "<BOS>"
    eos_token = "<EOS>"
    noise_token = "<NOISE>"              # for initialization / corruption logic

    # model arch
    d_model = 256
    n_heads = 4
    n_layers = 4
    ff_mult = 4
    dropout = 0.0

    # training
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 16
    lr = 3e-4
    grad_clip = 1.0
    max_steps = 20000
    print_every = 50
    use_bf16 = False

    # generation
    decode_steps = 8

cfg = CFG()


# ============================================================
# TOKENIZER (+ special tokens)
# ============================================================

def build_tokenizer_and_meta(cfg: CFG):
    tok = AutoTokenizer.from_pretrained(cfg.model_name)

    add_tokens = []
    if tok.pad_token is None:
        add_tokens.append(cfg.pad_token)
    if tok.bos_token is None:
        add_tokens.append(cfg.bos_token)
    if tok.eos_token is None:
        add_tokens.append(cfg.eos_token)
    # we also add <NOISE> to vocab so model can embed it
    add_tokens.append(cfg.noise_token)

    tok.add_special_tokens({"additional_special_tokens": list(set(add_tokens))})

    # set pad/bos/eos if missing
    if tok.pad_token is None:
        tok.pad_token = cfg.pad_token
    if tok.bos_token is None:
        tok.bos_token = cfg.bos_token
    if tok.eos_token is None:
        tok.eos_token = cfg.eos_token

    pad_id   = tok.convert_tokens_to_ids(tok.pad_token)
    bos_id   = tok.convert_tokens_to_ids(tok.bos_token)
    eos_id   = tok.convert_tokens_to_ids(tok.eos_token)
    noise_id = tok.convert_tokens_to_ids(cfg.noise_token)

    meta = {
        "pad_id": pad_id,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "noise_id": noise_id,
        "vocab_size": tok.vocab_size,
    }
    return tok, meta

tokenizer, tokmeta = build_tokenizer_and_meta(cfg)

cfg.pad_id = tokmeta["pad_id"]
cfg.bos_id = tokmeta["bos_id"]
cfg.eos_id = tokmeta["eos_id"]
cfg.noise_id = tokmeta["noise_id"]
cfg.vocab_size = tokmeta["vocab_size"]


# ============================================================
# DATA
# ============================================================

def encode_story(text: str, tokenizer, cfg: CFG):
    # Manual BOS/EOS to force block boundaries and closure.
    ids = [cfg.bos_id] + tokenizer.encode(text.strip(), add_special_tokens=False) + [cfg.eos_id]
    # truncate/pad
    if len(ids) >= cfg.max_seq_len:
        ids = ids[:cfg.max_seq_len]
    else:
        ids = ids + [cfg.pad_id] * (cfg.max_seq_len - len(ids))
    return ids

class TinyStoriesDataset(Dataset):
    def __init__(self, cfg: CFG, tokenizer, split="train", max_samples=None):
        raw = load_dataset(cfg.dataset_name, split=split)
        if max_samples is not None:
            raw = raw.select(range(min(max_samples, len(raw))))
        self.samples = []
        for row in raw:
            ids = encode_story(row["text"], tokenizer, cfg)
            self.samples.append(torch.tensor(ids, dtype=torch.long))
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        return self.samples[idx]  # (L,)

def collate_batch(batch):
    return torch.stack(batch, dim=0)  # (B,L)


# ============================================================
# TRANSFORMER CORE (DiT-like denoiser)
# ============================================================

class AttentionBlock(nn.Module):
    """
    Bidirectional self-attention block with fused scaled_dot_product_attention.
    No causal mask. This is a toy DiT layer.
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
        B,L,D = x.shape
        nH = self.n_heads
        hd = self.head_dim

        qkv = self.qkv(x)             # (B,L,3D)
        q,k,v = qkv.chunk(3, dim=-1)  # (B,L,D)

        def pack(t):
            # (B,L,D) -> (B*nH,L,hd)
            return t.view(B,L,nH,hd).transpose(1,2).reshape(B*nH,L,hd)

        qh,kh,vh = pack(q), pack(k), pack(v)

        attn_out = F.scaled_dot_product_attention(
            qh, kh, vh,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False
        )  # (B*nH,L,hd)

        # merge heads back -> (B,L,D)
        attn_out = attn_out.view(B,nH,L,hd).transpose(1,2).reshape(B,L,D)
        return self.proj(attn_out)

class FeedForward(nn.Module):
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
    Pre-LN block:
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
    Diffusion-style text denoiser:
    - Input is corrupted sequence represented as:
        token_guess_ids (B,L)   <-- current guess tokens (may be <NOISE>, may be real tokens)
        noise_levels    (B,L)   <-- scalar [0,1] saying how noisy/unreliable each slot still is
        eps_noise       (B,L,D) <-- gaussian noise vectors for each slot
    - We construct a noised embedding:
        e_noised = (1-noise)*E[token_guess] + noise*eps
      and also inject a learned encoding of noise_levels.

    - Model outputs:
        vocab_logits (B,L,V)  : predicts the true clean token for each slot
        conf_pred    (B,L)    : predicted confidence [0,1] for "how done" this slot is

    Training:
        - Cross-entropy vs clean tokens
        - Confidence regression (MSE) vs target confidence ~ cosine(guess,truth)
    """
    def __init__(self, cfg: CFG):
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model

        self.tok_embed = nn.Embedding(cfg.vocab_size, cfg.d_model)

        # map scalar noise level -> vector we add to embedding
        self.noise_mlp = nn.Sequential(
            nn.Linear(1, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )

        # learned absolute positions for simplicity
        self.pos_embed = nn.Embedding(cfg.max_seq_len, cfg.d_model)

        # transformer stack
        self.blocks = nn.ModuleList([
            DiTBlock(cfg.d_model, cfg.n_heads, cfg.ff_mult, cfg.dropout)
            for _ in range(cfg.n_layers)
        ])
        self.ln_f = nn.LayerNorm(cfg.d_model)

        # heads
        self.vocab_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.conf_head  = nn.Linear(cfg.d_model, 1, bias=True)

    def forward(self, token_guess_ids, noise_levels, eps_noise):
        """
        token_guess_ids : (B,L) long
        noise_levels    : (B,L) float in [0,1]
        eps_noise       : (B,L,D) gaussian ~ N(0,I)
        """
        B,L = token_guess_ids.shape
        D = self.cfg.d_model
        dev = token_guess_ids.device

        # embeddings of the guessed tokens (these might be <NOISE> token or real vocab tokens)
        e_guess = self.tok_embed(token_guess_ids)  # (B,L,D)

        # build corrupted embedding:
        # e_noised = (1-noise)*e_guess + noise*eps
        nl = noise_levels.unsqueeze(-1)            # (B,L,1)
        e_noised = (1.0 - nl)*e_guess + nl*eps_noise  # (B,L,D)

        # encode noise level itself and add (conditioning)
        noise_vec = self.noise_mlp(nl)             # (B,L,D)
        h = e_noised + noise_vec                   # (B,L,D)

        # add positional embedding
        pos_ids = torch.arange(L, device=dev).unsqueeze(0).expand(B,L)
        h = h + self.pos_embed(pos_ids)

        # transformer layers
        for blk in self.blocks:
            h = blk(h)
        h = self.ln_f(h)                           # (B,L,D)

        vocab_logits = self.vocab_head(h)          # (B,L,V)
        conf_pred = torch.sigmoid(
            self.conf_head(h)
        ).squeeze(-1)                              # (B,L) in [0,1]

        return vocab_logits, conf_pred


# ============================================================
# CORRUPTION / TRAIN TARGETS
# ============================================================

def build_corrupted_state(clean_tokens, cfg: CFG, model: DiffusionTransformer):
    """
    Simulate an in-progress denoising state:
      - Sample noise_levels in [0,1]
      - With prob noise, choose <NOISE> token as guess; with prob (1-noise), choose the clean token
      - Build eps ~ N(0,I)
      - Build confidence target from cosine similarity of guess vs true embedding
    """
    B,L = clean_tokens.shape
    dev = clean_tokens.device
    D = cfg.d_model

    # per-position noise ~ U(0,1)
    noise_levels = torch.rand(B,L, device=dev)  # (B,L)

    # choose "current guess" token_ids
    # with prob noise[i] -> guess = <NOISE>
    # else guess = the clean token
    rand_mask = torch.rand(B,L, device=dev)
    use_noise_token = (rand_mask < noise_levels)  # bool
    noise_token_mat = torch.full_like(clean_tokens, cfg.noise_id)
    token_guess_ids = torch.where(
        use_noise_token,
        noise_token_mat,
        clean_tokens
    )  # (B,L)

    # gaussian eps for mixing
    eps_noise = torch.randn(B,L,D, device=dev)     # (B,L,D)

    # confidence target: how "close" guess is to truth
    # we use cosine_similarity( Emb[guess], Emb[true] ), mapped to [0,1]
    with torch.no_grad():
        e_true  = model.tok_embed(clean_tokens)      # (B,L,D)
        e_guess = model.tok_embed(token_guess_ids)   # (B,L,D)
        sim = F.cosine_similarity(e_true, e_guess, dim=-1)   # [-1,1]
        conf_target = ((sim + 1.0) / 2.0).clamp(0.0, 1.0)    # -> [0,1]

    return token_guess_ids, noise_levels, eps_noise, conf_target


def training_step(model, optimizer, clean_tokens, cfg: CFG):
    """
    One supervised denoising step:
    - synthesize noisy mid-state
    - predict clean tokens + confidence
    - CE loss on tokens, MSE loss on confidence
    """
    clean_tokens = clean_tokens.to(cfg.device)

    token_guess_ids, noise_levels, eps_noise, conf_target = build_corrupted_state(
        clean_tokens, cfg, model
    )

    vocab_logits, conf_pred = model(token_guess_ids, noise_levels, eps_noise)

    B,L = clean_tokens.shape
    not_pad = (clean_tokens != cfg.pad_id).float()

    # token reconstruction loss
    ce_loss = F.cross_entropy(
        vocab_logits.reshape(B*L, cfg.vocab_size),
        clean_tokens.reshape(B*L),
        ignore_index=cfg.pad_id,
        reduction="none"
    ).view(B,L)
    ce_loss = (ce_loss * not_pad).sum() / not_pad.sum().clamp(min=1.0)

    # confidence regression loss
    mse_loss = F.mse_loss(
        conf_pred, conf_target,
        reduction="none"
    )
    mse_loss = (mse_loss * not_pad).sum() / not_pad.sum().clamp(min=1.0)

    loss = ce_loss + 0.1*mse_loss

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    optimizer.step()

    return loss.item(), ce_loss.item(), mse_loss.item()


# ============================================================
# INFERENCE / PARALLEL REFINEMENT SAMPLER
# ============================================================

@torch.no_grad()
def sample_block(model, cfg: CFG, block_len: int):
    """
    Parallel refinement decode loop:
    - We maintain:
        token_ids : current guess tokens
        noise     : per-position noise level in [0,1]
    - Start fully noisy: token_ids = <NOISE>, noise=1 everywhere
    - Each iteration:
        1. Build noisy embeddings from token_ids + noise
        2. Model predicts vocab logits + confidence
        3. token_ids <- argmax predicted tokens
        4. noise <- noise * (1 - confidence)
        5. Stop when everything ~0 noise
    """
    dev = cfg.device
    D = cfg.d_model

    # init state
    token_ids = torch.full(
        (1,block_len),
        cfg.noise_id,
        dtype=torch.long,
        device=dev
    )  # all <NOISE>
    noise = torch.ones(1,block_len, device=dev)  # all max noise

    eps_stop = 0.01

    for step in range(cfg.decode_steps):
        eps_noise = torch.randn(1,block_len,D, device=dev)

        vocab_logits, conf_pred = model(token_ids, noise, eps_noise)
        probs = F.softmax(vocab_logits, dim=-1)
        new_token_ids = probs.argmax(dim=-1)  # greedy

        # anneal noise using confidence
        # noise_next = noise * (1 - conf)
        noise = noise * (1.0 - conf_pred.clamp(0,1))

        token_ids = new_token_ids

        # early stop if nearly all settled
        if (noise < eps_stop).all():
            break

    out_ids = token_ids[0].tolist()
    # truncate at EOS if exists
    if cfg.eos_id in out_ids:
        cut = out_ids.index(cfg.eos_id)
        out_ids = out_ids[:cut]

    text = tokenizer.decode(out_ids, skip_special_tokens=True)
    return text


# ============================================================
# TRAIN LOOP
# ============================================================

def train(cfg: CFG):
    dataset = TinyStoriesDataset(cfg, tokenizer, split="train", max_samples=cfg.max_train_samples)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=True,
        collate_fn=collate_batch
    )

    model = DiffusionTransformer(cfg).to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    step = 0
    for epoch in range(10**9):  # manual stop by step count
        for clean_tokens in loader:
            loss, ce_loss, mse_loss = training_step(model, optimizer, clean_tokens, cfg)

            if step % cfg.print_every == 0:
                print(f"[step {step}] loss={loss:.4f} ce={ce_loss:.4f} mse={mse_loss:.4f}")
                # quick sample generation
                gen = sample_block(model, cfg, block_len=cfg.max_seq_len//2)
                print(">>> SAMPLE:", gen[:200].replace("\n"," "))

            step += 1
            if step >= cfg.max_steps:
                torch.save(model.state_dict(), "ldm_tokengauss_tinystories.pt")
                print("saved ldm_tokengauss_tinystories.pt")
                return


if __name__ == "__main__":
    train(cfg)

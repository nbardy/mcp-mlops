import os, math, random
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM


# ============================================================
# CONFIG
# ============================================================

class CFG:
    # --- data ---
    dataset_name = "roneneldan/TinyStories-1M"
    split = "train"
    max_train_samples = 10000        # None for full train split
    max_seq_len = 256                # total sequence len (past_ctx + block padded)
    block_size_tokens = 32           # size of the diffusion block we denoise in parallel

    # --- diffusion schedule ---
    diff_T = 10                      # number of diffusion steps (t in [0..T-1])
    min_mask_prob = 0.05             # corruption prob at t=0-ish (lightly masked)
    max_mask_prob = 0.6              # corruption prob at t=T-1-ish (heavily masked)

    # --- pretrained init ---
    pretrained_model_name = "Qwen/Qwen1.5-1.8B"  # replace w/ actual HF ID
    # You will likely want a smaller model for experimentation first.

    # --- training ---
    batch_size = 8                   # Qwen-ish is big; keep batch small
    lr = 3e-5                        # low LR; we are finetuning, not training from scratch
    max_steps = 20000
    print_every = 50
    grad_clip = 1.0
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = True

    # --- special tokens ---
    mask_token = "<MASK>"
    pad_token  = "<PAD>"
    bos_token  = "<BOS>"
    eos_token  = "<EOS>"

    # --- generation ---
    # At inference we iteratively denoise a fresh block using T steps.
    # After a block is finalized, you'd append it to context and continue. (Not fully shown.)
    greedy_decode = True

cfg = CFG()


# ============================================================
# TOKENIZER
# ============================================================

def build_tokenizer_and_resize(cfg: CFG):
    tok = AutoTokenizer.from_pretrained(cfg.pretrained_model_name, use_fast=True)

    add_tokens = []
    if tok.pad_token is None:
        add_tokens.append(cfg.pad_token)
    if tok.bos_token is None:
        add_tokens.append(cfg.bos_token)
    if tok.eos_token is None:
        add_tokens.append(cfg.eos_token)
    # diffusion absorbing token
    add_tokens.append(cfg.mask_token)

    tok.add_special_tokens({"additional_special_tokens": list(set(add_tokens))})

    if tok.pad_token is None:
        tok.pad_token = cfg.pad_token
    if tok.bos_token is None:
        tok.bos_token = cfg.bos_token
    if tok.eos_token is None:
        tok.eos_token = cfg.eos_token

    pad_id  = tok.convert_tokens_to_ids(tok.pad_token)
    bos_id  = tok.convert_tokens_to_ids(tok.bos_token)
    eos_id  = tok.convert_tokens_to_ids(tok.eos_token)
    mask_id = tok.convert_tokens_to_ids(cfg.mask_token)

    meta = {
        "pad_id":  pad_id,
        "bos_id":  bos_id,
        "eos_id":  eos_id,
        "mask_id": mask_id,
        "vocab_size": tok.vocab_size,
    }
    return tok, meta

tokenizer, tokmeta = build_tokenizer_and_resize(cfg)
cfg.pad_id   = tokmeta["pad_id"]
cfg.bos_id   = tokmeta["bos_id"]
cfg.eos_id   = tokmeta["eos_id"]
cfg.mask_id  = tokmeta["mask_id"]
cfg.vocab_size = tokmeta["vocab_size"]


# ============================================================
# DATASET
# ============================================================

def encode_story(text: str, tokenizer, cfg: CFG):
    # prepend BOS / append EOS
    ids = [cfg.bos_id] + tokenizer.encode(text.strip(), add_special_tokens=False) + [cfg.eos_id]
    # truncate/pad to max_seq_len
    if len(ids) >= cfg.max_seq_len:
        ids = ids[:cfg.max_seq_len]
    else:
        ids = ids + [cfg.pad_id]*(cfg.max_seq_len - len(ids))
    return ids

class TinyStoriesBlockDataset(Dataset):
    """
    Each item returns:
      past_ctx_ids: (Pmax,)
      curr_blk_ids: (Bsz,) clean block
    We build these so that:
      - The story text is padded/truncated to cfg.max_seq_len
      - We pick a random aligned block of size block_size_tokens from within it.
      - The prefix up to that block boundary is "past context".
    """
    def __init__(self, cfg: CFG, tokenizer, split="train", max_samples=None):
        self.cfg = cfg
        raw = load_dataset(cfg.dataset_name, split=split)
        if max_samples is not None:
            raw = raw.select(range(min(max_samples, len(raw))))

        self.samples = []
        for row in raw:
            ids = encode_story(row["text"], tokenizer, cfg)
            self.samples.append(torch.tensor(ids, dtype=torch.long))
        self.L = cfg.max_seq_len
        self.block = cfg.block_size_tokens

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x = self.samples[idx]              # (L,)
        # choose a random block boundary aligned to block_size_tokens
        max_start = self.L - self.block
        starts = list(range(0, max_start+1, self.block))
        start = random.choice(starts)

        past_ctx = x[:start]                          # (P,)
        curr_blk = x[start:start+self.block]          # (Bsz,)
        return past_ctx, curr_blk

def collate_batch(batch, pad_id:int):
    past_list = [b[0] for b in batch]
    blk_list  = [b[1] for b in batch]

    B = len(batch)
    Pmax = max(p.shape[0] for p in past_list)
    Bsz = blk_list[0].shape[0]

    past_ctx_batch = torch.full((B,Pmax), pad_id, dtype=torch.long)
    for i,p in enumerate(past_list):
        past_ctx_batch[i, :p.shape[0]] = p

    curr_blk_batch = torch.stack(blk_list, dim=0)     # (B,Bsz)
    return past_ctx_batch, curr_blk_batch


# ============================================================
# DIFFUSION SCHEDULE
# ============================================================

def get_mask_schedule(cfg: CFG, device):
    # simple linear schedule from min_mask_prob -> max_mask_prob across T steps
    probs = torch.linspace(cfg.min_mask_prob, cfg.max_mask_prob, steps=cfg.diff_T, device=device)
    return probs  # (T,)

def corrupt_block_discrete(curr_blk_clean: torch.Tensor,
                           t_idx: torch.Tensor,
                           mask_probs: torch.Tensor,
                           mask_id: int):
    """
    Classic discrete diffusion corruption:
      For timestep index t_idx[b], we mask tokens in that sample's block
      with probability mask_probs[t] independently.
    Inputs:
      curr_blk_clean: (B,Bsz) clean block tokens
      t_idx:          (B,) timestep index per sample
      mask_probs:     (T,) mask prob per timestep
    Returns:
      curr_corrupt: (B,Bsz) where masked tokens replaced w/ mask_id
      corrupt_mask: (B,Bsz) bool True where we actually masked
    """
    B,Bsz = curr_blk_clean.shape
    device = curr_blk_clean.device

    # gather mask prob per batch elem
    p = mask_probs[t_idx]                   # (B,)
    p = p.unsqueeze(1).expand(B,Bsz)        # (B,Bsz)

    rand = torch.rand_like(curr_blk_clean, dtype=torch.float32)
    corrupt_mask = rand < p                 # True = we corrupt that slot
    curr_corrupt = torch.where(
        corrupt_mask,
        torch.full_like(curr_blk_clean, mask_id),
        curr_blk_clean
    )
    return curr_corrupt, corrupt_mask


# ============================================================
# QWEN LAYER ADAPTERS
# ============================================================

class QwenAttentionAdapter(nn.Module):
    """
    Adapt one Qwen attention layer to:
    - accept our custom block mask (block diffusion mask)
    - apply rotary to q,k if available
    We assume layer.self_attn has q_proj/k_proj/v_proj/o_proj.
    """
    def __init__(self, qwen_attn, n_heads, head_dim, attn_dropout=0.0):
        super().__init__()
        self.n_heads  = n_heads
        self.head_dim = head_dim
        self.q_proj   = qwen_attn.q_proj
        self.k_proj   = qwen_attn.k_proj
        self.v_proj   = qwen_attn.v_proj
        self.o_proj   = qwen_attn.o_proj
        self.dropout  = attn_dropout
        self.rotary_emb = getattr(qwen_attn, "rotary_emb", None)

    def apply_rope(self, q, k, position_ids):
        if self.rotary_emb is not None:
            # many Qwen impls expose rotary_emb as a callable that applies rotation in-place
            return self.rotary_emb(q, k, position_ids)
        else:
            # fallback no-op
            return q, k

    def forward(self, x, attn_mask_bool, position_ids):
        """
        x: (B,L,D)
        attn_mask_bool: (B,L,L) bool. True = allow attend, False = block
        position_ids: (B,L) positional indices for RoPE
        """
        B,L,D = x.shape
        nH = self.n_heads
        hd = self.head_dim

        q = self.q_proj(x)  # (B,L,nH*hd)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # shape -> (B,nH,L,hd)
        def split_heads(t):
            return t.view(B,L,nH,hd).transpose(1,2)

        q = split_heads(q)
        k = split_heads(k)
        v = split_heads(v)

        # apply rotary embedding to q,k if provided
        q, k = self.apply_rope(q, k, position_ids)  # still (B,nH,L,hd)

        # merge batch+heads so we can call SDPA
        qh = q.reshape(B*nH, L, hd)
        kh = k.reshape(B*nH, L, hd)
        vh = v.reshape(B*nH, L, hd)

        # broadcast mask -> (B*nH,L,L)
        full_mask = attn_mask_bool.unsqueeze(1).expand(B,nH,L,L)
        full_mask = full_mask.reshape(B*nH, L, L)

        attn_out = F.scaled_dot_product_attention(
            qh, kh, vh,
            attn_mask=full_mask,                    # bool mask
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False
        )  # (B*nH,L,hd)

        # un-merge heads
        attn_out = attn_out.view(B,nH,L,hd).transpose(1,2).reshape(B,L,D)

        out = self.o_proj(attn_out)  # (B,L,D)
        return out


class QwenMLPAdapter(nn.Module):
    """
    Gated MLP from Qwen block.
    Typical form: silu(gate_proj(x)) * up_proj(x) -> down_proj
    """
    def __init__(self, qwen_mlp):
        super().__init__()
        self.gate_proj = qwen_mlp.gate_proj
        self.up_proj   = qwen_mlp.up_proj
        self.down_proj = qwen_mlp.down_proj
        self.act = nn.SiLU()

    def forward(self, x):
        hidden = self.act(self.gate_proj(x)) * self.up_proj(x)
        return self.down_proj(hidden)


class DiffusionBlock(nn.Module):
    """
    One transformer block in the diffusion LM.
    We're reusing Qwen block weights:
      - input_layernorm
      - self_attn -> QwenAttentionAdapter
      - post_attention_layernorm
      - mlp -> QwenMLPAdapter
    """
    def __init__(self, qwen_block, n_heads, head_dim, attn_dropout=0.0):
        super().__init__()
        # norms
        self.ln1 = qwen_block.input_layernorm
        self.ln2 = qwen_block.post_attention_layernorm

        # attention
        self.attn = QwenAttentionAdapter(
            qwen_block.self_attn,
            n_heads=n_heads,
            head_dim=head_dim,
            attn_dropout=attn_dropout,
        )

        # mlp
        self.mlp  = QwenMLPAdapter(qwen_block.mlp)

    def forward(self, x, attn_mask_bool, position_ids):
        x = x + self.attn(self.ln1(x), attn_mask_bool, position_ids)
        x = x + self.mlp(self.ln2(x))
        return x


# ============================================================
# BLOCK DIFFUSION WRAPPER AROUND QWEN
# ============================================================

class BlockDiffusionWrapper(nn.Module):
    """
    Wraps a Qwen-like causal LM into a block diffusion denoiser:

    Inputs:
      past_ctx_ids      (B,Pmax)
      curr_blk_corrupt  (B,Bsz)  <-- block tokens after discrete corruption (<MASK> where hidden)
      t_idx             (B,)     <-- diffusion timestep index (0..T-1)

    Behavior:
      1. Build attention mask:
         - Past context tokens: causal among themselves, cannot see future block.
         - Current block tokens: can see all past context AND are fully bidirectional within the block.
      2. Embed tokens (shared token embedding from Qwen).
      3. Add timestep conditioning t_embed[t_idx] to EVERY position.
      4. Run adapted Qwen layers with our mask.
      5. Predict logits ONLY for the current block span.

    Loss will be computed only where we actually masked tokens inside the block.
    """

    def __init__(self, cfg: CFG, qwen_model):
        super().__init__()
        self.cfg = cfg

        hidden_size = qwen_model.config.hidden_size
        n_heads     = qwen_model.config.num_attention_heads
        head_dim    = hidden_size // n_heads

        self.hidden_size = hidden_size
        self.n_heads     = n_heads
        self.head_dim    = head_dim

        # shared embedding + final norm + lm_head are reused
        self.tok_embed = qwen_model.model.embed_tokens  # (vocab, D)
        self.lm_head   = qwen_model.lm_head             # (D -> vocab)
        self.final_norm = qwen_model.model.norm

        # timestep embedding for diffusion step
        self.t_embed = nn.Embedding(cfg.diff_T, hidden_size)
        self.t_proj  = nn.Linear(hidden_size, hidden_size)
        self.t_act   = nn.SiLU()

        # adapted blocks
        self.blocks = nn.ModuleList([
            DiffusionBlock(layer, n_heads, head_dim, attn_dropout=0.0)
            for layer in qwen_model.model.layers
        ])

        self.pad_id   = cfg.pad_id
        self.mask_id  = cfg.mask_id

    @torch.no_grad()
    def init_new_special_tokens(self, old_vocab_size, new_vocab_size):
        # if we extended vocab (added <MASK>, <PAD>, etc.), init new rows
        if new_vocab_size > old_vocab_size:
            nn.init.normal_(self.tok_embed.weight[old_vocab_size:], mean=0.0, std=0.02)
            nn.init.normal_(self.lm_head.weight[old_vocab_size:], mean=0.0, std=0.02)

    def build_block_mask(self, past_ctx_ids, block_size):
        """
        Build block diffusion attention mask per sample.
        For each batch element i:
          let P_i = effective past_ctx length (ignoring pad_id at end)
          block positions are [P_i .. P_i+Bsz-1]

          - Past rows [0..P_i-1]:
              can attend causally <= their position
              cannot attend into the block
          - Block rows [P_i..P_i+Bsz-1]:
              can attend EVERYWHERE in [0..P_i+Bsz-1] (so full bidir in block + read prefix)
        We'll pad to Lmax across batch. Returns:
          attn_mask_bool: (B,Lmax,Lmax) bool
          past_lens:      (B,)
          full_lens:      (B,)
          Lmax:           int
        """
        B, Pmax = past_ctx_ids.shape
        device = past_ctx_ids.device
        Bsz = block_size

        # figure per-sample effective past length (stop at last non-pad)
        past_lens = []
        for i in range(B):
            row = past_ctx_ids[i]
            nz  = (row != self.pad_id).nonzero(as_tuple=False)
            if nz.numel() == 0:
                P_i = 0
            else:
                P_i = nz[-1].item() + 1
            past_lens.append(P_i)
        past_lens = torch.tensor(past_lens, device=device, dtype=torch.long)  # (B,)
        full_lens = past_lens + Bsz
        Lmax = int(full_lens.max().item())

        mask = torch.zeros(B, Lmax, Lmax, dtype=torch.bool, device=device)

        for i in range(B):
            P_i = int(past_lens[i].item())
            L_i = int(full_lens[i].item())

            # prefix causal
            for r in range(P_i):
                mask[i, r, :r+1] = True
            # block tokens can see everything in prefix+block
            mask[i, P_i:L_i, :L_i] = True
            # but prefix rows cannot see forward into block
            mask[i, :P_i, P_i:L_i] = False

        return mask, past_lens, full_lens, Lmax

    def forward(self,
                past_ctx_ids: torch.Tensor,   # (B,Pmax)
                curr_blk_corrupt: torch.Tensor,  # (B,Bsz)
                t_idx: torch.Tensor            # (B,)
               ):
        """
        Returns logits (B,Bsz,V) for current block positions only.
        """

        device = past_ctx_ids.device
        B,Pmax = past_ctx_ids.shape
        _,Bsz  = curr_blk_corrupt.shape

        attn_mask_bool, past_lens, full_lens, Lmax = self.build_block_mask(
            past_ctx_ids, Bsz
        )

        # concat prefix + corrupted block into a single sequence per sample
        full_batch = torch.full((B,Lmax), self.pad_id, dtype=torch.long, device=device)
        for i in range(B):
            P_i = past_lens[i].item()
            L_i = full_lens[i].item()
            full_batch[i, :P_i] = past_ctx_ids[i, :P_i]
            full_batch[i, P_i:L_i] = curr_blk_corrupt[i, :]

        # position ids for rotary
        pos_ids = torch.zeros((B,Lmax), dtype=torch.long, device=device)
        for i in range(B):
            L_i = full_lens[i].item()
            pos_ids[i, :L_i] = torch.arange(L_i, device=device)

        # token embeddings
        h = self.tok_embed(full_batch)  # (B,Lmax,D)

        # timestep conditioning (global t_idx per sample, broadcast over length)
        t_e = self.t_embed(t_idx)       # (B,D)
        t_e = self.t_act(self.t_proj(t_e))  # (B,D)
        t_e = t_e.unsqueeze(1).expand(B,Lmax,self.hidden_size)
        h = h + t_e

        # transformer stack with our attention mask
        for blk in self.blocks:
            h = blk(h, attn_mask_bool, pos_ids)

        # final norm
        h = self.final_norm(h)  # (B,Lmax,D)

        # slice block span and project to vocab
        logits_block = torch.zeros(
            B, Bsz, self.tok_embed.weight.shape[0],
            device=device,
            dtype=h.dtype
        )

        for i in range(B):
            P_i = past_lens[i].item()
            block_slice = h[i, P_i:P_i+Bsz, :]          # (Bsz,D)
            logits_block[i] = self.lm_head(block_slice) # (Bsz,V)

        return logits_block  # (B,Bsz,V)


# ============================================================
# TRAIN STEP
# ============================================================

def diffusion_loss_step(
    model: BlockDiffusionWrapper,
    past_ctx_ids: torch.Tensor,     # (B,Pmax)
    curr_blk_clean: torch.Tensor,   # (B,Bsz)
    mask_probs: torch.Tensor,       # (T,)
    cfg: CFG
):
    """
    1. Sample timestep t for each sample in batch
    2. Corrupt curr_blk_clean at that t -> curr_blk_corrupt
    3. Model predicts logits for entire block span
    4. CE loss on ONLY the masked tokens for each sample
    """
    device = past_ctx_ids.device
    B,Bsz  = curr_blk_clean.shape

    # sample t_idx in [0, diff_T)
    t_idx = torch.randint(
        low=0, high=cfg.diff_T,
        size=(B,),
        device=device
    )

    curr_blk_corrupt, corrupt_mask = corrupt_block_discrete(
        curr_blk_clean,
        t_idx,
        mask_probs,
        cfg.mask_id
    )  # (B,Bsz),(B,Bsz bool)

    logits = model(past_ctx_ids, curr_blk_corrupt, t_idx)  # (B,Bsz,V)

    ce = F.cross_entropy(
        logits.view(B*Bsz, cfg.vocab_size),
        curr_blk_clean.view(B*Bsz),
        ignore_index=cfg.pad_id,
        reduction="none"
    ).view(B,Bsz)

    # Only score positions we actually masked
    mask_float = corrupt_mask.float()
    denom = mask_float.sum().clamp(min=1.0)
    loss = (ce * mask_float).sum() / denom

    return loss


# ============================================================
# TRAIN LOOP
# ============================================================

def train(cfg: CFG):
    # 1. load base Qwen model
    base_model = AutoModelForCausalLM.from_pretrained(
        cfg.pretrained_model_name,
        torch_dtype=torch.bfloat16 if cfg.use_bf16 else torch.float16,
        low_cpu_mem_usage=True
    )

    old_vocab_size = base_model.config.vocab_size
    # we added new specials (<MASK>, maybe <PAD>, etc.) to tokenizer, so resize embeddings
    base_model.resize_token_embeddings(cfg.vocab_size)

    # wrap as block diffusion model
    diffusion_model = BlockDiffusionWrapper(cfg, base_model).to(cfg.device)
    diffusion_model.init_new_special_tokens(old_vocab_size, cfg.vocab_size)

    # 2. dataset / loader
    ds = TinyStoriesBlockDataset(cfg, tokenizer, split=cfg.split, max_samples=cfg.max_train_samples)
    dl = DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=True,
        collate_fn=lambda batch: collate_batch(batch, cfg.pad_id)
    )

    # 3. optimizer
    opt = torch.optim.AdamW(diffusion_model.parameters(), lr=cfg.lr)

    # 4. mask schedule
    mask_probs = get_mask_schedule(cfg, cfg.device)  # (T,)

    # 5. AMP
    amp_dtype = torch.bfloat16 if cfg.use_bf16 else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.use_bf16)

    step_idx = 0
    diffusion_model.train()

    while step_idx < cfg.max_steps:
        for past_ctx_ids, curr_blk_clean in dl:
            past_ctx_ids   = past_ctx_ids.to(cfg.device)
            curr_blk_clean = curr_blk_clean.to(cfg.device)

            with torch.cuda.amp.autocast(enabled=cfg.use_bf16, dtype=amp_dtype):
                loss = diffusion_loss_step(
                    diffusion_model,
                    past_ctx_ids,
                    curr_blk_clean,
                    mask_probs,
                    cfg
                )

            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(diffusion_model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)

            if step_idx % cfg.print_every == 0:
                print(f"[step {step_idx}] loss={loss.item():.4f}")
                # we could also run a tiny sample here by iterative fill; omitted for clarity

            step_idx += 1
            if step_idx >= cfg.max_steps:
                break

    print("training complete.")

    os.makedirs("checkpoints", exist_ok=True)
    torch.save({
        "model_state_dict": diffusion_model.state_dict(),
        "cfg": vars(cfg),
        "tokenizer_name": getattr(tokenizer, "name_or_path", "custom"),
        "pretrained_model_name": cfg.pretrained_model_name,
    }, "checkpoints/block_diffusion_baseline_qwen.pt")
    print("saved to checkpoints/block_diffusion_baseline_qwen.pt")


# ============================================================
# INFERENCE SAMPLER (BLOCK-LEVEL)
# ============================================================

@torch.no_grad()
def sample_block(diffusion_model: BlockDiffusionWrapper,
                 cfg: CFG,
                 past_ctx_ids: torch.Tensor,
                 block_len: int):
    """
    Block-level iterative fill, following baseline masked diffusion decoding:
      Input:
        past_ctx_ids: (1,P) prefix context (already generated text)
        block_len:    size of new block to generate
      Returns:
        sampled_block: (1,block_len) token ids

    Algorithm:
      1. init curr_blk = [<MASK>] * block_len
      2. for t in reversed(range(T)):
           - run model at timestep t
           - get logits -> pick tokens for currently-masked positions
           - fill them in
         end
      3. return the filled block

    Note:
      This is greedy fill. More advanced samplers do planner-style selective fills
      or temperature / nucleus sampling.
    """
    device = cfg.device
    T = cfg.diff_T

    # Start fully masked
    curr_blk = torch.full(
        (1, block_len),
        cfg.mask_id,
        dtype=torch.long,
        device=device
    )

    # We'll fill iteratively from high t -> low t
    for t in reversed(range(T)):
        t_idx = torch.full((1,), t, dtype=torch.long, device=device)

        logits_block = diffusion_model(past_ctx_ids.to(device), curr_blk, t_idx)
        # logits_block: (1,Bsz,V)

        probs = F.softmax(logits_block, dim=-1)  # (1,Bsz,V)
        if cfg.greedy_decode:
            new_tokens = probs.argmax(dim=-1)    # (1,Bsz)
        else:
            # sample multinomial per position
            new_tokens = torch.multinomial(
                probs[0], num_samples=1
            ).squeeze(-1).unsqueeze(0)

        # Fill only positions that are still <MASK>
        still_masked = (curr_blk == cfg.mask_id)
        curr_blk = torch.where(still_masked, new_tokens, curr_blk)

    return curr_blk  # (1,block_len)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    train(cfg)

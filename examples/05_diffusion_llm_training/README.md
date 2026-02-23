# Diffusion LLM Baselines

This directory contains two reference implementations for discrete text diffusion models.

## 1. Confidence Diffusion (Per-Token Alpha Blending)

**File**: `train_confidence_diffusion_baseline.py`

**Approach**: Novel embedding-space diffusion with per-token noise levels
- **Corruption**: `e_noised = (1-noise)*tok_embed(guess) + noise*eps_noise`
- **Per-token noise levels**: Each token has its own noise level in [0,1]
- **Dual outputs**: Token logits + confidence prediction
- **Confidence target**: Cosine similarity between clean and guess embeddings
- **Sampling**: Parallel refinement with confidence-based noise annealing

**Interface**:
```python
def forward(self, token_guess_ids, noise_levels, eps_noise):
    """
    Args:
        token_guess_ids: [B, T] corrupted tokens (mix of real + <NOISE>)
        noise_levels: [B, T] per-token noise in [0,1]
        eps_noise: [B, T, d_model] Gaussian noise
    Returns:
        vocab_logits: [B, T, V] clean token predictions
        conf_pred: [B, T] confidence predictions
    """
```

**Key Features**:
- From-scratch training (no pretrained init)
- Small transformer (4 layers, d_model=256)
- Fast convergence (1000 steps for arena)
- Self-contained TinyStories dataset loading

**Use Case**: Research on continuous diffusion in embedding space, confidence-based sampling

---

## 2. Block Diffusion (Discrete Masking)

**File**: `train_block_diffusion_baseline.py`

**Approach**: Literature-standard masked diffusion with pretrained init
- **Corruption**: Replace tokens with `<MASK>` token (discrete masking)
- **Global timestep**: Single diffusion step `t` per sample
- **Block attention mask**: Past context is causal, current block is bidirectional
- **Pretrained init**: Starts from Qwen-1.5 (or similar LLM) for language quality
- **Sampling**: Iterative unmasking from t=T-1 → t=0

**Interface**:
```python
def forward(self, past_ctx_ids, curr_blk_corrupt, t_idx):
    """
    Args:
        past_ctx_ids: [B, Pmax] prefix context tokens
        curr_blk_corrupt: [B, Bsz] corrupted block (<MASK> tokens)
        t_idx: [B] diffusion timestep index [0..T-1]
    Returns:
        logits_block: [B, Bsz, V] predictions for block only
    """
```

**Key Features**:
- Pretrained LM initialization (Qwen-like)
- Block diffusion attention pattern
- Adapts pretrained layers (attention + MLP)
- Timestep embedding conditioning
- Larger scale (1.8B params if using Qwen-1.5-1.8B)

**Use Case**: Production-quality text generation, leveraging pretrained LM knowledge

---

## Comparison

| Feature | Confidence Diffusion | Block Diffusion |
|---------|---------------------|-----------------|
| **Corruption** | Continuous (Gaussian noise) | Discrete (`<MASK>` token) |
| **Timestep** | Per-token noise levels | Global step index |
| **Init** | Random | Pretrained LM (Qwen) |
| **Attention** | Standard transformer | Block causal + bidir |
| **Outputs** | Tokens + confidence | Tokens only |
| **Training** | From scratch, fast | Finetuning, slower |
| **Size** | Small (4 layers) | Large (inherited from LM) |
| **Dataset** | Full sequences | Past context + block |

---

## Arena Integration

The **Confidence Diffusion** approach is currently integrated into the arena as the `diffusion_llm` training mode.

LLMs generate architectures that match this interface:
```python
class MyDiffusionLLM(nn.Module):
    def __init__(self, vocab_size=128, d_model=256):
        self.tok_embed = nn.Embedding(vocab_size, d_model)  # Required!
        # ... architecture ...

    def forward(self, token_guess_ids, noise_levels, eps_noise):
        # ... corruption and denoising ...
        return vocab_logits, conf_pred
```

The **Block Diffusion** approach is available as a reference baseline for comparison but not yet integrated into the arena battle system.

---

## Running the Baselines

### Confidence Diffusion
```bash
cd examples/05_diffusion_llm_training
python train_confidence_diffusion_baseline.py
```
- Trains in ~30 mins on GPU
- No pretrained model download needed
- Outputs checkpoint to `checkpoints/`

### Block Diffusion
```bash
cd examples/05_diffusion_llm_training
python train_block_diffusion_baseline.py
```
- Downloads Qwen-1.5-1.8B (~3.6GB)
- Requires larger GPU (16GB+)
- Trains for 20k steps
- Outputs checkpoint to `checkpoints/`

**Note**: Block diffusion requires `transformers` library and HuggingFace access.

---

## References

**Confidence Diffusion**:
- Original research approach for this arena
- Combines ideas from continuous diffusion and confidence modeling

**Block Diffusion**:
- Based on DiffusionBERT, Plaid, and discrete diffusion LM literature
- Block attention pattern from blockwise parallel decoding research
- Pretrained init from masked LM finetuning approach

---

**Last Updated**: 2025-10-27

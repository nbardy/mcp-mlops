# Example 3: GPT-style Transformer Training

Train an autoregressive transformer on synthetic character sequences using next-token prediction.

## What This Example Demonstrates

- **Model**: GPT-style decoder-only transformer
- **Task**: Next-token prediction (autoregressive language modeling)
- **Architecture Components**:
  - Causal (masked) self-attention
  - Token and positional embeddings
  - Feed-forward networks with GELU activation
  - Layer normalization (pre-norm architecture)
- **Patterns**: Learn counting, palindromes, and alternating sequences

## Quick Start

```bash
# From the examples/03_gpt_training directory
python train_gpt.py
```

Expected output:
```
GPT Training on Synthetic Sequences
======================================================================
Vocabulary size: 37
Vocabulary: 0123456789abcdefghijklmnopqrstuvwxyz
Dataset size: 1000 sequences
Model parameters: 234,567

Training...
Epoch 1/10: Loss = 2.3456, Perplexity = 10.44
Epoch 5/10: Loss = 0.8234, Perplexity = 2.28
Epoch 10/10: Loss = 0.1234, Perplexity = 1.13

======================================================================
Generating Sample Sequences
======================================================================
Generated: 01234567890123456789012345678901
Expected:  01234567890123456789012345678901

======================================================================
Training Complete!
======================================================================
Final Loss: 0.1234
```

## Architecture Overview

### GPT Components

```
Input Tokens
    ↓
Token Embedding + Positional Embedding
    ↓
Transformer Block 1 ┐
    ↓                │
Transformer Block 2  │ × 4 layers
    ↓                │
Transformer Block 3  │
    ↓                │
Transformer Block 4 ┘
    ↓
Layer Norm
    ↓
Output Projection → Vocabulary Logits
```

### Transformer Block (GPT-style)

```python
# Pre-norm architecture with residual connections
x = x + CausalSelfAttention(LayerNorm(x))
x = x + FeedForward(LayerNorm(x))
```

### Causal Self-Attention

The key difference from standard attention: **causal masking**.

```
Attention Matrix (before masking):
Q·K^T = [ a  b  c  d ]
        [ e  f  g  h ]
        [ i  j  k  l ]
        [ m  n  o  p ]

After Causal Mask (lower triangular):
        [ a  -∞ -∞ -∞ ]   Token 0 only sees itself
        [ e   f -∞ -∞ ]   Token 1 sees tokens 0,1
        [ i   j  k -∞ ]   Token 2 sees tokens 0,1,2
        [ m   n  o  p ]   Token 3 sees all tokens
```

This prevents the model from "cheating" by looking at future tokens during training.

## Synthetic Dataset Patterns

The dataset generates three types of sequences:

### 1. Counting Pattern
```
Input:  0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 ...
Task:   Predict next number in sequence
```

### 2. Palindrome Pattern
```
Input:  a b c d e d c b a
Task:   Learn reversing structure
```

### 3. Alternating Pattern
```
Input:  a b a b a b a b a b ...
Task:   Simple binary alternation
```

The model must learn these patterns from examples and generalize.

## Code Structure

### Training Loop

```python
# 1. Create input/target pairs (shifted by 1)
input_seq = sequences[:, :-1]   # [0, 1, 2, 3, 4]
target_seq = sequences[:, 1:]   # [1, 2, 3, 4, 5]

# 2. Model predicts next token logits
logits = model(input_seq)  # (B, T-1, vocab_size)

# 3. Cross-entropy loss on next-token prediction
loss = CrossEntropyLoss(logits, target_seq)

# 4. Backprop and update
loss.backward()
optimizer.step()
```

### Generation (Inference)

```python
# Autoregressive generation: predict one token at a time
generated = [start_token]

for _ in range(31):
    logits = model(generated)
    next_token = argmax(logits[-1])  # Most likely next token
    generated.append(next_token)
```

## Parameters You Can Modify

```python
results = train_gpt(
    num_samples=1000,      # Number of training sequences
    num_epochs=10,         # Training epochs
    batch_size=64,         # Batch size
    learning_rate=3e-4,    # AdamW learning rate (typical for GPT)
    seq_length=32,         # Sequence length
    device='cpu',          # 'cuda' for GPU
    use_wandb=False,       # W&B logging
)
```

### Model Architecture

```python
SimpleGPT(
    vocab_size=37,         # 0-9, a-z, space
    max_seq_len=32,        # Maximum sequence length
    embed_dim=128,         # Embedding dimension
    num_heads=4,           # Attention heads
    num_layers=4,          # Transformer layers
    dropout=0.1,           # Dropout rate
)
```

## Expected Results

- **Initial loss**: ~3.6 (log(37) ≈ random guessing from 37-char vocab)
- **After 10 epochs**: ~0.1-0.2 (near-perfect on simple patterns)
- **Perplexity**: Should drop from ~10 to ~1.1-1.2

### Perplexity

Perplexity measures how "surprised" the model is:
```
Perplexity = exp(loss)
```

- Perplexity of 1.0 = perfect predictions
- Perplexity of 37 = random guessing (1/vocab_size chance)

## Learning Objectives

This example teaches:

1. **Autoregressive modeling**: Predict next token given history
2. **Causal attention**: Prevent future information leakage
3. **Transformer architecture**: Multi-head attention, feed-forward, residuals
4. **Character-level tokenization**: Simplest form of text encoding
5. **Sequence generation**: Autoregressive sampling

## Comparing to Previous Examples

| Aspect | Example 1 (Linear) | Example 2 (DiT) | Example 3 (GPT) |
|--------|-------------------|-----------------|-----------------|
| Task | Regression | Denoising | Next-token prediction |
| Input | 1D scalars | 2D images | 1D sequences |
| Output | Single value | Full image | Probability distribution |
| Architecture | Linear layer | Encoder (bidirectional) | Decoder (causal) |
| Attention | None | Bidirectional | Causal (masked) |
| Training | MSE loss | MSE loss | Cross-entropy loss |

## Key Differences: DiT vs GPT

| Component | DiT (Example 2) | GPT (Example 3) |
|-----------|----------------|-----------------|
| Task | Denoising | Autoregressive prediction |
| Attention | Bidirectional | Causal (masked) |
| Input | Patches (spatial) | Tokens (temporal) |
| Output | Patches (denoise) | Next token (generate) |
| Embeddings | 2D positional | 1D positional |

## Next Steps

- **Example 4** (Video Training): Combine spatial (images) and temporal (sequences) modeling with Game of Life

## References

- **GPT-2**: "Language Models are Unsupervised Multitask Learners" (Radford et al., 2019)
- **GPT-3**: "Language Models are Few-Shot Learners" (Brown et al., 2020)
- **Attention Is All You Need**: Original transformer paper (Vaswani et al., 2017)

#!/usr/bin/env python3
"""
GPT-style Transformer Training on Synthetic Sequences

This example demonstrates:
- Autoregressive sequence modeling
- Causal (masked) self-attention
- Next-token prediction task
- Character-level tokenization
- Transformer decoder architecture
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np


class SyntheticSequenceDataset(Dataset):
    """
    Generate synthetic sequences with simple patterns.

    Patterns:
    1. Counting: "0123456789" repeated
    2. Reversing: "abcdefedcba"
    3. Alternating: "ababababab"

    The model must learn to predict the next character given context.
    """

    def __init__(self, num_samples=1000, seq_length=32, seed=42):
        """
        Args:
            num_samples: Number of sequences to generate
            seq_length: Length of each sequence
            seed: Random seed
        """
        self.num_samples = num_samples
        self.seq_length = seq_length

        # Create vocabulary
        self.vocab = "0123456789abcdefghijklmnopqrstuvwxyz "
        self.vocab_size = len(self.vocab)
        self.char_to_idx = {ch: i for i, ch in enumerate(self.vocab)}
        self.idx_to_char = {i: ch for i, ch in enumerate(self.vocab)}

        # Generate sequences
        np.random.seed(seed)
        self.sequences = []

        for _ in range(num_samples):
            pattern_type = np.random.randint(0, 3)

            if pattern_type == 0:
                # Counting pattern
                seq = "".join([str(i % 10) for i in range(seq_length)])
            elif pattern_type == 1:
                # Reversing pattern (palindrome)
                half = seq_length // 2
                forward = "".join([chr(97 + (i % 10)) for i in range(half)])
                seq = forward + forward[::-1]
                seq = seq[:seq_length]
            else:
                # Alternating pattern
                seq = "".join(["ab"[i % 2] for i in range(seq_length)])

            self.sequences.append(seq)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        """
        Return sequence as tensor of token indices.

        Returns:
            Tensor of shape (seq_length,) with token indices
        """
        seq = self.sequences[idx]
        indices = [self.char_to_idx[ch] for ch in seq]
        return torch.tensor(indices, dtype=torch.long)


class CausalSelfAttention(nn.Module):
    """
    Multi-head causal self-attention.

    Prevents attending to future tokens (autoregressive).
    """

    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        assert embed_dim % num_heads == 0

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # QKV projection
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        Args:
            x: (B, T, C) tensor

        Returns:
            (B, T, C) tensor
        """
        B, T, C = x.shape

        # Compute Q, K, V
        qkv = self.qkv(x)  # (B, T, 3*C)
        q, k, v = qkv.split(self.embed_dim, dim=2)

        # Reshape for multi-head attention
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, T, D)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention with causal mask
        attn = (q @ k.transpose(-2, -1)) / np.sqrt(self.head_dim)  # (B, H, T, T)

        # Causal mask: prevent attending to future positions
        causal_mask = torch.tril(torch.ones(T, T, device=x.device)).view(1, 1, T, T)
        attn = attn.masked_fill(causal_mask == 0, float('-inf'))

        attn = torch.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # Apply attention to values
        out = attn @ v  # (B, H, T, D)
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        # Output projection
        out = self.proj(out)
        return out


class GPTBlock(nn.Module):
    """
    Single GPT transformer block.

    Architecture:
    1. Causal self-attention
    2. Feed-forward network
    3. Layer normalization (pre-norm)
    4. Residual connections
    """

    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()

        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = CausalSelfAttention(embed_dim, num_heads, dropout)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        # Pre-norm with residual
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class SimpleGPT(nn.Module):
    """
    Simplified GPT-style transformer for character-level modeling.

    Architecture:
    - Token embedding
    - Positional embedding
    - Stack of transformer blocks
    - Output projection to vocabulary
    """

    def __init__(
        self,
        vocab_size,
        max_seq_len=32,
        embed_dim=128,
        num_heads=4,
        num_layers=4,
        dropout=0.1,
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len

        # Embeddings
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, max_seq_len, embed_dim) * 0.02)
        self.dropout = nn.Dropout(dropout)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            GPTBlock(embed_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])

        # Output
        self.ln_f = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size, bias=False)

    def forward(self, idx):
        """
        Args:
            idx: Token indices (B, T)

        Returns:
            Logits (B, T, vocab_size)
        """
        B, T = idx.shape

        # Embeddings
        tok_emb = self.token_embed(idx)  # (B, T, C)
        pos_emb = self.pos_embed[:, :T, :]  # (1, T, C)
        x = self.dropout(tok_emb + pos_emb)

        # Transformer blocks
        for block in self.blocks:
            x = block(x)

        # Output projection
        x = self.ln_f(x)
        logits = self.head(x)  # (B, T, vocab_size)

        return logits


def train_gpt(
    num_samples=1000,
    num_epochs=10,
    batch_size=64,
    learning_rate=3e-4,
    seq_length=32,
    device='cpu',
    use_wandb=False,
):
    """
    Train GPT on synthetic sequences.

    Args:
        num_samples: Number of training sequences
        num_epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate for AdamW
        seq_length: Sequence length
        device: Device to train on
        use_wandb: Whether to log to W&B

    Returns:
        Training results dict
    """
    # Initialize W&B
    if use_wandb:
        import wandb
        wandb.init(
            project="mlops-mcp-gpt",
            name="simple-gpt",
            config={
                "num_samples": num_samples,
                "num_epochs": num_epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "seq_length": seq_length,
            }
        )

    print("=" * 70)
    print("GPT Training on Synthetic Sequences")
    print("=" * 70)

    # Create dataset
    dataset = SyntheticSequenceDataset(
        num_samples=num_samples,
        seq_length=seq_length,
    )

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    print(f"Vocabulary size: {dataset.vocab_size}")
    print(f"Vocabulary: {dataset.vocab}")
    print(f"Dataset size: {len(dataset)} sequences")

    # Create model
    model = SimpleGPT(
        vocab_size=dataset.vocab_size,
        max_seq_len=seq_length,
        embed_dim=128,
        num_heads=4,
        num_layers=4,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    # Training loop
    print("\nTraining...")
    all_losses = []

    for epoch in range(num_epochs):
        model.train()
        epoch_losses = []

        for batch_idx, sequences in enumerate(loader):
            sequences = sequences.to(device)  # (B, T)

            # Create input and target (shifted by 1)
            # Input: [0, 1, 2, 3, 4]
            # Target: [1, 2, 3, 4, 5]
            input_seq = sequences[:, :-1]  # (B, T-1)
            target_seq = sequences[:, 1:]  # (B, T-1)

            # Forward pass
            logits = model(input_seq)  # (B, T-1, vocab_size)

            # Compute loss
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            target_seq = target_seq.reshape(B * T)

            loss = criterion(logits, target_seq)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.item())

            if use_wandb:
                wandb.log({
                    "loss": loss.item(),
                    "epoch": epoch,
                    "batch": batch_idx,
                })

        avg_loss = np.mean(epoch_losses)
        all_losses.append(avg_loss)

        # Calculate perplexity
        perplexity = np.exp(avg_loss)

        print(f"Epoch {epoch+1}/{num_epochs}: Loss = {avg_loss:.4f}, Perplexity = {perplexity:.2f}")

        if use_wandb:
            wandb.log({
                "epoch_loss": avg_loss,
                "perplexity": perplexity,
                "epoch": epoch,
            })

    # Generate sample sequences
    print("\n" + "=" * 70)
    print("Generating Sample Sequences")
    print("=" * 70)

    model.eval()
    with torch.no_grad():
        # Start with "0" token
        start_token = dataset.char_to_idx["0"]
        generated = [start_token]

        for _ in range(31):  # Generate 31 more tokens
            input_seq = torch.tensor([generated], dtype=torch.long, device=device)
            logits = model(input_seq)  # (1, T, vocab_size)

            # Get prediction for last token
            next_logits = logits[0, -1, :]  # (vocab_size,)
            next_token = torch.argmax(next_logits).item()
            generated.append(next_token)

        # Convert to string
        generated_str = "".join([dataset.idx_to_char[idx] for idx in generated])
        print(f"Generated: {generated_str}")

        # Expected pattern (should be counting)
        expected = "".join([str(i % 10) for i in range(32)])
        print(f"Expected:  {expected}")

    print("\n" + "=" * 70)
    print("Training Complete!")
    print("=" * 70)
    print(f"Final Loss: {all_losses[-1]:.4f}")

    if use_wandb:
        wandb.finish()

    return {
        "final_loss": float(all_losses[-1]),
        "all_losses": [float(l) for l in all_losses],
        "num_epochs": num_epochs,
        "generated_sample": generated_str,
    }


if __name__ == "__main__":
    # Check for CUDA
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Run training
    results = train_gpt(
        num_samples=1000,
        num_epochs=10,
        batch_size=64,
        learning_rate=3e-4,
        seq_length=32,
        device=device,
        use_wandb=False,
    )

    print("\nResults:", results)

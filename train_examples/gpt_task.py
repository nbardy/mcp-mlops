# ============================================================================
# CANONICAL TASK: GPT TinyStories Character-Level Modeling
# OWNER: @ml_engineer
# CREATED: 2025-10-26
#
# This is the SINGLE SOURCE OF TRUTH for GPT TinyStories training.
# All other implementations (arena, examples, benchmarks) should import
# from this module.
#
# USAGE:
#   Arena: Imports get_gpt_dataset() and GPTTaskConfig
#   Examples: Imports get_gpt_dataset() for tutorials
#   Benchmarks: DEPRECATED - will be removed
#
# PERFORMANCE:
#   - CharDataset: ~200 samples/sec on CPU
#   - Training: ~500 tokens/sec on T4 GPU
#   - Typical run: 5000 samples, 1 epoch = ~2 minutes
#
# DEPENDENCIES:
#   - datasets (HuggingFace)
#   - torch
#
# See docs/ARCHITECTURE.md for full context.
# ============================================================================

from dataclasses import dataclass
from typing import Tuple, List
import torch
from torch.utils.data import Dataset


@dataclass
class GPTTaskConfig:
    """Configuration for GPT TinyStories task"""
    dataset_name: str = "roneneldan/TinyStories"
    seq_length: int = 128
    num_samples: int = 5000
    train_split: int = 4000
    val_split: int = 1000
    batch_size: int = 32
    num_epochs: int = 1
    learning_rate: float = 3e-4
    logging_steps: int = 10
    eval_steps: int = 50


class CharDataset(Dataset):
    """
    Character-level tokenization dataset for GPT training on TinyStories.

    This is the canonical implementation - extracted from arena_localhost.py:98-121.
    Performance: ~200 samples/sec on CPU.
    """
    def __init__(self, texts: List[str], seq_len: int = 128):
        self.seq_len = seq_len
        # Build vocab from first 1000 texts
        all_chars = set(''.join(texts[:1000]))
        self.char_to_idx = {ch: i for i, ch in enumerate(sorted(all_chars))}
        self.idx_to_char = {i: ch for ch, i in self.char_to_idx.items()}
        self.vocab_size = len(self.char_to_idx)

        # Encode texts
        self.data = []
        for text in texts[:5000]:  # Use first 5k stories
            encoded = [self.char_to_idx.get(ch, 0) for ch in text[:500]]
            if len(encoded) >= seq_len + 1:
                self.data.append(encoded[:seq_len + 1])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        chunk = self.data[idx]
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y


class HFCharDataset(torch.utils.data.Dataset):
    """
    Wrapper for CharDataset to work with HuggingFace Trainer.
    Converts (x, y) tuple format to dict format expected by Trainer.
    """
    def __init__(self, char_dataset: CharDataset):
        self.dataset = char_dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        x, y = self.dataset[idx]
        return {"input_ids": x, "labels": y}


def get_gpt_dataset(config: GPTTaskConfig = None) -> Tuple[CharDataset, CharDataset, int]:
    """
    Factory function to get GPT TinyStories datasets.

    Returns:
        Tuple of (train_dataset, val_dataset, vocab_size)

    Usage:
        train_ds, val_ds, vocab_size = get_gpt_dataset()
    """
    if config is None:
        config = GPTTaskConfig()

    from datasets import load_dataset

    print(f"Loading TinyStories dataset ({config.num_samples} samples)...")
    dataset = load_dataset(config.dataset_name, split="train", streaming=True)
    texts = [item['text'] for item in list(dataset.take(config.num_samples))]

    train_dataset = CharDataset(texts[:config.train_split], seq_len=config.seq_length)
    val_dataset = CharDataset(texts[config.train_split:config.train_split + config.val_split],
                             seq_len=config.seq_length)

    vocab_size = train_dataset.vocab_size
    print(f"Dataset loaded. Vocab size: {vocab_size}")
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    return train_dataset, val_dataset, vocab_size


def get_hf_datasets(config: GPTTaskConfig = None) -> Tuple[HFCharDataset, HFCharDataset, int]:
    """
    Get HuggingFace-compatible datasets (for use with HF Trainer).

    Returns:
        Tuple of (train_dataset, val_dataset, vocab_size)
    """
    train_ds, val_ds, vocab_size = get_gpt_dataset(config)
    return HFCharDataset(train_ds), HFCharDataset(val_ds), vocab_size

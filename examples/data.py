"""Synthetic, learnable token data, so the example needs no downloads.

Each sample is an arithmetic sequence mod vocab_size with a random start and
stride. Predicting the next token requires inferring the stride from
context, so the loss falls visibly as the model trains.
"""

from __future__ import annotations

import torch
from torch.utils.data import Dataset


class ArithmeticSequences(Dataset):
    def __init__(self, num_samples: int, seq_len: int, vocab_size: int, seed: int = 0):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.seed = seed

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + i)
        start = torch.randint(self.vocab_size, (1,), generator=g)
        stride = torch.randint(1, self.vocab_size // 8, (1,), generator=g)
        seq = (start + stride * torch.arange(self.seq_len + 1)) % self.vocab_size
        return seq[:-1], seq[1:]

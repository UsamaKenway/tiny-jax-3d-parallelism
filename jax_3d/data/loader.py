from __future__ import annotations

from pathlib import Path

import numpy as np


class SyntheticLoader:
    def __init__(self, batch_size: int, seq_len: int, vocab_size: int, seed: int):
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        return self

    def __next__(self):
        starts = self.rng.integers(
            0,
            self.vocab_size,
            size=(self.batch_size, 1),
            dtype=np.int32,
        )
        positions = np.arange(self.seq_len + 1, dtype=np.int32)[None, :]
        tokens = (starts + positions) % self.vocab_size
        return {"input_ids": tokens[:, :-1], "labels": tokens[:, 1:]}


class NpyTokenLoader:
    def __init__(self, data_dir: str, split: str, batch_size: int, seq_len: int, seed: int):
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.rng = np.random.default_rng(seed)

        root = Path(data_dir) / "chunks"
        paths = sorted(root.glob(f"{split}_*.npy"))
        if not paths:
            raise FileNotFoundError(f"no {split}_*.npy chunks found in {root}")

        self.arrays = [np.load(path, mmap_mode="r") for path in paths]
        rows = np.array([arr.shape[0] for arr in self.arrays], dtype=np.float64)
        self.weights = rows / rows.sum()

    def __iter__(self):
        return self

    def __next__(self):
        out = np.empty((self.batch_size, self.seq_len + 1), dtype=np.int32)
        choices = self.rng.choice(len(self.arrays), size=self.batch_size, p=self.weights)
        for i, idx in enumerate(choices):
            arr = self.arrays[int(idx)]
            row = self.rng.integers(0, arr.shape[0])
            out[i] = arr[row].astype(np.int32)
        return {"input_ids": out[:, :-1], "labels": out[:, 1:]}

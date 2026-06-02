from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import sentencepiece as spm
from datasets import load_dataset
from tqdm import tqdm

from jax_3d.config import load_config


def iter_wikipedia(data_cfg):
    ds = load_dataset(
        data_cfg.dataset_name,
        data_cfg.dataset_config,
        split=data_cfg.split,
        streaming=True,
    )
    for i, row in enumerate(ds):
        if data_cfg.max_articles is not None and i >= data_cfg.max_articles:
            break
        text = (row.get("text") or "").strip()
        if text:
            yield text


def train_tokenizer(data_cfg, out_dir: Path, vocab_size: int):
    sample_path = out_dir / "tokenizer_sample.txt"
    model_prefix = out_dir / data_cfg.tokenizer_prefix
    model_file = model_prefix.with_suffix(".model")
    if model_file.exists():
        return model_file

    with open(sample_path, "w", encoding="utf-8") as f:
        for i, text in enumerate(tqdm(iter_wikipedia(data_cfg), desc="tokenizer sample")):
            if i >= data_cfg.tokenizer_sample_docs:
                break
            f.write(text.replace("\n", " ") + "\n")

    spm.SentencePieceTrainer.train(
        input=str(sample_path),
        model_prefix=str(model_prefix),
        vocab_size=vocab_size,
        model_type="bpe",
        character_coverage=0.9995,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        hard_vocab_limit=False,
    )
    return model_file


def flush(split: str, chunks: list[np.ndarray], shard_id: int, chunks_dir: Path) -> int:
    if not chunks:
        return shard_id
    arr = np.stack(chunks).astype(np.uint16)
    np.save(chunks_dir / f"{split}_{shard_id:05d}.npy", arr)
    chunks.clear()
    return shard_id + 1


def write_chunks(data_cfg, model_file: Path, out_dir: Path, seq_len: int):
    sp = spm.SentencePieceProcessor(model_file=str(model_file))
    eos = sp.eos_id()
    chunk_len = seq_len + 1
    val_every = max(1, round(1.0 / data_cfg.val_fraction))
    chunks_dir = out_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    buffer: list[int] = []
    train_chunks: list[np.ndarray] = []
    val_chunks: list[np.ndarray] = []
    train_id = val_id = chunk_id = 0

    for text in tqdm(iter_wikipedia(data_cfg), desc="tokenizing"):
        buffer.extend(sp.encode(text, out_type=int))
        buffer.append(eos)
        while len(buffer) >= chunk_len:
            chunk = np.asarray(buffer[:chunk_len], dtype=np.uint16)
            del buffer[:chunk_len]
            if chunk_id % val_every == 0:
                val_chunks.append(chunk)
                if len(val_chunks) >= data_cfg.shard_chunks:
                    val_id = flush("val", val_chunks, val_id, chunks_dir)
            else:
                train_chunks.append(chunk)
                if len(train_chunks) >= data_cfg.shard_chunks:
                    train_id = flush("train", train_chunks, train_id, chunks_dir)
            chunk_id += 1

    train_id = flush("train", train_chunks, train_id, chunks_dir)
    val_id = flush("val", val_chunks, val_id, chunks_dir)
    return {"chunks": chunk_id, "train_shards": train_id, "val_shards": val_id}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-articles", type=int)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.max_articles is not None:
        cfg.data.max_articles = args.max_articles

    out_dir = Path(cfg.data.data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_file = train_tokenizer(cfg.data, out_dir, cfg.model.vocab_size)
    stats = write_chunks(cfg.data, model_file, out_dir, cfg.model.seq_len)

    meta = {
        "dataset": cfg.data.dataset_name,
        "dataset_config": cfg.data.dataset_config,
        "split": cfg.data.split,
        "seq_len": cfg.model.seq_len,
        "tokenizer": str(model_file),
        **stats,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

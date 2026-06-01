from __future__ import annotations

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import sentencepiece as spm
from flax import serialization

from jax_3d.config import load_config
from jax_3d.models import GPT, GPTConfig


def sample_next(logits, rng: np.random.Generator, temperature: float, top_k: int) -> int:
    logits = np.asarray(logits, dtype=np.float64)
    if top_k > 0:
        keep = np.argpartition(logits, -top_k)[-top_k:]
        masked = np.full_like(logits, -np.inf)
        masked[keep] = logits[keep]
        logits = masked
    logits = logits / max(temperature, 1e-6)
    logits = logits - np.nanmax(logits)
    probs = np.exp(logits)
    probs = probs / probs.sum()
    return int(rng.choice(len(probs), p=probs))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default="/media/data/usama/jax_model/latest_params.msgpack")
    parser.add_argument("--tokenizer", default="data/wiki_20231101_en/tok32k.model")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--context-len", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg.model.use_sharding_constraints = False
    context_len = min(args.context_len, cfg.model.seq_len)
    model = GPT(GPTConfig(**cfg.model.__dict__))

    sp = spm.SentencePieceProcessor(model_file=args.tokenizer)
    tokens = sp.encode(args.prompt, out_type=int)
    if not tokens:
        tokens = [sp.bos_id()]
    tokens = tokens[-context_len:]

    dummy = jnp.zeros((1, context_len), dtype=jnp.int32)
    variables = model.init({"params": jax.random.PRNGKey(cfg.training.seed)}, dummy, train=False)
    params = serialization.from_bytes(variables["params"], Path(args.checkpoint).read_bytes())
    params = jax.device_put(params)

    @jax.jit
    def logits_for(input_ids):
        return model.apply({"params": params}, input_ids, train=False)

    rng = np.random.default_rng(args.seed)
    for _ in range(args.max_new_tokens):
        if len(tokens) >= context_len:
            tokens = tokens[-context_len:]
        x = np.zeros((1, context_len), dtype=np.int32)
        x[0, : len(tokens)] = np.asarray(tokens, dtype=np.int32)
        logits = logits_for(jnp.asarray(x))[0, len(tokens) - 1]
        next_id = sample_next(jax.device_get(logits), rng, args.temperature, args.top_k)
        tokens.append(next_id)
        if next_id == sp.eos_id():
            break

    print(sp.decode(tokens))


if __name__ == "__main__":
    main()

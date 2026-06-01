from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import optax
from flax import serialization
from flax.training import train_state

from jax_3d.config import load_config
from jax_3d.data import NpyTokenLoader, SyntheticLoader
from jax_3d.models import GPT, GPTConfig
from jax_3d.parallel.mesh import create_mesh, device_summary
from jax_3d.parallel.sharding import batch_sharding, param_shardings


def make_loader(cfg):
    if cfg.data.synthetic:
        return SyntheticLoader(
            cfg.training.batch_size,
            cfg.model.seq_len,
            cfg.model.vocab_size,
            cfg.training.seed,
        )
    return NpyTokenLoader(
        cfg.data.data_dir,
        "train",
        cfg.training.batch_size,
        cfg.model.seq_len,
        cfg.training.seed,
    )


def make_optimizer(cfg):
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=cfg.optim.learning_rate,
        warmup_steps=cfg.optim.warmup_steps,
        decay_steps=max(cfg.training.steps, cfg.optim.warmup_steps + 1),
        end_value=cfg.optim.min_learning_rate,
    )
    tx = optax.chain(
        optax.clip_by_global_norm(cfg.optim.grad_clip_norm),
        optax.adamw(schedule, weight_decay=cfg.optim.weight_decay),
    )
    return tx, schedule


def create_state(cfg, mesh):
    model_cfg = GPTConfig(**cfg.model.__dict__)
    model = GPT(model_cfg)
    rng = jax.random.PRNGKey(cfg.training.seed)
    dummy = jnp.zeros((cfg.training.batch_size, cfg.model.seq_len), dtype=jnp.int32)

    variables = model.init({"params": rng, "dropout": rng}, dummy, train=False)
    params = variables["params"]
    params = jax.device_put(params, param_shardings(params, mesh))

    tx, schedule = make_optimizer(cfg)
    state = train_state.TrainState.create(apply_fn=model.apply, params=params, tx=tx)
    return state, model, schedule


def cross_entropy(logits, labels):
    loss = optax.softmax_cross_entropy_with_integer_labels(logits, labels)
    return loss.mean()


def save_params(state, cfg):
    ckpt_dir = Path(cfg.training.checkpoint_dir)
    if not cfg.training.overwrite_checkpoint:
        ckpt_dir = ckpt_dir / cfg.run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    step = int(jax.device_get(state.step))
    name = "latest_params.msgpack" if cfg.training.overwrite_checkpoint else f"params_step_{step:08d}.msgpack"
    path = ckpt_dir / name
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_bytes(serialization.to_bytes(jax.device_get(state.params)))
    os.replace(tmp_path, path)
    meta = {
        "run_name": cfg.run_name,
        "step": step,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    }
    (ckpt_dir / "latest_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"saved {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    try:
        mesh = create_mesh(
            cfg.parallel.dp,
            cfg.parallel.tp,
            cfg.parallel.pp,
            require_homogeneous=cfg.parallel.require_homogeneous,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from None

    print(f"run: {cfg.run_name}")
    print(f"backend: {jax.default_backend()}")
    print(f"mesh: dp={cfg.parallel.dp} tp={cfg.parallel.tp} pp={cfg.parallel.pp}")
    print(device_summary(mesh.devices.flat))

    loader = make_loader(cfg)
    with jax.set_mesh(mesh):
        state, _model, schedule = create_state(cfg, mesh)
        b_sharding = batch_sharding(mesh)

        def train_step(state, batch, rng):
            def loss_fn(params):
                logits = state.apply_fn(
                    {"params": params},
                    batch["input_ids"],
                    train=True,
                    rngs={"dropout": rng},
                )
                return cross_entropy(logits.astype(jnp.float32), batch["labels"])

            loss, grads = jax.value_and_grad(loss_fn)(state.params)
            state = state.apply_gradients(grads=grads)
            return state, {"loss": loss, "lr": schedule(state.step)}

        train_step = jax.jit(train_step, donate_argnums=(0,))

        last = time.time()
        last_save = time.time()
        for step in range(1, cfg.training.steps + 1):
            rng = jax.random.fold_in(jax.random.PRNGKey(cfg.training.seed), step)
            batch = next(loader)
            batch = {k: jax.device_put(v, b_sharding) for k, v in batch.items()}

            state, metrics = train_step(state, batch, rng)

            if step % cfg.training.log_every == 0 or step == 1:
                metrics = jax.device_get(metrics)
                now = time.time()
                tok_per_s = cfg.training.batch_size * cfg.model.seq_len * cfg.training.log_every / max(now - last, 1e-6)
                last = now
                print(
                    f"step {step:5d} | loss {metrics['loss']:.4f} | "
                    f"lr {metrics['lr']:.2e} | {tok_per_s:,.0f} tok/s",
                    flush=True,
                )

            due_by_step = cfg.training.save_every and step % cfg.training.save_every == 0
            due_by_time = cfg.training.save_every_seconds and time.time() - last_save >= cfg.training.save_every_seconds
            if due_by_step or due_by_time:
                save_params(state, cfg)
                last_save = time.time()

        if cfg.training.save_every or cfg.training.save_every_seconds:
            save_params(state, cfg)


if __name__ == "__main__":
    main()

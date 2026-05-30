from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from flax import linen as nn
from jax.sharding import PartitionSpec as P

from jax_3d.config import ModelConfig, dtype_by_name


@dataclass
class GPTConfig(ModelConfig):
    pass


def _constrain_hidden(x, enabled: bool):
    if not enabled:
        return x
    return jax.lax.with_sharding_constraint(x, P("dp", None, None))


def _constrain_tp_hidden(x, enabled: bool):
    if not enabled:
        return x
    return jax.lax.with_sharding_constraint(x, P("dp", None, "tp"))


def _constrain_tp_heads(x, enabled: bool):
    if not enabled:
        return x
    return jax.lax.with_sharding_constraint(x, P("dp", None, "tp", None))


class RMSNorm(nn.Module):
    eps: float = 1e-6
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x):
        scale = self.param("scale", nn.initializers.ones, (x.shape[-1],), jnp.float32)
        x32 = x.astype(jnp.float32)
        y = x32 * jax.lax.rsqrt(jnp.mean(x32 * x32, axis=-1, keepdims=True) + self.eps)
        return (y * scale).astype(self.dtype)


def apply_rope(q, k):
    head_dim = q.shape[-1]
    half = head_dim // 2
    pos = jnp.arange(q.shape[1], dtype=jnp.float32)
    inv = 1.0 / (10000 ** (jnp.arange(half, dtype=jnp.float32) * 2 / head_dim))
    angles = pos[:, None] * inv[None, :]
    cos = jnp.cos(angles)[None, :, None, :]
    sin = jnp.sin(angles)[None, :, None, :]

    def rotate(x):
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        y = jnp.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), axis=-1)
        return y.reshape(x.shape)

    return rotate(q), rotate(k)


class CausalSelfAttention(nn.Module):
    config: GPTConfig

    @nn.compact
    def __call__(self, x, train: bool):
        cfg = self.config
        dtype = dtype_by_name(cfg.dtype)
        param_dtype = dtype_by_name(cfg.param_dtype)
        head_dim = cfg.d_model // cfg.n_heads

        def proj(name):
            return nn.Dense(
                cfg.d_model,
                use_bias=False,
                dtype=dtype,
                param_dtype=param_dtype,
                kernel_init=nn.initializers.normal(0.02),
                name=name,
            )(x)

        q = proj("q").reshape(x.shape[0], x.shape[1], cfg.n_heads, head_dim)
        k = proj("k").reshape(x.shape[0], x.shape[1], cfg.n_heads, head_dim)
        v = proj("v").reshape(x.shape[0], x.shape[1], cfg.n_heads, head_dim)
        q = _constrain_tp_heads(q, cfg.use_sharding_constraints)
        k = _constrain_tp_heads(k, cfg.use_sharding_constraints)
        v = _constrain_tp_heads(v, cfg.use_sharding_constraints)
        q, k = apply_rope(q, k)

        att = jnp.einsum("bthd,bshd->bhts", q, k).astype(jnp.float32)
        att = att / jnp.sqrt(jnp.asarray(head_dim, dtype=jnp.float32))
        mask = jnp.tril(jnp.ones((x.shape[1], x.shape[1]), dtype=bool))
        att = jnp.where(mask[None, None, :, :], att, -1.0e10)
        att = nn.softmax(att, axis=-1).astype(dtype)
        att = nn.Dropout(cfg.dropout)(att, deterministic=not train)

        y = jnp.einsum("bhts,bshd->bthd", att, v)
        y = y.reshape(x.shape[0], x.shape[1], cfg.d_model)
        y = nn.Dense(
            cfg.d_model,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=nn.initializers.normal(0.02),
            name="o_proj",
        )(y)
        return _constrain_hidden(y, cfg.use_sharding_constraints)


class MLP(nn.Module):
    config: GPTConfig

    @nn.compact
    def __call__(self, x):
        cfg = self.config
        dtype = dtype_by_name(cfg.dtype)
        param_dtype = dtype_by_name(cfg.param_dtype)
        init = nn.initializers.normal(0.02)

        gate = nn.Dense(cfg.d_ff, use_bias=False, dtype=dtype, param_dtype=param_dtype, kernel_init=init, name="gate")(x)
        up = nn.Dense(cfg.d_ff, use_bias=False, dtype=dtype, param_dtype=param_dtype, kernel_init=init, name="up")(x)
        mid = nn.silu(gate) * up
        mid = _constrain_tp_hidden(mid, cfg.use_sharding_constraints)
        y = nn.Dense(cfg.d_model, use_bias=False, dtype=dtype, param_dtype=param_dtype, kernel_init=init, name="down")(mid)
        return _constrain_hidden(y, cfg.use_sharding_constraints)


class Block(nn.Module):
    config: GPTConfig

    @nn.compact
    def __call__(self, x, train: bool):
        dtype = dtype_by_name(self.config.dtype)
        x = x + CausalSelfAttention(self.config, name="attn")(RMSNorm(dtype=dtype, name="attn_norm")(x), train=train)
        x = x + MLP(self.config, name="mlp")(RMSNorm(dtype=dtype, name="mlp_norm")(x))
        return x


class GPT(nn.Module):
    config: GPTConfig

    @nn.compact
    def __call__(self, input_ids, train: bool = False):
        cfg = self.config
        dtype = dtype_by_name(cfg.dtype)
        x = nn.Embed(
            num_embeddings=cfg.vocab_size,
            features=cfg.d_model,
            dtype=dtype,
            param_dtype=dtype_by_name(cfg.param_dtype),
            embedding_init=nn.initializers.normal(0.02),
            name="token_embed",
        )(input_ids)
        x = _constrain_hidden(x, cfg.use_sharding_constraints)
        x = nn.Dropout(cfg.dropout)(x, deterministic=not train)

        for i in range(cfg.n_layers):
            x = Block(cfg, name=f"blocks_{i}")(x, train=train)

        x = RMSNorm(dtype=dtype, name="final_norm")(x)
        emb = self.variables["params"]["token_embed"]["embedding"]
        logits = jnp.einsum("btd,vd->btv", x.astype(jnp.float32), emb.astype(jnp.float32))
        return logits

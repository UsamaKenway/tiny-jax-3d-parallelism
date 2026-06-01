from __future__ import annotations

import jax
from jax.sharding import NamedSharding, PartitionSpec as P


def batch_sharding(mesh):
    return NamedSharding(mesh, P("dp", None))


def _key_name(key) -> str:
    return str(getattr(key, "key", key))


def _path_name(path) -> str:
    return "/".join(_key_name(k) for k in path)


def _replicated(ndim: int):
    return P(*([None] * ndim))


def param_spec(path, leaf):
    name = _path_name(path)
    ndim = getattr(leaf, "ndim", 0)

    if ndim == 0:
        return P()
    if name.endswith("token_embed/embedding"):
        return P(None, None)
    if name.endswith("attn/q/kernel") or name.endswith("attn/k/kernel") or name.endswith("attn/v/kernel"):
        return P(None, "tp")
    if name.endswith("attn/o_proj/kernel"):
        return P("tp", None)
    if name.endswith("mlp/gate/kernel") or name.endswith("mlp/up/kernel"):
        return P(None, "tp")
    if name.endswith("mlp/down/kernel"):
        return P("tp", None)
    return _replicated(ndim)


def param_shardings(params, mesh):
    return jax.tree_util.tree_map_with_path(
        lambda path, leaf: NamedSharding(mesh, param_spec(path, leaf)),
        params,
    )

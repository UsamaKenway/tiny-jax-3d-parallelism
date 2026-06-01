from __future__ import annotations

import numpy as np
import jax
from jax.sharding import Mesh


AXES = ("dp", "tp", "pp")


def device_summary(devices=None) -> str:
    devices = list(jax.devices() if devices is None else devices)
    return "\n".join(f"  {i}: {d.device_kind} ({d.platform})" for i, d in enumerate(devices))


def create_mesh(dp: int, tp: int, pp: int, require_homogeneous: bool = True) -> Mesh:
    need = dp * tp * pp
    devices = list(jax.devices())
    if len(devices) < need:
        raise ValueError(f"need {need} JAX devices for dp={dp}, tp={tp}, pp={pp}; found {len(devices)}")

    selected = devices[:need]
    kinds = {d.device_kind for d in selected}
    if require_homogeneous and len(kinds) > 1:
        msg = [
            "multi-GPU JAX mesh selected mixed GPU models, which XLA cannot compile as one executable.",
            "Select homogeneous GPUs with CUDA_VISIBLE_DEVICES before running.",
            "Selected devices:",
            device_summary(selected),
        ]
        raise ValueError("\n".join(msg))

    mesh_devices = np.array(selected, dtype=object).reshape(dp, tp, pp)
    return Mesh(mesh_devices, AXES)

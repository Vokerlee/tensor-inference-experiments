"""Fixed INT8 weight vectors for CPU numerical controls, without calibration.

Each output channel has an independent current weight maximum for each 256
reduction values. Reconstructed FP32 weights are used by ordinary Torch Linear;
this does not implement INT32 partial accumulation or a low-bit hardware kernel.
"""

from contextlib import contextmanager

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from linear_pair_storage import linear_steps


def encode_weight(weight):
    if weight.device.type != "cpu" or weight.dtype != torch.float32 or weight.ndim != 2:
        raise ValueError("a finite CPU FP32 weight matrix is required")
    source = weight.detach().numpy()
    if not np.isfinite(source).all():
        raise ValueError("nonfinite weight matrix")
    n, k = source.shape
    cells = np.pad(source, ((0, 0), (0, (-k) % 256))).reshape(n, -1, 256)
    steps = linear_steps(np.max(np.abs(cells), axis=-1), 127)
    codes = np.rint(cells / steps[..., None]).astype(np.int8)
    restored = (
        (codes.astype(np.float32) * steps[..., None]).reshape(n, -1)[:, :k].copy()
    )
    if not np.isfinite(restored).all():
        raise ValueError("nonfinite reconstructed weight")
    return codes, steps, torch.from_numpy(restored)


def prepare_weights(layers, destination):
    arrays, bank, records = {}, {}, {}
    for name, layer in layers.items():
        codes, steps, restored = encode_weight(layer.weight)
        arrays[name + ".codes"] = codes
        arrays[name + ".steps"] = steps
        bank[name] = restored
        records[name] = {
            "shape": list(layer.weight.shape),
            "original_identity": array_identity(layer.weight.detach().numpy()),
            "codes_identity": array_identity(codes),
            "steps_identity": array_identity(steps),
            "reconstructed_identity": array_identity(restored.numpy()),
            "padded_code_bytes": codes.nbytes,
            "fp32_scale_bytes": steps.nbytes,
        }
    np.savez_compressed(destination, **arrays)
    return bank, {
        "format": "per-output-channel-k256-symmetric-int8-upward-fp32-scale-v1",
        "group": 256,
        "bits": 8,
        "arrays": destination.name,
        "arrays_sha256": digest(destination),
        "layers": records,
        "scope": __doc__,
    }


@contextmanager
def fixed_weights(layers, bank):
    if set(layers) != set(bank):
        raise ValueError("weight bank must exactly cover selected layers")
    originals = {name: layer.weight for name, layer in layers.items()}
    try:
        for name, layer in layers.items():
            value = bank[name]
            if value.shape != layer.weight.shape or value.dtype != layer.weight.dtype:
                raise ValueError("weight bank geometry or dtype differs")
            layer.weight = torch.nn.Parameter(value, requires_grad=False)
        yield
    finally:
        for name, layer in layers.items():
            layer.weight = originals[name]

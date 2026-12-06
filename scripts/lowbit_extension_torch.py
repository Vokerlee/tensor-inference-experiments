"""Model-side low-bit wrappers using the existing grouped CPU integer oracle."""

from contextlib import contextmanager

import numpy as np
import torch

from cpu_int8_matrix import linear as integer_linear
from cpu_int8_matrix import linear_steps as integer_linear_steps
from lowbit_extension import encode


@torch.inference_mode()
def linear(values, weights, bias, policy, *, encoder=encode, observer=None):
    if values.device.type != "cpu" or values.dtype != torch.float32 or values.ndim < 2:
        raise ValueError("CPU FP32 Linear operands required")
    shape = values.shape
    rows = values.detach().numpy().reshape(-1, shape[-1])
    encoded = encoder(rows, outputs=weights.outputs, policy=policy)
    output = (
        integer_linear(encoded.codes, encoded.exponents, weights, observer=observer)
        if encoded.steps is None
        else integer_linear_steps(
            encoded.codes, encoded.steps, weights, observer=observer
        )
    )
    if bias is not None:
        output = output + bias
    counts = dict(encoded.counts)
    repairs = 0
    if policy in ("uniform5", "fixed8", "width16", "linear5"):
        for g, matrix in enumerate(weights.matrices):
            flags = (encoded.codes[:, g] < -8) | (encoded.codes[:, g] > 7)
            nonzero = torch.count_nonzero(matrix[:, : weights.outputs], dim=1).numpy()
            repairs += int(np.sum(flags * nonzero[None, :], dtype=np.int64))
    counts.update(
        diagnostic_nonzero_weight_repair_products=repairs,
        mathematical_macs=len(rows) * shape[-1] * weights.outputs,
        integer_group_products=len(rows) * len(weights.matrices),
        padded_integer_macs=len(rows)
        * len(weights.matrices)
        * 256
        * weights.steps.shape[1],
    )
    return output.reshape(*shape[:-1], weights.outputs), counts


@contextmanager
def changed_linears(layers, bank, policy, records, *, encoder=encode, observers=None):
    if set(layers) != set(bank):
        raise ValueError("integer bank must exactly cover selected layers")
    if observers is not None and set(observers) != set(layers):
        raise ValueError("observers must exactly cover selected layers")
    originals = {name: layer.forward for name, layer in layers.items()}

    def replace(name, layer):
        def forward(values):
            output, counts = linear(
                values,
                bank[name],
                layer.bias,
                policy,
                encoder=encoder,
                observer=None if observers is None else observers[name],
            )
            row = records.setdefault(name, dict(calls=0))
            row["calls"] += 1
            for key, value in counts.items():
                if value is not None:
                    row[key] = row.get(key, 0) + value
            return output

        return forward

    try:
        for name, layer in layers.items():
            layer.forward = replace(name, layer)
        yield
    finally:
        for name, layer in layers.items():
            layer.forward = originals[name]

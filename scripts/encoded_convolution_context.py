"""Reversible Conv3d substitution for encoded numerical experiments.

Policies select fixed filter algorithms; this is not an adaptive quality/energy
controller. Preparation is lazy and reused within a context. Parent padding and
state handling remain outside the actual inner convolution being replaced.
"""

from contextlib import contextmanager
from math import prod

import torch

from array_evidence_audit import array_identity
from convolution3d_runtime import SCHEMES
from encoded_convolution3d import convolution, prepare


def eligible(model):
    return {
        name: layer
        for name, layer in model.named_modules()
        if isinstance(layer, torch.nn.Conv3d)
        and layer.kernel_size == (3, 3, 3)
        and layer.stride == layer.dilation == (1, 1, 1)
        and layer.groups == 1
        and layer.padding_mode == "zeros"
        and isinstance(layer.padding, tuple)
    }


def weight_record(plan):
    return dict(
        scheme=plan.kind,
        encoded_weight_identities={
            key: array_identity(value.detach().cpu().numpy())
            for key, value in (
                ("weight_codes", plan.weights.codes),
                ("weight_scales", plan.weights.scales),
            )
        },
    )


def weight_version(weight):
    """Storage identity plus an update counter when Torch provides one."""
    return (
        weight.data_ptr(),
        tuple(weight.shape),
        weight.dtype,
        weight.device,
        None if torch.is_inference(weight) else weight._version,
    )


@contextmanager
def modified(
    model,
    record,
    *,
    schemes=None,
    tile_batch=16,
    inverse_graph="default",
    progress=None
):
    layers = eligible(model)
    if schemes is None:
        schemes = {name: "spatial-sfc46" for name in layers}
    if (
        set(schemes) != set(layers)
        or any(value not in SCHEMES for value in schemes.values())
        or type(tile_batch) is not int
        or tile_batch < 1
        or inverse_graph not in ("default", "temporal-factorized")
        or (
            inverse_graph != "default"
            and any(kind != "temporal-f2-spatial-sfc46" for kind in schemes.values())
        )
    ):
        raise ValueError(
            "a supported fixed scheme for every eligible layer is required"
        )
    record["weight_preparation"] = []
    record.setdefault("calls", [])
    missing = object()
    originals = {
        name: layer.__dict__.get("forward", missing) for name, layer in layers.items()
    }
    prepared = {}
    versions = {}

    def replacement(name, layer):
        def forward(values):
            if name not in prepared:
                plan = prepare(layer.weight, schemes[name])
                prepared[name] = plan
                versions[name] = weight_version(layer.weight)
                plans = (
                    (plan.primary,) if plan.tail is None else (plan.primary, plan.tail)
                )
                record["weight_preparation"].append(
                    dict(layer=name, plans=[weight_record(item) for item in plans])
                )
                if progress is not None:
                    progress()
            if weight_version(layer.weight) != versions[name]:
                raise ValueError("convolution weights changed after preparation")
            result, stats = convolution(
                values,
                prepared[name],
                layer.bias,
                padding=layer.padding,
                tile_batch=tile_batch,
                inverse_graph=inverse_graph,
            )
            record["calls"].append(
                dict(
                    layer=name,
                    input_shape=list(values.shape),
                    input_dtype=str(values.dtype),
                    output_dtype=str(result.dtype),
                    native_dense_macs=result.numel() * layer.in_channels * 27,
                    mathematical_output_scalars=prod(result.shape),
                    **stats,
                )
            )
            if progress is not None:
                progress()
            return result

        return forward

    try:
        for name, layer in layers.items():
            layer.forward = replacement(name, layer)
        yield
    finally:
        for name, layer in layers.items():
            if originals[name] is missing:
                del layer.forward
            else:
                layer.forward = originals[name]

"""Model-layer integration for live paired-observer convolution experiments.

Records actual decisions and per-call work. Narrow-channel layers retain the
established BF16-F4 comparison path. Weight preparation is immutable per case.
"""

from contextlib import contextmanager, ExitStack
import hashlib
from pathlib import Path

import numpy as np
import torch

from layer_product_statistics import record_layer_products
from paired_bilinear_convolution import convolution
from paired_bilinear_runtime import prepare
from paired_integer_observer import FORMATS as INTEGER_FORMATS, IntegerGeometry
from paired_shared_weights import candidates, prepare as prepare_shared
from streamed_bilinear_receiver import prepare as prepare_spatial
from winograd_decoder_pilot import modified
from zero_product_rows import elide_zero_rows


def tensor_digest(value):
    raw = value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def preparation_record(name, family, *, plane_hashes=False):
    weights = family.weights
    row = {
        "layer": name,
        "family": family.kind,
        "channels": weights.channels,
        "outputs": weights.codes.shape[-1],
        "weight_code_bytes": weights.codes.numel(),
        "weight_scale_bytes": weights.scales.numel() * 4,
        "weight_codes_sha256": tensor_digest(weights.codes),
        "weight_scales_sha256": tensor_digest(weights.scales),
        "stored_factor_bytes": family.stored_factor_bytes,
        "decoded_factor_bytes": 0,
    }
    if plane_hashes:
        row["logical_weight_plane_sha256"] = [
            tensor_digest(plane) for plane in weights.codes
        ]
    if family.geometry is not None:
        geometry = family.geometry
        row["decoded_factor_bytes"] = geometry.runtime_metadata_bytes
        keys = (
            geometry.tensors
            if isinstance(geometry, IntegerGeometry)
            else ("delta_factor", "source_factor", "residual_factor")
        )
        row["decoded_factor_sha256"] = {
            key: tensor_digest(getattr(geometry, key)) for key in keys
        }
        if isinstance(geometry, IntegerGeometry):
            row["observer_arithmetic"] = {
                "coefficient_bits": geometry.coefficient_bits,
                "component_bits": geometry.component_bits,
                "execution_container": "torch.int64",
                "postscale_dtype": "torch.float32",
                "fractional_bits": 7,
            }
            if geometry.coefficient_encoding != "linear":
                row["observer_arithmetic"][
                    "coefficient_encoding"
                ] = geometry.coefficient_encoding
    return row


def shared_preparation(prepared, record):
    """Return only shared views; no old first-family code tensor is retained."""
    views, plans = {}, {}
    record["shared_weight_banks"] = []
    mapping, exponents = candidates()
    for name, families in prepared.items():
        views[name], plans[name] = prepare_shared(families)
        plan = plans[name]
        weights = plan.weights
        record["shared_weight_banks"].append(
            {
                "layer": name,
                "candidate_second_planes": list(mapping),
                "candidate_proportional_exponents": list(exponents),
                "accepted_aliases": list(weights.accepted_aliases),
                "first_physical_planes": list(weights.first.plane_ids),
                "second_physical_planes": list(weights.second.plane_ids),
                "bank_code_shape": list(weights.bank.codes.shape),
                "bank_codes_sha256": tensor_digest(weights.bank.codes),
                "physical_weight_plane_sha256": [
                    tensor_digest(plane) for plane in weights.bank.codes
                ],
                "rhs_panel_nonzero": weights.bank.panel_nonzero.cpu().tolist(),
                "bank_code_bytes": weights.bank.storage_bytes,
                "independent_code_bytes": weights.independent_code_bytes,
                "metadata_bytes_including_original_scales": weights.metadata_bytes,
                "receiver_plan_index_bytes": plan.metadata_bytes,
                "preparation_new_code_copy_bytes": weights.preparation_new_code_copy_bytes,
                "preparation_peak_code_bytes": weights.preparation_peak_code_bytes,
                "scope": "immutable code aliases; original scales and observer factors are separate; cold programming per source-row epoch",
            }
        )
    return views, plans


@contextmanager
def changed_wide(
    layers,
    record,
    *,
    mode,
    format,
    margin,
    tile_batch,
    output,
    shared_weights=False,
    stream_inverse=False,
    reference_policy=None,
):
    originals = {name: layer.forward for name, layer in layers.items()}
    names = ("f2", "sfc46") if mode == "auto" else (mode,)
    prepared = {
        name: {
            family: prepare(
                layer.weight,
                family=family,
                observer_format=format if mode == "auto" else None,
            )
            for family in names
        }
        for name, layer in layers.items()
    }
    record["routed_weight_preparation"] = [
        preparation_record(name, family, plane_hashes=shared_weights)
        for name, families in prepared.items()
        for family in families.values()
    ]
    plans = {}
    if shared_weights:
        prepared, plans = shared_preparation(prepared, record)
    streamed = (
        {name: prepare_spatial(prepared[name], plan) for name, plan in plans.items()}
        if stream_inverse
        else {}
    )
    output = Path(output)

    def replacement(name, layer):
        def forward(values):
            reference_call = (
                reference_policy.for_call(name, values.shape, len(record["calls"]))
                if reference_policy is not None
                else None
            )
            result, stats, decisions = convolution(
                values,
                prepared[name],
                layer.bias,
                mode=mode,
                margin=margin,
                tile_batch=tile_batch,
                padding=layer.padding[0],
                shared_plan=plans.get(name),
                stream_plan=streamed.get(name),
                reference_choice=reference_call,
            )
            if reference_call is not None:
                stats["reference_policy"] = reference_call.finish(result.shape)
            directory = output / record["case"] / "decisions"
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"call-{len(record['calls']):06d}.npz"
            if path.exists():
                raise ValueError(
                    "decision evidence must not overwrite an existing call"
                )
            np.savez_compressed(
                path, **{key: value.numpy() for key, value in decisions.items()}
            )
            record["calls"].append(
                {
                    "layer": name,
                    "input_shape": list(values.shape),
                    "output_shape": list(result.shape),
                    **stats,
                    "decisions": str(path.relative_to(output)),
                    "decisions_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
            return result

        return forward

    try:
        for name, layer in layers.items():
            layer.forward = replacement(name, layer)
        yield
    finally:
        for name, layer in layers.items():
            layer.forward = originals[name]


@contextmanager
def routed(
    layers,
    record,
    *,
    mode,
    format,
    margin,
    tile_batch,
    output,
    zero_aware=True,
    narrow_tile_batch=64,
    shared_weights=False,
    stream_inverse=False,
    reference_policy=None,
):
    if mode not in ("auto", "f2", "sfc46") or (
        mode == "auto" and format not in ("fp32", "pot", "dyadic3", *INTEGER_FORMATS)
    ):
        raise ValueError("known routing mode and live-observer format required")
    if shared_weights and mode != "auto":
        raise ValueError("shared paired weights require auto mode")
    if stream_inverse and not shared_weights:
        raise ValueError("spatial inverse requires shared paired weights")
    if reference_policy is not None and (
        not shared_weights
        or mode != "auto"
        or reference_policy.case["observer_format"] != format
        or reference_policy.case["margin"] != margin
    ):
        raise ValueError(
            "offline replay requires matching shared auto format and margin"
        )
    narrow = {
        name: layer
        for name, layer in layers.items()
        if 36 * ((layer.in_channels + 127) // 128)
        <= 64 * ((layer.in_channels + 255) // 256)
    }
    wide = {name: layer for name, layer in layers.items() if name not in narrow}
    record.update(
        narrow_layers=list(narrow),
        wide_layers=list(wide),
        mode=mode,
        observer_format=format,
        margin=margin,
    )
    with ExitStack() as stack:
        record.update(
            stack.enter_context(
                modified(narrow, "f4-bf16", record["calls"], narrow_tile_batch)
            )
        )
        stack.enter_context(
            changed_wide(
                wide,
                record,
                mode=mode,
                format=format,
                margin=margin,
                tile_batch=tile_batch,
                output=output,
                shared_weights=shared_weights,
                stream_inverse=stream_inverse,
                reference_policy=reference_policy,
            )
        )
        if zero_aware:
            record["product_execution"] = stack.enter_context(elide_zero_rows())
            stack.enter_context(record_layer_products(layers, record["calls"]))
        yield
        if reference_policy is not None:
            record["reference_policy"] = reference_policy.finish(record["calls"])

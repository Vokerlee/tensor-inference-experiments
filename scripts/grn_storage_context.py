"""CPU oracle for compressed retention across a global-normalization barrier.

Original-stat and recomputed-stat modes use the same selected source query.
All original tensors remain available for numerical diagnostics in this oracle;
no deployed storage schedule or traffic saving is established by these hooks.
"""

from contextlib import contextmanager

import numpy as np
import torch

from array_evidence_audit import array_identity
from bf16_exponent_storage import decode as decode_exponents, encode as encode_exponents
from bf16_quantizer_storage import bf16_bits
from code_budget_torch import POLICIES, Policy, transform
from packet_source_torch import transform as transform_packet


MODES = ("fp32-order", "preserved", "recomputed", "bf16-preserved", "bf16-recomputed")
STORAGE_POLICIES = {
    name: policy for name, policy in POLICIES.items() if policy.coarse_width != 7
}
STORAGE_POLICIES.update(
    {
        f"{name}468-t{j}": Policy("packet", tolerance_bits=j, mapping=allocation)
        for name, allocation in (("packet", "pooled"), ("cell", "cells"))
        for j in (2, 3, 4)
    }
)


def lossless_bf16_count(values):
    """Count the existing lossless exponent32 layout, including all metadata."""
    raw = bf16_bits(values)
    if raw.shape[-1] % 32:
        raise ValueError("whole32-channel cells required by this comparison")
    cells = raw.reshape(len(raw), -1, 32)
    maximum_exponent = ((cells & 32767).max(-1) >> 7).astype(np.int16)
    exponent = (cells >> 7) & 255
    tails = int(((exponent > 0) & (maximum_exponent[..., None] - exponent >= 14)).sum())
    groups = cells.size // 32
    return {
        "group": 32,
        "groups": groups,
        "tails": tails,
        "encoded_bytes": 3 * cells.size // 2 + 6 * groups + 4 + tails,
        "scope": "Counted existing exponent32 layout with sign/mantissa, max headers, uint32 offsets and exponent escapes",
    }


def evaluate(values, layer, mode, *, sample=False, group=256, policy_name="fine8"):
    if group not in (128, 256):
        raise ValueError("source storage groups must have128 or256 channels")
    if mode not in MODES or values.ndim != 4 or layer.channel_dim != -1:
        raise ValueError("a declared mode and NHWC GRN are required")
    if values.device.type != "cpu" or values.dtype != torch.float32:
        raise ValueError("CPU FP32 GRN input required")
    if policy_name not in STORAGE_POLICIES or (
        policy_name != "fine8" and (mode == "fp32-order" or mode.startswith("bf16-"))
    ):
        raise ValueError("integer storage policy requires an integer GRN mode")
    source_arrays = {}
    original_g = values.norm(p=2, dim=layer.spatial_dim, keepdim=True)
    original_n = original_g / (original_g.mean(dim=-1, keepdim=True) + layer.eps)
    if mode == "fp32-order":
        changed = values
        source_record = None
        changed_g = original_g
    elif mode.startswith("bf16-"):
        changed = values.to(torch.bfloat16).float()
        source_record = None
        changed_g = changed.norm(p=2, dim=layer.spatial_dim, keepdim=True)
    else:
        policy = STORAGE_POLICIES[policy_name]
        if policy.mode == "packet":
            if group != 128:
                raise ValueError(
                    "shared-scale packet storage requires128-value range groups"
                )
            changed, source_record, source_arrays = transform_packet(
                values, tolerance_bits=policy.tolerance_bits, allocation=policy.mapping
            )
        else:
            changed, source_record, source_arrays = transform(
                values, policy, group=group, storage_diagnostics=True
            )
        # This second norm is diagnostic only in the original-stat path.
        changed_g = changed.norm(p=2, dim=layer.spatial_dim, keepdim=True)
    changed_n = changed_g / (changed_g.mean(dim=-1, keepdim=True) + layer.eps)
    recomputed = mode.endswith("recomputed")
    selected_n = changed_n if recomputed else original_n
    bias, weight = layer.bias.view(layer.wb_shape), layer.weight.view(layer.wb_shape)
    result = changed + torch.addcmul(bias, weight, changed * selected_n)
    reference = values + torch.addcmul(bias, weight, values * original_n)
    error = result.double() - reference.double()
    reference_energy = reference.double().square().sum()
    rows = values.numel() // values.shape[-1]
    channels = values.shape[-1]
    record = {
        "mode": mode,
        "shape": list(values.shape),
        "source_record": source_record,
        "storage_group": group,
        "storage_policy": policy_name,
        "original_fp32_bytes": values.numel() * 4,
        "hypothetical_compact_int8_scale_bytes": rows
        * (channels + 4 * ((channels + group - 1) // group)),
        "hypothetical_padded_int8_scale_bytes": rows
        * ((channels + group - 1) // group)
        * (group + 4),
        "original_norm_state_bytes": original_g.numel() * 4,
        "grn_local_error_squared": float(error.square().sum()),
        "grn_reference_squared_norm": float(reference_energy),
        "grn_local_relative_l2": (
            float(torch.sqrt(error.square().sum() / reference_energy))
            if reference_energy > 0
            else None
        ),
        "used_original_statistics": not recomputed,
        "storage_bits": (
            32 if mode == "fp32-order" else (16 if mode.startswith("bf16-") else 8)
        ),
        "eps": layer.eps,
    }
    arrays = {
        "original_g": original_g.numpy().copy(),
        "changed_g": changed_g.numpy().copy(),
        "selected_n": selected_n.numpy().copy(),
    }
    arrays.update({"source_" + name: value for name, value in source_arrays.items()})
    if source_record:
        policy = STORAGE_POLICIES[policy_name]
        width_values = source_record["selected_width_values"]
        width_groups = source_record["selected_width_groups"]
        code_bytes = (
            sum(int(bits) * count for bits, count in width_values.items()) + 7
        ) // 8
        padded_bytes = (
            sum(
                int(bits) * count * source_record.get("precision_group_size", group)
                for bits, count in width_groups.items()
            )
            + 7
        ) // 8
        scales = source_record["groups"] * 4
        tags = (
            source_record["groups"]
            if policy.mode in ("family", "budget", "hybrid", "packet")
            else 0
        )
        descriptors = 4 * ((channels + group - 1) // group + 1) if tags else 0
        record["conditional_source_bytes"] = {
            "compact_code_bytes": code_bytes,
            "padded_code_bytes": padded_bytes,
            "scale_bytes": scales,
            "width_tag_bytes": tags,
            "plane_offset_bytes": descriptors,
            "compact_total_bytes": code_bytes + scales + tags + descriptors,
            "padded_total_bytes": padded_bytes + scales + tags + descriptors,
            "reader_contract": "Sequential per source plane with one plane-start/terminal offset table; arbitrary views are outside this count",
            "observer_summary_bytes_transient": source_record["summary_array_bytes"],
        }
        used_widths = [int(bits) for bits, count in width_groups.items() if count]
        record["storage_bits"] = used_widths[0] if len(used_widths) == 1 else None
    if mode.startswith("bf16-"):
        source = changed.reshape(rows, channels).numpy()
        record["lossless_bf16_exponent32"] = lossless_bf16_count(source)
        if sample:
            encoded = encode_exponents(source)
            if (
                encoded.payload_bytes
                != record["lossless_bf16_exponent32"]["encoded_bytes"]
                or decode_exponents(encoded).tobytes() != source.tobytes()
            ):
                raise ValueError("lossless BF16 count/roundtrip differs")
            record["lossless_bf16_first_input_actual_roundtrip"] = True
    if sample:
        indices = np.linspace(0, rows - 1, min(4, rows), dtype=np.int64)
        arrays["sample_indices"] = indices
        for label, value in (
            ("source", values),
            ("stored", changed),
            ("result", result),
            ("reference", reference),
        ):
            arrays["sample_" + label] = (
                value.reshape(rows, channels)[indices].numpy().copy()
            )
    record["array_identities"] = {
        key: array_identity(value) for key, value in arrays.items()
    }
    return result, record, arrays


@contextmanager
def modified_grns(layers, mode, records, choices, *, group=256, policy_name="fine8"):
    originals = {name: layer.forward for name, layer in layers.items()}
    seen = set()

    def replacement(name, layer):
        def forward(values):
            result, record, arrays = evaluate(
                values,
                layer,
                mode,
                sample=name not in seen,
                group=group,
                policy_name=policy_name,
            )
            seen.add(name)
            index = len(records)
            keys = {key: f"grn_{index:05d}_{key}" for key in arrays}
            choices.update({keys[key]: value for key, value in arrays.items()})
            record.update(layer=name, array_keys=keys)
            records.append(record)
            return result

        return forward

    try:
        for name, layer in layers.items():
            layer.forward = replacement(name, layer)
        yield
    finally:
        for name, layer in layers.items():
            layer.forward = originals[name]

"""CPU numerical Linear wrapper for code-only activation budgets.

Torch executes reconstructed FP32 operands. This is not a packed low-bit engine
or hardware timing model. All original tensors remain available in this oracle;
no memory-traffic reduction is established by its hooks.
"""

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as functional

from integer_precision_budget import map_codes, observe, select
from integer_precision_family import (
    choose as choose_family,
    map_query,
    observe as observe_family,
)
from linear_pair_storage import linear_steps
from source_storage_counts import fine8_counts


@dataclass(frozen=True)
class Policy:
    mode: str
    coarse_width: int = 4
    threshold: int = 2
    tolerance_bits: int = 3
    period: int = 3
    low_slots: int = 2
    mapping: str = "linear"


POLICIES = {
    "fine8": Policy("fine"),
    "uniform4": Policy("coarse"),
    "uniform6": Policy("coarse", coarse_width=6),
    "direct4": Policy("direct"),
    "direct6": Policy("direct", coarse_width=6),
    "uniform7": Policy("coarse", coarse_width=7),
    "periodic4-1of12": Policy("periodic", period=12, low_slots=1),
    "periodic6-2of3": Policy("periodic", coarse_width=6),
    "phase4-1of12": Policy("phase", period=12, low_slots=1),
    "phase6-2of3": Policy("phase", coarse_width=6),
    "budget4-t2": Policy("budget", tolerance_bits=2),
    "budget4-t3": Policy("budget"),
    "budget6-t4": Policy("budget", coarse_width=6, tolerance_bits=4),
    "prune1-t6": Policy("prune", threshold=1, tolerance_bits=6),
    "prune2-t5": Policy("prune", tolerance_bits=5),
    "prune2-t3": Policy("prune"),
    "hybrid4-prune2-t3": Policy("hybrid"),
    "linear468-t2": Policy("family", tolerance_bits=2),
    "linear468-t3": Policy("family", tolerance_bits=3),
    "linear468-t4": Policy("family", tolerance_bits=4),
    "shift468-t2": Policy("family", tolerance_bits=2, mapping="shift"),
    "shift468-t3": Policy("family", tolerance_bits=3, mapping="shift"),
    "shift468-t4": Policy("family", tolerance_bits=4, mapping="shift"),
    "uniform-shift4": Policy("shift", mapping="shift"),
    "uniform-shift6": Policy("shift", coarse_width=6, mapping="shift"),
}


def transform(values, policy, *, group=256, storage_diagnostics=False):
    if group not in (128, 256):
        raise ValueError("a K128 or K256 source group is required")
    if values.device.type != "cpu" or values.dtype != torch.float32 or values.ndim < 2:
        raise ValueError("finite CPU FP32 Linear operands required")
    source = values.detach().numpy().reshape(-1, values.shape[-1])
    if not np.isfinite(source).all():
        raise ValueError("nonfinite matrix source")
    width = source.shape[-1]
    cells = np.pad(source, ((0, 0), (0, (-width) % group))).reshape(
        len(source), -1, group
    )
    maximum = np.max(np.abs(cells), axis=-1)
    step = linear_steps(maximum, 127)
    fine = np.rint(cells / step[..., None]).astype(np.int8)
    baseline = fine.astype(np.float32) * step[..., None]
    changed = baseline.copy()
    coarse_selected = np.zeros(maximum.shape, dtype=bool)
    prune_selected = np.zeros(maximum.shape, dtype=bool)
    zero_mask = fine == 0
    after_zero = zero_mask.copy()
    summary_bytes = 0
    family = None
    coarse6_selected = np.zeros(maximum.shape, dtype=bool)
    if policy.mode in ("family", "shift"):
        if policy.mode == "shift" and policy.coarse_width not in (4, 6):
            raise ValueError("a fixed shift query must have4 or6 bits")
        if policy.mode == "family":
            family = observe_family(fine, mapping=policy.mapping)
            widths = choose_family(
                family, tolerance_bits=policy.tolerance_bits, fp32_store_guard=True
            )
            summary_bytes = family.payload_bytes
        else:
            widths = np.full(maximum.shape, policy.coarse_width, dtype=np.uint8)
        coarse_selected, coarse6_selected = widths < 8, widths == 6
        for bits in (4, 6):
            candidate = map_query(fine, policy.mapping, bits)
            candidate_step = (
                linear_steps(maximum, (1 << (bits - 1)) - 1)
                if policy.mapping == "linear"
                else np.ldexp(step, 8 - bits)
            )
            chosen = widths == bits
            changed = np.where(
                chosen[..., None],
                candidate.astype(np.float32) * candidate_step[..., None],
                changed,
            )
            after_zero = np.where(chosen[..., None], candidate == 0, after_zero)
    if policy.mode in ("coarse", "direct", "budget", "hybrid", "periodic", "phase"):
        candidate = map_codes(fine, kind="linear", parameter=policy.coarse_width)
        coarse_step = linear_steps(maximum, 2 ** (policy.coarse_width - 1) - 1)
        if policy.mode == "direct":
            candidate = np.rint(cells / coarse_step[..., None]).astype(np.int8)
        if policy.mode in ("coarse", "direct"):
            coarse_selected[:] = True
        elif policy.mode in ("periodic", "phase"):
            if not 0 <= policy.low_slots <= policy.period or policy.period < 1:
                raise ValueError(
                    "valid content-independent period and low slots required"
                )
            indices = np.arange(maximum.size).reshape(maximum.shape)
            if policy.mode == "phase":
                indices = (
                    np.arange(maximum.shape[0])[:, None]
                    + np.arange(maximum.shape[1])[None, :]
                )
            coarse_selected = (indices % policy.period) < policy.low_slots
        else:
            summary = observe(fine, parameter=policy.coarse_width)
            coarse_selected = select(
                summary, tolerance_bits=policy.tolerance_bits, fp32_store_guard=True
            )
            summary_bytes += summary.payload_bytes
        changed = np.where(
            coarse_selected[..., None],
            candidate.astype(np.float32) * coarse_step[..., None],
            changed,
        )
        after_zero = np.where(coarse_selected[..., None], candidate == 0, after_zero)
    if policy.mode in ("prune", "hybrid"):
        candidate = map_codes(fine, kind="prune", parameter=policy.threshold)
        summary = observe(fine, kind="prune", parameter=policy.threshold)
        prune_selected = (
            select(summary, tolerance_bits=policy.tolerance_bits, fp32_store_guard=True)
            & ~coarse_selected
        )
        summary_bytes += summary.payload_bytes
        changed = np.where(
            prune_selected[..., None],
            candidate.astype(np.float32) * step[..., None],
            changed,
        )
        after_zero = np.where(prune_selected[..., None], candidate == 0, after_zero)
    if policy.mode not in (
        "fine",
        "coarse",
        "direct",
        "budget",
        "prune",
        "hybrid",
        "periodic",
        "phase",
        "family",
        "shift",
    ):
        raise ValueError("unknown numerical policy")
    if not np.isfinite(baseline).all() or not np.isfinite(changed).all():
        raise ValueError("finite FP32 reconstructed products required")
    lengths = np.minimum(group, width - group * np.arange(maximum.shape[-1]))
    norm = (baseline.astype(np.float64) ** 2).sum(-1)
    difference = changed.astype(np.float64) - baseline.astype(np.float64)
    error = (difference**2).sum(-1)
    ratio = np.divide(error, norm, out=np.zeros_like(error), where=norm > 0)
    selected = coarse_selected | prune_selected
    checked = policy.mode in ("budget", "prune", "hybrid", "family")
    record = {
        "rows": len(source),
        "K": width,
        "group_size": group,
        "groups": maximum.size,
        "coarse_groups": int(coarse_selected.sum()),
        "prune_groups": int(prune_selected.sum()),
        "coarse_logical_reduction_values": int((coarse_selected * lengths).sum()),
        "source_values": source.size,
        "fine_zero_values": int(zero_mask.reshape(len(source), -1)[:, :width].sum()),
        "selected_zero_values": int(
            after_zero.reshape(len(source), -1)[:, :width].sum()
        ),
        "summary_array_bytes": summary_bytes,
        "maximum_increment_relative_to_fine_after_fp32_store": float(
            np.sqrt(ratio.max())
        ),
        "fp64_diagnostic_poststore_budget_violations": (
            int(
                np.count_nonzero(
                    selected & (ratio > 2.0 ** (-2 * policy.tolerance_bits))
                )
            )
            if checked
            else None
        ),
    }
    masks = {
        "coarse": np.packbits(coarse_selected.ravel(), bitorder="little"),
        "prune": np.packbits(prune_selected.ravel(), bitorder="little"),
    }
    if policy.mode in ("family", "shift"):
        record.update(
            family_mapping=policy.mapping,
            family_tolerance_bits=policy.tolerance_bits,
            coarse4_groups=int((coarse_selected & ~coarse6_selected).sum()),
            coarse6_groups=int(coarse6_selected.sum()),
            coarse6_logical_reduction_values=int((coarse6_selected * lengths).sum()),
        )
        masks["coarse6"] = np.packbits(coarse6_selected.ravel(), bitorder="little")
        if family is not None:
            masks["budget_family"] = family.payload
    if storage_diagnostics:
        coarse_values = record["coarse_logical_reduction_values"]
        six_groups = (
            int(coarse6_selected.sum())
            if policy.mode in ("family", "shift")
            else (record["coarse_groups"] if policy.coarse_width == 6 else 0)
        )
        six = (
            int((coarse6_selected * lengths).sum())
            if policy.mode in ("family", "shift")
            else (coarse_values if policy.coarse_width == 6 else 0)
        )
        if (
            coarse_values
            and policy.mode not in ("family", "shift")
            and policy.coarse_width not in (4, 6)
        ):
            raise ValueError("storage diagnostics support source widths4/6/8")
        record["selected_width_values"] = {
            "4": coarse_values - six,
            "6": six,
            "8": source.size - coarse_values,
        }
        record["selected_width_groups"] = {
            "4": record["coarse_groups"] - six_groups,
            "6": six_groups,
            "8": record["groups"] - record["coarse_groups"],
        }
        delta = difference.reshape(len(source), -1)[:, :width]
        squared = float(np.square(delta).sum())
        total = float(delta.sum())
        record.update(
            increment_signed_mean_vs_fine8=total / source.size,
            increment_rms_vs_fine8=float(np.sqrt(squared / source.size)),
            constant_direction_error_fraction=(
                total * total / (source.size * squared) if squared else 0
            ),
            lossless_fine8_counts=fine8_counts(fine, width),
        )
    result = changed.reshape(len(source), -1)[:, :width].copy().reshape(values.shape)
    return torch.from_numpy(result), record, masks


@contextmanager
def modified_linears(layers, policy, records, choices):
    originals = {name: layer.forward for name, layer in layers.items()}

    def replacement(name, layer):
        def forward(values):
            changed, record, masks = transform(values, policy)
            output = functional.linear(changed, layer.weight, layer.bias)
            index = len(records)
            record.update(
                layer=name,
                N=layer.out_features,
                logical_macs=record["rows"] * record["K"] * layer.out_features,
                coarse_logical_macs=record["coarse_logical_reduction_values"]
                * layer.out_features,
            )
            for kind, array in masks.items():
                choices[f"{kind}_{index:05d}"] = array
            records.append(record)
            return output

        return forward

    try:
        for name, layer in layers.items():
            layer.forward = replacement(name, layer)
        yield
    finally:
        for name, layer in layers.items():
            layer.forward = originals[name]

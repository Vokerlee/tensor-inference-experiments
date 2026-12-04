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
from linear_pair_storage import linear_steps


@dataclass(frozen=True)
class Policy:
    mode: str
    coarse_width: int = 4
    threshold: int = 2
    tolerance_bits: int = 3
    period: int = 3
    low_slots: int = 2


POLICIES = {
    "fine8": Policy("fine"),
    "uniform4": Policy("coarse"),
    "uniform6": Policy("coarse", coarse_width=6),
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
}


def transform(values, policy, *, group=256):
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
    if policy.mode in ("coarse", "budget", "hybrid", "periodic", "phase"):
        candidate = map_codes(fine, kind="linear", parameter=policy.coarse_width)
        coarse_step = linear_steps(maximum, 2 ** (policy.coarse_width - 1) - 1)
        if policy.mode == "coarse":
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
        "budget",
        "prune",
        "hybrid",
        "periodic",
        "phase",
    ):
        raise ValueError("unknown numerical policy")
    if not np.isfinite(baseline).all() or not np.isfinite(changed).all():
        raise ValueError("finite FP32 reconstructed products required")
    lengths = np.minimum(group, width - group * np.arange(maximum.shape[-1]))
    norm = (baseline.astype(np.float64) ** 2).sum(-1)
    error = ((changed.astype(np.float64) - baseline.astype(np.float64)) ** 2).sum(-1)
    ratio = np.divide(error, norm, out=np.zeros_like(error), where=norm > 0)
    selected = coarse_selected | prune_selected
    checked = policy.mode in ("budget", "prune", "hybrid")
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
            choices[f"coarse_{index:05d}"] = masks["coarse"]
            choices[f"prune_{index:05d}"] = masks["prune"]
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

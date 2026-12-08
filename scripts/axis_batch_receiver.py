"""One configured current-axis policy per patch batch, using CPU INT8 products.

Weights are prepared once per convolution; current source grids are reused across
N panels. Diagnostic encodings/statistics are software reference work, not a
physical streaming encoder, buffer schedule, target clock or energy measurement.
"""

from dataclasses import dataclass

import numpy as np
import torch

from array_evidence_audit import array_identity
from batched_axis_scatter import BatchedAxisScatter
from inverse_axis_scale_sharing import shared, select, orient, ungroup_view
from post_control_batch_dots import direct
from producer_batch_receiver import Prepared, Replay
from raw_winograd_frontends import transform
from winograd_column_scatter import assemble_tiles
from winograd_precision_control import Encoding
from winograd_reference import transform_weights, transforms

MODES = (
    "coordinate",
    "weight-axis",
    "axis-early",
    "axis-late",
    "range1.5",
    "range2.0",
    "range4.0",
    *(f"fixed{i}" for i in range(4)),
)


@dataclass(frozen=True)
class AxisPrepared(Prepared):
    axis: str
    shared_weights: bool


@torch.inference_mode()
def prepare(weight, bias=None, *, axis, shared_weights, weight_encoding=shared):
    if (
        axis not in ("row", "column")
        or type(shared_weights) is not bool
        or not callable(weight_encoding)
        or weight.dtype != np.float32
        or weight.ndim != 4
        or min(weight.shape) < 1
        or weight.shape[-2:] != (3, 3)
        or not np.isfinite(weight).all()
        or (
            bias is not None
            and (
                bias.dtype != np.float32
                or bias.shape != (len(weight),)
                or not np.isfinite(bias).all()
            )
        )
    ):
        raise ValueError(
            "finite3x3 weights/bias and declared axis/weight-sharing required"
        )
    kernel = transform_weights(
        torch.from_numpy(weight), transforms(2, dtype=torch.float32)
    ).numpy()
    banks = {}
    for first in range(0, weight.shape[1], 256):
        encoding = weight_encoding(
            kernel[:, first : first + 256].transpose(0, 2, 1),
            axis if shared_weights else "coordinate",
        )
        encoding = orient(encoding, axis)
        for panel in range(0, len(weight), 128):
            for plane in range(16):
                codes = encoding.codes[plane, panel : panel + 128].astype(np.int8)
                steps = encoding.steps[plane, panel : panel + 128].copy()
                codes.flags.writeable = steps.flags.writeable = False
                banks[panel, first, plane] = Encoding(codes, steps)
    return AxisPrepared(
        weight.shape[1],
        len(weight),
        banks,
        None if bias is None else bias.copy(),
        axis,
        shared_weights,
    )


def mix_grids(base, proposed, flags, axis):
    planes = ungroup_view(
        np.broadcast_to(flags[:, :, None], (4, flags.shape[1], 4)), axis
    )
    return Encoding(
        np.where(planes[:, :, None], proposed.codes, base.codes),
        np.where(planes, proposed.steps, base.steps),
    )


def source_encoding(values, mode, axis, *, forced_flags=None):
    base = shared(values, "coordinate")
    flags = np.zeros((4, values.shape[1]), bool)
    selected = base
    if mode not in ("coordinate", "weight-axis"):
        proposed = shared(values, axis)
        if mode.startswith("range"):
            selected, decision = select(
                values, base, proposed, axis=axis, ratio=float(mode[5:])
            )
            flags = decision["admitted"]
        elif mode.startswith("fixed"):
            flags[int(mode[-1])] = True
            selected = mix_grids(base, proposed, flags, axis)
        else:
            selected = proposed
            flags[:] = mode == "axis-late"
    natural = flags.copy()
    if forced_flags is not None:
        if (
            not mode.startswith("range")
            or forced_flags.dtype != bool
            or forced_flags.shape != flags.shape
        ):
            raise ValueError(
                "counterfactual replay requires matching Boolean range-policy flags"
            )
        flags = forced_flags.copy()
        selected = mix_grids(base, proposed, flags, axis)
    reconstructed = selected.codes.astype(np.float32) * selected.steps[:, :, None]
    error = reconstructed.astype(np.float64) - values.astype(np.float64)
    statistics = dict(
        source_identity=array_identity(values),
        source_codes=array_identity(selected.codes),
        source_steps=array_identity(selected.steps),
        baseline_steps=base.steps.tolist(),
        source_active=np.any(values != 0, axis=-1).tolist(),
        admitted=flags.tolist(),
        shared_groups=int(flags.sum()),
        eligible_groups=flags.size,
        range_compares=flags.size if mode.startswith("range") else 0,
        natural_admitted=natural.tolist(),
        counterfactual_mode_changes=int(np.count_nonzero(flags != natural)),
        source_sse=float(np.square(error).sum()),
        source_energy=float(np.square(values.astype(np.float64)).sum()),
        current_range_values=values.size,
        offline_reference_encoding_values=values.size
        * (1 if mode in ("coordinate", "weight-axis") else 2),
    )
    return orient(selected, axis), flags, statistics


@torch.inference_mode()
def replay(patches, prepared, *, mode, precombine=False, forced_flags=None):
    if mode not in MODES or prepared.shared_weights != (mode != "coordinate"):
        raise ValueError(
            "one configured policy and matching prepared weight grouping required"
        )
    source = transform(patches, "fp32-horizontal").values
    if source.shape[2] != prepared.channels:
        raise ValueError("matching prepared channels required")
    encodings = {}
    statistics = []
    if forced_flags is not None and set(forced_flags) != set(
        range(0, prepared.channels, 256)
    ):
        raise ValueError("complete counterfactual K-group decisions required")
    for first in range(0, prepared.channels, 256):
        q, flags, record = source_encoding(
            source[:, :, first : first + 256],
            mode,
            prepared.axis,
            forced_flags=None if forced_flags is None else forced_flags[first],
        )
        encodings[first] = (q, flags)
        statistics.append(dict(channel_start=first, **record))
    output = np.empty((len(patches), prepared.outputs, 4, 4), np.float32)
    work = dict(
        issued_vectors=0,
        software_integer_matmul_calls=0,
        merged_coordinate_vectors=0,
        zero_coordinate_rows=0,
        zero_weight_coordinate_rows=0,
        modeled_source_scale_multiplies=0,
        modeled_weight_or_retirement_multiplies=0,
        modeled_eager_inverse_additions=0,
        scale_exception_fallbacks=0,
        prepared_bank_payload_bytes=sum(
            b.codes.nbytes + b.steps.nbytes for b in prepared.banks.values()
        ),
        current_range_values=source.size,
        current_shared_groups=sum(r["shared_groups"] for r in statistics),
        current_decision_groups=sum(r["eligible_groups"] for r in statistics),
        range_compares=sum(r["range_compares"] for r in statistics),
        counterfactual_mode_changes=sum(
            r["counterfactual_mode_changes"] for r in statistics
        ),
    )
    for panel in range(0, prepared.outputs, 128):
        n = min(128, prepared.outputs - panel)
        collector = BatchedAxisScatter(
            groups=len(encodings),
            windows=source.shape[1],
            outputs=n,
            precombine=precombine,
        )
        for group, (first, (q, flags)) in enumerate(encodings.items()):
            banks = [prepared.banks[panel, first, plane] for plane in range(16)]
            steps = np.stack([b.steps for b in banks])
            active = np.any(q.codes != 0, axis=-1)
            weight_active = np.asarray([np.any(b.codes) for b in banks])
            collector.begin_group(group, q.steps, steps, flags, active, weight_active)
            for j in range(4):
                values = np.empty((4, source.shape[1], n), np.float32)
                for i in range(4):
                    plane = 4 * i + j
                    integer, counts = direct(
                        q.codes[plane].astype(np.int8), banks[plane].codes.T
                    )
                    values[i] = integer.astype(np.float32)
                    for field in (
                        "issued_vectors",
                        "software_integer_matmul_calls",
                        "merged_coordinate_vectors",
                        "zero_coordinate_rows",
                        "zero_weight_coordinate_rows",
                    ):
                        work[field] += counts[field]
                collector.push_column(group, j, values)
        windows = collector.finish()
        if prepared.axis == "row":
            windows = windows.swapaxes(-1, -2)
        result = assemble_tiles(windows)
        if prepared.bias is not None:
            result += prepared.bias[None, panel : panel + n, None, None]
        output[:, panel : panel + n] = result
        counts = collector.report()
        for target, field in (
            ("modeled_source_scale_multiplies", "source_scale_scalar_multiplies"),
            (
                "modeled_weight_or_retirement_multiplies",
                "weight_scale_scalar_multiplies",
            ),
            ("modeled_eager_inverse_additions", "inverse_scalar_additions"),
            ("scale_exception_fallbacks", "scale_exception_fallbacks"),
        ):
            work[target] += counts[field]
    return Replay(output, [], work, tuple(statistics))

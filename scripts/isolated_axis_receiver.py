"""CPU INT8 products reused by matched isolated-coordinate inverse collectors."""

import numpy as np
import torch

from array_evidence_audit import array_identity
from axis_batch_receiver import prepare
from inverse_axis_scale_sharing import orient, shared
from isolated_axis_scatter import IsolatedAxisScatter
from post_control_batch_dots import direct
from producer_batch_receiver import Replay
from raw_winograd_frontends import transform
from three_plus_one_scales import isolate
from winograd_column_scatter import assemble_tiles

MODES = (
    "weight-axis",
    "axis-late",
    "isolate-top",
    *(f"isolate-fixed{i}" for i in range(4)),
    "isolate-r2",
    "isolate-r4",
)
LAYOUTS = ("early", "spatial", "vertical")


def source_encoding(values, mode, axis):
    if mode not in MODES:
        raise ValueError("declared isolated-coordinate policy required")
    if mode in ("weight-axis", "axis-late"):
        encoding = shared(values, "coordinate" if mode == "weight-axis" else axis)
        decision = dict(
            mode=np.full((4, values.shape[1]), int(mode == "axis-late"), np.uint8),
            outlier=np.zeros((4, values.shape[1]), np.int64),
        )
    else:
        fixed = int(mode[-1]) if mode.startswith("isolate-fixed") else None
        ratio = float(mode[-1]) if mode.startswith("isolate-r") else None
        encoding, decision = isolate(values, axis=axis, index=fixed, ratio=ratio)
    reconstruction = encoding.codes.astype(np.float32) * encoding.steps[..., None]
    error = reconstruction.astype(np.float64) - values.astype(np.float64)
    statistics = dict(
        source_identity=array_identity(values),
        codes=array_identity(encoding.codes),
        steps=array_identity(encoding.steps),
        mode=decision["mode"].tolist(),
        outlier=decision["outlier"].tolist(),
        mode_counts=np.bincount(decision["mode"].ravel(), minlength=3).tolist(),
        outlier_counts=np.bincount(decision["outlier"].ravel(), minlength=4).tolist(),
        source_sse=float(np.square(error).sum()),
        source_energy=float(np.square(values.astype(np.float64)).sum()),
    )
    return orient(encoding, axis), decision, statistics


@torch.inference_mode()
def replay_many(patches, prepared, *, mode, layouts=LAYOUTS):
    if (
        not prepared.shared_weights
        or not layouts
        or len(layouts) != len(set(layouts))
        or any(x not in LAYOUTS for x in layouts)
    ):
        raise ValueError(
            "shared prepared weights and unique declared retirement layouts required"
        )
    source = transform(patches, "fp32-horizontal").values
    if source.shape[2] != prepared.channels:
        raise ValueError("matching prepared channels required")
    encoded, statistics = {}, []
    for first in range(0, prepared.channels, 256):
        q, decision, record = source_encoding(
            source[:, :, first : first + 256], mode, prepared.axis
        )
        encoded[first] = (q, decision)
        statistics.append(dict(channel_start=first, **record))
    outputs = {
        layout: np.empty((len(patches), prepared.outputs, 4, 4), np.float32)
        for layout in layouts
    }
    arithmetic = {layout: {} for layout in layouts}
    products = dict(
        issued_vectors=0,
        software_integer_matmul_calls=0,
        merged_coordinate_vectors=0,
        zero_coordinate_rows=0,
        zero_weight_coordinate_rows=0,
    )
    for panel in range(0, prepared.outputs, 128):
        n = min(128, prepared.outputs - panel)
        collectors = {
            layout: IsolatedAxisScatter(
                groups=len(encoded),
                windows=source.shape[1],
                outputs=n,
                layout="spatial" if layout == "early" else layout,
            )
            for layout in layouts
        }
        for group, (first, (q, decision)) in enumerate(encoded.items()):
            banks = [prepared.banks[panel, first, plane] for plane in range(16)]
            weights = np.stack([bank.steps for bank in banks])
            active = np.any(q.codes != 0, axis=-1)
            weight_active = np.asarray([np.any(b.codes) for b in banks])
            for layout, collector in collectors.items():
                modes = (
                    np.zeros_like(decision["mode"])
                    if layout == "early"
                    else decision["mode"]
                )
                collector.begin_group(
                    group,
                    q.steps,
                    weights,
                    modes,
                    decision["outlier"],
                    active,
                    weight_active,
                )
            for j in range(4):
                for i in range(4):
                    plane = 4 * i + j
                    returned, work = direct(
                        q.codes[plane].astype(np.int8), banks[plane].codes.T
                    )
                    returned = returned.astype(np.float32)
                    for field in products:
                        products[field] += work[field]
                    for window, value in enumerate(returned):
                        for collector in collectors.values():
                            collector.push(group, j, i, window, value)
        for layout, collector in collectors.items():
            windows = collector.finish()
            if prepared.axis == "row":
                windows = windows.swapaxes(-1, -2)
            result = assemble_tiles(windows)
            if prepared.bias is not None:
                result += prepared.bias[None, panel : panel + n, None, None]
            outputs[layout][:, panel : panel + n] = result
            for field, value in collector.report().items():
                total = arithmetic[layout]
                if field in (
                    "retained_plane_bytes",
                    "main_planes",
                    "metadata_bytes",
                    "scale_scratch_vector_bytes",
                ):
                    total[field] = max(total.get(field, 0), value)
                else:
                    total[field] = total.get(field, 0) + value
    common = dict(
        **products,
        current_range_values=source.size,
        current_decision_groups=sum(
            np.asarray(s["mode_counts"]).sum().item() for s in statistics
        ),
        prepared_bank_payload_bytes=sum(
            b.codes.nbytes + b.steps.nbytes for b in prepared.banks.values()
        ),
    )
    return {
        layout: Replay(
            outputs[layout], [], dict(**common, **arithmetic[layout]), tuple(statistics)
        )
        for layout in layouts
    }


def replay(patches, prepared, *, mode, layout):
    return replay_many(patches, prepared, mode=mode, layouts=(layout,))[layout]


def prepare_shared(weight, bias, *, axis, shared_weights=True):
    if shared_weights is not True:
        raise ValueError("isolated receiver requires shared-axis prepared weights")
    return prepare(weight, bias, axis=axis, shared_weights=True)


def configured(layout):
    """Adapt one declared retirement layout to the existing CPU model adapter."""
    if layout not in LAYOUTS:
        raise ValueError("a declared isolated retirement layout is required")

    def run(patches, prepared, *, mode, precombine=False, forced_flags=None):
        if precombine or forced_flags is not None:
            raise ValueError(
                "isolated layouts have explicit arithmetic and live source choices"
            )
        return replay(patches, prepared, mode=mode, layout=layout)

    return run

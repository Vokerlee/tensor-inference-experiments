"""Model-side CPU patch adapter for matched raw/producer Winograd policies."""

from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as functional

from array_evidence_audit import array_identity
from post_control_batch_receiver import (
    MODES as POST_MODES,
    prepare_control,
    replay as post_replay,
)
from producer_batch_receiver import prepare, replay as producer_replay
from producer_dynamic_headroom import MODES, Provider
from producer_fixed_headroom import provider
from producer_owned_activation import (
    OwnedActivation,
    input_statistics as observe_input,
    own,
)
from producer_zero_headers import quantize
from range_carry_batch_receiver import POLICIES as RANGE_MODES, replay as range_replay
from raw_batch_receiver import replay as raw_replay
from service_refinement_receiver import replay as service_replay
from refinement_admission import POLICIES as SERVICE_MODES
from source_consumer_graph import selected_plan


@torch.inference_mode()
def convolution(
    values,
    weight,
    bias=None,
    *,
    mode,
    regions_per_batch=4,
    source_records=None,
    post_trace=None,
    headroom=6,
    observer="fixed",
    tolerance_bits=5
):
    owned = isinstance(values, OwnedActivation)
    if owned and mode != "producer-pre8":
        raise ValueError(
            "writer-owned codes require a producer consumer; no hidden BF16 reconstruction"
        )
    tensor_valid = owned or (
        isinstance(values, torch.Tensor)
        and values.device.type == "cpu"
        and values.dtype == torch.bfloat16
        and values.ndim == 4
    )
    if (
        not tensor_valid
        or mode
        not in ("raw-post8", "producer-pre8", *POST_MODES, *RANGE_MODES, *SERVICE_MODES)
        or values.shape[0] != 1
        or any(d % 4 for d in values.shape[-2:])
        or regions_per_batch < 1
        or observer not in ("fixed", *MODES)
        or type(tolerance_bits) is not int
        or tolerance_bits not in range(1, 16)
        or (observer != "fixed" and headroom != 6)
    ):
        raise ValueError(
            "one CPU BF16 image, four-aligned dimensions and explicit policy required"
        )
    prepared = prepare(weight, bias)
    control = (
        prepare_control(
            prepared,
            mode=(
                "zero-point8"
                if mode in RANGE_MODES
                else "adaptive9-s8" if mode in SERVICE_MODES else mode
            ),
        )
        if mode in (*POST_MODES, *RANGE_MODES, *SERVICE_MODES)
        else None
    )
    source_prepare = provider(headroom) if observer == "fixed" else None
    height, width = values.shape[-2:]
    padded = None if owned else functional.pad(values, (1, 1, 1, 1))
    output = torch.empty((1, prepared.outputs, height, width), dtype=torch.bfloat16)
    coordinates = [(y, x) for y in range(0, height, 4) for x in range(0, width, 4)]
    work = {}
    for start in range(0, len(coordinates), regions_per_batch):
        locations = coordinates[start : start + regions_per_batch]
        patches = (
            None
            if owned
            else torch.stack(
                [padded[0, :, y : y + 6, x : x + 6] for y, x in locations]
            ).float()
        )
        if mode == "producer-pre8":
            tagged = values.gather(locations) if owned else quantize(patches)
            if observer != "fixed":
                source_prepare = Provider(
                    tagged, observer=observer, tolerance_bits=tolerance_bits
                )
            result = producer_replay(
                tagged.grid,
                prepared,
                record_partials=False,
                source_prepare=source_prepare,
            )
        elif mode in POST_MODES:
            result = post_replay(
                patches.numpy(), control, mode=mode, record_rows=post_trace is not None
            )
            if post_trace is not None:
                post_trace(locations, result.source_rows)
        elif mode in SERVICE_MODES:
            result = service_replay(
                patches.numpy(), control, mode=mode, record_rows=post_trace is not None
            )
            if post_trace is not None:
                post_trace(locations, result.source_rows)
        elif mode in RANGE_MODES:
            result = range_replay(
                patches.numpy(), control, mode=mode, record_rows=post_trace is not None
            )
            if post_trace is not None:
                post_trace(locations, result.source_rows)
        else:
            result = raw_replay(patches.numpy(), prepared)
        if source_records is not None:
            observed = dict(
                locations_yx=[list(p) for p in locations],
                raw_patch_identity=None if owned else array_identity(patches.numpy()),
                source_placement="writer" if owned else "consumer",
                stripes=list(result.source_statistics),
            )
            if mode == "producer-pre8":
                observed.update(
                    grid_statistics=tagged.grid.statistics(),
                    tagged_headers=array_identity(tagged.headers.numpy()),
                    tagged_codes=array_identity(tagged.grid.codes.numpy()),
                )
            source_records.append(observed)
        for key, value in result.work.items():
            if key.startswith("peak_") or key == "prepared_bank_payload_bytes":
                work[key] = max(work.get(key, 0), value)
            else:
                work[key] = work.get(key, 0) + value
        for i, (y, x) in enumerate(locations):
            output[0, :, y : y + 4, x : x + 4] = torch.from_numpy(result.output[i]).to(
                output.dtype
            )
    if prepared.outputs % 128:
        raise ValueError(
            "multiplicity accounting currently requires complete N128 panels"
        )
    both = work["paired_merge_scalar_additions"] // 128
    one = work["issued_vectors"] - 2 * both
    zero = work["merged_coordinate_vectors"] - one - both
    assert min(zero, one, both) >= 0
    work["actual_zero_product_rows"] = zero
    work["actual_one_product_rows"] = one
    work["actual_two_product_rows"] = both
    return output, work


@contextmanager
def modified(
    decoder,
    names,
    records,
    *,
    mode,
    regions_per_batch=4,
    progress=None,
    headroom=6,
    observer="fixed",
    tolerance_bits=5,
    route_policy="all",
    source_placement="consumer",
    graph_records=None,
    post_trace=None
):
    if route_policy not in ("all", "eligible", "shared") or source_placement not in (
        "consumer",
        "writer",
    ):
        raise ValueError("explicit graph route and source placement required")
    layers = {name: decoder.get_submodule(name) for name in names}
    for layer in layers.values():
        if (
            not isinstance(layer, torch.nn.Conv2d)
            or layer.kernel_size != (3, 3)
            or layer.stride != (1, 1)
            or layer.padding != (1, 1)
            or layer.groups != 1
        ):
            raise ValueError(
                "selected layers must be dense stride-one padded3x3 convolutions"
            )
    originals = {name: layer.forward for name, layer in layers.items()}
    modes = {name: mode for name in names}
    plan = None
    if mode == "producer-pre8" and (
        route_policy != "all" or source_placement == "writer"
    ):
        plan = selected_plan(decoder, names)
        for name, row in plan["layers"].items():
            selected = route_policy == "all" or (
                row["writer_eligible"]
                if route_policy == "eligible"
                else not row["writer_eligible"]
            )
            modes[name] = "producer-pre8" if selected else "raw-post8"
        if graph_records is not None:
            graph_records.append(plan)
    writers = {}
    if mode == "producer-pre8" and source_placement == "writer":
        for name, row in plan["layers"].items():
            if row["writer_eligible"] and modes[name] == "producer-pre8":
                writers[row["writer_target"]] = decoder.get_submodule(
                    row["writer_target"]
                )
        if not writers:
            raise ValueError("no graph-compatible producer writer selected")
    writer_originals = {name: module.forward for name, module in writers.items()}

    def writer_forward(original):
        def forward(*args, **kwargs):
            return own(original(*args, **kwargs))

        return forward

    def replacement(name, layer):
        def forward(values):
            input_statistics = (
                values.original_statistics
                if isinstance(values, OwnedActivation)
                else observe_input(values)
            )
            weight = layer.weight.detach().float().numpy()
            bias = None if layer.bias is None else layer.bias.detach().float().numpy()
            source_records = []
            result, work = convolution(
                values,
                weight,
                bias,
                mode=modes[name],
                regions_per_batch=regions_per_batch,
                source_records=source_records,
                post_trace=(
                    None
                    if post_trace is None
                    else lambda locations, rows: post_trace(name, locations, rows)
                ),
                headroom=headroom,
                observer=observer,
                tolerance_bits=tolerance_bits,
            )
            records.append(
                dict(
                    layer=name,
                    source_mode=modes[name],
                    source_storage=(
                        values.storage()
                        if isinstance(values, OwnedActivation)
                        else dict(
                            retained_input_bf16_bytes=2 * values.numel(),
                            scope="ordinary BF16 input; local feeder temporaries excluded",
                        )
                    ),
                    input_shape=list(values.shape),
                    output_shape=list(result.shape),
                    work=work,
                    input_statistics=input_statistics,
                    source_batches=source_records,
                )
            )
            if progress is not None:
                progress(name)
            return result

        return forward

    try:
        for name, module in writers.items():
            module.forward = writer_forward(writer_originals[name])
        for name, layer in layers.items():
            layer.forward = replacement(name, layer)
        yield
    finally:
        for name, module in writers.items():
            module.forward = writer_originals[name]
        for name, layer in layers.items():
            layer.forward = originals[name]

"""CPU model adapter for one current-axis policy, no model/output persistence."""

from contextlib import contextmanager

import torch
import torch.nn.functional as functional

from array_evidence_audit import array_identity
from axis_batch_receiver import prepare, replay
from bf16_winograd_receiver import PEAK_FIELDS as BF16_PEAK_FIELDS
from f4_integer_receiver import PEAK_FIELDS as F4_PEAK_FIELDS
from coherent46_receiver import PEAK_FIELDS as COHERENT_PEAK_FIELDS


@torch.inference_mode()
def convolution(
    values,
    weight,
    bias,
    *,
    axis,
    mode,
    precombine,
    regions_per_batch,
    observe=None,
    forced=None,
    prepare_policy=prepare,
    run_policy=replay,
    region_planner=None,
):
    if (
        values.device.type != "cpu"
        or values.dtype != torch.bfloat16
        or values.ndim != 4
        or values.shape[0] != 1
        or any(d % 4 for d in values.shape[-2:])
        or type(regions_per_batch) is not int
        or not 1 <= regions_per_batch <= 16
    ):
        raise ValueError(
            "one four-aligned CPU BF16 image and bounded region batch required"
        )
    h, w = values.shape[-2:]
    plan = None
    if region_planner is not None:
        if not callable(region_planner):
            raise ValueError("a callable runtime region planner required")
        geometry = dict(
            channels=values.shape[1], outputs=len(weight), regions=h * w // 16
        )
        plan = region_planner(**geometry)
        if (
            not isinstance(plan, dict)
            or plan.get("geometry") != geometry
            or type(plan.get("regions_per_batch")) is not int
            or not 1 <= plan["regions_per_batch"] <= min(128, geometry["regions"])
        ):
            raise ValueError(
                "a bounded plan for the current operator geometry required"
            )
        regions_per_batch = plan["regions_per_batch"]
    prepared = prepare_policy(
        weight, bias, axis=axis, shared_weights=mode != "coordinate"
    )
    padded = functional.pad(values, (1, 1, 1, 1))
    output = torch.empty((1, prepared.outputs, h, w), dtype=values.dtype)
    locations = [(y, x) for y in range(0, h, 4) for x in range(0, w, 4)]
    work = {}
    for first in range(0, len(locations), regions_per_batch):
        current = locations[first : first + regions_per_batch]
        patches = (
            torch.stack([padded[0, :, y : y + 6, x : x + 6] for y, x in current])
            .float()
            .numpy()
        )
        result = run_policy(
            patches,
            prepared,
            mode=mode,
            precombine=precombine,
            forced_flags=None if forced is None else forced(first, current),
        )
        for field, value in result.work.items():
            if (
                field in COHERENT_PEAK_FIELDS
                or field in F4_PEAK_FIELDS
                or field in BF16_PEAK_FIELDS
                or field
                in (
                    "prepared_bank_payload_bytes",
                    "retained_plane_bytes",
                    "main_planes",
                    "metadata_bytes",
                    "scale_scratch_vector_bytes",
                    "route_metadata_bytes",
                    "derived_weight_code_bytes",
                    "consumer_spatial_bytes",
                    "consumer_row_scratch_bytes",
                    "consumer_metadata_bytes",
                    "local_prefix_bytes",
                    "local_metadata_bytes",
                    "local_row_scratch_bytes",
                    "consumer_raw_scale_cache_bytes",
                    "consumer_cache_metadata_bytes",
                    "peak_oracle_coordinate_product_bytes",
                )
            ):
                work[field] = max(work.get(field, 0), value)
            else:
                work[field] = work.get(field, 0) + value
        for i, (y, x) in enumerate(current):
            output[0, :, y : y + 4, x : x + 4] = torch.from_numpy(result.output[i]).to(
                output.dtype
            )
        if observe is not None:
            item = dict(
                batch_start=first,
                locations_yx=[list(p) for p in current],
                groups=result.source_statistics,
            )
            if plan is not None:
                item["cohort_plan"] = plan
            observe(item)
    return output, work


@contextmanager
def modified(
    decoder,
    names,
    records,
    *,
    axis,
    mode,
    precombine,
    regions_per_batch=16,
    observe=None,
    progress=None,
    forced=None,
    prepare_policy=prepare,
    run_policy=replay,
    region_planner=None,
):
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
                "selected layers must be dense padded stride-one3x3 convolutions"
            )
    originals = {name: layer.forward for name, layer in layers.items()}

    def replacement(name, layer):
        def forward(values):
            identity = array_identity(values.float().numpy())
            weight = layer.weight.detach().float().numpy()
            bias = None if layer.bias is None else layer.bias.detach().float().numpy()
            observed_plan = {}

            def observe_batch(item):
                if "cohort_plan" in item:
                    if observed_plan and observed_plan != item["cohort_plan"]:
                        raise ValueError("cohort plan changed within one operator")
                    observed_plan.update(item["cohort_plan"])
                if observe is not None:
                    observe(name, item)

            result, work = convolution(
                values,
                weight,
                bias,
                axis=axis,
                mode=mode,
                precombine=precombine,
                regions_per_batch=regions_per_batch,
                observe=observe_batch
                if observe is not None or region_planner is not None
                else None,
                forced=None
                if forced is None
                else lambda first, locations: forced(name, first, locations),
                prepare_policy=prepare_policy,
                run_policy=run_policy,
                region_planner=region_planner,
            )
            record = dict(
                layer=name,
                input_shape=list(values.shape),
                output_shape=list(result.shape),
                input_identity=identity,
                output_identity=array_identity(result.float().numpy()),
                work=work,
            )
            if observed_plan:
                record["cohort_plan"] = observed_plan
            records.append(record)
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
            layer.forward = originals[name]

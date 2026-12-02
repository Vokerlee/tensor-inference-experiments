"""Current-region F2/SFC46 routing with explicit observer and operand costs.

Both cheap source/observer paths run before the selected receiving product.
No second receiving product or true output-error label participates in routing.
This materialized Torch oracle is not a target-buffer schedule or packed reader.
"""

from dataclasses import dataclass
from math import isfinite

import torch
import torch.nn.functional as functional

from block_scale_formats import (
    Weights,
    dequantize_weights,
    encode,
    encode_fractional,
    prepare as prepare_weights,
)
from encoded_block_products import multiply
from encoded_weight_bank import WeightView
from shared_encoded_products import multiply as multiply_shared
from streamed_bilinear_receiver import multiply as multiply_spatial
from paired_error_metadata import decode_geometry, encode_geometry
from paired_error_model import Geometry, prepare as prepare_geometry, predict
from paired_integer_observer import (
    FORMATS as INTEGER_FORMATS,
    IntegerGeometry,
    prepare as prepare_integer,
    predict as predict_integer,
)
from symbolic_fourier_46 import sfc4_46
from winograd_reference import (
    inverse_outputs,
    transform_inputs,
    transform_weights,
    transforms,
)


@dataclass(frozen=True)
class Family:
    kind: str
    weights: Weights | WeightView
    source_transform: object
    output_transform: object
    inverse_energy: torch.Tensor
    geometry: Geometry | IntegerGeometry | None
    stored_factor_bytes: int


@dataclass(frozen=True)
class EncodedSource:
    source: torch.Tensor
    codes: torch.Tensor
    scales: torch.Tensor
    subtiles: int
    fractional_residual: torch.Tensor | None = None


def prepare(weight, *, family, observer_format="dyadic3", rank=1):
    if (
        weight.ndim != 4
        or weight.shape[-2:] != (3, 3)
        or min(weight.shape) < 1
        or family not in ("f2", "sfc46")
        or observer_format not in (None, "fp32", "pot", "dyadic3", *INTEGER_FORMATS)
    ):
        raise ValueError("dense3x3 weights, known family and observer format required")
    if family == "f2":
        scheme = transforms(2, dtype=torch.float32, device=weight.device)
        coefficients = transform_weights(weight, scheme)
        source_transform, output_transform = scheme, scheme
        v = scheme.output.double().square().sum(0)
        inverse = (v[:, None] * v[None]).flatten()
    else:
        b, g, a = sfc4_46().torch(dtype=torch.float32, device=weight.device)
        coefficients = torch.einsum(
            "nck,pk->pcn", weight.float().flatten(2), g
        ).contiguous()
        source_transform, output_transform = b, a
        inverse = a.double().square().sum(-1)
    weights = prepare_weights(coefficients, "linear", 256)
    geometry, stored = None, 0
    if observer_format is not None:
        # Weight-only setup. FP64 preparation is not part of online observation.
        quantized = dequantize_weights(weights).cpu()
        original = coefficients.double().cpu()
        full = prepare_geometry(
            quantized, quantized - original, rank, dtype=torch.float64
        )
        if observer_format in INTEGER_FORMATS:
            geometry = prepare_integer(full, observer_format).to(device=weight.device)
            stored = geometry.runtime_metadata_bytes
        elif observer_format == "fp32":
            runtime = Geometry(
                full.delta_factor,
                full.source_factor,
                full.residual_factor,
                full.basis[:, :0],
            )
            geometry = runtime.to(device=weight.device, dtype=torch.float32)
            stored = geometry.runtime_metadata_bytes
        else:
            packed = encode_geometry(full, observer_format)
            stored = packed.metadata_bytes
            geometry = decode_geometry(packed).to(device=weight.device)
    return Family(
        family,
        weights,
        source_transform,
        output_transform,
        inverse.float(),
        geometry,
        stored,
    )


def encode_source(patches, prepared, *, observe=True):
    if (
        patches.ndim != 4
        or patches.shape[-2:] != (6, 6)
        or patches.shape[1] != prepared.weights.channels
        or patches.device != prepared.weights.scales.device
        or min(patches.shape) < 1
    ):
        raise ValueError("matching nonempty common6x6 patches required")
    if prepared.kind == "f2":
        selected = torch.cat(
            [patches[..., y : y + 4, x : x + 4] for y in (0, 2) for x in (0, 2)]
        )
        source = transform_inputs(selected, prepared.source_transform)
        subtiles = 4
    else:
        source = torch.einsum(
            "mci,pi->pmc", patches.float().flatten(2), prepared.source_transform
        ).contiguous()
        subtiles = 1
    padded = functional.pad(source, (0, (-source.shape[-1]) % 256))
    groups = padded.reshape(*source.shape[:2], -1, 256)
    if observe and isinstance(prepared.geometry, IntegerGeometry):
        codes, scales, residual = encode_fractional(groups, "linear")
    else:
        codes, scales = encode(groups, "linear")
        residual = None
    return EncodedSource(source, codes, scales, subtiles, residual)


def estimate(state, prepared):
    if prepared.geometry is None:
        raise ValueError("prepared observer factors required")
    if isinstance(prepared.geometry, IntegerGeometry):
        if state.fractional_residual is None:
            raise ValueError("fractional quantizer residual required")
        prediction = predict_integer(
            state.codes, state.scales, state.fractional_residual, prepared.geometry
        )
    else:
        reconstructed = (state.codes.float() * state.scales[..., None]).flatten(-2)[
            ..., : state.source.shape[-1]
        ]
        delta = reconstructed - state.source
        prediction = predict(state.source, delta, prepared.geometry)
    weighted = prediction.energy * prepared.inverse_energy[:, None]
    regions = state.source.shape[1] // state.subtiles
    common = weighted.sum(0).reshape(state.subtiles, regions).sum(0)
    return common, prediction.work


def choose(baseline, candidate, margin):
    if not isfinite(margin) or margin <= 0 or baseline.shape != candidate.shape:
        raise ValueError("finite positive margin and matching estimates required")
    return (
        torch.isfinite(baseline)
        & torch.isfinite(candidate)
        & (baseline >= 0)
        & (candidate >= 0)
        & (candidate <= margin * baseline)
    )


def inverse(products, prepared, regions):
    outputs = prepared.weights.scales.shape[-1]
    if prepared.kind == "f2":
        tiles = inverse_outputs(products, prepared.output_transform)
        return (
            tiles.reshape(2, 2, regions, outputs, 2, 2)
            .permute(2, 3, 0, 4, 1, 5)
            .reshape(regions, outputs, 4, 4)
        )
    return torch.einsum("pmn,po->mno", products, prepared.output_transform).reshape(
        regions, outputs, 4, 4
    )


def evaluate(
    patches,
    families,
    *,
    mode="auto",
    margin=1,
    shared_plan=None,
    stream_plan=None,
    reference_choice=None,
):
    if mode not in ("auto", "f2", "sfc46"):
        raise ValueError("forced or current-input routing mode required")
    if reference_choice is not None and mode != "auto":
        raise ValueError("offline reference choices require a live auto observer")
    if shared_plan is not None and (
        mode != "auto"
        or families["f2"].weights is not shared_plan.weights.first
        or families["sfc46"].weights is not shared_plan.weights.second
    ):
        raise ValueError("auto routing with the matching shared weight views required")
    if stream_plan is not None and (
        shared_plan is None or stream_plan.shared is not shared_plan
    ):
        raise ValueError("streamed inverse requires its matching shared receiver plan")
    names = ("f2", "sfc46") if mode == "auto" else (mode,)
    states = {
        name: encode_source(patches, families[name], observe=mode == "auto")
        for name in names
    }
    regions = len(patches)
    estimates, observer = {}, {}
    if mode == "auto":
        for name, state in states.items():
            estimates[name], work = estimate(state, families[name])
            for key, value in work.items():
                if key != "scope":
                    observer[key] = observer.get(key, 0) + value
            terms = state.source.shape[0] * state.source.shape[1]
            observer["spatial_weighting_multiplications"] = (
                observer.get("spatial_weighting_multiplications", 0) + terms
            )
            observer["common_region_additions"] = (
                observer.get("common_region_additions", 0) + terms - regions
            )
        live_take = choose(estimates["f2"], estimates["sfc46"], margin)
        take = live_take if reference_choice is None else reference_choice(live_take)
        if (
            take.dtype != torch.bool
            or take.shape != live_take.shape
            or take.device != live_take.device
        ):
            raise ValueError("reference choices must match current boolean regions")
    else:
        take = torch.full(
            (regions,), mode == "sfc46", dtype=torch.bool, device=patches.device
        )
    reference = next(iter(families.values())).weights
    result = torch.empty(
        regions,
        reference.scales.shape[-1],
        4,
        4,
        dtype=torch.float32,
        device=patches.device,
    )
    statistics = {
        "regions": regions,
        "selected_sfc46_regions": int(take.sum()),
        "observed_source_groups": sum(s.scales.numel() for s in states.values()),
        "source_residual_formation_scalars": (
            sum(s.codes.numel() for s in states.values()) if mode == "auto" else 0
        ),
        "materialized_fp32_source_bytes": sum(
            s.source.numel() * 4 for s in states.values()
        ),
        "materialized_encoded_source_bytes": sum(
            s.codes.numel() + s.scales.numel() * 4 for s in states.values()
        ),
        "materialized_fractional_residual_bytes": sum(
            s.fractional_residual.numel()
            for s in states.values()
            if s.fractional_residual is not None
        ),
        "materialized_selected_product_bytes": 0,
        "observer": observer,
        "activation_groups": 0,
        "activation_scale_logical_bits": 0,
        "integer_partial_vectors": 0,
        "output_dequant_scalar_multiplications": 0,
    }
    shared_outputs, shared_trace = None, {}
    if shared_plan is not None:
        selected_sources = []
        for name in names:
            state = states[name]
            rows = (take if name == "sfc46" else ~take).repeat(state.subtiles)
            selected_sources.extend(
                (state.codes[:, rows].contiguous(), state.scales[:, rows].contiguous())
            )
        if stream_plan is None:
            shared_outputs, work, trace = multiply_shared(
                *selected_sources, shared_plan
            )
        else:
            shared_outputs, work, trace = multiply_spatial(
                *selected_sources, stream_plan
            )
        work["selected_source_materialization_bytes"] = sum(
            value.untyped_storage().nbytes() for value in selected_sources
        )
        statistics["shared_receiver"] = work
        shared_trace = {"shared_" + key: value for key, value in trace.items()}
        statistics["materialized_selected_product_bytes"] = (
            sum(value.numel() * 4 for value in shared_outputs)
            if stream_plan is None
            else work["maximum_raw_product_bytes"]
        )
        for key in (
            "activation_groups",
            "activation_scale_logical_bits",
            "integer_partial_vectors",
            "output_dequant_scalar_multiplications",
        ):
            statistics[key] += work[key]
    for index, name in enumerate(names):
        selected = take if name == "sfc46" else ~take
        count = int(selected.sum())
        if not count:
            continue
        state, prepared = states[name], families[name]
        rows = selected.repeat(state.subtiles)
        if shared_outputs is None:
            products, work = multiply(
                state.codes[:, rows].contiguous(),
                state.scales[:, rows].contiguous(),
                prepared.weights,
            )
        else:
            products, work = shared_outputs[index], {}
        result[selected] = (
            inverse(products, prepared, count) if stream_plan is None else products
        )
        if stream_plan is None:
            statistics["materialized_selected_product_bytes"] = max(
                statistics["materialized_selected_product_bytes"], products.numel() * 4
            )
        for key, value in work.items():
            statistics[key] += value
    decisions = {
        "selected_sfc46": take,
        **{"estimated_" + key: value for key, value in estimates.items()},
        **shared_trace,
        **({"live_selected_sfc46": live_take} if reference_choice is not None else {}),
    }
    return result, statistics, decisions

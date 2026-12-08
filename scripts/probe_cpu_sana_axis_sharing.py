"""Complete cropped decoder forwards with live axis-sharing activation grids.

Reuses an old input and matched twelve-layer scope. Current statistics are
recomputed on propagated inputs. Save JSON/header statistics only, never model,
activation, image or output-array copies. CPU duration is not target latency.
"""

import argparse
from collections import Counter
from dataclasses import asdict
from functools import partial
import gzip
import hashlib
from io import TextIOWrapper
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from axis_decision_replay import DecisionReplay
from cpu_sana_axis_sharing import modified
from coherent46_receiver import prepare as prepare_coherent, replay as replay_coherent
from cohort_row_identity import RowIdentityLedger
from joint_column_storage import JointColumnContract
from f4_integer_receiver import prepare as prepare_f4, replay as replay_f4
from bf16_winograd_receiver import prepare as prepare_bf16, replay as replay_bf16
from cpu_sana_decoder import load_decoder
from experiment_evidence import local_checkpoint, save_report, source_provenance
from modern_models import SANA
from isolated_axis_receiver import configured, prepare_shared
from isolated_weight_receiver import (
    configured as configured_weights,
    prepare as prepare_weights,
)
from packed_inverse_receiver import prepare as prepare_packed, replay as packed_replay
from pre_return_receiver import replay as pre_return_replay
from probe_cpu_sana_quantization import SOURCES as PIPELINE_SOURCES, score

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "coordinate": ("coordinate", False),
    "weight-axis": ("weight-axis", False),
    "always-on": ("axis-late", True),
    "range2-sequential": ("range2.0", False),
    "range2-combined": ("range2.0", True),
    "range4-combined": ("range4.0", True),
}
DEFAULT_CASES = tuple(CASES)
CASES["range2-combined-fixed"] = ("range2.0", True)
for index in range(4):
    CASES[f"fixed{index}-combined"] = (f"fixed{index}", True)
ISOLATED_CASES = {
    f"isolated-{policy}-{layout}": (f"isolate-{policy}", layout)
    for policy in ("top", "fixed0", "fixed1", "fixed2", "fixed3", "r2", "r4")
    for layout in ("early", "spatial", "vertical")
}
ISOLATED_CASES["isolated-full-spatial"] = ("axis-late", "spatial")
PACKED_CASES = {
    f"packed-{name}": (
        "axis-late" if name == "full" else f"isolate-{name}",
        f"isolated-{name}-spatial",
    )
    for name in ("full", "fixed1", "top", "r2", "r4")
}
WEIGHT_CASES = {
    "isolated-weight-fixed1": False,
    "packed-isolated-weight-fixed1": True,
}
PACKED_CASES["packed-isolated-weight-fixed1"] = (
    "isolate-fixed1",
    "isolated-weight-fixed1",
)
COHERENT_CASES = {
    "coherent46-fixed": ("fixed-half", "fixed-half"),
    "coherent46-source-sum": ("sum-aware", "fixed-half"),
    "coherent46-weight-sum": ("fixed-half", "sum-aware"),
    "coherent46-both-sum": ("sum-aware", "sum-aware"),
}
PACKED_COMPLEX_CASES = {
    "coherent46-packed-fp32": "fp32",
    "coherent46-packed-fp16": "fp16",
    "coherent46-packed-bf16": "bf16",
}
ORDERED_COMPLEX_CASES = {
    f"coherent46-ordered-{format}": format for format in ("fp32", "fp16", "bf16")
}
ROWWISE_COMPLEX_CASES = {
    f"coherent46-rowwise-{format}": format for format in ("fp32", "fp16", "bf16")
}
COMPLEX_STATE_CASES = {
    **{label: (fmt, "packed-column") for label, fmt in PACKED_COMPLEX_CASES.items()},
    **{label: (fmt, "ordered-column") for label, fmt in ORDERED_COMPLEX_CASES.items()},
    **{
        label: (fmt, "ordered-column-rows")
        for label, fmt in ROWWISE_COMPLEX_CASES.items()
    },
}
BUDGET_CASE = "coherent46-budget-fp16"
BUDGET_CASES = {
    BUDGET_CASE: "ordered-column-rows",
    "coherent46-budget-global-fp16": "packed-column",
    "coherent46-budget-column-fp16": "ordered-column",
}
COMPLEX_STATE_CASES.update(
    {label: ("fp16", layout) for label, layout in BUDGET_CASES.items()}
)
EQUALITY_CASE = "coherent46-equal-fp16"
COMPLEX_STATE_CASES[EQUALITY_CASE] = ("fp16", "ordered-column-rows")
MINUS_CASE = "coherent46-minus-fp16"
COMPLEX_STATE_CASES[MINUS_CASE] = ("fp16", "ordered-column-rows")
COMPONENTS_CASE = "coherent46-components-fp16"
COMPLEX_STATE_CASES[COMPONENTS_CASE] = ("fp16", "ordered-column-rows")
NARROW_CASES = {
    "quadratic-fp32-column": ("fp32", "column"),
    "quadratic-fp16-library": ("fp16", "legacy"),
    "quadratic-fp16-column": ("fp16", "column"),
    "quadratic-bf16-column": ("bf16", "column"),
}
F4_CASES = {f"int8-{method}": method for method in ("classic-f4", "quadratic-f4")}
BF16_CASES = {f"bf16-{method}": method for method in ("f2", "f4", "one-axis")}
PRE_RETURN_CASE = "pre-return-isolated-weight-fixed1"
MATCHED_CASES = {label: pair[1] for label, pair in PACKED_CASES.items()}
MATCHED_CASES[PRE_RETURN_CASE] = "isolated-weight-fixed1"
RAW_SCALE_CASE = "raw-scale-isolated-weight-fixed1"
MATCHED_CASES[RAW_SCALE_CASE] = "isolated-weight-fixed1"
MATCHED_CASES[COMPONENTS_CASE] = MINUS_CASE
SOURCES = tuple(
    dict.fromkeys(
        (
            Path(__file__).name,
            "cpu_sana_axis_sharing.py",
            "cohort_row_identity.py",
            "source_row_identity.py",
            "joint_column_storage.py",
            "ordered_column_storage.py",
            "typed_convolution_storage.py",
            "convolution_residency.py",
            "spatial_source_packet.py",
            "packed_complex_inverse.py",
            "ordered_column_inverse.py",
            "coordinate_state.py",
            "coordinate_column_inverse.py",
            "coherent46_receiver.py",
            "packed_complex_products.py",
            "coherent_pair_quantization.py",
            "coherent_row_reconstruction.py",
            "complex_winograd.py",
            "bf16_winograd_receiver.py",
            "f4_integer_receiver.py",
            "quadratic_winograd.py",
            "winograd_error_observer.py",
            "winograd_one_axis.py",
            "winograd_mapping.py",
            "winograd_streaming.py",
            "zero_product_rows.py",
            "axis_decision_replay.py",
            "axis_batch_receiver.py",
            "isolated_axis_receiver.py",
            "isolated_weight_receiver.py",
            "isolated_axis_scatter.py",
            "three_plus_one_scales.py",
            "packed_inverse_receiver.py",
            "packed_inverse_scatter.py",
            "packed_inverse_packets.py",
            "pre_return_receiver.py",
            "pre_return_aggregate.py",
            "pre_return_retirement.py",
            "raw_scale_aggregate.py",
            "raw_scale_retirement.py",
            "batched_axis_scatter.py",
            "axis_scaled_scatter.py",
            "inverse_axis_scale_sharing.py",
            "post_control_batch_dots.py",
            "probe_cpu_sana_quantization.py",
            "one_sided_post_precision.py",
            "winograd_online_scatter.py",
            "winograd_precision_control.py",
            *PIPELINE_SOURCES,
        )
    )
)


def tail_statistics(value, reference):
    error = np.abs(value.astype(np.float64) - reference.astype(np.float64))
    return dict(
        absolute_error_quantiles=np.quantile(error, [0.5, 0.9, 0.99, 1]).tolist(),
        below_minus_one=int((value < -1).sum()),
        above_one=int((value > 1).sum()),
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--scope", type=Path, required=True)
    parser.add_argument("--axis", choices=("row", "column"), default="row")
    parser.add_argument(
        "--canonical-source-rows",
        action="store_true",
        help="Compact offline code/scale proof independent of cohort boundaries.",
    )
    parser.add_argument("--joint-row-engines", type=int, choices=(1, 4, 8), default=4)
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=tuple(
            dict.fromkeys(
                (
                    *COMPLEX_STATE_CASES,
                    *NARROW_CASES,
                    *COHERENT_CASES,
                    *F4_CASES,
                    *BF16_CASES,
                    *CASES,
                    *ISOLATED_CASES,
                    *PACKED_CASES,
                    *WEIGHT_CASES,
                    PRE_RETURN_CASE,
                    RAW_SCALE_CASE,
                )
            )
        ),
        default=list(DEFAULT_CASES),
    )
    parser.add_argument("--decision-reference", type=Path)
    parser.add_argument("--regions-per-batch", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.canonical_source_rows and not set(args.cases) <= COMPLEX_STATE_CASES.keys():
        parser.error("canonical source-row proof requires coherent typed-state cases")
    if ("range2-combined-fixed" in args.cases) != (args.decision_reference is not None):
        parser.error("fixed-routing diagnostic requires its decision reference")
    if not 1 <= args.regions_per_batch <= 16 or len(args.cases) != len(set(args.cases)):
        parser.error("bounded batch and unique cases required")
    for i, label in enumerate(args.cases):
        if label in MATCHED_CASES and MATCHED_CASES[label] not in args.cases[:i]:
            parser.error("a packed case requires its same-grid spatial reference first")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    provenance = source_provenance(ROOT, SOURCES)
    reference = json.loads(args.reference.read_text())
    scope = json.loads(args.scope.read_text())
    assert reference["status"] == scope["status"] == "complete"
    assert digest(args.reference) == scope["reference_sha256"]
    names = scope["selected_layers"]
    available = {c["layer"] for c in reference["repeats"][0]["convolutions"]}
    assert names and len(names) == len(set(names)) and set(names) <= available
    arrays = args.reference.parent / reference["arrays"]
    assert digest(arrays) == reference["arrays_sha256"]
    with np.load(arrays, allow_pickle=False) as data:
        inputs, expected = data["input"].copy(), data["raw"].copy()
    assert inputs.shape == (32, 4, 4) and expected.shape == (1, 3, 128, 128)
    routing = None
    if args.decision_reference is not None:
        routing = DecisionReplay(
            args.decision_reference, case="range2-sequential", axis=args.axis
        )
        assert routing.report["input_identity"] == array_identity(inputs)
        assert routing.report["selected_layers"] == names
        assert routing.report["settings"]["regions_per_batch"] == args.regions_per_batch
    folder = local_checkpoint(*SANA) / "vae"
    assert (
        reference["checkpoint"]["repository"],
        reference["checkpoint"]["revision"],
    ) == SANA
    for name in ("config.json", "diffusion_pytorch_model.safetensors"):
        assert (
            digest(folder / name)
            == reference["checkpoint"]["files_sha256"]["vae/" + name]
        )
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        phase="load",
        **provenance,
        axis=args.axis,
        settings=dict(regions_per_batch=args.regions_per_batch, cases=args.cases),
        reference_report=str(args.reference.resolve().relative_to(ROOT)),
        reference_sha256=digest(args.reference),
        scope_sha256=digest(args.scope),
        input_arrays_sha256=digest(arrays),
        input_identity=array_identity(inputs),
        crop=reference["crop"],
        selected_layers=names,
        native_repeats=[],
        cases=[],
        limitations=[
            "Complete decoder at128px on one reused central latent crop, not the original1024px image, independent prompts, semantic quality or a population benchmark.",
            f"{len(names)} declared ordinary convolutions are modified; other layers execute natively. Scope is not total model energy or all computation.",
            "Optional fixed routing is an offline counterfactual, not a deployed policy. Current source scales/codes still evolve; replaying Boolean choices does not freeze all numerical effects.",
            "Each configured policy receives its own propagated inputs and current range flags. No calibration or future output selects runtime modes.",
            "Integer cases use CPUtorch._int_mm at modeled K256/N128; BF16 controls use CPUFP32 GEMM on BF16-exact operands at K128/N128. Neither establishes target accumulator bits, chip timing or energy.",
            "Software materializes diagnostic candidate source encodings and batch scales. This is not a physical one-pass observer, finite-bank allocation or achieved schedule.",
            "Only cached decoder parameters load via meta/per-tensor assignment. No encoder, denoiser, new checkpoint or output-array archive is allocated.",
        ],
    )
    if args.canonical_source_rows:
        report["settings"]["canonical_source_rows"] = True
    path = args.output / "report.json"

    def save():
        save_report(path, report)

    save()
    decoder, loading = load_decoder(folder)
    report["decoder_load"] = loading
    tensor = torch.from_numpy(inputs[None]).bfloat16()
    for repeat in range(2):
        report["phase"] = f"native{repeat}"
        save()
        value = decoder(tensor).float().numpy()
        assert array_identity(value) == array_identity(expected), (
            "native CPU output differs from saved reference"
        )
        report["native_repeats"].append(array_identity(value))
        save()
        print("AXIS_DECODER_NATIVE", repeat, flush=True)
    retained = {}
    replay_references = {}
    pending_matches = Counter(
        MATCHED_CASES[label] for label in args.cases if label in MATCHED_CASES
    )
    headers = args.output / "source-headers.jsonl.gz"
    with (
        headers.open("xb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed,
        TextIOWrapper(compressed, encoding="utf8") as stream,
    ):
        for label in args.cases:
            policy_options = {}
            if label in COMPLEX_STATE_CASES:
                state_format, inverse_layout = COMPLEX_STATE_CASES[label]
                source_guard = weight_guard = "sum-aware"
                mode, combine = "coherent46", False
                if label == COMPONENTS_CASE:
                    matched = MINUS_CASE
                policy_options = dict(
                    prepare_policy=partial(
                        prepare_coherent,
                        weight_guard=weight_guard,
                        sign=-1 if label in (MINUS_CASE, COMPONENTS_CASE) else 1,
                        product_layout="packed-components-v1"
                        if label == COMPONENTS_CASE
                        else "karatsuba",
                    ),
                    run_policy=partial(
                        replay_coherent,
                        source_guard=source_guard,
                        state_format=state_format,
                        inverse_layout=inverse_layout,
                        record_source_rows=args.canonical_source_rows,
                        reconstruct_equal_rows=label == EQUALITY_CASE,
                    ),
                )
                if label in BUDGET_CASES:
                    joint_contract = JointColumnContract(
                        row_engines=args.joint_row_engines,
                        inverse_layout=inverse_layout,
                    )
                    policy_options["region_planner"] = joint_contract.plan
            elif label in NARROW_CASES:
                state_format, inverse_layout = NARROW_CASES[label]
                mode, combine = "f4-int8", False
                policy_options = dict(
                    prepare_policy=partial(prepare_f4, method="quadratic-f4"),
                    run_policy=partial(
                        replay_f4,
                        state_format=state_format,
                        inverse_layout=inverse_layout,
                    ),
                )
            elif label in COHERENT_CASES:
                source_guard, weight_guard = COHERENT_CASES[label]
                mode, combine = "coherent46", False
                policy_options = dict(
                    prepare_policy=partial(prepare_coherent, weight_guard=weight_guard),
                    run_policy=partial(replay_coherent, source_guard=source_guard),
                )
            elif label in F4_CASES:
                mode, combine = "f4-int8", False
                policy_options = dict(
                    prepare_policy=partial(prepare_f4, method=F4_CASES[label]),
                    run_policy=replay_f4,
                )
            elif label in BF16_CASES:
                mode, combine = "bf16", False
                policy_options = dict(
                    prepare_policy=partial(prepare_bf16, method=BF16_CASES[label]),
                    run_policy=replay_bf16,
                )
            elif label in (PRE_RETURN_CASE, RAW_SCALE_CASE):
                mode, combine, matched = "isolate-fixed1", False, MATCHED_CASES[label]
                policy_options = dict(
                    prepare_policy=prepare_weights,
                    run_policy=partial(
                        pre_return_replay,
                        layout="raw-scale" if label == RAW_SCALE_CASE else "paired",
                    ),
                )
            elif label in WEIGHT_CASES:
                mode, combine = "isolate-fixed1", False
                if label in PACKED_CASES:
                    _, matched = PACKED_CASES[label]
                policy_options = dict(
                    prepare_policy=prepare_weights,
                    run_policy=configured_weights(allow_packing=WEIGHT_CASES[label]),
                )
            elif label in PACKED_CASES:
                mode, matched = PACKED_CASES[label]
                combine = False
                policy_options = dict(
                    prepare_policy=prepare_packed, run_policy=packed_replay
                )
            elif label in ISOLATED_CASES:
                mode, layout = ISOLATED_CASES[label]
                combine = False
                policy_options = dict(
                    prepare_policy=prepare_shared, run_policy=configured(layout)
                )
            else:
                mode, combine = CASES[label]
            report["phase"] = label
            case = dict(
                case=label, mode=mode, precombine=combine, status="running", calls=[]
            )
            if label in COHERENT_CASES or label in COMPLEX_STATE_CASES:
                case["coherent46_guards"] = dict(
                    source=source_guard, weight=weight_guard
                )
                case["retirement_layout"] = "complex-coordinate-sum-before-inverse"
                case["prepared_weight_grid"] = "coherent-complex-int8"
            if label in COMPLEX_STATE_CASES:
                case["coordinate_state_format"] = state_format
                case["coordinate_inverse_layout"] = inverse_layout
                if label == EQUALITY_CASE:
                    case["complex_product_reconstruction"] = "equal-coded-rows"
                if label in (MINUS_CASE, COMPONENTS_CASE):
                    case["complex_karatsuba_sign"] = -1
                if label == COMPONENTS_CASE:
                    case["complex_product_layout"] = "packed-components-v1"
                if inverse_layout in ("ordered-column", "ordered-column-rows"):
                    case["consumer_execution_order"] = "panel,column,K,orbit,piece,row"
                    case["consumer_column_order"] = [0, 1, 2, 3, 5]
                if inverse_layout == "ordered-column-rows":
                    case["inverse_region_order"] = "one-row-at-a-time"
                if label in BUDGET_CASES:
                    case["cohort_contract"] = asdict(joint_contract)
            if label in NARROW_CASES:
                case["f4_integer_method"] = "quadratic-f4"
                case["coordinate_state_format"] = state_format
                case["coordinate_inverse_layout"] = inverse_layout
                case["retirement_layout"] = "coordinate-sum-before-inverse"
                case["prepared_weight_grid"] = "coordinate-int8"
            if label in F4_CASES:
                case["f4_integer_method"] = F4_CASES[label]
                case["retirement_layout"] = "coordinate-sum-before-inverse"
                case["prepared_weight_grid"] = "coordinate-int8"
            if label in BF16_CASES:
                case["prepared_weight_grid"] = "bf16"
                case["retirement_layout"] = "coordinate-sum-before-inverse"
                case["bf16_method"] = BF16_CASES[label]
            if label in ISOLATED_CASES:
                case["precombine"] = None
                case["retirement_layout"] = layout
            if label in PACKED_CASES:
                case["precombine"] = None
                case["retirement_layout"] = "packed-spatial"
            if label in WEIGHT_CASES:
                case["precombine"] = None
                case["prepared_weight_grid"] = "fixed-isolate1"
                case["packing_enabled"] = WEIGHT_CASES[label]
            if label in (PRE_RETURN_CASE, RAW_SCALE_CASE):
                case["precombine"] = None
                case["prepared_weight_grid"] = "fixed-isolate1"
                case["retirement_layout"] = (
                    "raw-scale-cache"
                    if label == RAW_SCALE_CASE
                    else "pre-return-row-stream"
                )
                case["proposed_local_aggregation"] = True
            frozen = label == "range2-combined-fixed"
            case["counterfactual_routing"] = frozen
            report["cases"].append(case)
            save()
            grid_identities = {}
            row_ledger = RowIdentityLedger() if args.canonical_source_rows else None

            def observe(layer, item):
                if row_ledger is not None:
                    row_ledger.collect(layer, item["batch_start"], item["groups"])
                for group in item["groups"]:
                    identity = {
                        k: group[k]
                        for k in (
                            "channel_start",
                            "source_identity",
                            "codes",
                            "steps",
                            "mode",
                            "outlier",
                            "mode_counts",
                            "outlier_counts",
                            "source_sse",
                            "source_energy",
                        )
                        if k in group
                    }
                    if "orbits" in group:
                        identity["orbits"] = [
                            {
                                key: orbit[key]
                                for key in ("coordinate", "codes", "steps")
                            }
                            for orbit in group["orbits"]
                        ]
                    key = (layer, item["batch_start"], group["channel_start"])
                    grid_identities[key] = hashlib.sha256(
                        json.dumps(
                            identity,
                            sort_keys=True,
                            separators=(",", ":"),
                            allow_nan=False,
                        ).encode()
                    ).hexdigest()
                stream.write(
                    json.dumps(
                        dict(case=label, layer=layer, **item),
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    + "\n"
                )

            def progress():
                save()
                print("AXIS_DECODER_LAYER", label, len(case["calls"]), flush=True)

            started = time.monotonic()
            with modified(
                decoder,
                names,
                case["calls"],
                axis=args.axis,
                mode=mode,
                precombine=combine,
                regions_per_batch=args.regions_per_batch,
                observe=observe,
                progress=progress,
                forced=routing.lookup if frozen else None,
                **policy_options,
            ):
                value = decoder(tensor).float().numpy()
            assert len(case["calls"]) == len(names) and {
                c["layer"] for c in case["calls"]
            } == set(names)
            if row_ledger is not None:
                case["canonical_source_rows"] = row_ledger.finish(
                    {
                        call["layer"]: call["input_shape"][-1]
                        * call["input_shape"][-2]
                        // 16
                        for call in case["calls"]
                    }
                )
            case.update(
                status="complete",
                output_identity=array_identity(value),
                vs_native=score(value, expected),
                tails=tail_statistics(value, expected),
                host_duration_seconds=time.monotonic() - started,
            )
            if frozen:
                case["routing_reference"] = routing.finish()
            if label in pending_matches:
                replay_references[label] = (
                    value.copy(),
                    case["calls"],
                    grid_identities,
                )
            if label in MATCHED_CASES:
                baseline, calls, grids = replay_references[matched]
                assert np.array_equal(
                    value.view(np.uint32), baseline.view(np.uint32)
                ), "packed complete decoder changed output words"
                assert grid_identities == grids, (
                    "packed current grids/decisions diverged"
                )
                if args.canonical_source_rows:
                    reference_case = next(
                        c for c in report["cases"] if c["case"] == matched
                    )
                    assert (
                        case["canonical_source_rows"]
                        == reference_case["canonical_source_rows"]
                    ), "canonical source-code/scale rows diverged"
                assert [
                    (c["layer"], c["input_identity"], c["output_identity"])
                    for c in case["calls"]
                ] == [
                    (c["layer"], c["input_identity"], c["output_identity"])
                    for c in calls
                ], "packed layer inputs/outputs diverged"
                case["matched_replay"] = dict(
                    reference=matched,
                    final_words_exact=True,
                    layer_inputs_outputs_exact=True,
                    current_grids_exact=True,
                    current_grid_records=len(grids),
                )
                pending_matches[matched] -= 1
                if not pending_matches[matched]:
                    del replay_references[matched]
            for other, baseline in retained.items():
                case["vs_" + other] = score(value, baseline)
            if label in ("coordinate", "range2-sequential", "isolated-fixed1-early"):
                retained[label] = value.copy()
            save()
            print("AXIS_DECODER_CASE", label, case["vs_native"], flush=True)
    report.update(
        status="complete",
        phase="complete",
        headers=headers.name,
        headers_sha256=digest(headers),
        host_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save()


if __name__ == "__main__":
    main()

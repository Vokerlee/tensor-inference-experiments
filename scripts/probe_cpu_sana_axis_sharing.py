"""Complete cropped decoder forwards with live axis-sharing activation grids.

Reuses an old input and matched twelve-layer scope. Current statistics are
recomputed on propagated inputs. Save JSON/header statistics only, never model,
activation, image or output-array copies. CPU duration is not target latency.
"""

import argparse
import gzip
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
from cpu_sana_decoder import load_decoder
from experiment_evidence import local_checkpoint, save_report, source_provenance
from modern_models import SANA
from isolated_axis_receiver import configured, prepare_shared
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
SOURCES = tuple(
    dict.fromkeys(
        (
            Path(__file__).name,
            "cpu_sana_axis_sharing.py",
            "axis_decision_replay.py",
            "axis_batch_receiver.py",
            "isolated_axis_receiver.py",
            "isolated_axis_scatter.py",
            "three_plus_one_scales.py",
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
        "--cases",
        nargs="+",
        choices=(*CASES, *ISOLATED_CASES),
        default=list(DEFAULT_CASES),
    )
    parser.add_argument("--decision-reference", type=Path)
    parser.add_argument("--regions-per-batch", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if ("range2-combined-fixed" in args.cases) != (args.decision_reference is not None):
        parser.error("fixed-routing diagnostic requires its decision reference")
    if not 1 <= args.regions_per_batch <= 16 or len(args.cases) != len(set(args.cases)):
        parser.error("bounded batch and unique cases required")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    provenance = source_provenance(ROOT, SOURCES)
    reference = json.loads(args.reference.read_text())
    scope = json.loads(args.scope.read_text())
    assert reference["status"] == scope["status"] == "complete"
    assert digest(args.reference) == scope["reference_sha256"]
    names = scope["selected_layers"]
    assert len(names) == len(set(names)) == 12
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
            "Twelve matched ordinary convolutions are modified; other layers execute natively. This is not all decoder layers or all model computation.",
            "Optional fixed routing is an offline counterfactual, not a deployed policy. Current source scales/codes still evolve; replaying Boolean choices does not freeze all numerical effects.",
            "Each configured policy receives its own propagated inputs and current range flags. No calibration or future output selects runtime modes.",
            "CPUtorch._int_mm evaluates integer products; counters describe proposed K256/N128 geometry, not target ISA execution or CPUtime as chiptime/energy.",
            "Software materializes diagnostic candidate source encodings and batch scales. This is not a physical one-pass observer, finite-bank allocation or achieved schedule.",
            "Only cached decoder parameters load via meta/per-tensor assignment. No encoder, denoiser, new checkpoint or output-array archive is allocated.",
        ],
    )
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
    headers = args.output / "source-headers.jsonl.gz"
    with (
        headers.open("xb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed,
        TextIOWrapper(compressed, encoding="utf8") as stream,
    ):
        for label in args.cases:
            policy_options = {}
            if label in ISOLATED_CASES:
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
            if label in ISOLATED_CASES:
                case["precombine"] = None
                case["retirement_layout"] = layout
            frozen = label == "range2-combined-fixed"
            case["counterfactual_routing"] = frozen
            report["cases"].append(case)
            save()

            def observe(layer, item):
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
            assert len(case["calls"]) == 12 and {
                c["layer"] for c in case["calls"]
            } == set(names)
            case.update(
                status="complete",
                output_identity=array_identity(value),
                vs_native=score(value, expected),
                tails=tail_statistics(value, expected),
                host_duration_seconds=time.monotonic() - started,
            )
            if frozen:
                case["routing_reference"] = routing.finish()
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

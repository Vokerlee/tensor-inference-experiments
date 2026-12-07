"""Complete cropped decoder controls: dynamic affine8 and sparse A9/S8.

Reuses the six-layer scope and historical input, with fresh original and raw8
forwards. CPU time is execution bookkeeping, never target hardware latency.
"""

import argparse
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from binary_precision_selection import (
    POLICIES as BINARY_MODES,
    ROW_FIELDS as BINARY_ROW_FIELDS,
)
from cpu_sana_decoder import load_decoder
from cpu_sana_quantization import modified
from experiment_evidence import local_checkpoint, save_report, source_provenance
from modern_models import SANA
from layer_progress_journal import LayerJournal
from normalized_control_source import POLICIES as NORMALIZED_MODES
from post_control_batch_receiver import DEFAULT_MODES as MODES
from post_control_rows import Recorder
from range_carry_batch_receiver import POLICIES as RANGE_MODES, ROW_FIELDS
from probe_cpu_sana_quantization import SOURCES as PIPELINE_SOURCES, score
from probe_lowbit_extension_vision import disk_guard
from supported_operator_contracts import bind
from refinement_admission import POLICIES as SERVICE_MODES
from decoder_operator_scope import SCOPES, select as select_scope

ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(
    dict.fromkeys(
        (
            *PIPELINE_SOURCES,
            "probe_cpu_sana_post_controls.py",
            "post_control_batch_dots.py",
            "post_control_batch_receiver.py",
            "post_control_rows.py",
            "layer_progress_journal.py",
            "normalized_control_source.py",
            "shared_normalization_source.py",
            "binary_precision_selection.py",
            "nested_binary_precision.py",
            "quarter_lattice_source.py",
            "integer_microscale_source.py",
            "range_carry_batch_receiver.py",
            "range_carry_batch_dots.py",
            "refinement_admission.py",
            "service_refinement_receiver.py",
            "decoder_operator_scope.py",
            "range_carry_precision.py",
            "activation_high_correction.py",
            "post_affine_control.py",
            "producer_affine_quant.py",
            "opportunistic_precision.py",
            "winograd_precision_control.py",
            "winograd_error_observer.py",
            "spatial_affine_winograd.py",
            "spatial_digit_execution.py",
        )
    )
)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--regions-per-batch", type=int, default=16)
    parser.add_argument(
        "--degree-limits", type=int, nargs="+", choices=(1, 2, 4, 8), default=[8]
    )
    parser.add_argument("--record-rows", action="store_true")
    parser.add_argument("--operator-scope", choices=SCOPES, default=SCOPES[0])
    range_group = parser.add_mutually_exclusive_group()
    range_group.add_argument("--range-carry", action="store_true")
    range_group.add_argument(
        "--range-policies", nargs="+", choices=tuple(RANGE_MODES), default=[]
    )
    parser.add_argument(
        "--service-policies", nargs="+", choices=tuple(SERVICE_MODES), default=[]
    )
    parser.add_argument(
        "--binary-policies", nargs="+", choices=BINARY_MODES, default=[]
    )
    parser.add_argument(
        "--normalized-policies", nargs="+", choices=tuple(NORMALIZED_MODES), default=[]
    )
    parser.add_argument("--previous-controls", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.regions_per_batch < 1:
        parser.error("positive patch batch size required")
    if len(set(args.degree_limits)) != len(args.degree_limits):
        parser.error("unique declared degree limits required")
    selected_range = list(RANGE_MODES) if args.range_carry else args.range_policies
    if len(set(selected_range)) != len(selected_range):
        parser.error("unique range policies required")
    if selected_range and not args.record_rows:
        parser.error(
            "--range-carry requires --record-rows for independent policy auditing"
        )
    if args.service_policies and (
        not args.record_rows
        or len(set(args.service_policies)) != len(args.service_policies)
    ):
        parser.error("unique service policies require --record-rows")
    if args.binary_policies and (
        not args.record_rows
        or len(set(args.binary_policies)) != len(args.binary_policies)
    ):
        parser.error("unique binary policies require --record-rows")
    if args.normalized_policies and (
        not args.record_rows
        or len(set(args.normalized_policies)) != len(args.normalized_policies)
    ):
        parser.error("unique normalized policies require --record-rows")
    modes = (MODES[0], *(f"adaptive9-s{d}" for d in args.degree_limits))
    modes = (*modes, *selected_range)
    modes = (*modes, *args.service_policies)
    modes = (*modes, *args.binary_policies)
    modes = (*modes, *args.normalized_policies)
    disk_guard()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    provenance = source_provenance(ROOT, SOURCES)
    baseline = json.loads(args.baseline.read_text())
    previous = (
        None
        if args.previous_controls is None
        else json.loads(args.previous_controls.read_text())
    )
    if previous is not None:
        assert (
            previous["status"] == "complete"
            and previous["reference_sha256"] == baseline["reference_sha256"]
        )
    assert baseline["status"] == "complete" and not baseline["experiments"]["dirty"]
    for field in ("reference_report", "batch_proof", "scope_report"):
        assert (
            digest(ROOT / baseline[field])
            == baseline[
                "reference_sha256" if field == "reference_report" else field + "_sha256"
            ]
        )
    reference_path = ROOT / baseline["reference_report"]
    reference = json.loads(reference_path.read_text())
    proof = json.loads((ROOT / baseline["batch_proof"]).read_text())
    assert proof["status"] == "complete" and proof["partial_records_checked"] == 4320
    for name, value in proof["source_sha256"].items():
        assert digest(ROOT / "scripts" / name) == value
    scope = json.loads((ROOT / baseline["scope_report"]).read_text())
    evidence = scope["evidence"]
    linked = bind(
        ROOT,
        ROOT / evidence["raw_report"],
        ROOT / evidence["support_report"],
        ROOT / evidence["column_report"],
    )
    assert all(scope[k] == v for k, v in linked.items())
    selection = select_scope(
        linked["contracts"], args.operator_scope, reference["crop"]
    )
    names = [r["layer"] for r in selection["layers"]]
    assert len(names) == (6 if args.operator_scope == SCOPES[0] else 12)
    baseline_scope_matches = names == baseline["selected_layers"]
    if args.operator_scope == SCOPES[0]:
        assert baseline_scope_matches
    if previous is not None:
        assert (
            previous["selected_layers"] == names
        ), "previous controls must use the same selected operators"
    arrays_path = reference_path.parent / reference["arrays"]
    assert digest(arrays_path) == reference["arrays_sha256"]
    with np.load(arrays_path, allow_pickle=False) as arrays:
        inputs, expected = arrays["input"].copy(), arrays["raw"].copy()
    folder = local_checkpoint(*SANA) / "vae"
    assert (
        reference["checkpoint"]["repository"],
        reference["checkpoint"]["revision"],
    ) == SANA
    for filename in ("config.json", "diffusion_pytorch_model.safetensors"):
        assert (
            digest(folder / filename)
            == reference["checkpoint"]["files_sha256"]["vae/" + filename]
        )
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        phase="load",
        **provenance,
        baseline_report=str(args.baseline.resolve().relative_to(ROOT)),
        baseline_sha256=digest(args.baseline),
        reference_report=baseline["reference_report"],
        reference_sha256=baseline["reference_sha256"],
        batch_proof=baseline["batch_proof"],
        batch_proof_sha256=baseline["batch_proof_sha256"],
        scope_report=baseline["scope_report"],
        scope_report_sha256=baseline["scope_report_sha256"],
        crop=reference["crop"],
        checkpoint=reference["checkpoint"],
        selected_layers=names,
        operator_selection=selection,
        baseline_scope_matches=baseline_scope_matches,
        settings=dict(
            device="cpu",
            threads=2,
            regions_per_batch=args.regions_per_batch,
            degree_limits=args.degree_limits,
            record_rows=args.record_rows,
            range_carry=args.range_carry,
            range_policies=selected_range,
            operator_scope=args.operator_scope,
            service_policies=args.service_policies,
            binary_policies=args.binary_policies,
            normalized_policies=args.normalized_policies,
            progress_checkpoint="case-boundary full report plus completed-layer journal",
            K=256,
            N=128,
            inverse="same early column/K sequential FP32 graph; source scale before W scale",
        ),
        cases=[],
        limitations=[
            "Two reused development conditions/crops, not original-resolution generation, new prompts, FID or unseen task validation.",
            f"Only the declared {len(names)} ordinary full-support convolutions change; other decoder operations retain the original BF16 implementation.",
            "Current-row min/max or absmax/degree choose established quantizers; no activation calibration or extra receiving GEMM selects a policy.",
            "Affine correction uses prepared I16 W sums; adaptive correction reads individual W rows. Their work, headers, preparation and buffering are additional.",
            "Service policies assume a dedicated repair lane and paid full N-panel drains; selected codes are actual, target timing is unmeasured.",
            "Service flags are shared across all N panels; header counts include F32 scale and U8 HIGH degree before aligned physical words.",
            "Arbitrary-step adaptive references materialize two FP encodings. Binary modes use one source carrier and two integer queries, still materialized as full candidate arrays.",
            "Binary metadata uses the selected exponent and HIGH count; logical carrier/header counts are not physical SRAM transactions or timing.",
            "Normalized modes use an explicit reciprocal/multiply contract with arbitrary current scales and one paid FP32 product per value; they do not preserve historical divided codes.",
            "Normalized modes materialize a carrier and both integer query arrays, including fixed8; count HIGH in adaptive headers and retain FP32 scales. These are not a physical streaming implementation.",
            "Numerical batching, NCHW storage and CPU timing do not establish physical source caching, array throughput, energy or novelty.",
            "Zero/one/two product rows count array work only; zero array rows may still need a center or sparse vector correction.",
            "Early inverse has a different FP32 association from historical plane-sum-before-inverse controls; those final bits are not an equivalence target.",
        ],
    )
    if previous is not None:
        report["previous_controls"] = dict(
            report=str(args.previous_controls.resolve().relative_to(ROOT)),
            sha256=digest(args.previous_controls),
        )
    save_report(output / "report.json", report)
    started = time.monotonic()
    decoder, information = load_decoder(folder)
    report["decoder_load"] = information
    values = torch.from_numpy(inputs[None]).bfloat16()
    for mode in ("original", "raw-post8", *modes):
        record = dict(mode=mode, status="running", layers=[])
        recorder = (
            Recorder(
                fields=(
                    BINARY_ROW_FIELDS
                    if mode in BINARY_MODES
                    else ROW_FIELDS if mode in RANGE_MODES else None
                )
            )
            if args.record_rows
            and (
                mode.startswith("adaptive9-")
                or mode in RANGE_MODES
                or mode in SERVICE_MODES
                or mode in BINARY_MODES
                or mode in NORMALIZED_MODES
            )
            else None
        )
        report["cases"].append(record)
        report["phase"] = mode
        save_report(output / "report.json", report)
        journal = (
            None
            if mode == "original"
            else LayerJournal(
                output / "in-progress-layers.log",
                output / "report.json",
                mode=mode,
                layers=names,
            )
        )

        def progress(name):
            assert journal is not None and record["layers"][-1]["layer"] == name
            journal.append(record["layers"][-1])
            print(
                json.dumps(
                    dict(mode=mode, layer=name, completed_layers=len(record["layers"]))
                ),
                flush=True,
            )

        if mode == "original":
            result = decoder(values).float().numpy()
            assert array_identity(result) == reference["repeats"][0]["output_identity"]
        else:
            with modified(
                decoder,
                names,
                record["layers"],
                mode=mode,
                regions_per_batch=args.regions_per_batch,
                progress=progress,
                post_trace=None if recorder is None else recorder.add,
            ):
                result = decoder(values).float().numpy()
            assert {r["layer"] for r in record["layers"]} == set(names)
        assert result.shape == expected.shape and np.isfinite(result).all()
        record.update(
            status="complete",
            output_identity=array_identity(result),
            quality=score(result, expected),
            issued_vectors=sum(r["work"]["issued_vectors"] for r in record["layers"]),
        )
        if mode == "raw-post8" and baseline_scope_matches:
            old = next(c for c in baseline["cases"] if c["mode"] == mode)
            assert (
                record["output_identity"] == old["output_identity"]
                and record["quality"] == old["quality"]
                and record["issued_vectors"] == old["issued_vectors"]
            )
            for new_layer, old_layer in zip(
                record["layers"], old["layers"], strict=True
            ):
                assert (
                    new_layer["layer"] == old_layer["layer"]
                    and new_layer["work"] == old_layer["work"]
                )
        if mode != "original":
            target = output / (mode + ".npz")
            matching = (
                None
                if previous is None
                else next((c for c in previous["cases"] if c["mode"] == mode), None)
            )
            if matching is not None:
                assert (
                    record["output_identity"] == matching["output_identity"]
                    and record["quality"] == matching["quality"]
                    and record["issued_vectors"] == matching["issued_vectors"]
                )
            if mode == "raw-post8" and baseline_scope_matches:
                old_path = args.baseline.parent / old["arrays"]
                assert digest(old_path) == old["arrays_sha256"]
                os.link(old_path, target)
            elif matching is not None:
                old_path = args.previous_controls.parent / matching["arrays"]
                assert digest(old_path) == matching["arrays_sha256"]
                os.link(old_path, target)
            else:
                np.savez_compressed(target, raw=result)
            record.update(arrays=target.name, arrays_sha256=digest(target))
            if recorder is not None:
                record["row_trace"] = recorder.save(
                    output / (mode + "-rows.npz"), names
                )
        if journal is not None:
            record["software_journal"] = journal.statistics
        save_report(output / "report.json", report)
        if journal is not None:
            journal.retire()
        print(
            json.dumps(
                dict(
                    mode=mode,
                    quality=record["quality"],
                    issued_vectors=record["issued_vectors"],
                )
            ),
            flush=True,
        )
    report.update(
        status="complete",
        phase="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        elapsed_seconds=time.monotonic() - started,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()

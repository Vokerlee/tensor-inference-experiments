"""Compare propagated raw/producer A8 policies with a fresh CPU decoder reference."""

import argparse
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from cpu_sana_decoder import load_decoder
from cpu_sana_quantization import modified
from experiment_evidence import local_checkpoint, save_report, source_provenance
from modern_models import SANA
from producer_dynamic_headroom import MODES
from probe_lowbit_extension_vision import disk_guard
from probe_producer_batch_receiver import SOURCES as BATCH_SOURCES
from supported_operator_contracts import bind

ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(
    dict.fromkeys(
        (
            *BATCH_SOURCES,
            "probe_cpu_sana_quantization.py",
            "cpu_sana_quantization.py",
            "cpu_sana_decoder.py",
            "raw_batch_receiver.py",
            "raw_winograd_frontends.py",
            "supported_operator_contracts.py",
            "archive_selective_reference_evidence.py",
            "archive_statistics.py",
            "modern_models.py",
            "producer_fixed_headroom.py",
            "producer_dynamic_headroom.py",
            "l1_alignment_headers.py",
            "producer_owned_activation.py",
            "source_consumer_graph.py",
            "headroom_window_probe.py",
            "winograd_headroom_policy.py",
            "producer_headroom_headers.py",
        )
    )
)


def score(values, reference):
    error = values.astype(np.float64) - reference.astype(np.float64)
    power = np.square(reference.astype(np.float64)).sum()

    def image(a):
        x = torch.from_numpy(a).bfloat16()
        return (x * 0.5 + 0.5).clamp(0, 1).float().numpy()

    image_mse = float(
        np.square(
            image(values).astype(np.float64) - image(reference).astype(np.float64)
        ).mean()
    )
    return dict(
        raw_relative_l2=float(np.sqrt(np.square(error).sum() / power)),
        raw_mse=float(np.square(error).mean()),
        raw_max_abs=float(np.abs(error).max()),
        image_mse=image_mse,
        image_psnr_db=-10 * float(np.log10(image_mse)) if image_mse else None,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--batch-proof", type=Path, required=True)
    parser.add_argument("--scope", type=Path, required=True)
    parser.add_argument("--regions-per-batch", type=int, default=4)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--equivalent-to", type=Path)
    parser.add_argument(
        "--route-policy", choices=("all", "eligible", "shared"), default="all"
    )
    parser.add_argument(
        "--source-placement", choices=("consumer", "writer"), default="consumer"
    )
    parser.add_argument("--headroom", type=int, choices=range(7), default=6)
    parser.add_argument("--observer", choices=("fixed", *MODES), default="fixed")
    parser.add_argument("--tolerance-bits", type=int, choices=range(1, 16), default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.regions_per_batch < 1:
        parser.error("positive patch batch size required")
    if args.observer != "fixed" and args.headroom != 6:
        parser.error("--headroom applies only to the fixed observer")
    if args.previous is not None and (args.headroom != 6 or args.observer != "fixed"):
        parser.error("observational --previous repeats require unchanged h6")
    if args.previous is not None and (
        args.equivalent_to is not None
        or args.route_policy != "all"
        or args.source_placement != "consumer"
    ):
        parser.error(
            "--previous is the unchanged consumer/all repeat; use --equivalent-to for placement proofs"
        )
    if args.source_placement == "writer" and args.route_policy == "shared":
        parser.error("shared-consumer controls have no eligible writer")
    comparison_path = args.equivalent_to or args.previous
    disk_guard()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    provenance = source_provenance(ROOT, SOURCES)
    reference = json.loads(args.reference.read_text())
    proof = json.loads(args.batch_proof.read_text())
    scope = json.loads(args.scope.read_text())
    assert reference["status"] == proof["status"] == scope["status"] == "complete"
    assert (
        proof["full_48_operator_coverage"] and proof["partial_records_checked"] == 4320
    )
    for name, value in proof["source_sha256"].items():
        assert digest(ROOT / "scripts" / name) == value
    e = scope["evidence"]
    linked = bind(
        ROOT,
        ROOT / e["raw_report"],
        ROOT / e["support_report"],
        ROOT / e["column_report"],
    )
    assert all(scope[k] == v for k, v in linked.items())
    names = [
        name
        for c in linked["contracts"].values()
        if sum(c["active_planes"]) == 16
        and c["shape"]["channels"] == c["shape"]["outputs"] == 512
        for name in c["layers"]
    ]
    assert len(names) == len(set(names)) == 6
    previous = (
        None if comparison_path is None else json.loads(comparison_path.read_text())
    )
    if previous is not None:
        assert previous["status"] == "complete" and previous["selected_layers"] == names
        assert previous["crop"] == reference["crop"]
        assert previous["settings"]["regions_per_batch"] == args.regions_per_batch
        if args.equivalent_to is not None:
            settings = previous["settings"]
            assert settings.get("observer", "fixed") == args.observer
            assert settings.get("headroom", 6) == (
                args.headroom if args.observer == "fixed" else None
            )
            assert settings.get("tolerance_bits") == (
                args.tolerance_bits if args.observer != "fixed" else None
            )
            assert settings.get("route_policy", "all") == args.route_policy
    path = args.reference.parent / reference["arrays"]
    assert digest(path) == reference["arrays_sha256"]
    with np.load(path, allow_pickle=False) as arrays:
        inputs = arrays["input"].copy()
        expected = arrays["raw"].copy()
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
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        phase="load",
        **provenance,
        torch=torch.__version__,
        reference_report=str(args.reference.resolve().relative_to(ROOT)),
        reference_sha256=digest(args.reference),
        batch_proof=str(args.batch_proof.resolve().relative_to(ROOT)),
        batch_proof_sha256=digest(args.batch_proof),
        scope_report=str(args.scope.resolve().relative_to(ROOT)),
        scope_report_sha256=digest(args.scope),
        crop=reference["crop"],
        checkpoint=reference["checkpoint"],
        selected_layers=names,
        cases=[],
        settings=dict(
            device="cpu",
            threads=2,
            regions_per_batch=args.regions_per_batch,
            K=256,
            N=128,
            route_policy=args.route_policy,
            source_placement=args.source_placement,
            headroom=args.headroom if args.observer == "fixed" else None,
            observer=args.observer,
            tolerance_bits=args.tolerance_bits if args.observer != "fixed" else None,
            weights="same prepared post-transform containing linear W8 per K256/output channel",
            scope="six ordinary C512->512 residual convolutions only; remaining network unchanged",
        ),
        limitations=[
            "Complete small-resolution decoder on one reused cropped latent, not independent prompts, original1024px generation, FID or task quality.",
            "Raw-post8 and producer-pre8 use identical prepared W8 banks and early FP32 inverse. Original uses BF16 weights; its difference includes weight as well as activation approximation.",
            "Producer source uses pixel128 POT8 plus the declared fixed or current-metadata common-grid headroom and exact normalized radix256 products. Raw source uses containing linear post-transformA8; neither uses activation calibration or extra receiving GEMMs for control.",
            "Patch batching repeats some numerical source preparation; software workspace/calls do not establish target SRAM, bank rate, latency or energy.",
            "Only the six supported ordinaryC512 operators are modified. Their crop-dependent geometry differs from the original1024px scope. Propagated product frequencies must not be extrapolated to all models or resolutions.",
            "Current-metadata decisions certify additional alignment only, excluding initial producer quantization, weights and network quality; no novelty or target energy is claimed.",
            "Source reconciliation/normalization statistics and full-layer input moments are offline numerical diagnostics. Their software arithmetic, hashes and retention are not free deployed observer work.",
            "An unavailable current-window certificate aborts explicitly; no unpriced BF16 fallback or unchecked h6 substitution is implemented.",
            "Graph routing uses FX-visible consumers of non-inplace pointwise writers. Owned activation payload is measured after the writer returns, excluding encoder scratch, skip tensors, weights and reader workspace; it is not complete graph peak or target energy.",
        ]
    )
    if previous is not None:
        report.update(
            previous_report=str(comparison_path.resolve().relative_to(ROOT)),
            previous_sha256=digest(comparison_path),
            comparison_kind=(
                "placement equivalence"
                if args.equivalent_to is not None
                else "observational repeat"
            ),
        )
    save_report(output / "report.json", report)
    started = time.monotonic()
    decoder, information = load_decoder(folder)
    report["decoder_load"] = information
    values = torch.from_numpy(inputs[None]).bfloat16()
    for mode in ("original", "raw-post8", "producer-pre8"):
        record = dict(mode=mode, status="running", layers=[], source_graphs=[])
        report["cases"].append(record)
        report["phase"] = mode
        save_report(output / "report.json", report)

        def progress(name):
            save_report(output / "report.json", report)
            print(
                json.dumps(
                    dict(mode=mode, layer=name, completed_layers=len(record["layers"]))
                ),
                flush=True,
            )

        if mode == "original":
            result = decoder(values).float().numpy()
        else:
            with modified(
                decoder,
                names,
                record["layers"],
                mode=mode,
                regions_per_batch=args.regions_per_batch,
                progress=progress,
                headroom=args.headroom,
                observer=args.observer,
                tolerance_bits=args.tolerance_bits,
                route_policy=args.route_policy,
                source_placement=args.source_placement,
                graph_records=record["source_graphs"],
            ):
                result = decoder(values).float().numpy()
        assert result.shape == expected.shape and np.isfinite(result).all()
        if mode == "original":
            assert array_identity(result) == reference["repeats"][0]["output_identity"]
        else:
            assert {r["layer"] for r in record["layers"]} == set(names)
            target = output / (mode + ".npz")
            if previous is None:
                np.savez_compressed(target, raw=result)
            else:
                old = previous["cases"][len(report["cases"]) - 1]
                assert array_identity(result) == old["output_identity"]
                old_path = comparison_path.parent / old["arrays"]
                assert digest(old_path) == old["arrays_sha256"]
                os.link(old_path, target)
            record.update(arrays=target.name, arrays_sha256=digest(target))
        record.update(
            status="complete",
            output_identity=array_identity(result),
            quality=score(result, expected),
            issued_vectors=sum(r["work"]["issued_vectors"] for r in record["layers"]),
            two_product_rows=sum(
                r["work"]["actual_two_product_rows"] for r in record["layers"]
            ),
        )
        if previous is not None:
            old = previous["cases"][len(report["cases"]) - 1]
            for key in (
                "mode",
                "output_identity",
                "quality",
                "issued_vectors",
                "two_product_rows",
            ):
                assert record[key] == old[key], key
            for current, original in zip(record["layers"], old["layers"], strict=True):
                assert (
                    current["layer"] == original["layer"]
                    and current["work"] == original["work"]
                )
                assert current["input_statistics"] == original["input_statistics"]
                for new_batch, old_batch in zip(
                    current["source_batches"], original["source_batches"], strict=True
                ):
                    for field in (
                        "locations_yx",
                        "grid_statistics",
                        "tagged_headers",
                        "tagged_codes",
                        "stripes",
                    ):
                        if field in old_batch:
                            assert new_batch[field] == old_batch[field], field
        save_report(output / "report.json", report)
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

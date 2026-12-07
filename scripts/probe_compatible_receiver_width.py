"""Check source-only width certificates on all historical compatible inputs.

No new receiving products select a width. Source identities and previous
complete execution prefix maxima anchor the evidence. Result-byte counts are
logical requirements for a proposed typed receiver, not measured allocation.
"""

import argparse
import json
from pathlib import Path

import torch

from array_evidence_audit import array_identity, digest
from compatible_receiver_width import certify
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from producer_exact_winograd import reconcile_k
from producer_grid import quantize

ROOT = Path(__file__).resolve().parents[1]


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "compatible_receiver_width.py",
            "frozen_spatial_inputs.py",
            "producer_grid.py",
            "producer_exact_winograd.py",
            "producer_grid_winograd.py",
            "winograd_input_encoding.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    parent = json.loads(a.parent.read_text())
    assert parent["status"] == "complete"
    work = ROOT / parent["work_report"]
    assert digest(work) == parent["work_report_sha256"]
    a.output.resolve().relative_to(ROOT / "results")
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    report = dict(
        status="running",
        **provenance,
        parent_report_sha256=digest(a.parent),
        operators=[],
        totals={
            mode: dict(
                source_windows=0,
                certified32=0,
                fallback_windows=0,
                all_certified_consumer_groups=0,
                maximum_previous_observed_prefix=0,
            )
            for mode in ("direct", "one-axis", "winograd")
        },
        limitations=[
            "Same48 frozen decoder inputs, not a population-wide certification rate or complete modified decoder.",
            "Positive certificate is a sufficient bound; failure does not prove actual overflow.",
            "INT32 availability, narrowing/packing, retained source, observer timing and memory ports require implementation.",
            "Earlier prefix maxima are independent execution evidence, not deployed selector inputs.",
            "Base activation/filter approximation and final image quality remain separate from exact execution width.",
        ],
    )
    for identity, data, weight, _ in operators(ROOT, work):
        old = parent["operators"][len(report["operators"])]
        assert all(old[k] == v for k, v in identity.items())
        grid = quantize(torch.from_numpy(data["patches"]), spatial=1, group=128, bits=8)
        aligned = reconcile_k(
            grid.windows(0, 4 * len(data["patches"]), tile=2, padding=0)
        )
        assert aligned.statistics == old["source"]
        source = aligned.codes.numpy()[:, : weight.shape[1]]
        groups = []
        for start in range(0, weight.shape[1], 256):
            x = source[:, start : start + 256]
            consumers = [g for g in old["groups"] if g["channel_start"] == start]
            assert all(c["source_codes"] == array_identity(x) for c in consumers)
            result = certify(x)
            for mode, c in result["modes"].items():
                safe = sum(c["safe32"])
                total = report["totals"][mode]
                total["source_windows"] += len(x)
                total["certified32"] += safe
                total["fallback_windows"] += len(x) - safe
                observed = max(
                    g["work"][mode]["observed_maximum_integer_prefix"]
                    for g in consumers
                )
                total["maximum_previous_observed_prefix"] = max(
                    total["maximum_previous_observed_prefix"], observed
                )
                c["previous_observed_maximum_prefix"] = observed
                if safe == len(x):
                    assert observed < 1 << 31
                    total["all_certified_consumer_groups"] += len(consumers)
                c["logical_result_bytes_N128_if64"] = 4 * len(x) * 128 * 8
                c["logical_result_bytes_N128_if_mixed"] = (
                    4 * 128 * (4 * safe + 8 * (len(x) - safe))
                )
            groups.append(
                dict(
                    channel_start=start,
                    channels=x.shape[1],
                    source_codes=array_identity(x),
                    output_panels=len(consumers),
                    certificate=result,
                )
            )
        report["operators"].append(dict(**identity, groups=groups))
        save_report(a.output / "report.json", report)
        print("WIDTH_CERTIFICATE", len(report["operators"]), flush=True)
    assert len(report["operators"]) == 48
    report["status"] = "complete"
    save_report(a.output / "report.json", report)
    print("WIDTH_TOTALS", json.dumps(report["totals"]), flush=True)


if __name__ == "__main__":
    main()

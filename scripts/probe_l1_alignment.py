"""Compare code-only alignment certificates on existing frozen source windows."""

import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from headroom_window_probe import digit_statistics, source, transformed
from l1_alignment_headers import certificate as l1_certificate, packets
from probe_adaptive_winograd_headroom import SOURCES as ADAPTIVE_SOURCES
from winograd_headroom_policy import certificate, reconcile

ROOT = Path(__file__).resolve().parents[1]
MODES = ("l1-log", "energy-log", "exponent-only", "wide-energy")
TOLERANCE_BITS = tuple(range(3, 9))
SOURCES = tuple(
    dict.fromkeys(
        (
            *ADAPTIVE_SOURCES,
            "probe_l1_alignment.py",
            "l1_alignment_headers.py",
            "headroom_window_probe.py",
            "producer_headroom_headers.py",
            "winograd_headroom_policy.py",
            "producer_grid.py",
            "winograd_input_encoding.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        )
    )
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    old = json.loads(args.source.read_text())
    assert old["status"] == "complete" and len(old["operators"]) == 48
    destination = args.output.resolve()
    destination.relative_to(ROOT / "results")
    destination.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        modes=list(MODES),
        tolerance_bits=list(TOLERANCE_BITS),
        operators=[],
        limitations=[
            "Certificates bound additional alignment vs already POT8 encoded source only; birth quantization, convolution output and network quality are excluded.",
            "Same48 frozen patch operators, no model or receiving matrix products. Reused digit counts are unweighted source rows, not target energy, panel-weighted work or latency.",
            "Only L1 needs abs/reduction and leading-bit logic; energy-log and wide-energy use additional square/reduction taps. Existing full-source birth-error bits/taps are unused in this comparison.",
            "Proposed L1 fields fit13 bits/one16-bit word as a replacement header; retaining both old and new header planes would cost extra. No physical packer or bank schedule is implemented.",
            "Unavailable bounds are explicit -1 outcomes, never zero-cost hardware fallbacks; eligible-only work excludes them from both compared sides.",
        ],
    )
    save_report(destination / "report.json", report)
    started = time.monotonic()
    for index, operator in enumerate(old["operators"]):
        path = ROOT / operator["source_arrays"]
        assert digest(path) == operator["source_arrays_sha256"]
        with np.load(path, allow_pickle=False) as archive:
            patches = archive["patches"]
        _, _, codes, metadata, _ = source(patches)
        energy_headers, energy_tap, residual_tap, exponents = metadata
        l1_headers = packets(codes, exponents)
        fine = np.ldexp(codes.astype(np.float64), exponents[..., None])
        energy = np.square(fine).sum((-1, -2))
        errors = []
        for h in range(7):
            aligned, reference = reconcile(codes, exponents, h)
            rebuilt = np.ldexp(aligned.astype(np.float64), reference[..., None, None])
            errors.append(np.square(rebuilt - fine).sum((-1, -2)))
            if h == 6:
                current = digit_statistics(transformed(aligned, reference)[0])[
                    "digit_vectors"
                ]
        previous_arrays = ROOT / operator["arrays"]
        assert digest(previous_arrays) == operator["arrays_sha256"]
        with np.load(previous_arrays, allow_pickle=False) as archive:
            vectors = archive["digit_vectors"].copy()
        np.testing.assert_array_equal(current, vectors[6])
        errors = np.stack(errors)
        bounds = np.empty((len(MODES), 7, *energy.shape, 2), np.uint64)
        choices = np.full((len(MODES), len(TOLERANCE_BITS), *energy.shape), -1, np.int8)
        for row, group in np.ndindex(energy.shape):
            headers = energy_headers[row, group]
            for h in range(7):
                values = [l1_certificate(l1_headers[row, group], h)]
                values += [
                    certificate(
                        headers,
                        h,
                        mode=mode,
                        taps=(
                            (energy_tap[row, group], residual_tap[row, group])
                            if mode == "wide-taps"
                            else None
                        ),
                    )
                    for mode in ("compact", "exponent-only", "wide-taps")
                ]
                anchor = int(
                    exponents[row, group][np.any(codes[row, group] != 0, -1)].max(
                        initial=-1000
                    )
                )
                for m, value in enumerate(values):
                    lower = value.energy_lower_q32
                    upper = (
                        value.alignment_upper_q32
                        if m == 0
                        else value.alignment_error_upper_q32
                    )
                    bounds[m, h, row, group] = (lower, upper)
                    if anchor != -1000:
                        # Scalar numeric cross-check; core tests additionally use exact fractions.
                        assert np.ldexp(float(lower), 2 * anchor - 32) <= energy[
                            row, group
                        ] * (1 + 1e-14)
                        assert errors[h, row, group] <= np.ldexp(
                            float(upper), 2 * anchor - 32
                        ) * (1 + 1e-13)
                    for t, p in enumerate(TOLERANCE_BITS):
                        if choices[m, t, row, group] < 0 and upper <= lower >> (2 * p):
                            choices[m, t, row, group] = h
        selections = []
        indices = np.indices(energy.shape)
        for m, mode in enumerate(MODES):
            for t, p in enumerate(TOLERANCE_BITS):
                choice = choices[m, t]
                live = choice >= 0
                key = (choice.clip(0), *indices)
                sse = float(errors[key][live].sum())
                selected_energy = float(energy[live].sum())
                assert np.all(
                    errors[key][live] <= energy[live] * 2.0 ** (-2 * p) * (1 + 1e-12)
                )
                selections.append(
                    dict(
                        mode=mode,
                        tolerance_bits=p,
                        eligible_windows=int(live.sum()),
                        unavailable_windows=int((~live).sum()),
                        headroom_histogram={
                            str(h): int(np.count_nonzero(choice == h))
                            for h in range(-1, 7)
                        },
                        eligible_alignment_sse=sse,
                        eligible_encoded_source_energy=selected_energy,
                        eligible_source_vectors=int(vectors[key][live].sum()),
                        same_eligible_h6_vectors=int(vectors[6][live].sum()),
                    )
                )
        arrays_path = destination / f"operator{index:03d}.npz"
        np.savez_compressed(
            arrays_path,
            l1_headers=l1_headers,
            encoded_source_energy=energy,
            alignment_sse=errors,
            bounds_q32=bounds,
            choices=choices,
        )
        report["operators"].append(
            dict(
                capture=operator["capture"],
                layer=operator["layer"],
                source_arrays=operator["source_arrays"],
                source_arrays_sha256=operator["source_arrays_sha256"],
                prior_arrays=operator["arrays"],
                prior_arrays_sha256=operator["arrays_sha256"],
                windows=int(energy.size),
                selections=selections,
                arrays=str(arrays_path.relative_to(ROOT)),
                arrays_sha256=digest(arrays_path),
            )
        )
        save_report(destination / "report.json", report)
        print(json.dumps(dict(operator=index, layer=operator["layer"])), flush=True)
    report.update(
        status="complete",
        elapsed_seconds=time.monotonic() - started,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(destination / "report.json", report)


if __name__ == "__main__":
    main()

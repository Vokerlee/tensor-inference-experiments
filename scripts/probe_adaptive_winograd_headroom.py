"""Screen pre-F2 headroom with archived activations only; no weight products."""

import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from headroom_window_probe import (
    digit_statistics,
    single_window_quantization,
    source,
    squared_error,
    transformed,
)
from producer_exact_winograd import tile_major
from winograd_headroom_policy import certificate, reconcile


ROOT = Path(__file__).resolve().parents[1]
MODES = ("compact", "wide-taps", "exponent-only")
DENOMINATORS = (200, 100, 50, 25)
SOURCES = (
    "probe_adaptive_winograd_headroom.py",
    "headroom_window_probe.py",
    "producer_headroom_headers.py",
    "winograd_headroom_policy.py",
    "producer_grid.py",
    "producer_grid_winograd.py",
    "producer_exact_winograd.py",
    "winograd_input_encoding.py",
    "exact_dyadic_packing.py",
    "one_sided_post_precision.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
)


def summarize_selection(choice, source_sse, energy, vectors):
    accepted = choice >= 0
    rows = np.indices(choice.shape)
    index = (choice.clip(0), *rows)
    error = np.where(accepted, source_sse[index], 0)
    denominator = np.sum(energy[accepted])
    return dict(
        eligible_windows=int(accepted.sum()),
        total_windows=int(choice.size),
        headroom_histogram={
            str(h): int(np.count_nonzero(choice == h)) for h in range(-1, 7)
        },
        eligible_source_sse=float(error.sum()),
        eligible_source_energy=float(denominator),
        eligible_source_relative_l2=(
            float(np.sqrt(error.sum() / denominator)) if denominator else 0
        ),
        eligible_digit_vectors=int(np.sum(vectors[index][accepted])),
        same_eligible_h6_vectors=int(np.sum(vectors[6][accepted])),
        fallback_windows=int((~accepted).sum()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    parent = json.loads(args.source.read_text())
    assert parent["status"] == "complete" and len(parent["operators"]) == 48
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        modes=list(MODES),
        tolerance_denominators=list(DENOMINATORS),
        operators=[],
        limitations=[
            "Same 48 sampled activation patches; no new model, weights, full-image statistics or changed-network outputs.",
            "Certificate controls unfolded source-window norm error only; it is not a convolution-output or network guarantee.",
            "Digit counts assume a nonzero prepared W8 bank per output panel; no weight loading or target cycle/energy measurement.",
            "Eligible-only counts exclude original-BF16 fallback work; fallback is never counted as a zero-cost replacement.",
            "Packet and fixed-point arithmetic are executable references, not a synthesized observer or verified source-bank schedule.",
            "All selected h values use one global tolerance, without per-layer fitting; observed-error selection is a labeled offline ceiling.",
        ],
    )
    save_report(output / "report.json", report)
    for operator_index, old in enumerate(parent["operators"]):
        path = ROOT / old["source_arrays"]
        assert digest(path) == old["source_arrays_sha256"]
        with np.load(path, allow_pickle=False) as arrays:
            patches = arrays["patches"]
        grid, original, codes, metadata, producer_stat = source(patches)
        packets, energy_tap, residual_tap, e = metadata
        assert array_identity(grid.codes.numpy()) == old["producer"]["producer_codes"]
        assert (
            array_identity(grid.exponents.numpy())
            == old["producer"]["producer_exponents"]
        )
        energy = np.sum(original.astype(np.float64) ** 2, axis=(-1, -2))
        fine = np.ldexp(codes.astype(np.float64), e[..., None])
        birth_sse = np.sum((fine - original) ** 2, axis=(-1, -2))
        saved = dict(
            packets=packets,
            code_energy=energy_tap,
            residual_upper=residual_tap,
            source_energy=energy,
            birth_sse=birth_sse,
        )
        errors, vectors, high_counts, high_maxima = [], [], [], []
        fixed = []
        for h in range(7):
            aligned, reference = reconcile(codes, e, h)
            transformed_codes, transformed_e = transformed(aligned, reference)
            digit = digit_statistics(transformed_codes)
            error = squared_error(original, aligned, reference)
            errors.append(error)
            vectors.append(digit["digit_vectors"])
            high_counts.append(digit["high_nonzeros"])
            high_maxima.append(digit["high_maximum"])
            fixed.append(
                dict(
                    headroom=h,
                    source_sse=float(error.sum()),
                    source_relative_l2=float(np.sqrt(error.sum() / energy.sum())),
                    digit_vectors=int(digit["digit_vectors"].sum()),
                    high_nonzero_histogram=np.bincount(
                        digit["high_nonzeros"].ravel(), minlength=257
                    ).tolist(),
                )
            )
            if h == 6:
                previous = next(
                    c for c in old["cases"] if c["key"] == "exact-producer-trim"
                )
                for g, prior_group in enumerate(previous["groups"]):
                    first = g * 256
                    last = min(first + 256, patches.shape[1])
                    assert (
                        array_identity(
                            tile_major(
                                transformed_codes[:, :, first:last],
                                len(patches),
                                planes=True,
                            )
                        )
                        == prior_group["source_codes"]
                    )
                    assert (
                        array_identity(
                            tile_major(
                                transformed_e[:, :, g], len(patches), planes=True
                            )
                        )
                        == prior_group["source_exponents"]
                    )
        errors, vectors = np.stack(errors), np.stack(vectors)
        saved.update(
            source_sse=errors,
            digit_vectors=vectors,
            high_nonzeros=np.stack(high_counts),
            high_maxima=np.stack(high_maxima),
        )
        single, single_e = single_window_quantization(original)
        single_codes, _ = transformed(single, single_e)
        single_digit = digit_statistics(single_codes)
        single_error = squared_error(original, single, single_e)
        saved.update(
            single_sse=single_error, single_vectors=single_digit["digit_vectors"]
        )
        bounds = np.empty((len(MODES), 7, *energy.shape, 3), np.uint64)
        choices = np.full((len(MODES), len(DENOMINATORS), *energy.shape), -1, np.int8)
        for row, group in np.ndindex(energy.shape):
            taps = energy_tap[row, group], residual_tap[row, group]
            for mode_index, mode in enumerate(MODES):
                for h in range(7):
                    cert = certificate(packets[row, group], h, mode=mode, taps=taps)
                    bounds[mode_index, h, row, group] = (
                        cert.energy_lower_q32,
                        cert.birth_error_upper_q32,
                        cert.alignment_error_upper_q32,
                    )
                    for t, denominator in enumerate(DENOMINATORS):
                        if choices[mode_index, t, row, group] < 0 and cert.accepts(
                            1, denominator
                        ):
                            choices[mode_index, t, row, group] = h
        saved.update(bounds_q32=bounds, choices=choices)
        selections = []
        for m, mode in enumerate(MODES):
            for t, denominator in enumerate(DENOMINATORS):
                choice = choices[m, t]
                live = choice >= 0
                row, group = np.indices(energy.shape)
                if live.any():
                    assert np.all(
                        errors[choice.clip(0), row, group][live]
                        <= energy[live] / denominator**2 * (1 + 1e-12)
                    )
                selections.append(
                    dict(
                        mode=mode,
                        tolerance_denominator=denominator,
                        **summarize_selection(choice, errors, energy, vectors),
                    )
                )
        oracle = []
        for denominator in DENOMINATORS:
            choice = np.full(energy.shape, -1, np.int8)
            for h in range(7):
                choice[(choice < 0) & (errors[h] <= energy / denominator**2)] = h
            oracle.append(
                dict(
                    tolerance_denominator=denominator,
                    **summarize_selection(choice, errors, energy, vectors),
                )
            )
        array_path = output / f"operator{operator_index:03d}.npz"
        np.savez_compressed(array_path, **saved)
        report["operators"].append(
            dict(
                capture=old["capture"],
                layer=old["layer"],
                source_arrays=old["source_arrays"],
                source_arrays_sha256=old["source_arrays_sha256"],
                source_shape=list(patches.shape),
                window_shape=list(energy.shape),
                source_energy=float(energy.sum()),
                birth_sse=float(birth_sse.sum()),
                producer_packet_bytes=producer_stat.packets.nbytes,
                producer_error_bucket_histogram=np.bincount(
                    (producer_stat.packets >> 14).ravel(), minlength=4
                ).tolist(),
                fixed_headroom=fixed,
                selections=selections,
                observed_error_ceiling=oracle,
                single_window_q8=dict(
                    source_sse=float(single_error.sum()),
                    digit_vectors=int(single_digit["digit_vectors"].sum()),
                ),
                arrays=str(array_path.relative_to(ROOT)),
                arrays_sha256=digest(array_path),
                historical_h6_codes_and_exponents_match=True,
            )
        )
        save_report(output / "report.json", report)
        print(
            json.dumps(
                dict(
                    operator=operator_index,
                    capture=old["capture"],
                    layer=old["layer"],
                    elapsed_seconds=time.monotonic() - start,
                )
            ),
            flush=True,
        )
    report.update(
        status="complete",
        elapsed_seconds=time.monotonic() - start,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()

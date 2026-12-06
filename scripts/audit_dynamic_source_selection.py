"""Independently replay source decisions from saved current producer metadata.

Uses integer divisions and decoded packet fields, without importing the observer,
selector, transform or receiving matrix implementation. Source codes and network
outputs are not recomputed; a separate saved-output audit verifies final quality.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance

ROOT = Path(__file__).resolve().parents[1]


def directed(coefficient, exponent, *, ceiling):
    if exponent >= 0:
        return coefficient * (2**exponent)
    divisor = 2 ** (-exponent)
    return (coefficient + divisor - 1) // divisor if ceiling else coefficient // divisor


def bounds(packet, observer, h):
    decoded = []
    for word in packet:
        word = int(word)
        e = word & 511
        e = e if e < 256 else e - 512
        assert -139 <= e <= 122
        if observer == "l1-log":
            assert word < 8192
            logarithm = (word >> 9) & 15
            if logarithm == 15:
                continue
            assert 6 <= logarithm <= 13
            lower = max(4096, 2 ** (2 * logarithm - 7))
            upper = min(128 * 127**2, 127 * (2 ** (logarithm + 1) - 1))
        else:
            assert word < 16384
            logarithm = (word >> 9) & 31
            if logarithm == 31:
                continue
            assert 12 <= logarithm <= 20
            if observer == "exponent-only":
                assert logarithm == 12
                lower, upper = 4096, 128 * 127**2
            else:
                assert observer == "energy-log"
                lower, upper = 2**logarithm, 2 ** (logarithm + 1) - 1
        decoded.append((e, lower, upper))
    if not decoded:
        return 0, 0, 0
    anchor = max(e for e, _, _ in decoded)
    reference = max(min(e for e, _, _ in decoded), anchor - h)
    norm_lower = sum(
        directed(lower, 2 * (e - anchor) + 32, ceiling=False) for e, lower, _ in decoded
    )
    error_upper = sum(
        min(
            directed(32, 2 * (reference - anchor) + 32, ceiling=True),
            directed(upper, 2 * (e - anchor) + 32, ceiling=True),
        )
        for e, _, upper in decoded
        if e < reference
    )
    assert 0 <= norm_lower < 2**64 and 0 <= error_upper < 2**64
    return reference, norm_lower, error_upper


def check_selection(selection, regions):
    observer = selection["observer"]
    p = selection["tolerance_bits"]
    assert observer in ("l1-log", "exponent-only", "energy-log") and 1 <= p <= 15
    shape = selection["producer_packet_shape"]
    assert (
        len(shape) == 4
        and shape[0] == regions
        and shape[1] in (1, 2)
        and shape[2:] == [6, 6]
    )
    array = np.array(selection["producer_packets"], np.uint16).reshape(shape)
    assert array_identity(array) == selection["producer_packet_identity"]
    assert (
        array.size == selection["producer_cells_in_patch_grid"]
        and selection["packet_word_bytes"] == 2
    )
    zero = (15 if observer == "l1-log" else 31) << 9
    if shape[1] == 1:
        array = np.concatenate((array, np.full_like(array, zero)), axis=1)
    rows = []
    for region in range(regions):
        for y, x in ((0, 0), (0, 2), (2, 0), (2, 2)):
            rows.append(array[region, :, y : y + 4, x : x + 4].reshape(32))
    assert len(rows) == selection["source_windows"] == 4 * regions
    assert (
        len(rows) == len(selection["selections"])
        and selection["unavailable_windows"] == 0
    )
    histogram = {str(h): 0 for h in range(7)}
    for packet, recorded in zip(rows, selection["selections"], strict=True):
        for h in range(7):
            e, lower, upper = bounds(packet, observer, h)
            if upper * 2 ** (2 * p) <= lower:
                break
        else:
            raise AssertionError("recorded window has no certified choice")
        assert recorded == dict(
            headroom=h,
            reference_exponent=e,
            energy_lower_q32=lower,
            alignment_upper_q32=upper,
        )
        histogram[str(h)] += 1
    assert histogram == selection["selected_headroom_histogram"]
    return len(rows), int(array.size if shape[1] == 2 else array.size // 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            "audit_dynamic_source_selection.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    report = json.loads(args.source.read_text())
    assert report["status"] == "complete" and not report["experiments"]["dirty"]
    for name, expected in report["source_sha256"].items():
        blob = subprocess.check_output(
            ["git", "show", report["experiments"]["commit"] + ":scripts/" + name],
            cwd=ROOT,
        )
        assert hashlib.sha256(blob).hexdigest() == expected
    assert report["settings"]["observer"] != "fixed"
    windows = cells = layers = skipped_raw_layers = 0
    for layer in report["cases"][2]["layers"]:
        if layer.get("source_mode", "producer-pre8") == "raw-post8":
            assert layer["work"]["high_vectors"] == 0
            assert all(not batch["stripes"] for batch in layer["source_batches"])
            skipped_raw_layers += 1
            continue
        checked = 0
        for batch in layer["source_batches"]:
            regions = len(batch["locations_yx"])
            for stripe in batch["stripes"]:
                statistics = stripe["statistics"]
                selection = statistics["selection"]
                assert selection["observer"] == report["settings"]["observer"]
                assert (
                    selection["tolerance_bits"] == report["settings"]["tolerance_bits"]
                )
                count, visits = check_selection(selection, regions)
                checked += count
                cells += visits
                alignment = statistics["reconciliation"]
                assert alignment["headroom_bits"] is None
                assert alignment["encoded_source_alignment_sse"] <= alignment[
                    "encoded_source_energy"
                ] * 2.0 ** (-2 * selection["tolerance_bits"]) * (1 + 1e-12)
        b, c, h, w = layer["input_shape"]
        outputs = layer["output_shape"][1]
        assert b == 1 and checked == (h // 2) * (w // 2) * ((c + 255) // 256)
        assert layer["work"]["merged_coordinate_vectors"] == 16 * checked * (
            (outputs + 127) // 128
        )
        windows += checked
        layers += 1
    assert layers + skipped_raw_layers == 6 and layers > 0
    destination = args.output.resolve()
    destination.relative_to(ROOT / "results")
    destination.mkdir(parents=True, exist_ok=False)
    save_report(
        destination / "report.json",
        dict(
            status="complete",
            **provenance,
            source_report=str(args.source.resolve().relative_to(ROOT)),
            source_report_sha256=digest(args.source),
            layers_checked=layers,
            raw_layers_checked=skipped_raw_layers,
            current_window_decisions_checked=windows,
            producer_cell_visits_checked=cells,
            limitations=[
                "Independent saved-metadata decision replay and coverage audit; not an independent source encoder, transform, neural-network forward or hardware-cost verification. Existing saved-output audit separately verifies final quality and digit multiplicities."
            ]
        ),
    )


if __name__ == "__main__":
    main()

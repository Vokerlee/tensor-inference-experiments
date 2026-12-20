"""Check whether an existing SANA projection prefix can narrow its paired skip."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest, round_bf16
from ltx_skip_precursor_bound import CAPS, stored_upper, upper
from sana_fc2_feedback_precision import (
    BLOCKS, CAPTURE, SHAPE, WINDOW, dot_segment, fetch_tensor, load_rows, open_tree, relative, residual,
)
from sana_skip_continuation_budget import (
    ALIGNED, DIVISORS, LANES, LINE, PANELS, WORD, choose, continued_bound, lattice, quantize, rounded_gap,
)


PREFIX = 16 * WINDOW
RAW = PANELS * WORD


def panel_values(values):
    return values.reshape(-1, PANELS, LANES)


def suffix_column_limits(source, weight, cut):
    norms = stored_upper(upper(np.sqrt(upper(np.sum(source[:, cut:].astype(np.float64)**2, axis=-1)))))
    columns = stored_upper(upper(np.sqrt(upper(np.sum(weight[:, cut:]**2, axis=-1)))))
    return upper(norms[:, None] * columns)


def caps_from_state(prefix, radius, length, gate):
    unit = 2.0**-24
    gamma = length * unit / (1 - length * unit)
    # Exact BF16 products fit FP32 here. This guard allows rounding the
    # FP32 accumulator after each update, including the inherited prefix.
    magnitude = upper((np.abs(prefix.astype(np.float64)) + radius) * (1 + gamma))
    return np.max(panel_values(round_bf16(upper(round_bf16(magnitude).astype(np.float64) * abs(gate)))), axis=-1)


def choices(skip, product, caps, continuations):
    shape = skip.shape[:-1]
    bounded = [np.zeros((len(CAPS) + 1, *shape))]
    actual = [np.zeros(shape)]
    for level in (127, 7):
        decoded = quantize(skip, level)
        bounds, _ = continued_bound(skip, decoded, continuations, CAPS)
        bounded.append(np.sum(np.asarray(bounds)**2, axis=-1))
        actual.append(np.sum(rounded_gap(skip, decoded, product)**2, axis=-1))
    charges = np.stack(bounded, axis=-1)
    measured = np.stack(actual, axis=-1)
    source_energy = np.sum(skip.astype(np.float64)**2, axis=(1, 2))
    peak = np.max(abs(product), axis=-1)
    results = []
    for row, divisor in np.ndindex(len(skip), len(DIVISORS)):
        allowance = source_energy[row] / (DIVISORS[divisor]**2)
        paths = {}
        for label in (*caps, "late_oracle", "wide"):
            if label == "wide":
                estimate = np.full((PANELS, 3), np.inf)
                estimate[:, 0] = 0
            elif label == "late_oracle":
                estimate = measured[row]
            else:
                bins = (np.searchsorted(CAPS, caps[label][row], side="left") if label != "unrestricted"
                        else np.full(PANELS, len(CAPS)))
                estimate = charges[bins, row, np.arange(PANELS)]
            stored, (_, mask) = choose(estimate, allowance * (1 - 2**-32))
            measured_sq = sum(measured[row, j, mode] for j, mode in enumerate(mask))
            assert measured_sq <= allowance
            changed = sum(mode != 0 for mode in mask)
            tags = LINE if changed else 0
            # At first use reuse the stream. At K16 the original skip
            # has been in backing, so conversion needs a separate read.
            reread = label in ("prefix", "prefix_exact_abs", "late_cap", "late_oracle")
            ideal = sum(WORD if mode == 0 else ALIGNED[mode] * 2 for mode in mask)
            traffic = ideal + 2 * tags + (WORD * changed if reread else 0)
            paths[label] = dict(storage=stored, after_tags=stored + tags, traffic=traffic,
                                ideal_without_tags_or_reread=ideal,
                                changed=changed, int4=mask.count(2), mask=mask)
        results.append(dict(row=row, divisor=DIVISORS[divisor], paths=paths))
    return dict(rows=results, peaks={label: value.tolist() for label, value in caps.items() if value is not None},
                observed_peaks=peak.tolist())


def evaluate(call, weight, continuations):
    source, skip, gate, native = load_rows(call)
    initial = np.zeros_like(skip)
    prefix = dot_segment(source, weight, 0, PREFIX, initial)
    wide = dot_segment(source, weight, PREFIX, SHAPE[1], prefix)
    before = residual(skip, wide, gate)
    archived_error = max(relative(a, b) for a, b in zip(before, residual(skip, native, gate), strict=True))
    assert archived_error < 1 / 128
    product = round_bf16(round_bf16(wide) * gate)
    unobserved = suffix_column_limits(source, weight, 0)
    tail = suffix_column_limits(source, weight, PREFIX)
    # Diagnostic only. The exact sum of magnitudes is an extra dense
    # operation and is never proposed for implementation.
    abs_tail = upper(abs(source[:, PREFIX:].astype(np.float64)) @ abs(weight[:, PREFIX:]).T)
    assert np.all(abs_tail <= tail)
    caps = dict(unrestricted=None,
                early_norm=caps_from_state(initial, unobserved, SHAPE[1], gate),
                prefix=caps_from_state(prefix, tail, SHAPE[1] - PREFIX, gate),
                prefix_exact_abs=caps_from_state(prefix, abs_tail, SHAPE[1] - PREFIX, gate),
                late_cap=np.max(abs(panel_values(product)), axis=-1))
    for value in caps.values():
        if value is not None:
            assert np.all(value >= caps["late_cap"])
    return dict(block=call["block"], arrays_sha256=call["arrays_sha256"], ref_to_native_max=archived_error,
                **choices(panel_values(skip), panel_values(product), caps, continuations))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = CAPTURE / "report.json.gz"
    archived = json.loads(gzip.decompress(manifest.read_bytes()))
    assert archived["status"] == "complete" and archived["read_only_capture_matches_native_bytes"]
    graph = CAPTURE / "installed_sana_transformer.py"
    graph_index = graph.read_text()
    assert graph_index.index("norm_hidden_states = self.norm2(hidden_states)") < graph_index.index(
        "ff_output = self.ff(norm_hidden_states)") < graph_index.index(
        "hidden_states = hidden_states + gate_mlp * ff_output")
    assert digest(graph) == archived["installed_transformer_sha256"]
    url, size, header, parsed = open_tree(archived["checkpoint"])
    continuations = lattice()
    weights, studies = [], []
    for block in BLOCKS:
        entry = next(row for row in archived["weights"] if row["block"] == block)
        weight, receipt = fetch_tensor(entry, url, size, header, parsed)
        weights.append(receipt)
        for call in archived["calls"]:
            if call["block"] == block:
                studies.append(evaluate(call, weight, continuations))
                print(block, len(studies), flush=True)
    args.output.write_text(json.dumps(dict(prefix=PREFIX, capture_sha256=digest(manifest),
                                          graph_sha256=digest(graph), weights=weights,
                                          caps=CAPS, raw_bytes=RAW, studies=studies),
                                     separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

"""Price norm-based early bounds for a distinct fixed-weight LTX residual branch."""

import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from array_evidence_audit import digest, round_bf16
from sana_skip_continuation_budget import (
    ALIGNED, DIVISORS, FORMATS, LANES, LINE, ROOT, WORD, choose,
    continued_bound, lattice, quantize, rounded_gap,
)


ARCHIVE = ROOT / "reports/statistics/2026-12-02-ltx-causal-projection-risk"
NATIVE = ARCHIVE / "ltx-native-main-projections-20261202"
PROBE = ARCHIVE / "ltx-main-projection-risk-probe-20261202"
CASES = (
    (0, 3, "self_attention_out"), (49, 3, "self_attention_out"),
    (0, 15, "ffn_last"), (24, 15, "ffn_last"),
    (24, 27, "self_attention_out"), (49, 27, "self_attention_out"),
    (0, 42, "ffn_last"), (49, 42, "ffn_last"),
)
ROWS = 4
GROUP = 256
CAPS = (0.25, 1, 4, 16, 64, 256, 1024, 4096)


def record_key(record):
    return record["step"], record["block"], record["operation"]


def load(root, entry, fields):
    path = root / entry["arrays"]
    assert digest(path) == entry["arrays_sha256"]
    with np.load(path, allow_pickle=False) as data:
        return [data[name] for name in fields]


def upper(values):
    """Round positive FP64 reductions outward with a relative allowance."""
    return np.nextafter(values * (1 + 2.0**-36), np.inf)


def stored_upper(values):
    """Represent a positive upper bound in the charged four-byte descriptor."""
    rounded = np.asarray(values, dtype=np.float32)
    return np.where(rounded < values, np.nextafter(rounded, np.float32(np.inf)), rounded).astype(np.float64)


def predicted_peaks(source, gates, frobenius, spectral):
    rows, k = source.shape
    groups = k // GROUP
    n = gates.shape[1]
    panels = n // LANES
    assert k % GROUP == n % LANES == 0
    assert frobenius.shape == (groups, panels) and spectral.shape == (panels,)
    square = source.astype(np.float64).reshape(rows, groups, GROUP)**2
    group_norm_sq = stored_upper(upper(np.sum(square, axis=2)))
    source_norm = stored_upper(upper(np.sqrt(upper(np.sum(square, axis=(1, 2))))))
    shared_row_norm = upper(np.sqrt(upper(group_norm_sq.sum(axis=1))))
    grouped = upper(upper(np.sqrt(group_norm_sq)) @ upper(np.sqrt(stored_upper(frobenius))))
    by_spectral = upper(source_norm[:, None] * upper(np.sqrt(stored_upper(spectral)))[None, :])
    joint_spectral = upper(shared_row_norm[:, None] * upper(np.sqrt(stored_upper(spectral)))[None, :])
    gamma = k * 2.0**-24 / (1 - k * 2.0**-24)
    peak_gate = np.max(abs(gates).reshape(rows, panels, LANES), axis=2).astype(np.float64)

    def gated(projection):
        carrier = round_bf16(upper(projection * (1 + gamma))).astype(np.float64)
        return round_bf16(upper(carrier * peak_gate))

    return {"row_norm": gated(by_spectral), "group_norm": gated(grouped),
            "joint_norm": gated(np.minimum(joint_spectral, grouped))}



def choices(skip, product, predicted, source_width, continuations):
    rows, panels, _ = skip.shape
    proof = [np.zeros((len(CAPS) + 1, rows, panels))]
    actual = [np.zeros((rows, panels))]
    for code in (127, 7):
        decoded = quantize(skip, code)
        bounds, _ = continued_bound(skip, decoded, continuations, CAPS)
        proof.append(np.sum(np.asarray(bounds)**2, axis=-1))
        actual.append(np.sum(rounded_gap(skip, decoded, product)**2, axis=-1))
    upper_energy = np.stack(proof, axis=-1)
    actual_energy = np.stack(actual, axis=-1)
    energy = np.sum(skip.astype(np.float64)**2, axis=(1, 2))
    observed = np.max(abs(product), axis=-1)
    for cap_index, cap in enumerate(CAPS):
        covered = observed <= cap
        assert np.all(upper_energy[cap_index][covered] >= actual_energy[covered])
    predicted["late_peak"] = observed
    indices = {key: np.searchsorted(CAPS, value, side="left") for key, value in predicted.items()}
    for key in ("row_norm", "group_norm", "joint_norm"):
        assert np.all(predicted[key] >= observed)
    raw = panels * WORD
    results = []
    for row in range(rows):
        for divisor in DIVISORS:
            budget = energy[row] / divisor**2
            limit = budget * (1 - 2.0**-32)
            paths = {}
            for name, bins in indices.items():
                bounds = upper_energy[bins[row], row, np.arange(panels)]
                aligned, (_, path) = choose(bounds, limit)
                achieved = sum(actual_energy[row, j, mode] for j, mode in enumerate(path))
                assert achieved <= budget
                norm_words = 1 if name == "row_norm" else source_width // GROUP
                meta = 0 if name == "late_peak" else LINE * ((4 * norm_words + LINE - 1) // LINE)
                transport = sum(WORD if f == 0 else 2 * ALIGNED[f] for f in path)
                paths[name] = dict(aligned=aligned, norm_state=meta,
                                   net_state=aligned + meta,
                                   local_transport=transport + 2 * meta,
                                   formats=[FORMATS[f] for f in path],
                                   cap_bins=bins[row].tolist())
            aligned, (_, path) = choose(actual_energy[row], limit)
            paths["oracle"] = dict(aligned=aligned, net_state=aligned, norm_state=0,
                                   local_transport=sum(WORD if f == 0 else 2 * ALIGNED[f] for f in path),
                                   formats=[FORMATS[f] for f in path])
            results.append(dict(row=row, divisor=divisor, raw_bytes=raw, source_sq=float(energy[row]),
                                observed_caps=observed[row].tolist(), paths=paths))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    native_path = NATIVE / "report.json.gz"
    probe_path = PROBE / "report.json.gz"
    native_bytes = gzip.decompress(native_path.read_bytes())
    native = json.loads(native_bytes)
    probe = json.loads(gzip.decompress(probe_path.read_bytes()))
    assert native["status"] == probe["status"] == "complete"
    assert probe["capture_report_sha256"] in (digest(native_path), sha256(native_bytes).hexdigest())
    n_calls = {record_key(row): row for row in native["calls"]}
    p_calls = {record_key(row): row for row in probe["calls"]}
    p_weights = {row["checkpoint_key"]: row for row in probe["weights"]}
    continuations = lattice()
    cases = []
    for key in CASES:
        call, diagnostic = n_calls[key], p_calls[key]
        metadata = p_weights[call["checkpoint_key"]]
        source, skip, gate = load(NATIVE, call, ("source_rows", "skip_rows", "gate_rows"))
        projection, = load(PROBE, diagnostic, ("reference_projection",))
        norm, spectrum = load(PROBE, metadata, ("panel_frobenius_squared", "panel_spectral_squared_upper"))
        selected = np.linspace(0, len(source) - 1, ROWS, dtype=int)
        source, skip, gate, projection = (item[selected] for item in (source, skip, gate, projection))
        for bf16 in (source, skip, gate):
            assert np.array_equal(bf16.view(np.uint32), round_bf16(bf16).view(np.uint32))
        predicted = predicted_peaks(source, gate, norm, spectrum)
        product = round_bf16(round_bf16(projection) * gate)
        assert product.shape == skip.shape
        shape = (ROWS, skip.shape[1] // LANES, LANES)
        rows = choices(skip.reshape(shape), product.reshape(shape), predicted, source.shape[1], continuations)
        payload = dict(key=key, native_sha256=call["arrays_sha256"], probe_sha256=diagnostic["arrays_sha256"],
                       weight_metadata_sha256=metadata["arrays_sha256"], selected=selected.tolist(),
                       norm_reduction_lanes=source.shape[1], standalone_read_bytes=2 * source.shape[1],
                       static_metadata_bytes=dict(single=4 * spectrum.size, grouped=4 * norm.size), rows=rows)
        cases.append(payload)
        print(key, len(rows), flush=True)
    data = dict(status="complete", caps=CAPS, native_manifest=digest(native_path),
                probe_manifest=digest(probe_path), source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                cases=cases)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(data, indent=2) + chr(10))


if __name__ == "__main__":
    main()

"""Test early, whole-panel omission at the SANA gated BF16 residual."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest, round_bf16
from sana_residual_bank_last_read import LANES, PANELS, ROOT


ARCHIVE = (ROOT / "reports/statistics/2026-12-02-sana-causal-projection-risk"
           / "sana-projection-capture-20261202")
DIVISORS = (128, 256)
MASKS = ((np.arange(1 << PANELS)[:, None] >> np.arange(PANELS)) & 1).astype(np.int32)
CARDINALITIES = MASKS.sum(axis=1)


def capture(call):
    path = ARCHIVE / call["arrays"]
    assert digest(path) == call["arrays_sha256"]
    with np.load(path, allow_pickle=False) as data:
        source, skip, gate, projection = (data[key] for key in
                                        ("source_rows", "skip_rows", "gate", "native_projection_rows"))
    for value in (source, skip, gate, projection):
        assert np.isfinite(value).all()
        assert np.array_equal(value.view(np.uint32), round_bf16(value).view(np.uint32))
    assert skip.shape == projection.shape == (len(source), PANELS * LANES)
    assert source.shape[1] == 2880
    assert gate.shape == (1, PANELS * LANES)
    return source, skip, gate, projection


def l2(value):
    return np.sqrt(np.sum(value.astype(np.float64)**2, axis=-1))


def floor_bf16(value):
    """Keep the largest positive BF16 magnitude no larger than the cap."""
    value = np.asarray(value, dtype=np.float64)
    as_fp32 = value.astype(np.float32)
    words = as_fp32.view(np.uint32) >> 16
    values = (words << 16).view(np.float32)
    # A value rounded by the intermediate FP32 cast can overshoot an
    # FP64 cap exactly at the start of a new BF16 interval.
    overshot = values.astype(np.float64) > value
    words = words - overshot.astype(np.uint32)
    result = (words << 16).view(np.float32)
    assert np.all(result <= value) and np.all(result >= 0)
    return result


def energies(a, b):
    delta = a.astype(np.float64) - b.astype(np.float64)
    return np.sum(delta.reshape(-1, PANELS, LANES)**2, axis=-1)


def bound_panel_energies(skip, gate, cap):
    # A different endpoint can maximize each coordinate. Select before
    # summing, so this gives the full independent-coordinate enclosure.
    addend = round_bf16(abs(gate) * floor_bf16(cap))
    positive = round_bf16(skip + addend).astype(np.float64) - skip
    negative = round_bf16(skip - addend).astype(np.float64) - skip
    worst = np.maximum(positive * positive, negative * negative)
    return np.sum(worst.reshape(-1, PANELS, LANES), axis=-1)


def choose(charges, budgets):
    costs = charges @ MASKS.T
    valid = costs <= budgets[:, None]
    # The integer ordering breaks ties by mask ID. Feasibility never
    # reads the actual projection of the current row on a bounded path.
    return np.argmax(np.where(valid, CARDINALITIES, -1), axis=1)


def shared(charges, budgets):
    valid = np.all(charges @ MASKS.T <= budgets[:, None], axis=0)
    return int(np.argmax(np.where(valid, CARDINALITIES, -1)))


def run_block(entries):
    rows = [capture(entry) for entry in entries]
    source, skip, gate, z = (np.concatenate(part) for part in zip(*rows, strict=True))
    gate = np.repeat(gate, [len(row[0]) for row in rows], axis=0)
    norms = l2(source)
    assert np.all(norms > 0)
    reference = round_bf16(skip + round_bf16(gate * z))
    oracle = energies(skip, reference)
    first = len(rows[0][0])
    magnitude = abs(z.astype(np.float64))
    # These are observed lower floors on any valid universal magnitude
    # ceiling or any proportional-to-L2 envelope of the same form.
    # They are not upper bounds to deploy. Include the held call in the
    # floor deliberately, and round downward to favor the observer.
    norm_floor = np.max(magnitude / norms[:, None], axis=0) * (1.0 - 2.0**-32)
    extent_floor = np.max(magnitude, axis=0)
    norm_energy = bound_panel_energies(skip, gate, norms[:, None] * norm_floor)
    extent_energy = bound_panel_energies(skip, gate, extent_floor)
    assert np.all(extent_energy >= oracle)
    exact_gate = np.all(gate.reshape(-1, PANELS, LANES) == 0, axis=-1)
    bit_zero = np.all((reference.view(np.uint32) == skip.view(np.uint32)).reshape(-1, PANELS, LANES), axis=-1)
    assert np.all(oracle[exact_gate] == 0)
    output = dict(rows=len(skip), first=first, gate_zero_lanes=int(np.count_nonzero(gate == 0)),
                  gate_zero_panels=int(np.count_nonzero(exact_gate)),
                  actual_zero_panels=int(np.count_nonzero(oracle == 0)), bit_zero_panels=int(np.count_nonzero(bit_zero)),
                  source_shape=source.shape, gate_static_within_each_call=all(item[2].shape[0] == 1 for item in rows),
                  limits={})
    skip_energy = l2(skip)**2
    assert np.all(skip_energy > 0)
    min_ratio = np.sqrt(np.min(oracle, axis=1) / skip_energy)
    output["first_omittable"] = dict(minimum=float(np.min(min_ratio)), median=float(np.median(min_ratio)))
    # Fit one vector on the earlier rows and carry it through the
    # actual second-call gate. The prototype uses no held projection.
    prototype = round_bf16(np.mean(z[:first], axis=0, dtype=np.float64).astype(np.float32))
    substitute = round_bf16(skip + round_bf16(gate * prototype))
    prototype_energy = energies(reference, substitute)
    output["finer_zero_candidates"] = {}
    delta = (reference.astype(np.float64) - skip)**2
    for width in (32, 64):
        charges = np.sum(delta.reshape(len(skip), -1, width), axis=-1)
        output["finer_zero_candidates"][width] = [
            int(np.count_nonzero(np.min(charges, axis=1) <= skip_energy / divisor**2))
            for divisor in DIVISORS
        ]
    for divisor in DIVISORS:
        budget = skip_energy / divisor**2
        frozen = shared(oracle[:first], budget[:first])
        common = shared(oracle, budget)
        compared = {}
        for label, model in (("norm_floor", norm_energy), ("extent_floor", extent_energy), ("future_oracle", oracle)):
            ids = choose(model, budget)
            actual = np.sum(oracle * MASKS[ids], axis=-1)
            compared[label] = dict(omissions=int(np.sum(CARDINALITIES[ids])),
                                   rows_any=int(np.count_nonzero(CARDINALITIES[ids])),
                                   held_rows_any=int(np.count_nonzero(CARDINALITIES[ids[first:]])),
                                   fail=int(np.count_nonzero(actual > budget)),
                                   worst_relative=float(np.max(np.sqrt(actual / skip_energy))))
        fixed_errors = oracle @ MASKS[frozen]
        proto = shared(prototype_energy[:first], budget[:first])
        proto_cost = prototype_energy @ MASKS[proto]
        proto_oracle = choose(prototype_energy[first:], budget[first:])
        output["limits"][divisor] = dict(
            flexible=compared, common_panels=MASKS[common].nonzero()[0].tolist(),
            frozen_panels=MASKS[frozen].nonzero()[0].tolist(),
            prototype_panels=MASKS[proto].nonzero()[0].tolist(),
            prototype_held_failed=int(np.count_nonzero(proto_cost[first:] > budget[first:])),
            prototype_held_any=int(np.count_nonzero(CARDINALITIES[proto_oracle])),
            prototype_held_omissions=int(np.sum(CARDINALITIES[proto_oracle])),
            frozen_held_failed=int(np.count_nonzero(fixed_errors[first:] > budget[first:])),
            frozen_held_worst=float(np.max(np.sqrt(fixed_errors[first:] / skip_energy[first:]))),
        )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = ARCHIVE / "report.json.gz"
    graph = ARCHIVE / "installed_sana_transformer.py"
    source = graph.read_text()
    assert source.index("shift_mlp, scale_mlp, gate_mlp") < source.index(
        "ff_output = self.ff(norm_hidden_states)") < source.index("hidden_states = hidden_states + gate_mlp * ff_output")
    payload = json.loads(gzip.decompress(report.read_bytes()))
    assert digest(graph) == payload["installed_transformer_sha256"]
    cases = []
    for block in range(payload["block_count"]):
        entries = [call for call in payload["calls"] if call["block"] == block]
        assert len(entries) == 2
        cases.append(dict(block=block, array_sha256=[call["arrays_sha256"] for call in entries], **run_block(entries)))
    args.output.write_text(json.dumps(dict(parent_sha256=digest(report), graph_sha256=digest(graph), cases=cases),
                                      separators=(",", ":"), sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

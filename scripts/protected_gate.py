"""One protected activation group chosen before an ordered SANA projection."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from probe_glu_storage_error import encode
from sana_fc2_feedback_precision import (
    BLOCKS, CAPTURE, fetch_tensor, layernorm, load_rows, open_tree, replay, residual,
)


def score_rows(candidate, reference):
    candidate = candidate.astype(np.float64)
    reference = reference.astype(np.float64)
    numerator = np.sum((candidate - reference) ** 2, axis=1)
    denominator = np.sum(reference ** 2, axis=1)
    assert np.all(denominator > 0)
    return {
        "sse": float(numerator.sum()),
        "max_relative": float(np.max(np.sqrt(numerator / denominator))),
        "row_sse": numerator.tolist(),
    }


def select(weight, gate):
    # All coefficients are from the fixed weights. No activation is read.
    table = np.abs(weight).reshape(len(gate), 45, 64).sum(axis=2)
    row_total = table.sum(axis=1)
    best = table.argmax(axis=1)
    static = int(np.max(row_total[:, None] - table, axis=0).argmin())

    gain = np.abs(gate.astype(np.float64))
    pressure = gain * row_total
    top = int(pressure.argmax())
    short = int(best[top])
    witness = float(gain[top] * (row_total[top] - table[top, short]))
    runner_up = float(np.partition(pressure, -2)[-2])
    certified = witness >= runner_up

    # Independent exhaustive envelope: add every unprotected group.
    radius = np.array([np.max(gain * np.delete(table, group, axis=1).sum(axis=1))
                       for group in range(45)])
    full = int(radius.argmin())
    optimal = abs(float(radius[short] - radius[full])) <= 1e-12 * float(radius[full])
    assert not certified or optimal
    choices = {"all_byte": None, "last": 44, "static": static, "short": short, "full": full}
    return choices, {
        "gate_coordinate": top,
        "max_pressure": float(pressure[top]),
        "runner_up": runner_up,
        "optimistic_floor": witness,
        "certified": bool(certified),
        "optimal": bool(optimal),
        "unit_bounds": {k: float(pressure.max() if g is None else radius[g])
                        for k, g in choices.items()},
    }


def evaluate(call, weight):
    source, skip, gate, native = load_rows(call)
    choices, bound = select(weight, gate)
    wide, _ = replay(source, weight, (), "fp32")
    target = residual(skip, wide, gate)
    native_gap = score_rows(target, residual(skip, native, gate))
    assert native_gap["max_relative"] < 1 / 128

    _, _, decoded = encode(source, 8)
    normalized_target = layernorm(target)
    outcomes = {}
    for key, group in choices.items():
        data = decoded.copy()
        if group is not None:
            cols = slice(64 * group, 64 * (group + 1))
            data[:, cols] = source[:, cols]
        candidate, _ = replay(data, weight, (), "fp32")
        output = residual(skip, candidate, gate)
        outcomes[key] = {"group": group,
                         "residual": score_rows(output, target),
                         "centered": score_rows(layernorm(output), normalized_target)}

    short = outcomes["short"]
    comparisons = {}
    for key in ("all_byte", "last", "static", "full"):
        other = outcomes[key]
        diff = np.subtract(short["residual"]["row_sse"], other["residual"]["row_sse"])
        comparisons[key] = {
            "strict_sse_gain": short["residual"]["sse"] < other["residual"]["sse"],
            "no_worse_centered": short["centered"]["max_relative"] <= other["centered"]["max_relative"],
            "better_rows": int((diff < 0).sum()), "worse_rows": int((diff > 0).sum()),
            "equal_rows": int((diff == 0).sum()),
        }
    accepted = all(comparisons[key]["strict_sse_gain"] and comparisons[key]["no_worse_centered"]
                   for key in ("static", "last"))
    return {"block": call["block"], "capture": call["arrays"], "sha256": call["arrays_sha256"],
            "rows": len(source), "native_max_relative": native_gap["max_relative"],
            "bound": bound, "strategies": outcomes, "short_vs": comparisons, "accepted": accepted}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    archive = json.loads(gzip.decompress((CAPTURE / "report.json.gz").read_bytes()))
    assert archive["status"] == "complete" and archive["read_only_capture_matches_native_bytes"]
    location = open_tree(archive["checkpoint"])
    weights = []
    calls = []
    for block in BLOCKS:
        record = next(entry for entry in archive["weights"] if entry["block"] == block)
        weight, info = fetch_tensor(record, *location)
        weights.append(info)
        selected = [call for call in archive["calls"] if call["block"] == block]
        assert len(selected) == 2
        calls.extend(evaluate(call, weight) for call in selected)

    summary = {"accepted": all(call["accepted"] for call in calls),
               "bound_optimal": sum(call["bound"]["optimal"] for call in calls),
               "dominance": sum(call["bound"]["certified"] for call in calls)}
    report = {"weights": weights, "calls": calls, "summary": summary}
    print(json.dumps(summary))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

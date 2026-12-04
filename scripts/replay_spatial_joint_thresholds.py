"""Check exact threshold modes and causal hint work on audited source traces.

No network inference, hidden-activation rederivation or hardware timing.
Intermediate search predicates are answered by independently checked monotone
first-feasible prices. Actual threshold argmins are recomputed at both saved
bracket endpoints; exhaustive seed/threshold search validates the work lookup.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from spatial_joint_audit import verify
from spatial_joint_thresholds import choose_thresholds, search_price


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("last", "median3", "ema-half")


def query_table():
    """Exhaustive standard search, not a learned or measured-table policy."""
    table = np.zeros((49, 49), np.uint8)
    for seed in range(-32, 17):
        for truth in range(-32, 17):
            result = search_price(lambda p: p >= truth, seed)
            assert result.high == truth
            table[seed + 32, truth + 32] = len(result.queries)
    return table


def causal_counts(truth, cold, table, method):
    """Predict before reading the current threshold; reset every source call."""
    hints = np.full(len(truth), -33, np.int16)
    evaluations = np.zeros(len(truth), np.uint8)
    history, ema = [], 0
    for index in range(len(truth)):
        if history:
            if method == "last":
                seed = history[-1]
            elif method == "median3":
                recent = sorted(history[-3:])
                seed = recent[len(recent) // 2]
            elif method == "ema-half":
                seed = (ema + 8) // 16
            else:
                raise ValueError("unsupported causal predictor")
            hints[index] = seed
            evaluations[index] = table[seed + 32, int(truth[index]) + 32]
        else:
            evaluations[index] = cold[index]
            ema = int(truth[index]) * 16
        history.append(int(truth[index]))
        if len(history) > 3:
            del history[0]
        ema = (ema + int(truth[index]) * 16) // 2
    return hints, evaluations


def replay(paths, audit):
    audit_document = json.loads(audit.read_text())
    assert audit_document["status"] == "complete"
    checked_parents = {
        row["campaign"]: row["report_sha256"] for row in audit_document["campaigns"]
    }
    table = query_table()
    parents, rows, calls, offsets = [], [], [], [0]
    hints, evaluations, original, thresholds = [], [], [], []
    checked_packets = checked_calls = 0
    for path in paths:
        path = path.resolve()
        path.relative_to(ROOT)
        report = json.loads(path.read_text())
        assert report["status"] == "complete" and not report["experiments"]["dirty"]
        assert checked_parents[path.parent.name] == digest(path)
        assert report["settings"]["energy_allocator"] == "joint"
        parents.append(dict(report=str(path.relative_to(ROOT)), sha256=digest(path)))
        for case in report["cases"]:
            if case["case"] == "native":
                continue
            total = {
                m: dict(queries=0, more_than_cold=0, packets=0, maximum=0)
                for m in METHODS
            }
            cold_sum = 0
            array_path = ROOT / case["arrays"]
            array_path.resolve().relative_to(ROOT)
            assert digest(array_path) == case["arrays_sha256"]
            with np.load(array_path, allow_pickle=False) as data:
                for call in case["calls"]:
                    count = verify(call, data, case["case"], 4)
                    assert count > 0
                    checked_packets += count
                    checked_calls += 1
                    prefix = call["trace_prefix"] + "-joint-"
                    error, costs, valid = (
                        data[prefix + key] for key in ("errors", "costs", "valid")
                    )
                    for endpoint in ("low", "high"):
                        modes, _ = choose_thresholds(
                            error, costs, data[prefix + endpoint + "_prices"], valid
                        )
                        np.testing.assert_array_equal(
                            modes, data[prefix + endpoint + "_modes"]
                        )
                    truth, cold = (
                        data[prefix + "high_prices"],
                        data[prefix + "evaluations"],
                    )
                    cold_sum += int(cold.sum())
                    call_hints, call_evaluations = [], []
                    for method in METHODS:
                        seed, counts = causal_counts(truth, cold, table, method)
                        call_hints.append(seed)
                        call_evaluations.append(counts)
                        row = total[method]
                        row["queries"] += int(counts.sum())
                        row["more_than_cold"] += int(np.count_nonzero(counts > cold))
                        row["packets"] += count
                        row["maximum"] = max(row["maximum"], int(counts.max()))
                    hints.append(np.stack(call_hints))
                    evaluations.append(np.stack(call_evaluations))
                    thresholds.append(truth)
                    original.append(cold)
                    offsets.append(offsets[-1] + count)
                    calls.append(
                        dict(
                            parent=len(parents) - 1,
                            case=case["case"],
                            layer=call["layer"],
                            input_index=call["input_index"],
                        )
                    )
            assert cold_sum == case["totals"]["source_price_evaluations"]
            row = dict(
                parent=len(parents) - 1,
                inputs=case["inputs_complete"],
                case=case["case"],
                row_penalty_bytes=report["settings"]["row_penalty_bytes"],
                cold_queries=cold_sum,
                predictors=total,
            )
            rows.append(row)
            print(json.dumps(row), flush=True)
    return dict(
        parents=parents,
        rows=rows,
        calls=calls,
        checked_calls=checked_calls,
        checked_packets=checked_packets,
        checked_bracket_row_choices=checked_packets * 16 * 2,
    ), dict(
        hints=np.concatenate(hints, axis=1),
        evaluations=np.concatenate(evaluations, axis=1),
        thresholds=np.concatenate(thresholds),
        cold_evaluations=np.concatenate(original),
        call_offsets=np.array(offsets, np.int64),
        exhaustive_queries=table,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", nargs="+", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "spatial_joint_thresholds.py",
            "spatial_joint_audit.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    report, arrays = replay([p / "report.json" for p in args.campaign], args.audit)
    attachment = output / "arrays.npz"
    np.savez_compressed(attachment, **arrays)
    save_report(
        output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            **report,
            audit=dict(
                path=str(args.audit.resolve().relative_to(ROOT)),
                sha256=digest(args.audit),
            ),
            methods=list(METHODS),
            arrays=str(attachment.relative_to(ROOT)),
            arrays_sha256=digest(attachment),
            process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            nominal_per_price_inventory=dict(
                thresholds=dict(
                    shared_cost_difference_thresholds=6,
                    row_subtractions=48,
                    row_comparisons=48,
                ),
                original_scores=dict(
                    row_additions=64,
                    row_comparisons=48,
                    row_error_shifts_if_nonnegative_price=64,
                    shared_cost_shifts_if_negative_price=4,
                ),
            ),
            limitations=[
                "Known exact algebra and causal predictors, not a novelty or physical cost claim",
                "Saved error planes, not independent hidden-activation reconstruction or another model inference",
                "Search work is exact monotone-predicate replay, not evaluation of every intermediate row score",
                "Same exact bracket implies unchanged boundary mixing and task outputs; no new model-quality measurement",
                "First packet retains cold work; some packets worsen and worst case rises to nine queries",
                "Threshold generation, fanout, pipeline state, source preparation, inverse and physical ports remain charged separately",
            ]
        ),
    )


if __name__ == "__main__":
    main()

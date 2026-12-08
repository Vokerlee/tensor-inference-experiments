"""Independent integer guard, association counterexample and finite FIFO checks."""

from collections import Counter
import json
from pathlib import Path
import runpy

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from probe_integer_partial_codec import load_arrays, read_parent
from deferred_return_queue_private_20261208 import program, simulate


def scalar_prefix(partials, exponents, limit):
    state, old_e, accepted = [0] * 128, None, 0
    for part, new_e in zip(partials, exponents, strict=True):
        ell = int(new_e) if old_e is None else min(old_e, int(new_e))
        a = 0 if old_e is None else old_e - ell
        b = int(new_e) - ell
        if max(a, b) > limit:
            break
        left = [value << a for value in state]
        right = [int(value) << b for value in part]
        if any(value < -(1 << 31) or value >= (1 << 31) for value in left + right):
            break
        candidate = [x + y for x, y in zip(left, right, strict=True)]
        if any(value < -(1 << 23) or value >= (1 << 23) for value in candidate):
            break
        state, old_e, accepted = candidate, ell, accepted + 1
    return accepted


def audit_trace(inputs, output, capacity, offered, updates):
    fifo, pending, cursor = [], [], 0
    emitted = []
    for tick, record in enumerate(output["trace"]):
        assert record["tick"] == tick
        sent = [fifo.pop(0)] if fifo else []
        assert [list(packet) for packet in sent] == [list(packet) for packet in record["sent"]]
        emitted.extend(sent)
        # Replay the serialized ownership/ordering independently of scheduling.
        for index in record["accepted"]:
            assert index == cursor
            pending.extend(inputs[index][2])
            cursor += 1
        assert len(record["accepted"]) <= offered
        selected = [inputs[index][0] for index in record["accepted"] if inputs[index][1]]
        assert len(selected) == len(set(selected)) <= updates
        for packet in record["enqueued"]:
            assert pending and tuple(packet) == tuple(pending.pop(0))
            fifo.append(packet)
            assert len(fifo) <= capacity
        assert len(fifo) == record["queued"] and len(pending) == record["pending"]
    assert cursor == len(inputs) and not fifo and not pending
    expected = [packet for row, needed, packets in inputs for packet in packets]
    assert emitted == expected


def main():
    root, ops = Path.cwd(), Path(__file__).resolve().parent
    output = root / "results/ltx-deferred-prefix-audit-private-20261208"
    output.mkdir(exist_ok=False)
    parent_root = root / "reports/statistics/2026-12-04-integer-partial-codec/ltx-integer-partial-arithmetic-20261203"
    parent, parent_sha = read_parent(parent_root)
    v1_path = root / "results/ltx-deferred-prefix-private-20261208/report.json"
    v2_path = root / "results/ltx-deferred-prefix-controls-private-20261208/report.json"
    v1, v2 = json.loads(v1_path.read_text()), json.loads(v2_path.read_text())
    assert v1["status"] == v2["status"] == "complete"
    assert v1["parent_report_sha256"] == v2["parent_report_sha256"] == parent_sha
    by_id = {(row["call"], row["rounding"], row["cohort"], row["shift_limit"]): row for row in v2["calls"]}
    for old in v1["calls"]:
        new = by_id[old["call"], old["rounding"], old["cohort"], old["shift_limit"]]
        assert all(new[key] == value for key, value in old.items())
    vector_prefixes, scaled_words = 0, 0
    weights = {record["key"]: record for record in parent["weights"]}
    for index, call in enumerate(parent["calls"]):
        with load_arrays(parent_root, weights[call["checkpoint_key"]]) as data:
            weight_exp = data["weight_exponents"]
        with load_arrays(parent_root, call) as data:
            fraction, exponent = np.frexp(data["source_scales"])
            assert (fraction == .5).all()
            exponents = (exponent - 1)[:, :, None] + weight_exp[None]
            for mode in ("rne", "sr16"):
                partials = data[mode + "_integer_partials"]
                expected = by_id[index, mode, 1, 8]
                for row in range(4):
                    for panel in range(partials.shape[2] // 128):
                        actual = scalar_prefix(partials[row, :, panel*128:(panel+1)*128], exponents[row, :, panel], 8)
                        assert actual == expected["prefix_lengths"][row][panel]
                        vector_prefixes += 1
                scaled = np.ldexp(partials.astype(np.float32), np.repeat(exponents, 128, axis=-1))
                assert scaled.tobytes() == data[mode + "_scaled_partials"].tobytes()
                scaled_words += scaled.size
    # Classic association counterexample: restarting a later exact chunk is unsafe.
    source = np.zeros((1, 3, 128), np.int32)
    source[:, 0] = 1 << 21
    source[:, 1:] = 1
    exponent = np.array([[[3], [0], [0]]], np.int32)
    scaled = np.ldexp(source.astype(np.float32), np.repeat(exponent, 128, axis=-1))
    ordered = np.zeros((1, 128), np.float32)
    for group in range(3):
        ordered += scaled[:, group]
    regrouped = scaled[:, 0] + (scaled[:, 1] + scaled[:, 2])
    assert ordered[0, 0] == 2**24 and regrouped[0, 0] == 2**24 + 2
    prototype = runpy.run_path(str(ops / "ltx-deferred-prefix-controls-private-20261208.py"))
    toy = prototype["run"](source, exponent, ordered, 8, 1)
    assert toy["prefix_lengths"] == [[1]]
    # Four small programs exercise two-packet failure bursts and partial drains.
    trace_checks = 0
    for lengths, groups, mode in (([[2], [4]], 4, "integer"), ([[2], [4]], 4, "fp32-compact"),
                                  ([[4], [4]], 4, "fp32-full"), ([[0], [0]], 4, "raw")):
        inputs = program(lengths, groups, mode)
        for capacity in (1, 2, 4):
            for offered in (1, 5):
                for updates in (1, 2):
                    checked = simulate(inputs, capacity=capacity, offered=offered, updates=updates, trace=True)
                    audit_trace(inputs, checked, capacity, offered, updates)
                    trace_checks += 1
    recounted = {}
    for row in v2["calls"]:
        key = f"cohort{row['cohort']}/" + ("fp32-compact" if row["shift_limit"] is None else f"shift{row['shift_limit']}")
        recounted.setdefault(key, Counter()).update(row["counts"])
        assert sum(row["prefix_length_histogram"]) == row["counts"]["contexts"]
    assert {key: dict(value) for key, value in recounted.items()} == v2["totals"]
    report = dict(status="complete", **source_provenance(root, ["probe_integer_partial_codec.py", "array_evidence_audit.py"]),
                  prototype_sha256=digest(Path(__file__)), parents=[dict(path=str(path.relative_to(root)),sha256=digest(path)) for path in (v1_path,v2_path)],
                  checks=dict(v1_cases_unchanged=len(v1["calls"]), independent_scalar_prefixes=vector_prefixes,
                              scaled_partial_words=scaled_words, association_counterexample=True,
                              independently_audited_queue_traces=trace_checks, recounted_v2_cases=len(v2["calls"])))
    save_report(output / "report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

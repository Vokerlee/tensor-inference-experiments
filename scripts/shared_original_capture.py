"""Compare a fanout of a mandatory stream with a separately priced reread."""

import argparse
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import round_bf16
from gradient_argument_handoff import MODES, PRIOR, STREAMED, profile
from gradient_streamed_landing import RAW_BYTES, exact_source, independent_source, prepare
from sana_residual_bank_last_read import LANES, PANELS, ROOT, WORD, calendars, panel_arrays


REPORTS = ROOT / "reports/statistics"
SANA = REPORTS / "2026-12-20-sana-residual-bank-last-read/result.json"
INJECTED = REPORTS / "2026-12-20-route-evidence-binding/result.json"
CAPTURE = REPORTS / "2026-12-02-sana-causal-projection-risk/sana-projection-capture-20261202"
HANDOFFS = REPORTS / "2026-12-20-gradient-argument-handoff/result.json.gz"


def capture_audit(row, panel, original, receiver, want_read):
    address = original.copy()
    pending = {}
    outputs = {}
    held = None
    reads = []
    for actions in row["events"]:
        for operation, index in actions:
            if operation == "read":
                assert np.array_equal(address[index].view(np.uint32), original[index].view(np.uint32))
                pending[index] = receiver[index]
            elif operation == "write":
                address[index] = pending.pop(index)
            elif operation in ("capture_fanout", "capture_read"):
                assert index == panel and held is None
                if operation == "capture_fanout":
                    assert ("read", index) in actions
                held = address[index].copy()
                assert np.array_equal(held.view(np.uint32), original[index].view(np.uint32))
            elif operation == "late_saved":
                assert held is not None
                if want_read:
                    reads.append(held)
                held = None
            elif operation == "late_skip":
                if want_read:
                    reads.append(address[index].copy())
            elif operation == "drain":
                outputs[index] = address[index].copy()
            else:
                raise ValueError(operation)
    assert not pending and held is None
    assert len(outputs) == len(receiver) and len(reads) == int(want_read)
    if reads:
        assert np.array_equal(reads[0].view(np.uint32), original[panel].view(np.uint32))
    assert np.array_equal(np.stack([outputs[i] for i in range(len(outputs))]).view(np.uint32),
                          receiver.view(np.uint32))


def footprint(plan, slot):
    return sum(plan["per_bank_bytes"]) + plan["pending_vector_bytes"] + (2 + slot) * WORD


def search(panel, release, mode, budget):
    accepted = []
    for incoming, staging, slot in product(("same", "panel", "stream"), (1, 2), (False, True)):
        if mode is None and slot:
            continue
        row = calendars(2, (incoming, incoming, 0), True, 1, True, staging, 2,
                        optional_skip_read=(panel, release), skip_capture=mode, capture_slot=slot)
        if not row["feasible"] or footprint(row, slot) > budget:
            continue
        copies = sum(op == "capture_read" for events in row["events"] for op, _ in events)
        fanouts = sum(op == "capture_fanout" for events in row["events"] for op, _ in events)
        direct = sum(op == "late_skip" for events in row["events"] for op, _ in events)
        accepted.append(dict(**row, bytes=footprint(row, slot), extra_slot=slot, bank_reads_added=copies + direct,
                             fanouts=fanouts))
    return min(accepted, key=lambda x: (x["ticks"], x["bytes"], x["bank_reads_added"]), default=None)


def residual():
    raw = (CAPTURE / "report.json.gz").read_bytes()
    base = json.loads(SANA.read_bytes())
    assert sha256(raw).hexdigest() == base["archive_sha256"]
    source, projection, gate = panel_arrays(CAPTURE, json.loads(gzip.decompress(raw))["calls"][0])
    original = source[:2].reshape(-1, LANES)
    result = round_bf16(source[:2] + round_bf16(projection[:2] * gate)).reshape(-1, LANES)
    derived = json.loads(INJECTED.read_bytes())["sana"]
    cases = []
    for test in derived["cases"]:
        panel, release = test["panel"], test["extra_reader_release"]
        menus = {}
        for budget in (5632, 5632 + WORD):
            candidates = {}
            for mode in (None, "copy", "fanout"):
                plan = search(panel, release, mode, budget)
                if plan:
                    capture_audit(plan, panel, original, result, True)
                    capture_audit(plan, panel, original, result, False)
                candidates[mode or "delay"] = plan
            if budget == 5632:
                target = test["alias"]
                control = candidates["delay"]
                assert (control is None) == (target is None)
                if control:
                    assert (control["ticks"], control["bytes"]) == (target["ticks"], target["bytes"])
            menus[budget] = candidates
        print("SANA", panel, release,
              [[(k, v["ticks"] if v else None) for k, v in menu.items()] for menu in menus.values()], flush=True)
        cases.append(dict(panel=panel, release=release, menus=menus))
    windows = {test["panel"]: test["original_write"] for test in derived["cases"]}
    disclose = max(windows.values()) + 1
    assert all(tick < disclose for tick in windows.values())
    return dict(cases=cases, independent_disjoint_budget=derived["original_separate"],
                disjoint_ticks=32, source_report_sha256=sha256(raw).hexdigest(),
                unknown_support=dict(disclose=disclose, candidates=windows, raw_bytes=len(windows) * WORD))


def forward():
    prior_bytes = PRIOR.read_bytes()
    prior = json.loads(prior_bytes)
    prior_relay = json.loads(gzip.decompress(HANDOFFS.read_bytes()))
    assert sha256(prior_bytes).hexdigest() == prior_relay["prior_sha256"]
    lineage = json.loads(STREAMED.read_bytes())
    primary, capture = exact_source([lineage["cohorts"][0]["offset"]])
    independent, transfer = independent_source()
    assert capture == prior_relay["capture"] and transfer == prior_relay["transfer"]
    cases = []
    for label, source in (("primary", primary[0]), ("independent", independent)):
        prepared = prepare(source)
        for rate, lhs in product((32, 256), (1, 2)):
            controls = next(r["candidates"] for r in prior[label] if r["result_rate"] == rate)
            archived = next(r for r in prior_relay["studies"] if (r["cohort"], r["dma"], r["result_rate"], r["lhs_slots"])
                            == (label, 4, rate, lhs))
            paid = [profile(source, prepared, controls, rate, 4, lhs, mode, "relayed") for mode in MODES]
            archived_paid = {x["mode"]: x["best"] for x in archived["cases"] if x["handoff"] == "relayed"}
            for row in paid:
                assert row["best"]["completions_sha256"] == archived_paid[row["mode"]]["completions_sha256"]
            tapped = [profile(source, prepared, controls, rate, 4, lhs, mode, "fanned") for mode in MODES]
            pipeline = [profile(source, prepared, controls, rate, 4, lhs, mode, "fanned-pipeline") for mode in MODES]
            compact = {key: {x["mode"]: x["best"] for x in table}
                       for key, table in (("reread", paid), ("fanout", tapped), ("fanout_pipeline", pipeline))}
            print("FC2", label, rate, lhs, archived["minima"],
                  {x["mode"]: x["best"]["finish"] for x in tapped}, flush=True)
            cases.append(dict(cohort=label, result_rate=rate, lhs_slots=lhs, static_minima=archived["minima"],
                              argument_capture_bytes=RAW_BYTES, relay_slot_bytes=RAW_BYTES, routes=compact))
    return dict(cases=cases, controls_sha256=sha256(prior_bytes).hexdigest(), capture=capture, transfer=transfer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("sana", "fc2"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = residual() if args.case == "sana" else forward()
    args.output.write_text(json.dumps(dict(status="complete", **evidence), separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

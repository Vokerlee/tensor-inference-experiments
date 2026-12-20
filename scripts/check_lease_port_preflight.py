"""Audit address and port feasibility before ranking archived exact placements."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from check_sdxl_checkpoint_slice_reuse import (
    ARCHIVED, CREDIT_PRIOR, DEPENDENCY, ROOT, ROWS, SOURCE_CHANNELS, SLICES, SliceCredit,
)
from deadline_service_screen import all_contained_windows, bounds, screen
from graph_route_decision import Contract, Witness, select
from residual_k_service_calendar import Calendar
from sdxl_partial_result_release import BATCH, HALF
from sdxl_prefix_queue_observation import run
from sdxl_shortcut_layer_calendar import ARGUMENT_CAPACITY, RESULT_CAPACITY, TILE


REPORTS = ROOT / "reports" / "statistics"
LTX = REPORTS / "2026-12-20-ltx-physical-result-layout"
SDXL = REPORTS / "2026-12-20-sdxl-checkpoint-slice-reuse"
CAPS = {"argument": ARGUMENT_CAPACITY, "result": RESULT_CAPACITY}


def digest(data):
    return sha256(data).hexdigest()


def archived(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data)), digest(data)


def ancestors(tasks, node):
    pending = list(tasks[node][3])
    seen = set()
    while pending:
        task = pending.pop()
        if task not in seen:
            seen.add(task)
            pending.extend(tasks[task][3])
    return seen


def tail_addresses(cal):
    gates = {i: int(name.rsplit("_", 1)[1]) for i, (_, _, name, _) in enumerate(cal.tasks)
             if name.startswith("tail_reuse_slot_")}
    leases = []
    for i, (_, _, label, deps) in enumerate(cal.tasks):
        if label == "main_return":
            for gate in gates.keys() & set(deps):
                slot = gates[gate]
                leases.append((cal.tail_actual[slot], gate, i))
    assert len(leases) == len(gates)
    return leases


class Times(Calendar):
    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        self.trace = started, finished


def replay_without_last_read(cal, leases, target, first, final):
    # This ablation keeps the physical requirement for the *audit*.
    # It removes only the compiler edge enforcing it.
    relaxed = Times(cal.rates["dma"], cal.rates["result"], cal.rates["matrix"])
    relaxed.rates.update(cal.rates)
    gates = {gate for _, gate, _ in leases}
    relaxed.tasks = [(lane, duration, name, [] if i in gates else deps)
                     for i, (lane, duration, name, deps) in enumerate(cal.tasks)]
    relaxed.task_bytes = cal.task_bytes
    relaxed.exclusive_accesses = cal.exclusive_accesses
    relaxed.simulate("critical")
    starts, ends = relaxed.trace
    outputs = {"early": ends[first], "final": max(ends[i] for i in final)}
    violations = [{"read_finish": ends[reader], "write_start": starts[writer]}
                  for reader, _, writer in leases if ends[reader] > starts[writer]]
    fits = all(outputs[k] <= v for k, v in target.items())
    return dict(outputs=outputs, meets_deadlines=fits, violations=violations)


def ltx_control():
    """Use only the frozen physical allocator facts in the four-pass check."""
    frontier_path = REPORTS / "2026-12-20-ltx-ingress-result-cut/frontier.json"
    source = frontier_path.read_bytes()
    frontier = json.loads(source)
    raw_minimum = min(row["argument"] for row in frontier["rows"] if not row["packed"])
    assert raw_minimum > CAPS["argument"]
    samples = {}
    for case in ("physical_raw", "physical_raw_reuse", "physical_separate", "physical_larger_spill", "physical_reuse"):
        evidence, checksum = archived(LTX / f"{case}.json.gz")
        records = [row for layer in evidence["layers"] for row in layer["plans"][0]["records"]]
        for record in records:
            for field, attr in (("argument_layout", "reserved_argument"), ("result_layout", "result_reserved")):
                ranges = record[field]
                assert all(a[2] <= b[1] for a, b in zip(ranges, ranges[1:]))
                assert ranges[-1][2] == record[attr]
        peak = {"argument": max(r["reserved_argument"] for r in records),
                "result": max(r["result_reserved"] for r in records)}
        samples[case] = dict(sha256=checksum, evidence=evidence["pair"], peak=peak,
                             residual_roundtrip=2 * evidence["spill"])
    baseline = samples["physical_raw"]
    contract = Contract(CAPS, {"early": baseline["evidence"]["bridge_ready"]}, quality_deadline=0)
    claims = {}
    for name, row in samples.items():
        pair = row["evidence"]
        claims[name] = Witness((name,), row["peak"], {"early": pair["bridge_ready"], "final": pair["finish"]},
                               quality_tick=0, bytes=row["residual_roundtrip"])
    selected = select(claims["physical_raw"], claims.values(), contract)
    assert selected.identity == ("physical_reuse",)
    return dict(four_pass_raw_excluded_by_argument=raw_minimum, frontier_sha256=digest(source),
                comparison=samples, selected=selected.identity)


def assessment(cal, peak, limits):
    leases = tail_addresses(cal)
    assert all(reader in ancestors(cal.tasks, writer) for reader, _, writer in leases)
    neighbor = [i for i, (_, _, name, _) in enumerate(cal.tasks) if name == "neighbor_vector_store"]
    half = TILE // (2 * BATCH)
    first = neighbor[(cal.ready_position + 1) * half - 1]
    final = [i for i, (_, _, name, _) in enumerate(cal.tasks)
             if name in ("row_ready", "neighbor_vector_store")]
    targets = {first: limits["early"], **{i: limits["final"] for i in final}}
    # The archived makespan includes all tasks, even if they are auxiliary.
    # It is therefore also a valid horizon for each intermediate job.
    earliest, _ = bounds(cal.tasks, targets, limits["final"])
    dependency_only = dict(early=earliest[first] + cal.tasks[first][1],
                           final=max(ready + t[1] for ready, t in zip(earliest, cal.tasks, strict=True)))
    sampled = screen(cal.tasks, cal.exclusive_accesses, targets, limits["final"])
    complete = sampled or screen(cal.tasks, cal.exclusive_accesses, targets, limits["final"],
                                 complete_contained=True)
    return dict(peak=peak, leases=len(leases), earliest=dependency_only, sampled_rejection=sampled,
                rejection=complete,
                ablation=replay_without_last_read(cal, leases, limits, first, final) if leases else None)


def sdxl_control(dma, tails):
    old, checks = archived(SDXL / f"{dma}-{tails}.json.gz")
    supplied = json.loads(gzip.decompress(CREDIT_PRIOR.read_bytes()))[f"{dma}-{tails}"]["data"]
    gate = supplied["decision_gate"]
    worlds = dict(together=(0, 0), conflict_first=(0, gate + 32768),
                  near=(gate + 4096, 0), late=(gate + 32768, 0))
    cut = next(c for c in json.loads(DEPENDENCY.read_bytes())["cases"] if c["k"] == SOURCE_CHANNELS)
    contract = next(c for c in cut["contracts"] if c["order"] == "channel_first")
    recipe = (2, (0, tails - 1), (False, False), False, False, True)
    candidates = []
    for name, fixture in worlds.items():
        reference = old["references"][name]
        limits = dict(early=reference["early_limit"], final=reference["baseline"]["finish"] - 1)
        for layout, addresses in SLICES.items():
            state = {}
            first = fixture.index(0)
            slots = tuple(s for s in addresses if s is not None)
            credit = SliceCredit(fixture, first, True, coarse=layout == "coarse", reserved=True, slots=slots)

            def observe(cal, argument, result):
                # The disjoint half of the neighbor remains charged at the
                # result peak. The overlapping half has already been checked
                # by its explicit last-read dependencies and by the envelope.
                peak = dict(argument=argument, result=max(result + HALF, RESULT_CAPACITY))
                state["calendar"] = cal
                state.update(assessment(cal, peak, limits))

            row = run(contract, dma, tails, recipe, priorities=("critical",), credit=credit,
                      checkpoint_tail_rows=ROWS, tail_addresses=addresses,
                      hoist_producer=True, before_schedule=observe)
            assert row is not None
            previous = [r for r in old["candidates"] if r["fixture"] == name and r["identity"] ==
                        [layout, True, "ready", "critical"]]
            original, = previous
            assert row["finish"] == original["finish"] and row["events"]["ready_half_store"] == original["early"]
            witnesses = [r for r in old["candidates"] if r["fixture"] == name and r["identity"][:3] ==
                         [layout, True, "ready"] and r["finish"] <= limits["final"] and r["early"] <= limits["early"]]
            assert not (witnesses and state["rejection"])
            descriptor = Contract(CAPS, {"early": limits["early"]}, quality_deadline=0)
            bound_witness = Witness((layout,), state["peak"], {}, quality_tick=0, bytes=original["backing"])
            assert bound_witness.resource_eligible(descriptor)
            calendar = state.pop("calendar")
            critical_witness = original["early"] <= limits["early"] and original["finish"] <= limits["final"]
            chosen = "critical" if critical_witness else None
            if not state["rejection"] and not critical_witness:
                fifo = calendar.simulate("fifo")
                previous_fifo, = (r for r in old["candidates"] if r["fixture"] == name and
                                  r["identity"] == [layout, True, "ready", "fifo"])
                assert fifo["finish"] == previous_fifo["finish"]
                assert fifo["events"]["ready_half_store"] == previous_fifo["early"]
                if fifo["finish"] <= limits["final"] and fifo["events"]["ready_half_store"] <= limits["early"]:
                    chosen = "fifo"
            preflight = "reject" if state["rejection"] else "witness" if chosen else "unresolved"
            candidates.append(dict(fixture=name, layout=layout, limits=limits, accepted_policy=chosen,
                                   archived_witness=bool(witnesses), preflight=preflight, **state))
    counts = Counter(row["preflight"] for row in candidates)
    counts["archived_witness_without_critical_witness"] = sum(
        row["archived_witness"] and row["accepted_policy"] != "critical" for row in candidates)
    counts["archived_witness_without_portfolio_witness"] = sum(
        row["archived_witness"] and row["accepted_policy"] is None for row in candidates)
    counts["new_all_boundary_rejections"] = sum(
        row["rejection"] is not None and row["sampled_rejection"] is None for row in candidates)
    counts["last_read_violations_in_ablation"] = sum(
        bool(row["ablation"] and row["ablation"]["violations"]) for row in candidates)
    counts["dependency_only_false_permission"] = sum(
        row["rejection"] is not None and all(row["earliest"][k] <= row["limits"][k] for k in ("early", "final"))
        for row in candidates)
    counts["without_last_read_illegal_deadline_witness"] = sum(
        bool(row["ablation"] and row["ablation"]["meets_deadlines"] and row["ablation"]["violations"])
        for row in candidates)
    return dict(dma=dma, tails=tails, archive_sha256=checks, source_sha256=digest(ARCHIVED.read_bytes()),
                counts=dict(counts), candidates=candidates)


def crosscheck_intervals():
    rng = Random(21)
    rejected = 0
    for _ in range(512):
        jobs = []
        for i in range(rng.randrange(1, 21)):
            start = rng.randrange(0, 40)
            end = start + rng.randrange(1, 18)
            duration = rng.randrange(1, end - start + 1)
            jobs.append((i, start, end, duration))
        expected = any(sum(p for _, r, d, p in jobs if r >= a and d <= b) > b - a
                       for _, a, _, _ in jobs for _, _, b, _ in jobs if a < b)
        actual = all_contained_windows({"result": jobs})
        assert (actual is not None) == expected
        if actual:
            a, b = actual["window"]
            assert actual["demand"] == sum(p for _, r, d, p in jobs if r >= a and d <= b)
            rejected += 1
    return dict(cases=512, rejected=rejected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("ltx", "calibration", "held"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = ltx_control() if args.case == "ltx" else sdxl_control(
        *((128, 2) if args.case == "calibration" else (32, 4))
    )
    result["interval_controls"] = crosscheck_intervals()
    args.output.write_text(json.dumps(result, separators=(",", ":"), sort_keys=True) + chr(10), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Audit exact address reuse and ideal one-beat output projection feedback."""

import argparse
from collections import Counter
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path

from check_sana_attention_output import (
    ARCHIVE, BASELINE, CONFIG, INPUT, PARENT, PARENT_RUN, PARTIAL_N, PORT, REPORTS, ROUTE, TIMED,
    AttentionCalendar, Shape, add_attention, add_output, phased_tail,
)
from check_transfer_insertion_windows import build_graph, service_order
from residual_k_service_calendar import PRIORITIES
from sana_qkv_coupled_transfer import coupled_schedule
from sana_retained_qkv import build_calendar


OUTPUTS = REPORTS / "2026-12-20-sana-attention-output"
MODES = (("raw_separate", PARTIAL_N, False, 0), ("raw_reuse", PARTIAL_N, True, 0),
         ("half_ideal", PARTIAL_N // 2, True, 0), ("half_paid", PARTIAL_N // 2, True, 1))
ENDPOINTS = ("raw", "first_qkv", "first_attention", "first")


def observe(cal, attention, out, policy, *, frozen=None, overhead=0):
    if frozen is None:
        replay = cal.simulate(policy)
        starts, ends = cal.trace
        digest = replay["completions_sha256"]
    else:
        tasks, orders, reference, locks = frozen
        assert locks == cal.exclusive_accesses
        assert len(tasks) == len(cal.tasks)
        for old, new in zip(tasks, cal.tasks, strict=True):
            assert (old[0], old[3], bool(old[1])) == (new[0], new[3], bool(new[1]))
            assert new[1] <= old[1]
            assert old[2] == new[2] or (old[2], new[2]) == ("out_fp32_return", "out_narrow_partial_store")
        old_trace = build_graph(tasks, orders)
        assert old_trace["end"] == reference
        if overhead:
            cal.tasks = [(lane, ticks + (overhead if kind in ("out_narrow_partial_store", "out_reload_fp32") else 0),
                          kind, deps) for lane, ticks, kind, deps in cal.tasks]
        retimed = build_graph(cal.tasks, orders)
        ends = retimed["end"]
        if not overhead:
            assert all(end <= control for end, control in zip(ends, reference, strict=True))
        starts = [end - t[1] for end, t in zip(ends, cal.tasks, strict=True)]
        cal.audit(starts, ends, {lane: sum(cal.tasks[i][1] for i in ids) for lane, ids in orders.items()})
        digest = sha256(json.dumps(ends, separators=(",", ":")).encode()).hexdigest()
    endpoints = {k: max(ends[i] for i in refs) for k, refs in
                 (("first_qkv", attention["first_qkv"]), ("first_attention", attention["first"]),
                  ("first", out["first"]), ("full", out["full"]))}
    endpoints["raw"] = max(ends[i] for i in cal.raw_exports)
    operations = ("out_reload_fp32", "out_narrow_partial_store", "out_fp32_return",
                  "out_encode_feedback", "out_decode_feedback")
    service = {k: sum(ends[i] - starts[i] for i, t in enumerate(cal.tasks) if t[2] == k)
               for k in operations}
    spilled = Counter()
    for i, (_, _, name, _) in enumerate(cal.tasks):
        if name.startswith("out_") and cal.exclusive_accesses.get(i) == ("dma",):
            spilled[name] += cal.task_bytes[i]
    return endpoints, dict(service, backed_bytes=sum(spilled.values())), digest


def select(candidates, target, protected):
    eligible = [r for r in candidates if all(r["metrics"][k] <= target["metrics"][k] for k in protected)]
    return min(eligible, key=lambda row: row["metrics"]["full"], default=None)


def run(ports, *, port_side=False, observe_candidate=None):
    output_path = OUTPUTS / f"{ports}.json.gz"
    attention_path = PARENT_RUN / f"{ports}.json.gz"
    placement_path = ARCHIVE / f"{ports}.json.gz"
    paths = (BASELINE, TIMED, INPUT, PARENT, CONFIG, placement_path, attention_path, output_path)
    docs = {p: p.read_bytes() for p in paths}
    output, attention, placement = (json.loads(gzip.decompress(docs[p]))
                                    for p in (output_path, attention_path, placement_path))
    base = next(row for row in json.loads(gzip.decompress(docs[BASELINE]))
                if row["ports"] == ports and row["bridge"] == PORT)
    timed, source, native = (json.loads(docs[p]) for p in (TIMED, INPUT, PARENT))
    shape = Shape(**next(r["shape"] for r in source["results"]["sana"]
                         if r["core_vectors"] == 128 and r["dma_profile"] == "rolling_lhs"))
    profile = next(p for p in timed["results"] if p["ports"] == ports)
    assert native["config_sha256"] == sha256(docs[CONFIG]).hexdigest()
    geometry = native["geometry"]
    tail = phased_tail(shape, geometry, profile)
    old = base["best_dma"]
    plan = next(r for r in timed["plans"] if r["order"] == old["order"])
    comparison = next(r for r in profile["comparison"] if r["order"] == old["order"])
    choices = []
    witnesses = {}
    middle = tuple(range(1, shape.rows // 128 - 1))
    for label, kept in (("backed", ()), ("reclaimed", middle)):
        parent = min((r for r in attention["rows"] if r["placement"] == label and r["mode"] == "protected"),
                     key=lambda r: r["metrics"]["full"])

        def calendar(dma, result, rhs, quota):
            return AttentionCalendar(dma, result, rhs, quota, PORT, shape, tail["panel_group"], kept, False)

        cal, phase, _, retained, result_base, argument = build_calendar(
            shape, plan, comparison, profile, tail, old["quota"], False,
            calendar_type=calendar, qkv_route=ROUTE, qkv_builder=coupled_schedule,
        )
        assert not retained and argument == old["argument_bytes"]
        cal.result_base = result_base
        cal.phase_task = phase
        cal.raw_exports = [i for i, (_, _, name, _) in enumerate(cal.tasks)
                           if name == ("row_ready" if old["order"] == "panel_backing" else "bridge_raw_store")]
        expected = old if label == "backed" else (placement["protected"] if ports == "narrow" else next(
            row for row in placement["observations"] if row["mode"] == "middle_range" and row["policy"] == old["policy"]))
        assert cal.simulate(expected["policy"])["completions_sha256"] == expected["completions_sha256"]
        quotient = add_attention(cal, shape, geometry, "protected", parent["post_order"], single_context=True)
        variants = [("first_full_tile", 9, MODES), ("first_k_blocks", 9, MODES)]
        variants += [("first_k_blocks", lanes, (MODES[1],)) for lanes in (1, 3, 6)]
        if port_side:
            extra = (("port_codec", PARTIAL_N // 2, True, 1),
                     ("back_last", PARTIAL_N, True, 0), ("back_middle", PARTIAL_N, True, 0),
                     ("back_alternate", PARTIAL_N, True, 0))
            variants.append(("first_k_blocks", 9, extra))
        spills = {"back_last": (5, 6, 7, 8), "back_middle": (2, 3, 4, 5), "back_alternate": (1, 3, 5, 7)}
        for variant, early, formats in variants:
            for name, width, reuse, price in formats:
                graph = deepcopy(cal)
                result = add_output(graph, Shape(shape.rows, shape.n, shape.n), quotient, variant,
                                    feedback_bytes=width, reuse=reuse, codec_ticks=price, early_panels=early,
                                    port_codec=name == "port_codec", backed_panels=spills.get(name, ()))
                for policy in PRIORITIES:
                    metrics, service, digest = observe(graph, quotient, result, policy)
                    if early == 9 and name in ("raw_separate", "raw_reuse"):
                        exact = next(r for r in output["candidates"] if r["placement"] == label
                                     and r["variant"] == variant and r["policy"] == policy)
                        assert metrics == exact["metrics"]
                    if early == 9 and name == "raw_reuse":
                        separate = next(row for row in choices if row["placement"] == label and row["policy"] == policy
                                        and row["variant"] == variant and row["format"] == "raw_separate")
                        assert digest == separate["digest"] and service == separate["service"]
                        assert result["split_lease"] + PARTIAL_N == separate["split_lease"]
                    row = dict(placement=label, variant=variant, format=name, policy=policy,
                               early_panels=early, split_lease=result["split_lease"],
                               metrics=metrics, service=service, digest=digest,
                               result_peak=max(result_base, quotient["result_peak"], result["peak_result"]))
                    choices.append(row)
                    if observe_candidate is not None:
                        observe_candidate(graph, quotient, result, row)
                    key = label, variant, policy
                    if early == 9 and name == "raw_reuse":
                        starts, ends = graph.trace
                        orders = service_order(graph.tasks, starts, graph.exclusive_accesses)
                        witnesses[key] = graph.tasks, orders, ends, graph.exclusive_accesses
                    if name in ("half_ideal", "port_codec"):
                        frozen, service, digest = observe(graph, quotient, result, policy, frozen=witnesses[key])
                        choices.append(dict(row, metrics=frozen, service=service, digest=digest, policy=policy + "_fixed"))
                    if name == "port_codec":
                        plus, service, digest = observe(deepcopy(graph), quotient, result, policy,
                                                        frozen=witnesses[key], overhead=1)
                        choices.append(dict(row, metrics=plus, service=service, digest=digest, policy=policy + "_fixed_setup"))
    exact = [r for r in output["candidates"] if r["variant"] in ("fenced", "row_ready")]
    raw = [*exact, *(r for r in choices if r["format"] == "raw_reuse" or r["format"] in spills)]
    limits = output["limits"]
    original = [row for row in raw if all(row["metrics"][key] <= value for key, value in limits.items())]
    original_best = min(original, key=lambda row: row["metrics"]["full"])
    references = {"published": output["best"], "best_original_contract": original_best}
    summary = {}
    for key, ref in references.items():
        menus = {name: [*raw, *(row for row in choices if row["format"] == name)]
                 for name, *_ in MODES if name != "raw_separate"}
        if port_side:
            port = [row for row in choices if row["format"] == "port_codec"]
            menus["port_codec"] = [*raw, *(r for r in port if not r["policy"].endswith("_setup"))]
            menus["port_codec_setup"] = [*raw, *(r for r in port if r["policy"].endswith("_setup"))]
        modes = {name: select(menu, ref, ENDPOINTS) for name, menu in menus.items()}
        quota = 192 * 1024
        capped = {name: select([row for row in menu if row.get("split_lease", 0) <= quota], ref, ENDPOINTS)
                  for name, menu in menus.items()}
        summary[key] = dict(reference=ref, best=modes, early_workspace_cap=quota, capped=capped)
    return dict(ports=ports, results=summary, candidates=choices,
                archives={str(p.relative_to(REPORTS)): sha256(data).hexdigest() for p, data in docs.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ports", choices=("narrow", "wide"), required=True)
    parser.add_argument("--port-side", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.ports, port_side=args.port_side), separators=(",", ":")) + chr(10), encoding="utf-8")

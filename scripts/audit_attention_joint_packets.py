"""Replay numerical paths and jointly selected packet/link witnesses."""

import argparse
from collections import Counter, defaultdict
import gzip
from itertools import combinations, product
import json
from pathlib import Path
from zipfile import ZipFile

from audit_attention_packet_selection import CAPTURE, audit_path, compile_choices, heads, prepare
from audit_attention_shared_staging import completion, exhaustive, prepare_graph


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/attention-joint-packets-20261216/protocol.json"
TIMING_RULES = ROOT / "data/attention-shared-staging-20261216/protocol.json"
REPORTS = ROOT / "reports/statistics"


def evidence(report):
    with ZipFile(REPORTS / f"2026-12-16-{report}" / "evidence.zip") as archive:
        return json.loads(gzip.decompress(archive.read("summary.json.gz")))


def legal_families(labels, source, denominator, end):
    at = defaultdict(list)
    for packet, values in labels.items():
        if packet[2] != "rebase":
            at[packet[0]].append((packet, values))
    result = []
    for row, scale in enumerate(source):
        prefixes = defaultdict(list, {0: [((), (0,) * 128)]})
        for offset in range(0, end, 128):
            for packet, values in at[offset]:
                for route, total in prefixes[offset]:
                    prefixes[packet[1]].append(((*route, packet),
                                                tuple(a + b for a, b in zip(total, values[row][1], strict=True))))
        result.append(sorted(route for route, last in prefixes[end] if max(last) * denominator <= scale))
    return result


def make_case(captured, denominator):
    _, raw_p, raw_v, ep, ev = captured
    p, v = prepare(raw_p, raw_v, ep, ev)
    amp = max(max(map(abs, values)) for values in raw_v)
    source = [amp * sum(row) for row in raw_p]
    labels = compile_choices(p, v, 64)
    paths = legal_families(labels, source, denominator, len(v))
    return paths, (labels, v, raw_p, raw_v, source, denominator)


def packet_floor(paths, ticks, timing):
    lhs, load, ret = (timing[field] for field in ("lhs_ticks", "panel_ticks", "return_ticks"))
    best = None
    for groups in product(*paths):
        count = sum(map(len, groups))
        unique = len({packet for path in groups for packet in path})
        floor = max(lhs * count + load * unique + ret * len(paths), lhs + load + ticks * count + ret)
        best = floor if best is None else min(best, floor)
    return best


def witness(result, paths, cap, ticks, timing):
    catalog = list(map(tuple, result["catalog"]))
    trace, retire, formats, transfers = [], [], [[] for _ in paths], []
    live = -1
    for action in result["actions"]:
        transfers.append(action[0])
        if action[0] == "R":
            retire.append(action[1])
            continue
        _, row, panel, kept = action
        assert 0 <= row < len(paths) and 0 <= panel < len(catalog)
        assert kept in (live, panel)
        trace.append((row, live != panel))
        live = kept
        formats[row].append(catalog[panel])
    for allowable, selected in zip(paths, formats, strict=True):
        assert tuple(selected) in allowable
    last = {row: index for index, (row, _) in enumerate(trace)}
    assert retire == sorted(last, key=last.get)
    done, _ = completion(prepare_graph(trace, cap, ticks, timing), transfers)
    assert done is not None and done == result["done"]
    return formats, len(trace), sum(miss for _, miss in trace)


def cache_traces(keys, rows):
    def visit(i, panel, prefix):
        if i == len(keys):
            yield prefix
            return
        key = keys[i]
        miss = key != panel
        for following in {panel, key}:
            yield from visit(i + 1, following, [*prefix, (rows[i], miss)])

    hit_streams = set()
    for trace in visit(0, None, []):
        frozen = tuple(trace)
        if frozen not in hit_streams:
            hit_streams.add(frozen)
            yield trace


def exhaustive_two(paths, ticks, timing, optimum):
    checked = 0
    lhs, load, ret = (timing[field] for field in ("lhs_ticks", "panel_ticks", "return_ticks"))
    for left, right in product(*paths):
        n = len(left) + len(right)
        for slots in combinations(range(n), len(left)):
            left_at = set(slots)
            rows = [0 if i in left_at else 1 for i in range(n)]
            streams = [iter(left), iter(right)]
            keys = [next(streams[row]) for row in rows]
            for trace in cache_traces(keys, rows):
                lower = max(n * lhs + sum(miss for _, miss in trace) * load + 2 * ret,
                            lhs + load + n * ticks + ret)
                if lower >= optimum:
                    continue
                actual, amount = exhaustive(prepare_graph(trace, 2, ticks, timing))
                checked += amount
                assert actual is not None and actual >= optimum
    return checked


def audit_high(records, captured, cfg, timing, checks, samples):
    seen = set()
    numeric = {(head, k): make_case(source, k) for head, source in captured.items() for k in cfg["denominators"]}
    candidates = {}
    for key, (family, _) in numeric.items():
        scores = []
        for pair in combinations(range(len(family)), 2):
            options = [family[row] for row in pair]
            minimal = [[p for p in paths if len(p) == min(map(len, paths))] for paths in options]
            ticks = cfg["matrix_ticks"][0]
            gap = packet_floor(minimal, ticks, timing) - packet_floor(options, ticks, timing)
            scores.append((-gap, -sum(map(len, options)), pair))
        candidates[key] = min(scores)[2]
    for record in records:
        head, k, ticks = tuple(record["head"]), record["k"], record["ticks"]
        key = head, k, ticks
        assert key not in seen
        seen.add(key)
        family, (labels, values, raws, raw_v, scales, _) = numeric[head, k]
        pair = tuple(record["pair"])
        assert pair == candidates[head, k]
        choices = [family[i] for i in pair]
        minimal = [[path for path in row if len(path) == min(map(len, row))] for row in choices]
        lo = packet_floor(minimal, ticks, timing)
        first, joint = record["restricted"], record["joint"]
        assert first["done"] >= lo
        assert packet_floor(choices, ticks, timing) <= joint["done"] <= first["done"]
        checks["high_resolution/cases"] += 1
        checks["high_resolution/joint_floor_exact"] += joint["done"] == packet_floor(choices, ticks, timing)
        for result, menu in [(first, minimal), (joint if joint["actions"] is not None else first, choices)]:
            selected, issues, loads = witness(result, menu, 2, ticks, timing)
            for row, plan in zip(pair, selected, strict=True):
                drift = audit_path(plan, row, labels, values, raws[row], raw_v, scales[row], k, "signed")
                checks["high_resolution/capture_pass"] += drift * k <= scales[row]
                checks["high_resolution/receiving_checks"] += 1
            if menu is choices and joint["done"] < first["done"]:
                minimum = sum(len(row[0]) for row in minimal)
                assert issues > minimum
                checks["high_resolution/joint_beats_issue_floor"] += 1
                checks["high_resolution/strict_gap_certified_by_floor"] += joint["done"] < lo
                samples.setdefault(f"long/{ticks}", dict(head=head, pair=pair, k=k, ticks=ticks,
                                                        joint=joint["done"], comparison=first["done"],
                                                        restricted_lower_bound=lo, chosen=selected,
                                                        issues=issues, loads=loads, minimum_issues=minimum))
    assert seen == set(product(captured, cfg["denominators"], cfg["matrix_ticks"]))


def audit_nonmonotone_control(control, ticks, timing, checks, samples):
    a, b, c, d = (0, 128, "bf16"), (128, 256, "bf16"), (256, 261, "bf16"), (0, 256, "direct")
    plans = {
        "tight": [[(a, b, c)], [(a, b, c)]],
        "loose_first": [[(d, c)], [(a, b, c)]],
        "loose_joint": [[(a, b, c), (d, c)], [(a, b, c)]],
    }
    summary = {}
    for key, admissible in plans.items():
        candidate = control[key]
        selected, issues, loads = witness(candidate, admissible, 2, ticks, timing)
        checks["control_link_merges"] += exhaustive_two(admissible, ticks, timing, candidate["done"])
        summary[key] = dict(done=candidate["done"], issues=issues, loads=loads, chosen=selected)
    assert summary["loose_joint"]["done"] <= summary["tight"]["done"] < summary["loose_first"]["done"]
    assert summary["tight"]["issues"] > summary["loose_first"]["issues"]
    samples["monotonicity_control"] = summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    target = parser.parse_args().directory
    raw = json.loads(gzip.decompress((target / "summary.json.gz").read_bytes()))
    cfg, timing = (json.loads(path.read_bytes()) for path in (PROTOCOL, TIMING_RULES))
    captures = json.loads(CAPTURE.read_bytes())
    captured = {tuple(case[0]): case for case in heads(captures)}
    small = {head: case for head, case in captured.items() if head[0] == cfg["resolution"]}
    large = {head: case for head, case in captured.items() if head[0] == cfg["pair_resolution"]}
    prior = {(tuple(case["head"]), case["k"], case["menu"], s["capacity"], s["matrix_ticks"]): s["done"]
             for case in evidence("attention-shared-staging") for s in case["schedules"]
             if s["mode"] == "minimum_loads"}
    old_packets = {tuple(case["head"]): case for case in evidence("attention-packet-selection")["cases"]}
    checks = Counter()
    samples = {}
    totals = Counter()
    numeric = {(head, k): make_case(source, k) for head, source in small.items() for k in cfg["denominators"]}
    seen = set()
    for record in raw["cases"]:
        head, k, cap, ticks = tuple(record["head"]), record["k"], record["capacity"], record["ticks"]
        key = head, k, cap, ticks
        assert key not in seen
        seen.add(key)
        paths, (labels, values, raws, raw_v, scales, _) = numeric[head, k]
        assert paths == [[tuple(tuple(packet) for packet in path) for path in row] for row in record["family"]]
        min_paths = [[path for path in row if len(path) == min(map(len, row))] for row in paths]
        first, joint = record["restricted"], record["joint"]
        assert first["done"] <= record["issue_first"] == prior[head, k, "individual", cap, ticks]
        common = prior[head, k, "shared", cap, ticks]
        wide_key = head, cfg["denominators"][0], "bf16", cap, ticks
        ref_key = wide_key if record["baseline_choice"] == "bf16" else (head, k, record["baseline_choice"], cap, ticks)
        assert record["baseline"] == min(record["issue_first"], common, prior[wide_key])
        assert record["baseline"] == prior[ref_key]
        assert joint["done"] <= min(record["baseline"], first["done"])
        for policy, result, allowable in [("issue_first", first, min_paths), ("joint", joint, paths)]:
            lower = packet_floor(allowable, ticks, timing)
            assert result["done"] >= lower
            checks[f"{policy}/floor_exact"] += result["done"] == lower
            if result["actions"] is not None:
                selected, issues, loads = witness(result, allowable, cap, ticks, timing)
                checks[f"{policy}/new_witnesses"] += 1
            elif policy == "joint" and first["done"] <= record["baseline"] and first["actions"] is not None:
                selected, issues, loads = witness(first, min_paths, cap, ticks, timing)
            else:
                menu = "individual" if policy == "issue_first" or first["done"] <= record["baseline"] else record["baseline_choice"]
                if menu == "bf16":
                    n = len(values)
                    selected = [[(i, min(n, i + 128), "bf16") for i in range(0, n, 128)] for _ in paths]
                else:
                    plan, = (plan for plan in old_packets[head]["plans"]
                             if (plan["menu"], plan["denominator"], plan["evidence"]) == ("direct", k, "signed"))
                    selected = plan[menu]["paths"]
                assert all(tuple(map(tuple, row)) in allowed for row, allowed in zip(selected, allowable, strict=True))
                assert result["done"] == prior[wide_key if menu == "bf16" else (head, k, menu, cap, ticks)]
                issues = sum(map(len, selected))
                loads = None
            for row, plan in enumerate(selected):
                drift = audit_path(plan, row, labels, values, raws[row], raw_v, scales[row], k, "signed")
                checks[f"{policy}/capture_pass"] += drift * k <= scales[row]
                checks["receiving_checks"] += 1
            label = f"{k}/{cap}/{ticks}/{policy}"
            totals[label + "/finish"] += result["done"]
            totals[label + "/issues"] += issues
            if policy == "joint" and result["done"] < first["done"]:
                checks["joint_beats_issue_floor"] += 1
                assert loads is not None and issues > sum(len(row[0]) for row in min_paths)
                samples.setdefault(f"joint/{ticks}", dict(head=head, k=k, capacity=cap, ticks=ticks,
                                                          joint=result["done"], comparison=first["done"],
                                                          chosen=selected, issues=issues, loads=loads,
                                                          minimum_issues=sum(len(row[0]) for row in min_paths)))
        checks["cases"] += 1
        checks["joint_beats_previous"] += joint["done"] < record["baseline"]
        checks["optimizing_order_beats_previous_issue_first"] += first["done"] < record["issue_first"]
        totals[f"{k}/{cap}/{ticks}/previous/finish"] += record["baseline"]
    assert seen == set(product(small, cfg["denominators"], cfg["row_credits"], cfg["matrix_ticks"]))
    expected_diagnostics = set(product([(256, 5, 0)], cfg["denominators"],
                                       [cfg["matrix_ticks"][0], cfg["matrix_ticks"][-1]]))
    for sample in raw["diagnostics"]:
        head, k, ticks = tuple(sample["head"]), sample["k"], sample["ticks"]
        expected_diagnostics.remove((head, k, ticks))
        paths = numeric[head, k][0][:2]
        result = sample["result"]
        witness(result, paths, 2, ticks, timing)
        checks["diagnostic_link_merges"] += exhaustive_two(paths, ticks, timing, result["done"])
        checks["diagnostics"] += 1
    assert not expected_diagnostics
    audit_high(raw["high_resolution"], large, cfg, timing, checks, samples)
    audit_nonmonotone_control(raw["control"], cfg["matrix_ticks"][0], timing, checks, samples)
    result = dict(counts=checks, totals=totals, samples=samples)
    (target / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(checks, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

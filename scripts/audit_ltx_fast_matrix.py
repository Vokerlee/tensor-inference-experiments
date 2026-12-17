"""Compare two learned convolutions when only the matrix service is accelerated."""

import argparse
from collections import Counter, defaultdict
import gzip
from itertools import product
import json
from pathlib import Path
from statistics import median

from audit_ltx_issue_envelopes import POLICIES, admissible, read_parent
from audit_ltx_lowering_deadline import variants
from ltx_banked_lowering_schedule import (
    MODES, RESULT_BYTES, ROOT, load, matrix_trace, norm_completion, service,
)

TICK_SCALE = 10
ISSUE_UNITS = (0, 1, 2, 10)
RHS_TICKS = (0, 9)
RETURN_TICKS = 4
RECORD_BYTES = dict(zip(MODES, (2048, 10240), strict=True))


def choose(operator, shape, cut, capacity, pitch, inverse, issue, rhs, references,
           lhs_ticks=None, lhs_slots=1):
    channels, panels = shape
    choices = {}
    for mode, prep in zip(MODES, (1, pitch), strict=True):
        key = mode, "aligned", "split", 1, prep
        candidates = []
        archived = ()
        if (issue, rhs, cut) == (10, 9, "spatial") and lhs_ticks in (None, 0):
            archived = variants(references[operator, mode, prep], capacity, inverse)
        for policy in POLICIES:
            batch = int(policy.split("/")[1]) if policy.startswith("weight-major/") else 1
            if batch * RECORD_BYTES[mode] > capacity:
                continue
            row = service(key, channels, panels, policy, issue, RETURN_TICKS, inverse,
                          capacity, TICK_SCALE, rhs * TICK_SCALE, lhs_ticks, lhs_slots)
            if archived:
                assert row["last_spatial_group"] == TICK_SCALE * archived[policy]["last_spatial_group"]
                for field in ("rhs_bytes", "array_lhs_bytes", "fp32_return_bytes", "result_peak"):
                    assert row[field] == archived[policy][field]
            end = (norm_completion(row, panels, TICK_SCALE) if cut == "norm"
                   else row["last_spatial_group"])
            candidates.append((end, row["rhs_bytes"], policy, row))
        end, rhs_bytes, policy, row = min(candidates)
        choices[mode] = dict(end=end, policy=policy, rhs_bytes=rhs_bytes,
                             issues=row["array_lhs_bytes"] // 256,
                             return_bytes=row["fp32_return_bytes"],
                             inverse_vector_adds=row["inverse_vector_adds"],
                             result_peak=row["result_peak"])
    return choices


def replay(operators, spatial, normalized, references):
    sources = {"spatial": defaultdict(list), "norm": defaultdict(list)}
    for cut, rows in (("spatial", spatial), ("norm", normalized)):
        for row in rows:
            sources[cut][row["operator"]].append(row)

    cases = []
    summary = defaultdict(Counter)
    ratios = defaultdict(lambda: defaultdict(list))
    for op in operators:
        operator = op["operator"]
        panels = -(-op["outputs"] // 128)
        shape = op["channels"], panels
        cuts = [("spatial", 2**14, 2**14), ("spatial", RESULT_BYTES, RESULT_BYTES)]
        if sources["norm"][operator]:
            cuts.append(("norm", RESULT_BYTES, RESULT_BYTES - 32 * panels * 512))
        for (cut, total, capacity), pitch, inverse in product(cuts, (1, 4), ("local", "external")):
            outcomes = {(issue, rhs): choose(operator, shape, cut, capacity, pitch, inverse,
                                             issue, rhs, references)
                        for issue, rhs in product(ISSUE_UNITS, RHS_TICKS)}
            eligibility = Counter()
            for row in sources[cut][operator]:
                eligible = admissible(cut if cut == "norm" else "local", row, 128)
                eligibility["both" if len(eligible) == 2 else eligible[0] if eligible else "none"] += 1
            for mode in MODES:
                for rhs in RHS_TICKS:
                    ends = [outcomes[issue, rhs][mode]["end"] for issue in ISSUE_UNITS]
                    assert ends == sorted(ends)
                for issue in ISSUE_UNITS:
                    assert outcomes[issue, 0][mode]["end"] <= outcomes[issue, 9][mode]["end"]
            for (issue, rhs), choices in outcomes.items():
                direct, winograd = (choices[mode]["end"] for mode in MODES)
                winner = "tie" if direct == winograd else MODES[int(winograd < direct)]
                label = f"{cut}/{total}/{pitch}/{inverse}/{issue}/{rhs}"
                summary[label][winner] += 1
                summary[label]["both_eligible/" + winner] += eligibility["both"]
                if issue:
                    for mode in MODES:
                        baseline = outcomes[10, rhs][mode]["end"]
                        ratios[label][mode].append(baseline / choices[mode]["end"])
                cases.append(dict(operator=operator, channels=shape[0], panels=panels,
                                  profile=label, eligibility=dict(eligibility), choices=choices))
        matrix_trace.cache_clear()
        service.cache_clear()
    return cases, summary, ratios


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    normalized, references, banked_sha = read_parent()
    ledger, spatial, spatial_sha = load()
    assert (len(ledger["operators"]), len(spatial), len(normalized)) == (45, 232, 105)
    cases, summary, ratios = replay(ledger["operators"], spatial, normalized, references)
    assert len(cases) == (45 * 2 + 20) * 2 * 2 * len(ISSUE_UNITS) * len(RHS_TICKS)
    medians = {label: {mode: median(values) for mode, values in paths.items()}
               for label, paths in ratios.items()}
    for label, counts in sorted(summary.items()):
        cut = label.split("/")[0]
        assert sum(counts[mode] for mode in (*MODES, "tie")) == (20 if cut == "norm" else 45)
        if cut == "norm":
            assert sum(counts["both_eligible/" + mode] for mode in (*MODES, "tie")) == 85
        print(label, dict(counts), "median completion speedup", medians.get(label))
    report = dict(tick_scale=TICK_SCALE, cases=cases, counts=summary, median_speedups=medians,
                  banked_sha256=banked_sha, spatial_sha256=spatial_sha)
    args.output.mkdir(parents=True, exist_ok=False)
    payload = json.dumps(report, sort_keys=True, allow_nan=False).encode()
    (args.output / "report.json.gz").write_bytes(gzip.compress(payload, mtime=0))


if __name__ == "__main__":
    main()

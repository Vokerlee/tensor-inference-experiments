"""Check FIFO completion safety and replay causal panel dispatch per tick."""

import argparse
from collections import Counter
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from audit_ltx_late_vector_admission import FULL, PAYLOAD_WIDTHS, prior_rows, regroup


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/ltx-ordered-completion-credit-20261216/protocol.json"


def worst_completion_safe(stored, pending, limit):
    free = limit - sum(stored)
    for count, future in zip(stored, pending, strict=True):
        if future > free:
            return False
        free += count
    return True


@lru_cache(maxsize=None)
def exhaustive(state, limit):
    if not state:
        return True
    population = sum(stored for stored, _ in state)
    if population > limit:
        return False
    if state[0][1] == 0 and exhaustive(state[1:], limit):
        return True
    for index, (stored, remaining) in enumerate(state):
        if remaining and exhaustive((*state[:index], (stored + 1, remaining - 1), *state[index + 1:]),
                                    limit):
            return True
    return False


def control():
    cases = 0
    for values in product(range(3), repeat=6):
        group = tuple(zip(values[::2], values[1::2], strict=True))
        for limit in range(1, 10):
            assert exhaustive(group, limit) == worst_completion_safe(values[::2], values[1::2], limit)
            cases += 1
    return cases


def replay(rows, settings, strategy, deadline):
    capacity, window, layout, codec = settings
    active = []
    position = [0] * len(rows)
    stored = [0] * len(rows)
    ready = {}
    finished = {}
    launched = []
    incoming = None
    entered = next_consumer = highest = 0
    decoder = 0

    def remaining(row):
        return 256 * (7 - min(7, position[row]))

    for time in range(deadline + 1):
        active = [row for row in active if finished.get(row, deadline + 1) > time]
        if incoming and incoming[0] == time:
            _, row, panel, size = incoming
            position[row] += 1
            stored[row] += size
            resident = sum(stored[item] for item in active)
            highest = max(highest, resident)
            assert resident <= capacity
            if panel == 7:
                ready[row] = time
            incoming = None
        while next_consumer in ready:
            row = next_consumer
            decoder = max(decoder, ready[row]) + 9 + codec[1] * sum(code < 2 for code in rows[row])
            finished[row] = decoder
            next_consumer += 1
        if next_consumer == len(rows):
            assert not incoming and len(launched) == 8 * len(rows)
            return dict(last=decoder, peak=highest, issued=launched,
                        completion=[finished[row] for row in range(len(rows))])
        while len(active) < window and entered < len(rows):
            promise = sum(stored[row] + remaining(row) for row in active)
            if strategy == "reservation" and promise + FULL > capacity:
                break
            active.append(entered)
            entered += 1
        if incoming:
            continue
        for row in active:
            panel = position[row]
            if panel == 8:
                continue
            if layout == "staggered" and 2 * row + (2 if row % 2 else 5) * panel > time:
                continue
            if strategy == "ordered_credit":
                sizes = [stored[item] + (256 if item == row and panel < 7 else 0)
                         for item in active]
                promised = [remaining(item) - (256 if item == row and panel < 7 else 0)
                            for item in active]
                if not worst_completion_safe(sizes, promised, capacity):
                    continue
            code = rows[row][panel] if panel < 7 else 2
            incoming = (time + 1 + (codec[0] if code < 2 else 0),
                        row, panel, PAYLOAD_WIDTHS[code] if panel < 7 else 0)
            launched.append([row, panel, time])
            break
    raise AssertionError("independent scheduler did not finish")


def evaluate(cohort, saved, spec, results, examples):
    assert [row["labels"] for row in cohort] == saved["keys"]
    assert cohort[0]["fixture"] == saved["fixture"]
    rows = [row["policies"][spec["tolerance"]]["prefix"]["choices"] for row in cohort]
    matrix = product(spec["capacities"], spec["active_row_limit"], spec["ready_profiles"],
                     spec["codec_profiles"])
    for parameters, case in zip(matrix, saved["cases"], strict=True):
        assert tuple(case["config"]) == parameters
        for edition, plan in case["replay"].items():
            assert plan == replay(rows, parameters, edition, plan["last"])
        a, b = case["replay"]["reservation"], case["replay"]["ordered_credit"]
        modes = results[parameters[2]]
        difference = a["last"] - b["last"]
        modes["cases"] += 1
        modes["faster"] += difference > 0
        modes["slower"] += difference < 0
        modes["net_slots_saved"] += difference
        modes["higher_persistent_peak"] += b["peak"] > a["peak"]
        for label, benefit in (("saved", difference), ("lost", -difference)):
            if benefit > examples.get(label, {}).get("difference", 0):
                examples[label] = dict(difference=benefit, keys=saved["keys"], fixture=saved["fixture"],
                                      parameters=parameters, refund_time=a["last"], credit_time=b["last"],
                                      refund_peak=a["peak"], credit_peak=b["peak"],
                                      first_refund=a["completion"][0], first_credit=b["completion"][0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    previous = (ROOT / spec["admission_protocol"]).read_bytes()
    assert sha256(previous).hexdigest() == spec["admission_protocol_sha256"]
    report = json.loads(gzip.decompress((args.directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    groups = regroup(prior_rows(json.loads(previous)), spec["cohort_size"])
    result = {name: Counter() for name in spec["ready_profiles"]}
    examples = {}
    for cohort, saved in zip(groups, report["cohorts"], strict=True):
        evaluate(cohort, saved, spec, result, examples)
    stats = dict(settings=result, witnesses=examples, exhaustive_controls=control(), cohorts=len(groups))
    (args.directory / "audit.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    print(json.dumps(stats, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

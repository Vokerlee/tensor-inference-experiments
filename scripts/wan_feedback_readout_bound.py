"""Test whether a mandatory FP32 return can certify a narrower feedback word."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import round_bf16
from wan_endpoint_projection_reuse import DIRECT, direct_output, get_weights, normed, window_inputs
from wan_subframe_last_read import PARTS, ROOT, Scenario, arrivals


ARCHIVE = ROOT / "reports/statistics/2026-12-20-wan-subframe-last-read/result.json"
SCENARIOS = (Scenario(640, 128, 12288, 128), Scenario(640, 48, 16384, 128))
CAPS = (0.0625, 0.25, 1.0, 4.0, 16.0)
TOLERANCE = 1 / 128
OUTPUT_BYTES = {"fp32": 512, "bf16": 256, "int8": 256}
REALM = ("row_norm", "component", "late_oracle")


def published_plan(data, profile):
    row = next(r for r in data["results"] if r["route"] == "direct"
               and r["scenario"] == vars(profile))
    return next(x for x in row["comparison"] if x["split"] and x["feedback"] and not x["programs"])


def boundary(plan, profile):
    events = []
    for i, (start, end, kind, span, peak) in enumerate(plan["calendar"]):
        if not kind.startswith("direct-") or not kind.endswith("-2") or span not in ([0, 1], [1, 2]):
            continue
        row = int(kind.split("-")[1])
        after_part = span[1]
        due = arrivals(profile)[(row + 2) * PARTS + after_part]
        assert end <= due
        following = next(j for j in range(i + 1, len(plan["calendar"]))
                         if plan["calendar"][j][2] == kind)
        assert plan["calendar"][following][3][0] == after_part
        events.append(dict(row=row, after_part=after_part, save=i, reload=following, available=end, deadline=due,
                           service_slack=due - end))
    return events


def chunks(raw, weight, row, after_part):
    values = raw[DIRECT[row]].reshape(3, PARTS, 3, 256)
    filters = weight.reshape(3, PARTS, 3, 128, 256)
    terms = np.einsum("tpkc,tpkoc->tpo", values, filters, optimize=False)
    return terms.reshape(3 * PARTS, -1).astype(np.float32), values[2, after_part:], filters[2, after_part:]


def accumulate(terms, start=None):
    state = np.zeros(terms.shape[-1], dtype=np.float32) if start is None else start.copy()
    for term in terms:
        state += term
    return state


def payloads(prefix):
    peak = float(np.max(abs(prefix)))
    scale = 2.0 ** np.ceil(np.log2(max(peak, 2.0**-120) / 127))
    codes = np.clip(np.rint(prefix / scale), -127, 127)
    return {"fp32": prefix, "bf16": round_bf16(prefix),
            "int8": (codes.astype(np.float64) * scale).astype(np.float32)}


def relative(a, b):
    a, b = normed(a.astype(np.float64)), normed(b.astype(np.float64))
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def outward(values):
    return np.nextafter(values * (1 + 2.0**-35), np.inf)


def classify(prefix, changed, max_suffix, remaining):
    """Bound the RMSNorm relative perturbation for all allowed suffixes."""
    p = prefix.astype(np.float64)
    q = changed.astype(np.float64)
    # Charge the remaining FP32 chunk additions to both paths.
    unit = remaining * 2.0**-24
    gamma = unit / (1 - unit)
    ap, aq = abs(p), abs(q)
    tail = outward(max_suffix * (1 + 2.0**-23) + 2.0**-125)
    e = outward(abs(q - p) + gamma * (ap + aq + 2 * tail) + 2.0**-125)
    lower_coordinates = np.maximum(0, ap - tail - gamma * (ap + tail) - 2.0**-125)
    component = max(0.0, np.linalg.norm(lower_coordinates) * (1 - 2.0**-35))
    row = max(0.0, np.linalg.norm(p) * (1 - 2.0**-35)
              - np.linalg.norm(outward(tail + gamma * (ap + tail) + 2.0**-125)) * (1 + 2.0**-35))
    # Normalize the augmented [x, sqrt(n * eps)] vector, then restrict to x.
    # This gives 2 ||delta|| / ||x|| for relative error on the restricted output.
    upper_error = 2 * np.linalg.norm(e) * (1 + 2.0**-35)
    return {"row_norm": float(upper_error / row) if row else None,
            "component": float(upper_error / component) if component else None}


def exercise(raw, weight, entry):
    row = entry["row"]
    after_part = entry["after_part"]
    remaining = PARTS - after_part
    terms, suffix_x, suffix_w = chunks(raw, weight, row, after_part)
    prefix = accumulate(terms[:-remaining])
    suffix = terms[-remaining:]
    expected = accumulate(suffix, prefix)
    reference = direct_output(raw[DIRECT[row:row+1]], weight)[0]
    assert relative(expected, reference) < 1 / 4096
    coefficients = np.abs(suffix_w).sum(axis=(0, 1, 3))
    actual_peak = float(np.max(abs(suffix_x)))
    trials = []
    encodings = payloads(prefix)
    measured = {fmt: relative(accumulate(suffix, q), expected) for fmt, q in encodings.items()}
    for cap in CAPS:
        scores = {fmt: classify(prefix, q, cap * coefficients, remaining)
                  for fmt, q in encodings.items() if fmt != "fp32"}
        allowed = {}
        for rule in REALM:
            allowed[rule] = ["fp32"]
            for fmt, bound in scores.items():
                score = measured[fmt] if rule == "late_oracle" else bound[rule]
                if score is not None and score <= TOLERANCE:
                    allowed[rule].append(fmt)
            if actual_peak <= cap and rule != "late_oracle":
                assert all(measured[fmt] <= TOLERANCE for fmt in allowed[rule])
        trials.append(dict(cap=cap, matches=actual_peak <= cap, bounds=scores, allowed=allowed))
    return dict(**entry, actual_peak=actual_peak, measured=measured, trials=trials)


def replay(plan, items, encode, decode):
    """Reuse the recorded order and immutable arrival ticks with priced local edits."""
    saving = {}
    for item in items:
        for event, price in ((item["save"], encode), (item["reload"], decode)):
            saving[event] = saving.get(event, 0) + 1 - price
    now = 0
    for i, (start, end, kind, _, _) in enumerate(plan["calendar"]):
        if kind == "intake":
            if now > start:
                return None
            now = end
        else:
            now += end - start - saving.get(i, 0)
    return now


def compact_peak(plan, items, *, during_io):
    """Live-byte estimate for already reusable 256-byte result half-slots."""
    peaks = []
    for i, event in enumerate(plan["calendar"]):
        saved = sum(256 for item in items if
                    (item["save"] <= i <= item["reload"] if during_io else item["save"] < i < item["reload"]))
        peaks.append(event[-1] - saved)
    return max(peaks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = ARCHIVE.read_bytes()
    previous = json.loads(prior)
    runs = []
    for profile in SCENARIOS:
        plan = published_plan(previous, profile)
        entries = boundary(plan, profile)
        assert replay(plan, [], 0, 0) == plan["finish"]
        rows = []
        if entries:
            for call, position, raw, blob in window_inputs():
                weight = get_weights(blob, 128)
                rows.append(dict(call=call, position=position,
                                 results=[exercise(raw, weight, entry) for entry in entries]))
        timings = []
        for source in rows:
            for after_part in (1, 2):
                at_boundary = [item for item in source["results"] if item["after_part"] == after_part]
                if not at_boundary:
                    continue
                for cap in CAPS:
                    evaluations = [(item, next(trial for trial in item["trials"] if trial["cap"] == cap))
                                   for item in at_boundary]
                    for rule in REALM:
                        chosen = [(item, trial) for item, trial in evaluations if len(trial["allowed"][rule]) > 1]
                        certified = rule == "late_oracle" or all(trial["matches"] for _, trial in chosen)
                        actions = [item for item, _ in chosen]
                        timings.append(dict(call=source["call"], position=source["position"],
                                            cap=cap, rule=rule, changed=len(chosen), after_part=after_part,
                                            covered=sum(trial["matches"] for _, trial in evaluations),
                                            under_contract=certified,
                                            free=replay(plan, actions, 0, 0) if certified else None,
                                            fused_read=replay(plan, actions, 1, 0) if certified else None,
                                            paid=replay(plan, actions, 1, 1) if certified else None,
                                            interval_peak=compact_peak(plan, actions, during_io=False) if certified else None,
                                            fused_peak=compact_peak(plan, actions, during_io=True) if certified else None))
        runs.append(dict(profile=vars(profile), archive_finish=plan["finish"],
                         archive_peak=plan["peak"], archived_boundaries=entries, values=rows, timings=timings))
        print(vars(profile), len(entries), len(rows), flush=True)
    data = dict(status="complete", archive_sha256=sha256(prior).hexdigest(),
                tolerance=TOLERANCE, payload_bytes=OUTPUT_BYTES, results=runs)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(data, indent=2) + chr(10))


if __name__ == "__main__":
    main()

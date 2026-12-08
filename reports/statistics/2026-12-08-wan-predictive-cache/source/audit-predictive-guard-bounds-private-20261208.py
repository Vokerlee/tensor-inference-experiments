"""Exact integer oracle across every finite BF16 word and neighbor cases."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from bf16_error_intervals_private_20261208 import norm_interval
from array_evidence_audit import digest
from experiment_evidence import source_provenance


def value(word):
    field, fraction = (word >> 7) & 255, word & 127
    mantissa = fraction + (128 if field else 0)
    return (-mantissa if word >> 15 else mantissa), field - 134 if field else -133


def scale(word):
    mantissa, unit = value(word)
    mantissa = abs(mantissa)
    if not mantissa:
        return 0
    exponent = unit + mantissa.bit_length() - 5
    if (mantissa << max(unit - exponent, 0)) > (31 << max(exponent - unit, 0)):
        exponent += 1
    return exponent


checks = Counter()
batch = []


def test(rows):
    original = np.repeat(np.array([row[0] for row in rows], np.uint16)[:, None], 128, axis=1)
    restored = np.repeat(np.array([row[1] for row in rows], np.uint16)[:, None], 128, axis=1)
    exponents = np.array([scale(row[0]) for row in rows], np.int32)
    for fraction in (4, 6, 8):
        low, high, safe = norm_interval(original, restored, exponents, fraction)
        assert low.max() <= 128 * (1 << (2 * fraction))
        assert high.max() <= 128 * (1 << (2 * fraction))
        for index, (a, b) in enumerate(rows):
            if not safe[index]:
                checks["rejected_outside_bounded_domain"] += 1
                continue
            ma, ua = value(a)
            mb, ub = value(b)
            base = min(ua, ub)
            delta = (mb << (ub - base)) - (ma << (ua - base))
            power = 2 * (base + fraction - int(exponents[index]))
            numerator = 128 * delta**2 << max(power, 0)
            denominator = 1 << max(-power, 0)
            assert int(low[index]) * denominator <= numerator <= int(high[index]) * denominator
            checks["exact_rational_interval_rows"] += 1


for word in range(65536):
    if ((word >> 7) & 255) == 255:
        continue
    checks["finite_bf16_words"] += 1
    for other in (word, word - 1, word + 1, word ^ 32768):
        if not 0 <= other <= 65535 or ((other >> 7) & 255) == 255:
            continue
        batch.append((word, other))
        if len(batch) == 256:
            test(batch)
            batch.clear()
if batch:
    test(batch)
for bad in (0x7f80, 0xff80, 0x7fc1, 0xffc1):
    _, _, safe = norm_interval(np.zeros((1, 128), np.uint16), np.full((1, 128), bad, np.uint16), np.array([0], np.int32), 6)
    assert not safe[0]
    checks["nonfinite_rows_rejected"] += 1
assert checks["finite_bf16_words"] == 65280
root = Path.cwd()
ops = root.parents[1] / ".research-local/autonomous-20261205"
names = ["wan-pair-predictive-cache-private-20261208", "wan-predictive-integer-guard-private-20261208", "wan-predictive-integer-guard-v2-private-20261208"]
reports = [json.loads((root / "results" / name / "report.json").read_text()) for name in names]
assert all(report["status"] == "complete" for report in reports)
summaries = defaultdict(Counter)
for operator in reports[0]["operators"]:
    for policy in operator["policies"]:
        key = operator["capture"], policy["name"]
        summaries[key].update(payload_bytes=policy["bytes"], cells=operator["cells"], a_sse=sum(policy["a_sse"]), b_sse=sum(policy["b_sse"]))
for floating, integer in zip(reports[1]["operators"], reports[2]["operators"], strict=True):
    assert (floating["capture"], floating["call"]) == (integer["capture"], integer["call"])
    baseline = next(row for row in reports[0]["operators"] if row["capture"] == integer["capture"] and row["call"] == integer["call"])
    for first, second in zip(floating["guards"], integer["guards"], strict=True):
        assert first["selected_bits"] == second["selected_bits"]
        assert np.all(np.array(second["b_sse"]) <= np.array(baseline["baseline_b6_sse"]))
        checks["matched_float_integer_guard_rows"] += len(second["selected_bits"])
        summaries[(integer["capture"], "integer-guard-f" + str(second["fraction_bits"]))].update(
            payload_bytes=second["counts"]["payload_bytes"], cells=integer["cells"],
            a_sse=sum(baseline["baseline_a6_sse"]), b_sse=sum(second["b_sse"]))
modules = ["array_evidence_audit.py", "experiment_evidence.py"]
report = dict(status="complete", **source_provenance(root, modules), prototype_sha256=digest(Path(__file__)),
              helper_sha256=digest(ops / "bf16_error_intervals_private_20261208.py"), checks=dict(checks),
              source_payloads=[dict(path="results/" + name + "/report.json", sha256=digest(root / "results" / name / "report.json")) for name in names],
              policy_summaries=[dict(capture=key[0], policy=key[1], **dict(value)) for key, value in summaries.items()],
              scope="ExactintegeroracleagainstallfiniteBF16wordswithneighbor/identity/sign-flipcases; repeated128-value rows, notexhaustiveallmixedrows. RealmixedrowsseparatelycheckedbyFP64oracle. AllguardclaimsareLOCALsourceSSE, notreceiving/taskerror. Payloadcountsaredeclaredbudget, notserializedhardwarecache.")
out = root / "results/wan-predictive-guard-audit-private-20261208"
out.mkdir(exist_ok=False)
(out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
print(dict(status="complete", checks=dict(checks)))
for row in report["policy_summaries"]:
    if row["policy"] in ("independent6", "independent3", "closed-a6-d4", "closed-a4-d2", "integer-guard-f6"):
        print(row)

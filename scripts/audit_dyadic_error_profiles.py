"""Independent exact-rational audit of the frozen dyadic error-query evidence."""

import argparse
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "scripts/dyadic_error_profiles.py", "scripts/probe_dyadic_error_profiles.py",
    "scripts/audit_dyadic_error_profiles.py", "scripts/research_log_capsule.py",
    "tests/test_dyadic_error_profiles.py", ".github/workflows/dyadic-error-profile.yml",
)


def need(condition, message):
    if not condition:
        raise ValueError(message)


@lru_cache(maxsize=1024)
def power(exponent):
    return Fraction(1 << exponent) if exponent >= 0 else Fraction(1, 1 << -exponent)


@lru_cache(maxsize=65536)
def value(word):
    need(type(word) is int and 0 <= word <= 65535, "invalid word")
    magnitude = word & 32767
    exponent, fraction = divmod(magnitude, 128)
    need(exponent < 255, "nonfinite word")
    unsigned = fraction * power(-133) if not exponent else (128 + fraction) * power(exponent - 134)
    return -unsigned if word & 32768 else unsigned


def ceil_exponent(number):
    need(number > 0, "positive exponent argument required")
    exponent = number.numerator.bit_length() - number.denominator.bit_length()
    while power(exponent) < number:
        exponent += 1
    while power(exponent - 1) >= number:
        exponent -= 1
    return exponent


@lru_cache(maxsize=16384)
def distance(word, exponent):
    source = abs(value(word))
    step = power(exponent)
    quotient = source / step
    lower = quotient.numerator // quotient.denominator
    return min(source - lower * step, (lower + 1) * step - source)


@lru_cache(maxsize=2048)
def reference(source, qmax):
    maximum = max((abs(value(word)) for word in source), default=Fraction(0))
    if not maximum:
        return 0, None, None, ()
    word = max(word & 32767 for word in source)
    need(value(word) == maximum, "maximum word ordering failed")
    lower = ceil_exponent(maximum / qmax)
    upper = ceil_exponent(2 * maximum)
    errors = tuple(max(distance(word, a) for word in source) for a in range(lower, upper))
    return word, lower, upper, errors


def profile(source, qmax, data):
    need(set(data) == {"code_bound", "maximum", "lower", "upper", "errors"}, "wrong profile fields")
    maximum, lower, upper, errors = reference(tuple(source), qmax)
    need((data["code_bound"], data["maximum"], data["lower"], data["upper"])
         == (qmax, maximum, lower, upper), "wrong profile header/offset")
    need(len(data["errors"]) == len(errors), "missing profile errors")
    for word, expected in zip(data["errors"], errors, strict=True):
        need(word <= 32767 and value(word) == expected, "wrong exact residual word")
    need(len(errors) <= (2 * qmax - 1).bit_length(), "profile exceeded horizon")
    return maximum, lower, upper, errors


def scalar_row(qmax, row, expected_word):
    positive, negative, lower, upper, errors = row
    need((positive, negative) == (expected_word, expected_word | 32768), "source inventory mismatch")
    data = dict(code_bound=qmax, maximum=positive, lower=lower, upper=upper, errors=errors)
    profile([positive], qmax, data)
    profile([negative], qmax, data)


def scalar_table(data):
    need(data["schema"] == "sign-paired complete profiles", "wrong scalar schema")
    need([g["qmax"] for g in data["groups"]] == [7, 127], "missing code bound")
    fields = 0
    for group in data["groups"]:
        rows = group["rows"]
        need(len(rows) == 32513, "missing source word")
        for row, word in zip(rows, [0, *range(128, 32640)], strict=True):
            scalar_row(group["qmax"], row, word)
            fields += len(row[4])
    return fields


def tree(source, qmax, data, start=0):
    need((data["start"], data["stop"]) == (start, start + len(source)), "tree binding mismatch")
    profile(source, qmax, data["profile"])
    if len(source) == 1:
        need(set(data) == {"start", "stop", "profile"}, "unexpected leaf fields")
        return
    middle = len(source) // 2
    tree(source[:middle], qmax, data["left"], start)
    tree(source[middle:], qmax, data["right"], start + middle)


def merge_table(rows):
    mixed = [0, 0x3F80, 0xBF80, 0x4280, 0xC280, 0x3E00,
             0xBE40, 0x3F90, 0x40E0, 0xC0E0, 0x42FE, 0xC2FE]
    bank = [("signed-zero", [0, 32768]), ("mixed", mixed),
            ("reverse", list(reversed(mixed))),
            ("magnitude-order", sorted(mixed, key=lambda x: abs(value(x)))),
            ("changing-maxima", [129, 0x3F80, 0x8081, 0x7F7F, 0xFF7F, 257]),
            ("padded128", mixed + [0] * 116)]
    bank.extend(("prefix-" + str(n), mixed[:n]) for n in range(1, 13))
    expected = [(q, name, source) for q in (7, 127) for name, source in bank]
    need(len(rows) == len(expected), "missing merge cases")
    updates = 0
    for row, (qmax, name, source) in zip(rows, expected, strict=True):
        need((row["qmax"], row["name"], row["source"]) == (qmax, name, source), "merge source mismatch")
        _, lower, upper, _ = profile(source, qmax, row["profile"])
        n = len(source)
        need(len(row["prefixes"]) == len(row["suffixes"]) == n + 1, "missing stream state")
        need(len(row["costs"]) == n, "missing cost records")
        for i in range(n + 1):
            profile(source[:i], qmax, row["prefixes"][i])
            profile(source[n-i:], qmax, row["suffixes"][i])
            if i:
                h = len(row["prefixes"][i]["errors"])
                singleton_fields = len(reference((source[i-1],), qmax)[3])
                need(row["costs"][i-1] == dict(source_residual_evaluations=singleton_fields,
                     merge_response_requests=2*h, merge_response_comparisons=h,
                     source_maximum_comparisons=1, merge_window_evaluation_upper_bound=2+6*h,
                     profile_error_fields_written=h+singleton_fields), "cost ledger changed")
        tree(source, qmax, row["tree"])
        exponents = [] if lower is None else list(range(lower, upper + 2))
        need([x[0] for x in row["queries"]] == exponents, "query inventory changed")
        for a, error in row["queries"]:
            need(value(error) == max(distance(word, a) for word in source), "wrong direct query")
        updates += n
    return updates


def context_query(source, mask, k, row):
    need(row["k"] == row["exponent"] == k, "wrong query exponent")
    need(value(row["anchor"]) == 127 * power(k), "wrong future anchor")
    need(value(row["tolerance"]) == power(k-2), "wrong future tolerance")
    combined = source + [row["anchor"]]
    profile(combined, 127, row["profile"])
    maximum = max(abs(value(x)) for x in combined)
    need(ceil_exponent(maximum / 127) == k, "not the covering scale")
    error = max(distance(word, k) for word in combined)
    accepted = error <= value(row["tolerance"])
    need(value(row["error"]) == error and row["accepted"] == accepted, "wrong late verdict")
    need(accepted == (not bool(mask & (1 << k))), "mask bit was lost")


def contexts(rows):
    need(len(rows) == 128, "missing source masks")
    patterns = set()
    for mask, row in enumerate(rows):
        source = [0x4280] + [((126+k) << 7) if mask & (1 << k) else 0 for k in range(7)] + [0]*120
        need(row["mask"] == mask and row["source"] == source, "wrong mask binding")
        profile(source, 127, row["profile"])
        need(len(row["queries"]) == 7, "missing future context")
        for k, query in enumerate(row["queries"]):
            context_query(source, mask, k, query)
        patterns.add(tuple(x["accepted"] for x in row["queries"]))
    need(len(patterns) == 128, "answer vectors are not distinguishable")


def controls(data):
    late = data["late_tolerance"]
    need([r["source"] for r in late] == [[0x40E0, 0x3E00], [0x40E0, 0x3E40]], "late controls changed")
    for row in late:
        maximum, lower, upper, _ = profile(row["source"], 7, row["profile"])
        need((row["fixed_tolerance"], row["later_tolerance"], row["exponent"]) == (0x3E80, 0x3E00, 0), "wrong budget")
        safe = max(a for a in range(lower, upper)
                   if max(distance(x, a) for x in row["source"]) <= Fraction(1,4))
        error = max(distance(x, 0) for x in row["source"])
        need((row["maximum"], row["safe_exponent"]) == (maximum, safe), "wrong fixed-budget summary")
        need(safe == 0 and value(row["error"]) == error and row["accepted"] == (error <= Fraction(1,8)), "wrong collision answer")
    need([r["accepted"] for r in late] == [True, False], "late separation failed")
    positional = data["positional"]
    need([r["source"] for r in positional] == [[0x40E0,0x3F90],[0x3F90,0x40E0]], "position sources changed")
    for row in positional:
        profile(row["source"], 7, row["profile"])
        selected = row["source"][:1]
        profile(selected, 7, row["selected_profile"])
        a = ceil_exponent(abs(value(selected[0]))/7)
        error = distance(selected[0], a)
        need(row["selected"] == [0] and row["exponent"] == a, "wrong selected binding")
        need(value(row["tolerance"]) == Fraction(1,16) and value(row["error"]) == error, "wrong selected error")
        need(row["accepted"] == (error <= Fraction(1,16)), "wrong positional answer")
    need(positional[0]["profile"] == positional[1]["profile"], "full profiles do not collide")
    need([r["accepted"] for r in positional] == [True,False], "position limitation missing")
    weak = data["weak_controls"]
    need((weak["source"],weak["q"],weak["exponent"],weak["tolerance"]) == ([0x40E0,0x3F90],7,0,0x3E80), "weak source changed")
    error = max(distance(x, 0) for x in weak["source"])
    need(value(weak["error"]) == error and weak["direct_accepted"] == (error<=Fraction(1,4)), "wrong direct control")
    need(weak["exactness_accepted"] == (error==0) and weak["blanket_half_step_accepted"] == (Fraction(1,2)<=Fraction(1,4)), "wrong weak controls")


def rejects(operation):
    try:
        operation()
    except (ValueError, KeyError, TypeError):
        return
    raise ValueError("corrupted evidence was accepted")


def audit(directory):
    report = json.loads((directory / "report.json").read_text())
    need(report["status"] == "complete", "producer incomplete")
    need(report["revision"] == subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(), "source changed")
    need(set(report["sources"]) == set(FILES), "source inventory changed")
    for name in FILES:
        need(sha256((ROOT/name).read_bytes()).hexdigest() == report["sources"][name], "source hash mismatch")
    need(set(report["files"]) == {"scalar_profiles.json","merges.json","contexts.json","controls.json"}, "evidence inventory changed")
    for name, meta in report["files"].items():
        blob = (directory/name).read_bytes()
        need(len(blob)==meta["bytes"] and sha256(blob).hexdigest()==meta["sha256"], "file hash mismatch")
    table = json.loads((directory / "scalar_profiles.json").read_text())
    fields = scalar_table(table)
    removed = table["groups"][0]["rows"].pop()
    rejects(lambda: scalar_table(table))
    table["groups"][0]["rows"].append(removed)
    corrupted = list(table["groups"][0]["rows"][2])
    corrupted[4] = list(corrupted[4])
    corrupted[4][0] = 0
    rejects(lambda: scalar_row(7, corrupted, 129))
    del table
    merges = json.loads((directory / "merges.json").read_text())
    updates = merge_table(merges)
    changed = dict(merges[1]["profile"])
    changed["lower"] += 1
    rejects(lambda: profile(merges[1]["source"], 7, changed))
    queries = json.loads((directory / "contexts.json").read_text())
    contexts(queries)
    changed = dict(queries[0]["queries"][0])
    changed["accepted"] = not changed["accepted"]
    rejects(lambda: context_query(queries[0]["source"], 0, 0, changed))
    controls(json.loads((directory / "controls.json").read_text()))
    counts = dict(source_words=65026,checked_profiles=130052,factorized_rows=65026,
                  factorized_error_fields=fields,merge_cases=len(merges),streaming_updates=updates,
                  context_masks=128,context_queries=896)
    need(report["counts"] == counts, "coverage counts changed")
    need(all(x is False for x in report["claims"].values()), "unsupported claims")
    producer = "probe_dyadic_error_profiles" in sys.modules
    helper = "dyadic_error_profiles" in sys.modules
    oracle = "audit_continuation_summary" in sys.modules
    need(not producer and not helper and not oracle, "audit is not independent")
    result = dict(status="passed",revision=report["revision"],counts=counts,expected_rejections=4,
                  producer_imported=producer,helper_imported=helper,oracle_imported=oracle,
                  reference="exact Fraction neighbors; no producer bit-residue formula",
                  general_proof_executed=False,target_energy=False,target_cycles=False)
    (directory / "audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    audit(parser.parse_args().directory)

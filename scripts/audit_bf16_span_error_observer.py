"""Independent rational/codebook audit of the bounded integer observer.

Neither the new observer nor its producer is imported. The old independently
verified codebook oracle supplies exact physical values and cast errors.
"""

import argparse
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import traceback

from audit_fp8_squared_budget_triage import (
    intrinsic_squared, least_scale, oracle_cast, pair, power, rational, require,
    source_value, summary_for,
)


CONFIGURATIONS = ((4, 13, 256, 64), (3, 28, 256, 128), (4, 0, 2, 32))
BUDGETS = (None, 0, 10, 12, 32)
WORK_COLUMNS = (
    "decoded_words", "normalized_nonzero", "source_squares", "residual_squares",
    "intrinsic_roundings", "source_alignment_shifts", "anchor_realign_shifts",
    "source_counter_additions", "merges", "merge_alignment_shifts", "merge_counter_additions",
)
FROZEN_PATHS = (
    "scripts/bf16_span_error_observer.py", "scripts/probe_bf16_span_error_observer.py",
    "scripts/audit_bf16_span_error_observer.py", ".github/workflows/bf16-span-error-observer.yml",
    "scripts/fp8_squared_budget_triage.py", "scripts/audit_fp8_squared_budget_triage.py",
)


def save(path, value):
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")


def expected_sources():
    for length in range(6):
        for index, words in enumerate(product([0, 16256, 16264, 14464], repeat=length)):
            yield f"exhaustive/{length}/{index}", list(words)
    core = [16264, 16256, 16256, 16128, 16128, 16128, 16000, 15872, 15872, 15872, 15744, 15744, 15744]
    boundary = core + [13952]
    groups = [("core13", core), ("boundary14", boundary),
              ("boundary128", boundary + [0] * (128 - len(boundary))),
              ("boundary256", boundary + [0] * (256 - len(boundary)))]
    groups += [(f"one_zeros_{length}", [16256] + [0] * (length - 1)) for length in (128, 256)]
    for depth in (13, 14, 28, 29):
        descending = [128 * exponent for exponent in range(127, 126 - depth, -1)]
        groups.extend([(f"descending_{depth}", descending), (f"ascending_{depth}", list(reversed(descending)))])
        for maximum in (16352, 16368):
            for tail in (0, 16):
                lower = 128 * (127 - depth) + tail
                identifier = f"max_{maximum:04x}_depth_{depth}_tail_{tail}"
                groups += [(identifier, [maximum, lower]), (identifier + "_signed", [maximum + 32768, lower])]
    for word in (1, 127, 128, 32639):
        groups += [(f"extreme_{word:04x}", [0, word, 0]),
                   (f"extreme_{word:04x}_signed", [32768, word + 32768, 0])]
    groups.append(("mixed_extremes", [0, 1, 127, 128, 32639, 32768]))
    for limit in (2, 256):
        for length in (limit, limit + 1):
            groups.append((f"ones_{length}_limit_{limit}", [16256] * length))
    for identifier, words in groups:
        yield identifier, words
        yield identifier + "/reverse", list(reversed(words))


def binade(value):
    require(value > 0, "Nonzero exponent required")
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    require(power(exponent) <= value < power(exponent + 1), "Independent binade")
    return exponent


def reference_prefixes(words, specification):
    precision, span, limit, bits = specification
    source_width = (limit - 1).bit_length() + 2 * span + 16
    error_width = max(1, (limit - 1).bit_length() + 2 * span + 15 - 2 * precision)
    require(max(source_width, error_width) <= bits, "Configuration widths")
    work = [0] * 11
    result = [[0, 0, None, 0, 0, [], list(work)]]
    energy, error, maximum, minimum = Fraction(0), Fraction(0), 0, None
    for count, word in enumerate(words, 1):
        value = abs(source_value(word))
        old_minimum = minimum
        maximum = max(maximum, word % 32768)
        if value:
            exponent = binade(value)
            minimum = exponent if minimum is None else min(minimum, exponent)
        energy += value * value
        error += intrinsic_squared(word, precision)
        reasons = []
        if count > limit:
            reasons.append("count")
        if minimum is not None and binade(abs(source_value(maximum))) - minimum > span:
            reasons.append("span")
        work[0] += 1
        work[1] += int(value != 0)
        if value and not reasons:
            for column in (2, 3, 4):
                work[column] += 1
            for column in (5, 7):
                work[column] += 2
            if old_minimum is not None and minimum < old_minimum:
                work[6] += 2
        if reasons:
            counters = [None, None]
        else:
            unit = Fraction(1) if minimum is None else power(2 * (minimum - 7))
            counters = [energy / unit, error / unit]
            require(all(value.denominator == 1 for value in counters), "Exact common-unit integers")
            counters = [value.numerator for value in counters]
            require(0 <= counters[0] < 2 ** source_width and 0 <= counters[1] < 2 ** error_width,
                    "Prefix counter width")
        result.append([min(count, limit + 1), maximum, minimum, *counters, reasons, list(work)])
    return result


def reference_merge(left, right, specification):
    left_state, right_state = reference_prefixes(left, specification)[-1], reference_prefixes(right, specification)[-1]
    result = reference_prefixes(left + right, specification)[-1]
    work = [a + b for a, b in zip(left_state[6], right_state[6], strict=True)]
    work[8] += 1
    if not result[5]:
        children = int(left_state[2] is not None) + int(right_state[2] is not None)
        work[9] += 2 * children
        work[10] += 2 * children
    result[6] = work
    return result


def verify_row(row, expected):
    identifier, words, index = expected
    specification = CONFIGURATIONS[index]
    precision = specification[0]
    name, grid, cap = ("E4M3FN", -9, 448) if precision == 4 else ("E5M2", -16, 57344)
    require(row["id"] == identifier and row["words"] == words and row["configuration"] == index
            and row["format"] == name, "Source identity")
    prefixes = reference_prefixes(words, specification)
    require(row["prefixes"] == prefixes, "Complete prefix state or source work")
    final = prefixes[-1]
    require(row["query_state_after"] == final, "Query must not mutate source state")
    middle = len(words) // 2
    halves = words[:middle], words[middle:]
    merges = {"midpoint": reference_merge(*halves, specification),
              "reversed": reference_merge(halves[1], halves[0], specification),
              "empty_left": reference_merge([], words, specification),
              "empty_right": reference_merge(words, [], specification)}
    require(row["merges"] == merges, "Complete merged state or merge work")
    summary = summary_for(words, precision)
    require(row["baseline_summary"] == summary, "Rational baseline source state and work")
    maximum, energy, intrinsic = (rational(summary[key]) for key in ("maximum", "source_energy", "intrinsic_error"))
    least = least_scale(maximum, name)
    require(row["least_scale"] == least, "Least covering scale")
    require(len(row["queries"]) == 4, "Four scale queries")
    outcomes = {key: 0 for key in ("accept", "refuse", "refine", "fallback", "uncovered")}
    counts = dict(queries=0, normal_exact=0, evidence_casts=0, replay_reads=0, replay_casts=0,
                  baseline_refines=0, resolved_baseline_refines=0)
    for query, scale in zip(row["queries"], range(least - 1, least + 3), strict=True):
        require(query["scale"] == scale, "Query scale")
        require(all(len(query[key]) == 5 for key in ("answers", "baseline", "actual", "providers")), "Five complete budgets")
        covered = maximum <= cap * power(scale)
        casts = [oracle_cast(word, name, scale) for word in words] if covered else []
        outputs = [item[0] for item in casts]
        error = sum((item[1] for item in casts), Fraction(0)) if covered else None
        upper = min(energy, intrinsic + len(words) * power(2 * (scale + grid) - 2)) if covered else None
        require(query["error"] == (None if error is None else pair(error))
                and query["reconstruction_words"] == outputs, "Exact finite-codebook reconstruction")
        require(query["evidence_casts"] == (len(words) if covered else 0), "Evidence cast ledger")
        counts["evidence_casts"] += query["evidence_casts"]
        normal = final[2] is not None and final[2] >= scale + grid + precision - 1
        if covered:
            require(intrinsic <= error <= upper, "Physical enclosure")
            if normal:
                require(error == intrinsic, "Normality certificate soundness")
        for position, shift in enumerate(BUDGETS):
            budget = Fraction(0) if shift is None else energy * power(-shift)
            control = "uncovered" if not covered else "accept" if upper <= budget else "refuse" if intrinsic > budget else "refine"
            require(query["baseline"][position] == [control, pair(intrinsic), None if upper is None else pair(upper), pair(budget)],
                    "Rational baseline bounds and verdict")
            if not covered:
                answer = ["uncovered", "range"]
            elif final[5]:
                answer = ["fallback", "+".join(final[5])]
            elif final[2] is None:
                answer = ["accept", "zero"]
            elif normal:
                answer = ["accept" if intrinsic <= budget else "refuse", "normal_exact"]
            elif intrinsic > budget:
                answer = ["refuse", "intrinsic_lower"]
            else:
                answer = ["accept" if upper <= budget else "refine", "tail_bound"]
            require(query["answers"][position] == answer, "Bounded verdict or normality reason")
            actual = None if error is None else error <= budget
            require(query["actual"][position] is actual, "Actual squared-error admission")
            if answer[0] == "accept":
                require(actual is True, "False admission")
            if answer[0] == "refuse":
                require(actual is False, "False refusal")
            provider = [len(words), len(words), pair(error), outputs] if answer[0] in ("refine", "fallback") else None
            require(query["providers"][position] == provider, "Complete paid exact fallback/refinement")
            if provider is not None:
                counts["replay_reads"] += len(words)
                counts["replay_casts"] += len(words)
            outcomes[answer[0]] += 1
            counts["queries"] += 1
            counts["normal_exact"] += answer[1] == "normal_exact"
            counts["baseline_refines"] += control == "refine"
            counts["resolved_baseline_refines"] += control == "refine" and answer[0] in ("accept", "refuse")
    return outcomes, counts


def verify_invalid(records):
    labels = ["word:-1", "word:65536", "word:True", "word:1.0", "word:32640", "word:32705",
              "format:unknown", "format:precision", "merge:type", "merge:configuration", "constructor:type",
              "scale:-161", "scale:161", "scale:True", "scale:0.5",
              "budget:-1", "budget:33", "budget:True", "budget:0.5"]
    labels += ["config:" + key for key in ("p2", "pbool", "Dlow", "Dhigh", "Dbool", "Nlow", "Nhigh", "Nbool", "bits", "bitsbool", "width")]
    require(len(records) == 3 * len(labels), "Invalid API corpus size")
    require({(record["configuration"], record["operation"]) for record in records}
            == {(index, label) for index in range(3) for label in labels}, "Invalid API corpus identities")
    for record in records:
        expected = reference_prefixes([16264], CONFIGURATIONS[record["configuration"]])[-1]
        require(record["exception"] == "ValueError" and record["before"] == record["after"] == expected,
                "Invalid API must reject atomically")


def corruptions(selected):
    definitions = (
        ("wrong_anchor", "descending_13", 0),
        ("missing_double_realign", "descending_13", 0),
        ("wrong_energy", "core13", 0),
        ("wrong_intrinsic", "core13", 0),
        ("lost_span_fallback", "descending_14", 0),
        ("lost_count_fallback", "ones_257_limit_256", 0),
        ("false_normality", "max_3ff0_depth_13_tail_16", 0),
        ("omitted_work", "descending_13", 0),
    )
    results = []
    for kind, identifier, index in definitions:
        original = selected[(identifier, index)]
        damaged = deepcopy(original)
        if kind == "wrong_anchor":
            damaged["prefixes"][2][2] = 0
        elif kind == "missing_double_realign":
            require(original["prefixes"][2][3] == 81920, "Realignment fault fixture")
            damaged["prefixes"][2][3] = 49152
        elif kind == "wrong_energy":
            damaged["prefixes"][-1][3] += 1
        elif kind == "wrong_intrinsic":
            damaged["prefixes"][-1][4] += 1
        elif kind in ("lost_span_fallback", "lost_count_fallback"):
            require(original["prefixes"][-1][5], "Fallback fault fixture")
            damaged["prefixes"][-1][5] = []
        elif kind == "false_normality":
            query = original["queries"][3]
            require(query["answers"][0] == ["refine", "tail_bound"] and query["actual"][0] is False,
                    "False normality must hide a real nonzero error")
            damaged["queries"][3]["answers"][0] = ["accept", "normal_exact"]
        else:
            require(original["merges"]["midpoint"][6][9] > 0, "Merge work fault fixture")
            damaged["merges"]["midpoint"][6][9] = 0
        rejection = None
        try:
            verify_row(damaged, (identifier, original["words"], index))
        except ValueError as error:
            rejection = str(error)
        require(rejection is not None, "Undetected corruption: " + kind)
        results.append(dict(kind=kind, damaged_record=damaged, rejection=rejection))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    totals = dict(rows=0, queries=0, normal_exact=0, evidence_casts=0, replay_reads=0,
                  replay_casts=0, baseline_refines=0, resolved_baseline_refines=0,
                  verdicts={key: 0 for key in ("accept", "refuse", "refine", "fallback", "uncovered")})
    try:
        provenance = json.loads((args.directory / "provenance.json").read_text())
        require(provenance["protocol_sha256"] == args.protocol_sha256
                and provenance["schema"] == "bounded-source-observer-v1", "Protocol and schema binding")
        require(provenance["configurations"] == [list(item) for item in CONFIGURATIONS]
                and provenance["budget_shifts"] == list(BUDGETS), "Frozen configuration and query corpus")
        require(provenance["state_columns"] == ["count", "maximum_word", "minimum_exponent", "energy", "intrinsic_error", "fallback", "work"]
                and provenance["work_columns"] == list(WORK_COLUMNS)
                and provenance["answer_columns"] == ["verdict", "reason"]
                and provenance["baseline_columns"] == ["verdict", "lower_error", "upper_error", "budget"]
                and provenance["provider_columns"] == ["source_reads", "codebook_casts", "error", "reconstruction_words"], "All compact columns declared")
        require(provenance["source_hashes"] == {path: sha256(Path(path).read_bytes()).hexdigest() for path in FROZEN_PATHS},
                "All six transitive source hashes")
        selected = {}
        with (args.directory / "records.jsonl").open() as stream:
            for identifier, words in expected_sources():
                for index in range(3):
                    line = stream.readline()
                    require(bool(line), "Missing complete source row")
                    row = json.loads(line)
                    outcomes, counts = verify_row(row, (identifier, words, index))
                    totals["rows"] += 1
                    for key, value in counts.items():
                        totals[key] += value
                    for key, value in outcomes.items():
                        totals["verdicts"][key] += value
                    if not identifier.startswith("exhaustive/"):
                        selected[(identifier, index)] = row
            require(not stream.readline(), "Unexpected extra source row")
        require(totals["rows"] == 4449, "Frozen corpus must contain 4449 configuration/source rows")
        invalid = json.loads((args.directory / "invalid.json").read_text())
        verify_invalid(invalid)
        faults = corruptions(selected)
        save(args.directory / "faults.json", faults)
        save(args.directory / "audit.json", dict(status="passed", **totals, invalid=len(invalid), fault_rejections=len(faults)))
        print(json.dumps(dict(status="passed", **totals, invalid=len(invalid), fault_rejections=len(faults))))
    except Exception:
        save(args.directory / "audit-failure.json", dict(status="failed", **totals, traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()

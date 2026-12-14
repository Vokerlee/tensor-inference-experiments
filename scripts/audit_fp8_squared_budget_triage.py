"""Independent exact finite-codebook audit; no producer or summary imports."""

import argparse
from bisect import bisect_right
from copy import deepcopy
from fractions import Fraction
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import traceback


def require(condition, message):
    if not condition:
        raise ValueError(message)


def power(exponent):
    return Fraction(2) ** exponent


def pair(value):
    return [value.numerator, value.denominator]


def rational(value):
    require(isinstance(value, list) and len(value) == 2, "Malformed rational")
    require(all(type(item) is int for item in value) and value[1] > 0, "Invalid rational terms")
    result = Fraction(*value)
    require(pair(result) == value, "Noncanonical rational")
    return result


@lru_cache(maxsize=2048)
def source_value(word):
    require(type(word) is int and 0 <= word < 65536, "Invalid source word")
    field, fraction = (word // 128) % 256, word % 128
    require(field < 255, "Nonfinite source")
    magnitude = Fraction(fraction, 128) * power(-126) if field == 0 else (1 + Fraction(fraction, 128)) * power(field - 127)
    return -magnitude if word >= 32768 else magnitude


@lru_cache(maxsize=4096)
def intrinsic_squared(word, precision):
    value = abs(source_value(word))
    if value == 0:
        return Fraction(0)
    rough = value.numerator.bit_length() - value.denominator.bit_length()
    candidates = [Fraction(significand, 1 << (precision - 1)) * power(exponent)
                  for exponent in (rough - 1, rough, rough + 1)
                  for significand in range(1 << (precision - 1), 1 << precision)]
    return min((value - candidate) ** 2 for candidate in candidates)


@lru_cache(maxsize=256)
def entries(name, scale):
    mantissa, bias, last_field = (3, 7, 15) if name == "E4M3FN" else (2, 15, 30)
    result = [(Fraction(index) * power(1 - bias - mantissa + scale), index)
              for index in range(1 << mantissa)]
    for field in range(1, last_field + 1):
        for tail in range(1 << mantissa):
            if name == "E4M3FN" and field == 15 and tail == 7:
                continue
            value = (1 + Fraction(tail, 1 << mantissa)) * power(field - bias + scale)
            result.append((value, (field << mantissa) + tail))
    require(len(result) == (127 if name == "E4M3FN" else 124), "Codebook size")
    return tuple(result)


@lru_cache(maxsize=16384)
def oracle_cast(word, name, scale):
    value = abs(source_value(word))
    table = entries(name, scale)
    values = tuple(item[0] for item in table)
    split = bisect_right(values, value)
    alternatives = list(range(max(0, split - 1), min(len(values), split + 1)))
    distances = [(abs(values[index] - value), table[index][1] % 2, index) for index in alternatives]
    _, _, best = min(distances)
    output = table[best][1] + (128 if word >= 32768 else 0)
    return output, (value - values[best]) ** 2


@lru_cache(maxsize=256)
def least_scale(maximum, name):
    if not maximum:
        return 0
    limit = 448 if name == "E4M3FN" else 57344
    return next(scale for scale in range(-160, 161) if maximum <= limit * power(scale))


def summary_for(words, precision):
    values = [source_value(word) for word in words]
    nonzero = sum(value != 0 for value in values)
    roundings = sum(((word % 128) + (128 if (word // 128) % 256 else 0)).bit_length() > precision for word in words)
    return dict(precision=precision, count=len(words), maximum=pair(max(map(abs, values), default=Fraction(0))),
                source_energy=pair(sum((value * value for value in values), Fraction(0))),
                intrinsic_error=pair(sum((intrinsic_squared(word, precision) for word in words), Fraction(0))),
                work=dict(decoded_source_words=len(words), intrinsic_projections=nonzero,
                          precision_roundings=roundings, source_squares=nonzero,
                          residual_squares=nonzero, scaled_codebook_casts=0))


def sources():
    for length in range(6):
        for index, word in enumerate(product((0x0000, 0x3F80, 0x3F88), repeat=length)):
            yield f"exhaustive/{length}/{index}", list(word), False
    core = [0x3F88, 0x3F80, 0x3F80, 0x3F00, 0x3F00, 0x3F00, 0x3E80,
            0x3E00, 0x3E00, 0x3E00, 0x3D80, 0x3D80, 0x3D80]
    boundary = core + [0x3680]
    a, b, h = [0x4000, 0x3F52, 0x3F8C], [0x4000, 0, 0x3FAF], [0x3F88, 0x3F88]
    named = [("core13", core), ("boundary14", boundary), ("boundary128", boundary + [0] * 114),
             ("boundary256", boundary + [0] * 242), ("credit_left", a), ("credit_right", b),
             ("credit_left_appended", a + h), ("credit_right_appended", b + h)]
    extremes = [1, 127, 128, 32639, 32769, 32895, 32896, 65407]
    named += [(f"single_{word:04x}", [word]) for word in extremes]
    named.append(("mixed_extremes", extremes + [0]))
    for length in (128, 256):
        named += [(f"signed_alternating_{length}", [0xBF80, 0x3F88] * (length // 2)),
                  (f"opposite_alternating_{length}", [0x3F80, 0xBF88] * (length // 2)),
                  (f"zeros_{length}", [0] * length)]
    for identifier, word in named:
        yield identifier, word, True


def verify_row(row, expected):
    identifier, words, name, named = expected
    require(row["id"] == identifier and row["words"] == words and row["format"] == name, "Source identity")
    precision, g, maximum_format = (4, -9, 448) if name == "E4M3FN" else (3, -16, 57344)
    summary = summary_for(words, precision)
    require(row["summary"] == summary, "Complete summary or source-work ledger")
    require(row["merges"] == {key: summary for key in ("midpoint", "reversed", "empty_left", "empty_right")}, "Merge state or work")
    maximum, energy, intrinsic = (rational(summary[key]) for key in ("maximum", "source_energy", "intrinsic_error"))
    least = least_scale(maximum, name)
    require(row["least_scale"] == least, "Least covering scale")
    scales = [least - 1, least, least + 1] if named else ([least, least + 1] if maximum else [0])
    expected_queries = [(scale, Fraction(1, denominator) if denominator else Fraction(0))
                        for scale in scales for denominator in (0, 64, 32, 16)]
    require(len(row["queries"]) == len(expected_queries), "Query count")
    outcome = {key: 0 for key in ("accept", "refuse", "refine", "uncovered")}
    replay_reads = 0
    for query, (scale, rho) in zip(row["queries"], expected_queries, strict=True):
        require(query["scale"] == scale and rational(query["tolerance"]) == rho, "Query identity")
        budget = rho * rho * energy
        covered = maximum <= maximum_format * power(scale)
        upper = min(energy, intrinsic + len(words) * power(2 * (scale + g) - 2)) if covered else None
        verdict = "uncovered" if not covered else "accept" if upper <= budget else "refuse" if intrinsic > budget else "refine"
        decision = dict(verdict=verdict, scale_exponent=scale, tolerance=pair(rho),
                        lower_error=pair(intrinsic), upper_error=None if upper is None else pair(upper), budget=pair(budget))
        require(query["decision"] == decision, "Bounds, budget or verdict")
        if covered:
            casts = [oracle_cast(word, name, scale) for word in words]
            error = sum((entry[1] for entry in casts), Fraction(0))
            outputs = [entry[0] for entry in casts]
            actual = error <= budget
            require(intrinsic <= error <= upper, "Unsound squared-error enclosure")
            if verdict == "accept":
                require(actual, "False admission")
            if verdict == "refuse":
                require(not actual, "False refusal")
            require(query["reconstruction_words"] == outputs and rational(query["error"]) == error, "Reconstruction or actual error")
            require(query["actual_admission"] is actual, "Actual admission")
            require(query["evidence_oracle_casts"] == len(words), "Evidence work")
            provider = dict(source_reads=len(words), codebook_casts=len(words), words=outputs, error=pair(error), admitted=actual)
            require(query["refinement_provider"] == (provider if verdict == "refine" else None), "Paid refinement provider")
            replay_reads += len(words) if verdict == "refine" else 0
            if maximum and scale == least:
                require(error - intrinsic < len(words) * power(2 * g) * energy / (maximum_format ** 2), "Least-scale correction band")
        else:
            require(query["error"] is None and query["actual_admission"] is None, "Uncovered error used as certificate")
            require(query["reconstruction_words"] == [] and query["evidence_oracle_casts"] == 0, "Uncovered cast work")
            require(query["refinement_provider"] is None, "Uncovered refinement")
        outcome[verdict] += 1
    return outcome, replay_reads


def invalid_audit(rows):
    labels = ["word:-1", "word:65536", "word:True", "word:32640", "word:32705",
              "precision:2", "precision:bool", "merge:precision", "merge:type",
              "tolerance:negative", "tolerance:float", "tolerance:bool", "scale:bool",
              "scale:float", "scale:high", "scale:low", "format:unknown", "format:precision"]
    expected = {(name, label) for name in ("E4M3FN", "E5M2") for label in labels}
    require(len(rows) == len(expected), "Invalid API corpus size")
    require({(row["format"], row["operation"]) for row in rows} == expected, "Invalid API corpus coverage")
    for row in rows:
        reference = summary_for([0x3F88], 4 if row["format"] == "E4M3FN" else 3)
        require(row["exception"] == "ValueError" and row["before"] == row["after"] == reference, "Atomic invalid operation")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    totals = dict(rows=0, queries=0, verdicts={key: 0 for key in ("accept", "refuse", "refine", "uncovered")}, refinement_reads=0)
    try:
        provenance = json.loads((args.directory / "provenance.json").read_text())
        require(provenance["protocol_sha256"] == args.protocol_sha256, "Protocol binding")
        expected = [(identifier, words, name, named) for identifier, words, named in sources() for name in ("E4M3FN", "E5M2")]
        rows = [json.loads(line) for line in (args.directory / "records.jsonl").read_text().splitlines()]
        require(len(expected) == len(rows) == 774, "Complete frozen source corpus")
        for row, specification in zip(rows, expected, strict=True):
            outcomes, reads = verify_row(row, specification)
            totals["rows"] += 1
            totals["queries"] += len(row["queries"])
            totals["refinement_reads"] += reads
            for key, count in outcomes.items():
                totals["verdicts"][key] += count
        invalid = json.loads((args.directory / "invalid.json").read_text())
        invalid_audit(invalid)
        summary = json.loads((args.directory / "summary.json").read_text())
        for key in ("rows", "queries", "verdicts", "refinement_reads"):
            require(summary[key] == totals[key], "Producer aggregate ledger")
        require(summary["complete"] and summary["exhaustive_sources"] == 364 and summary["named_sources"] == 23, "Source aggregate coverage")
        require(summary["intrinsic_projections"] == sum(row["summary"]["work"]["intrinsic_projections"] for row in rows), "Projection aggregate")
        require(summary["scaled_evidence_casts"] == sum(q["evidence_oracle_casts"] for row in rows for q in row["queries"]), "Oracle aggregate")
        named = {row["id"]: row for row in rows if row["format"] == "E4M3FN"}
        require(named["core13"]["least_scale"] == -8, "Hand core scale")
        require(rational(named["core13"]["summary"]["source_energy"]) == 4, "Hand core energy")
        require(rational(named["core13"]["summary"]["intrinsic_error"]) == Fraction(1, 256), "Hand core intrinsic loss")
        for label in ("boundary14", "boundary128", "boundary256"):
            record = named[label]
            query = next(q for q in record["queries"] if q["scale"] == -8 and q["tolerance"] == [1, 32])
            require(rational(record["summary"]["source_energy"]) == 4 + power(-36), "Boundary energy")
            require(rational(query["error"]) == Fraction(1, 256) + power(-36), "Boundary error")
            require(rational(query["decision"]["lower_error"]) <= rational(query["decision"]["budget"]), "Intrinsic-only must falsely admit")
            require(query["decision"]["verdict"] == "refine" and query["actual_admission"] is False, "Padded boundary verdict")
        for label, admitted in (("credit_left_appended", False), ("credit_right_appended", True)):
            record = named[label]
            query = next(q for q in record["queries"] if q["scale"] == record["least_scale"] and q["tolerance"] == [1, 32])
            require(query["actual_admission"] is admitted, "Credit continuation must give opposite truths")
        index = next(i for i, row in enumerate(rows) if row["id"] == "boundary14" and row["format"] == "E4M3FN")
        boundary = rows[index]
        target = next(i for i, query in enumerate(boundary["queries"]) if query["scale"] == -8 and query["tolerance"] == [1, 32])
        require(boundary["queries"][target]["decision"]["verdict"] == "refine", "Boundary must refine")
        require(boundary["queries"][target]["actual_admission"] is False, "Boundary must fail exact error")
        faults = []
        for kind in ("understated_upper", "intrinsic_sum", "false_boundary_admission", "multiplicity", "coverage", "rounding_work", "reconstruction_word", "source_word"):
            damaged = deepcopy(boundary)
            query = damaged["queries"][target]
            if kind == "understated_upper": query["decision"]["upper_error"] = [0, 1]
            elif kind == "intrinsic_sum": damaged["summary"]["intrinsic_error"] = [1, 1]
            elif kind == "false_boundary_admission": query["decision"]["verdict"] = "accept"
            elif kind == "multiplicity": damaged["summary"]["count"] += 1
            elif kind == "coverage": damaged["queries"][0]["decision"]["verdict"] = "accept"
            elif kind == "rounding_work": damaged["summary"]["work"]["precision_roundings"] = 0
            elif kind == "reconstruction_word": query["reconstruction_words"][-1] = 1
            else: damaged["words"][-1] += 1
            try:
                verify_row(damaged, expected[index])
            except ValueError as error:
                faults.append(dict(kind=kind, rejected=str(error), record=damaged))
            else:
                raise ValueError(f"Corruption accepted: {kind}")
        (args.directory / "faults.json").write_text(json.dumps(faults, sort_keys=True, separators=(",", ":")) + "\n")
        result = dict(status="passed", invalid_operations=len(invalid), rejected_corruptions=[row["kind"] for row in faults], **totals)
        (args.directory / "audit.json").write_text(json.dumps(result, sort_keys=True) + "\n")
        print(json.dumps(result, sort_keys=True))
    except BaseException:
        (args.directory / "audit-failure.json").write_text(json.dumps(dict(totals=totals, traceback=traceback.format_exc())) + "\n")
        raise


if __name__ == "__main__":
    main()

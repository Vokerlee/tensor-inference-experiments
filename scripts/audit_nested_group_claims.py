"""Independent integer-lattice replay; imports neither candidate nor producer."""

import argparse
from copy import deepcopy
import json
from math import gcd
from pathlib import Path


UNIT = 1 << 24


def shifted(integer, exponent):
    if exponent >= 0:
        return integer << exponent
    divisor = 1 << -exponent
    assert integer % divisor == 0, "value leaves the frozen integer lattice"
    return integer // divisor


def source_units(word):
    assert type(word) is int and 0 <= word < 65536
    if word == 0:
        return 0
    exponent = (word >> 7) & 255
    assert 1 <= exponent <= 254
    magnitude = shifted(128 + (word & 127), exponent - 110)
    return -magnitude if word & 32768 else magnitude


def word_units(word):
    assert type(word) is int and 0 <= word < 1 << 32
    if word & 0x7FFFFFFF == 0:
        return 0
    exponent = (word >> 23) & 255
    assert 1 <= exponent <= 254
    magnitude = shifted((1 << 23) + (word & 0x7FFFFF), exponent - 126)
    return -magnitude if word >> 31 else magnitude


def nearest(integer):
    magnitude = abs(integer)
    discarded = max(0, magnitude.bit_length() - 24)
    if discarded:
        divisor = 1 << discarded
        whole, remainder = divmod(magnitude, divisor)
        whole += 2 * remainder > divisor or (2 * remainder == divisor and whole & 1)
        magnitude = whole * divisor
    return -magnitude if integer < 0 else magnitude


def encoded(integer):
    if not integer:
        return 0
    magnitude = abs(integer)
    width = magnitude.bit_length()
    exponent = width + 102
    assert 1 <= exponent <= 254
    significand = shifted(magnitude, 24 - width)
    assert 1 << 23 <= significand < 1 << 24
    return ((int(integer < 0) << 31) | (exponent << 23)
            | (significand - (1 << 23)))


def exact_record(integer):
    common = gcd(abs(integer), UNIT)
    return [integer // common, UNIT // common]


def checked_source(source, level):
    length, half = 1 << (level + 1), 1 << level
    assert set(source) == {"level", "m", "n", "k", "lhs", "rhs_columns", "initial"}
    assert (source["level"], source["m"], source["n"], source["k"]) == (level, 1, 128, length)
    assert source["lhs"] == [0x3F80] * length and source["initial"] == [0] * 128
    assert len(source["rhs_columns"]) == 128
    for column, words in enumerate(source["rhs_columns"]):
        expected = [0] * length
        if column < level:
            expected[0], expected[1] = 0x3F80, 0x3400
            expected[half], expected[half + (1 << column)] = 0x3380, 0xB380
        assert words == expected, "source does not match the precommitted producer"
    return ([source_units(w) for w in source["lhs"]],
            [[source_units(w) for w in c] for c in source["rhs_columns"]])


def replay(source, level, model):
    left, columns = checked_source(source, level)
    width, length = 1 << model, source["k"]
    results, traces = [], []
    for column, right in enumerate(columns):
        accumulator, groups = 0, []
        if column >= level:
            assert all(a * b == 0 for a, b in zip(left, right))
            results.append(0)
            continue
        for start in range(0, length, width):
            exact = 0
            for k in range(start, start + width):
                product = left[k] * right[k]
                assert product % UNIT == 0
                exact += product // UNIT
            partial = nearest(exact)
            following = nearest(accumulator + partial)
            groups.append(dict(start=start, stop=start + width, exact=exact_record(exact),
                               partial_word=encoded(partial), before_word=encoded(accumulator),
                               after_word=encoded(following)))
            accumulator = following
        traces.append(dict(column=column, groups=groups))
        results.append(encoded(accumulator))
    return dict(level=level, model=model, group_width=width, columns=traces, outputs=results)


def validate(sources, trajectories, claims, probes, *, levels=range(1, 8)):
    levels = tuple(levels)
    assert [s["level"] for s in sources] == list(levels)
    expected_keys = [(level, j) for level in levels for j in range(level + 1)]
    assert [(t["level"], t["model"]) for t in trajectories] == expected_keys
    source_by_level = {s["level"]: s for s in sources}
    oracle = []
    for actual, (level, model) in zip(trajectories, expected_keys):
        expected = replay(source_by_level[level], level, model)
        assert actual == expected, "complete grouped trajectory differs from integer oracle"
        assert expected["outputs"][:level] == [0x3F800001 + int(model < r) for r in range(1, level + 1)]
        assert expected["outputs"][level:] == [0] * (128 - level)
        oracle.append(expected)
    table = {(t["level"], t["model"]): t for t in oracle}
    for level in levels:
        signatures = {tuple(table[level, j]["outputs"]) for j in range(level + 1)}
        assert len(signatures) == level + 1, "batched identification is ambiguous"
    expected_claim_keys = [(level, mask) for level in levels for mask in range(1 << (level + 1))]
    assert [(c["level"], c["mask"]) for c in claims] == expected_claim_keys
    assert [(p["level"], p["mask"]) for p in probes] == expected_claim_keys
    readouts, constants, endpoint_failures = 0, 0, 0
    for actual, probe, (level, mask) in zip(claims, probes, expected_claim_keys):
        signs = [1 if (mask >> j) & 1 else -1 for j in range(level + 1)]
        coefficients = [signs[r] - signs[r + 1] for r in range(level)]
        outcomes = []
        for model in range(level + 1):
            accumulator, stages = 2 * signs[-1], []
            for column, coefficient in enumerate(coefficients):
                output = word_units(table[level, model]["outputs"][column])
                difference = nearest(output - (UNIT + 2))
                term = nearest(coefficient * difference)
                accumulator = nearest(accumulator + term)
                stages.append([encoded(difference), encoded(term), encoded(accumulator)])
            assert accumulator == 2 * signs[model]
            outcomes.append(dict(model=model, stages=stages, word=encoded(accumulator),
                                 positive=accumulator > 0))
        assert actual == dict(level=level, mask=mask, signs=signs,
                              coefficients=coefficients, outcomes=outcomes)
        constant = all(s == signs[0] for s in signs)
        constants += constant
        readouts += len(outcomes)
        endpoint_failures += signs[0] == signs[-1] and not constant
        length = 1 << (level + 1)
        panels = (length + 127) // 128
        expected_probe = dict(level=level, mask=mask, claim_calls=int(not constant),
                              identification_calls=1,
                              robust_label=signs[0] if constant else None,
                              endpoint_agreement=signs[0] == signs[-1],
                              endpoint_interior_conflict=signs[0] == signs[-1] and not constant,
                              k_panels_per_probe=panels,
                              padded_k=128 * panels, dense_lhs_bytes=length * 2,
                              dense_rhs_bytes=length * 256, padded_lhs_bytes=panels * 256,
                              padded_rhs_bytes=panels * 32768, final_output_bytes=512,
                              bytes_per_exported_partial=512, exported_partial_count=None,
                              native_cycles=None, native_energy=None)
        assert probe == expected_probe, "probe geometry or conditional call bound is wrong"
        assert expected_probe["padded_lhs_bytes"] + expected_probe["padded_rhs_bytes"] <= 2 * 1024**2
    counts = dict(source_families=len(sources), models=len(oracle),
                  active_output_traces=sum(len(t["columns"]) for t in oracle),
                  group_updates=sum(len(c["groups"]) for t in oracle for c in t["columns"]),
                  complete_output_words=128 * len(oracle), claim_words=len(claims),
                  readouts=readouts, constant_claims=constants,
                  nonconstant_claims=len(claims) - constants,
                  endpoint_agreement_failures=endpoint_failures)
    return counts, oracle


def corruptions_rejected(sources, trajectories, claims, probes, *, levels=range(1, 8)):
    rejected = []
    for fault in ("source", "partial", "accumulator", "missing_group", "guard", "zero_call"):
        s, t, c, p = deepcopy((sources, trajectories, claims, probes))
        if fault == "source":
            s[0]["rhs_columns"][0][1] = 0
        elif fault == "partial":
            t[0]["columns"][0]["groups"][0]["partial_word"] ^= 1
        elif fault == "accumulator":
            t[0]["columns"][0]["groups"][0]["after_word"] ^= 1
        elif fault == "missing_group":
            t[0]["columns"][0]["groups"].pop()
        elif fault == "guard":
            c[0]["outcomes"][0]["positive"] = not c[0]["outcomes"][0]["positive"]
        else:
            next(row for row in p if row["claim_calls"] == 1)["claim_calls"] = 0
        try:
            validate(s, t, c, p, levels=levels)
        except (AssertionError, ValueError):
            rejected.append(fault)
        else:
            raise AssertionError("corrupted evidence was accepted: " + fault)
    return rejected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    sources = json.loads((directory / "sources.json").read_text())
    trajectories = [json.loads(line) for line in (directory / "trajectories.jsonl").read_text().splitlines()]
    claims = [json.loads(line) for line in (directory / "claims.jsonl").read_text().splitlines()]
    probes = json.loads((directory / "probes.json").read_text())
    counts, oracle = validate(sources, trajectories, claims, probes)
    report = json.loads((directory / "report.json").read_text())
    assert all(report[k] == v for k, v in counts.items())
    assert report["hardware_measurement"] is False and report["general_proof_executed"] is False
    assert report["full_service_optimality_established"] is False
    rejected = corruptions_rejected(sources, trajectories, claims, probes)
    (directory / "oracle-trajectories.jsonl").write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in oracle))
    audit = dict(status="passed", **counts, corruptions_rejected=rejected,
                 arithmetic="independent integer lattice / ties-even quotient-remainder",
                 hardware_measurement=False, general_proof_executed=False)
    (directory / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()

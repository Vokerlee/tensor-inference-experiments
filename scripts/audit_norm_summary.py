"""Independent exact-rational replay; no producer algorithm is imported."""

import argparse
from fractions import Fraction
from hashlib import file_digest
import itertools
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["K", "x_code", "w1_code", "w2_code", "source_norms", "receiver_norms",
          "global_norms", "per_output_squared", "T_squared", "R_squared",
          "grouped_squared", "actual_squared", "groups"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def profile(vector):
    return [sum(abs(value) for value in vector), max(abs(value) for value in vector),
            sum(value**2 for value in vector)]


def rational_cell(ratio, base):
    level, edge = 0, Fraction(1)
    while ratio < edge:
        edge /= base
        level += 1
    return level


def oracle(source, columns):
    require(bool(source) and bool(columns) and all(len(column) == len(source) for column in columns),
            "nonempty matching vectors required")
    require(all(type(value) is int for vector in [source, *columns] for value in vector),
            "integer entries required")
    sx, receivers = profile(source), [profile(column) for column in columns]
    global_norms = [max(value[index] for value in receivers) for index in range(3)]
    def squared(value):
        return min((sx[1] * value[0])**2, (sx[0] * value[1])**2, sx[2] * value[2])
    buckets = {}
    for index, (total, largest, squares) in enumerate(receivers):
        if total:
            tag = (rational_cell(Fraction(largest, total), 2),
                   rational_cell(Fraction(squares, total**2), 4))
            buckets.setdefault(tag, []).append(index)
    groups = []
    for tag in sorted(buckets):
        members = buckets[tag]
        summary = [max(receivers[index][coordinate] for index in members) for coordinate in range(3)]
        groups.append([*tag, *summary, members])
    per_output = [squared(value) for value in receivers]
    products = [sum(Fraction(left) * right for left, right in zip(source, column)) for column in columns]
    actual = max(map(abs, products))**2
    require(actual.denominator == 1, "unexpected noninteger output square")
    result = dict(source_norms=sx, receiver_norms=receivers, global_norms=global_norms,
                  per_output_squared=per_output, T_squared=max(per_output),
                  R_squared=squared(global_norms),
                  grouped_squared=max((squared(group[2:5]) for group in groups), default=0),
                  actual_squared=actual.numerator, groups=groups)
    t, r, grouped = result["T_squared"], result["R_squared"], result["grouped_squared"]
    require(actual <= t <= r, "receiving or max-min bound failed")
    require(r**3 <= len(source)**2 * t**3, "cube-root bound failed")
    require(t <= grouped <= 4 * t, "grouped approximation failed")
    first = rational_cell(Fraction(1, len(source)), 2)
    second = rational_cell(Fraction(1, len(source)), 4)
    require(len(groups) <= min(sum(value[0] > 0 for value in receivers), (first + 1) * (second + 1)),
            "group-count bound failed")
    return result


def check_result(source, columns, record):
    expected = oracle(source, columns)
    for key, value in expected.items():
        require(record.get(key) == value, "record differs: " + key)
    return expected


def integer_word(value):
    """Independent exact binary32 encoding for the fixed small positive sums."""
    require(type(value) is int and 0 <= value < 2**24, "small nonnegative integer required")
    if not value:
        return 0
    bits = value.bit_length()
    return ((bits + 126) << 23) | ((value << (24 - bits)) - (1 << 23))


def check_native(case):
    traces = []
    for column in case["columns"]:
        accumulator = 0
        words = []
        for left, right in zip(case["source"], column):
            accumulator += left * right
            words.append(integer_word(accumulator))
        traces.append(dict(primitives=[words], merges=[integer_word(accumulator)],
                           output_word=integer_word(accumulator)))
    require(len(case["source"]) == 64 and case["rn32_trace"] == traces, "RN32 K64 trace differs")
    return [trace["output_word"] for trace in traces]


def audit(directory):
    report = json.loads((directory / "report.json").read_text())
    require(report["status"] == "complete" and report["failures"] == [], "incomplete producer result")
    require(report["grid_fields"] == FIELDS and report["grid_counts"] == {"2": 729, "3": 19683},
            "fixed grid changed")
    grid = report["grid"]
    require(grid["path"] == "grid.ndjson", "grid path differs")
    path = directory / grid["path"]
    require(path.stat().st_size == grid["bytes"] and digest(path) == grid["sha256"], "grid bytes differ")
    counts = dict(cases=0, collapsed_strictly_larger=0, grouped_strictly_larger=0)
    histogram = {}
    with path.open() as stream:
        for dimension in (2, 3):
            vectors = [list(reversed(value)) for value in itertools.product((-1, 0, 1), repeat=dimension)]
            for first, a in enumerate(vectors):
                for second, b in enumerate(vectors):
                    for source_code, source in enumerate(vectors):
                        row = json.loads(next(stream))
                        require(len(row) == len(FIELDS) and row[:4] == [dimension, source_code, first, second],
                                "case order or fixed index differs")
                        expected = check_result(source, [a, b], dict(zip(FIELDS, row)))
                        counts["cases"] += 1
                        counts["collapsed_strictly_larger"] += expected["R_squared"] > expected["T_squared"]
                        counts["grouped_strictly_larger"] += expected["grouped_squared"] > expected["T_squared"]
                        size = str(len(expected["groups"]))
                        histogram[size] = histogram.get(size, 0) + 1
        require(stream.read() == "", "unexpected extra grid cases")
    require(len(report["collisions"]) == 8, "collision family changed")
    native_words, collision_results = [], []
    for index, u in enumerate((1, 2, 4, 8)):
        pair = report["collisions"][2 * index:2 * index + 2]
        dimension = u**3
        source = [1] * u + [0] * (dimension - u)
        for expanded, case in enumerate(pair):
            second = ([u] * u + [0] * (dimension - u)) if expanded else [u] + [0] * (dimension - 1)
            columns = [[1] * dimension, second]
            require(case["u"] == u and case["expanded"] == bool(expanded)
                    and case["source"] == source and case["columns"] == columns, "collision definition differs")
            check_result(source, columns, case)
            require(case["global_norms"] == [u**3, u, u**3], "collision descriptor differs")
            require(case["actual_squared"] == (u**4 if expanded else u**2), "actual collision effect differs")
            require(case["R_squared"] == u**4, "collapsed witness bound differs")
            if not expanded:
                require(case["T_squared"] == u**2, "sharp old envelope differs")
            if u == 4:
                native_words.append(check_native(case))
            else:
                require("rn32_trace" not in case, "unplanned native family")
        require(pair[0]["source_norms"] == pair[1]["source_norms"]
                and pair[0]["global_norms"] == pair[1]["global_norms"], "information collision failed")
        collision_results.append(dict(u=u, K=dimension, descriptor=pair[0]["global_norms"],
                                      old_actual_squared=pair[0]["actual_squared"],
                                      new_actual_squared=pair[1]["actual_squared"],
                                      old_T_squared=pair[0]["T_squared"], R_squared=u**4))
    bank = report["redundant_bank"]
    source = [1] * 4 + [0] * 60
    columns = [[int(index == position % 64) for index in range(64)] for position in range(128)]
    require(bank["K"] == 64 and bank["p"] == 128 and bank["source"] == source
            and bank["columns"] == columns, "fixed bank differs")
    check_result(source, columns, bank)
    require(len(bank["groups"]) == 1 and bank["T_squared"] == bank["grouped_squared"] == 1,
            "redundant-bank prediction failed")
    return dict(status="complete", oracle="independent integers/Fractions; no producer imports",
                grid=counts, group_histogram=histogram, collisions=collision_results,
                rn32_output_words=native_words, bank=dict(K=64, p=128, groups=1,
                                                         T_squared=1, grouped_squared=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    report = json.loads((directory / "report.json").read_text())
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    require(report["provenance"]["experiments"] == dict(commit=commit, dirty=False), "source revision differs")
    for name, expected in report["provenance"]["source_sha256"].items():
        require(Path(name).name == name and digest(ROOT / "scripts" / name) == expected, "source hash differs")
    result = audit(directory)
    (directory / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

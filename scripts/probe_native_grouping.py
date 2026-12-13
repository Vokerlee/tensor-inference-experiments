"""Frozen finite-format restriction and source-derived grouping evidence."""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import platform
import struct
import subprocess

from audit_continuation_summary import round_significand
from native_grouping import choices, family, kernel, observer, plan, quantize

ROOT = Path(__file__).resolve().parents[1]
ALPHABET = tuple(map(Fraction, (-7, -6, -1))) + (Fraction(-1, 2), Fraction(0), Fraction(1, 2),
                                             Fraction(1), Fraction(6), Fraction(7))
FILES = (
    "scripts/native_grouping.py", "scripts/probe_native_grouping.py",
    "scripts/audit_native_grouping.py", "scripts/audit_continuation_summary.py",
    "scripts/packet_grouping.py", "scripts/research_log_capsule.py",
    "tests/test_native_grouping.py", ".github/workflows/native-grouping.yml",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fp32(value):
    value = Fraction(value)
    require(not value or Fraction(1, 1 << 126) <= abs(value) <= (2 - Fraction(1, 1 << 23)) * (1 << 127),
            "outside the declared normal finite FP32 domain")
    rounded = round_significand(value, 24)
    require(not rounded or Fraction(1, 1 << 126) <= abs(rounded) < 1 << 128,
            "rounded value left the normal finite FP32 domain")
    return rounded


def encode(value):
    if isinstance(value, Fraction):
        return [value.numerator, value.denominator]
    if isinstance(value, dict):
        return {key: encode(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [encode(item) for item in value]
    return value


def bits(value):
    require(fp32(value) == value, "bit serialization needs an exact FP32 value")
    return int.from_bytes(struct.pack(">f", float(value)), "big")


def quant_record(values):
    scale, codes, reconstructed = quantize(values)
    quotients = tuple(fp32(value / scale) for value in values)
    require(all(a == b / scale for a, b in zip(quotients, values, strict=True))
            and tuple(round(value) for value in quotients) == codes,
            "table division/nearest-code graph changed")
    errors = tuple(abs(x - y) for x, y in zip(values, reconstructed, strict=True))
    for value in (*values, scale, *reconstructed, *errors):
        require(fp32(value) == value, "table intermediate is not FP32-exact")
    require(all(round_significand(value, 8) == value for value in values), "source is not BF16")
    return dict(source=values, scale=scale, quotients=quotients, codes=codes,
                reconstructed=reconstructed, errors=errors)


def restriction_table():
    rows = []
    lookup = {}
    for length in range(1, 5):
        for indices in product(range(len(ALPHABET)), repeat=length):
            item = quant_record(tuple(ALPHABET[i] for i in indices))
            item["indices"] = indices
            lookup[indices] = item
            rows.append(item)
    digest = sha256()
    histogram = Counter()
    comparisons = coordinates = 0
    for parent in rows:
        indices = parent["indices"]
        for start in range(len(indices)):
            for end in range(start + 1, len(indices) + 1):
                child = lookup[indices[start:end]]
                slack = min(a - b for a, b in zip(parent["errors"][start:end], child["errors"], strict=True))
                require(slack >= 0, "covering-grid restriction increased error")
                row = [list(indices), start, end, encode(slack)]
                digest.update((json.dumps(row, separators=(",", ":")) + "\n").encode())
                histogram[str(slack)] += 1
                comparisons += 1
                coordinates += end - start
    return rows, dict(comparisons=comparisons, retained_coordinates=coordinates,
                      row_sha256=digest.hexdigest(),
                      minimum_slack_histogram=dict(sorted(histogram.items(), key=lambda x: Fraction(x[0]))))


def squared_norm(values):
    trace = [Fraction(0)]
    for value in values:
        trace.append(fp32(trace[-1] + fp32(value * value)))
    return trace


def ordinary(values, native, inherited=False):
    values = tuple(map(Fraction, values))
    rounding = fp32 if native else Fraction
    scale = Fraction(1) if inherited else rounding(max(map(abs, values)) / 7)
    quotients = tuple(rounding(value / scale) for value in values)
    codes = tuple(round(value) for value in quotients)
    reconstructed = tuple(rounding(code * scale) for code in codes)
    errors = tuple(abs(rounding(x - y)) for x, y in zip(values, reconstructed, strict=True))
    result = dict(source=values, scale=scale, quotients=quotients, codes=codes,
                  reconstructed=reconstructed, errors=errors,
                  accepted=max(errors) <= Fraction(1, 8))
    if native:
        result["bits"] = dict(scale=bits(scale), quotients=[bits(v) for v in quotients],
                              reconstructed=[bits(v) for v in reconstructed], errors=[bits(v) for v in errors])
    return result


def controls():
    relative = []
    for values in ((Fraction(7), Fraction(7), Fraction(1, 2)),
                   (Fraction(7), Fraction(1, 2))):
        item = quant_record(values)
        source_norm = squared_norm(values)
        error_norm = squared_norm(tuple(x - y for x, y in zip(values, item["reconstructed"], strict=True)))
        item.update(source_squared_norm=source_norm, error_squared_norm=error_norm,
                    accepted=error_norm[-1] <= fp32(source_norm[-1] / 256))
        relative.append(item)
    require([item["accepted"] for item in relative] == [True, False], "relative counter disappeared")
    ideal = [ordinary(values, False) for values in ((7, 6, 1), (6, 1))]
    native = [ordinary(values, True) for values in ((7, 6, 1), (6, 1))]
    inherited = ordinary((6, 1), True, inherited=True)
    require([item["accepted"] for item in ideal] == [True, False], "ideal absmax counter failed")
    require([item["accepted"] for item in native] == [True, False] and inherited["accepted"],
            "native absmax/inheritance control failed")
    return dict(relative=relative, ideal_absmax=ideal, native_absmax=native, inherited=inherited)


def native_families():
    kernels = {}
    rows = []
    planned_packets = 0
    configurations = (("full", False, "free"), ("underfilled", True, "free"),
                      ("aligned4", False, "four"), ("aligned24", False, "both"))
    for size in range(1, 33):
        source = family(size)
        reference = Fraction(128 * sum(source))
        histories = [observer(source, initial) for initial in (64, Fraction(129, 2))]
        require(histories[0][1:] == histories[1][1:], "observer did not join")
        fields = []
        plans = []
        for name, underfilled, alignment in configurations:
            for initial_index, history in enumerate(histories):
                options = choices(source, history, underfill=underfilled, alignment=alignment)
                endpoints = [i + max(length for length, _ in row) for i, row in enumerate(options)]
                if underfilled:
                    require(endpoints == sorted(endpoints), "underfilled endpoint map is not monotone")
                field_index = len(fields)
                fields.append(dict(name=name, initial_index=initial_index, choices=options, endpoints=endpoints))
                for policy in (("greedy", "optimal", "lookahead") if name == "full" else ("greedy",)):
                    packets = []
                    combined = [Fraction(0)]
                    for start, valid, capacity in plan(options, policy):
                        units = source[start:start + valid]
                        key = str(capacity) + ":" + ",".join(map(str, units))
                        if key not in kernels:
                            kernels[key] = kernel(capacity, units)
                        item = kernels[key]
                        expected = tuple(Fraction(v) for v in units for _ in range(128))
                        expected += (Fraction(0),) * (128 * (capacity - valid))
                        require(item["reconstructed"] == expected, "issued packet changed source values")
                        combined.append(fp32(combined[-1] + item["partial"]))
                        packets.append([start, valid, capacity, key])
                    count = len(packets)
                    if name == "full" and policy == "greedy":
                        expected_count = 2 * size + 1 if initial_index == 0 else size + 1
                    elif name == "aligned4":
                        expected_count = 2 * size + 1
                    elif name == "aligned24":
                        expected_count = 2 * size + 1 + initial_index
                    else:
                        expected_count = size + 1
                    require(count == expected_count and combined[-1] == reference, "plan/result control failed")
                    planned_packets += count
                    plans.append(dict(field_index=field_index, policy=policy, packets=packets,
                                      vector_add_trace=combined, final=combined[-1], lhs_payload_bytes=256 * count))
        first, second = fields[0]["choices"], fields[1]["choices"]
        require(first[0] != second[0] and first[1:] == second[1:], "full eligibility discrepancy is not local")
        for start, options in enumerate(first):
            if (4, 4) in options:
                require(all((2, 2) in first[i] for i in range(start, start + 3)), "safe options are not nested")
        require(reference <= 1056768 < 1 << 24, "positive integer FP32 admission failed")
        rows.append(dict(m=size, units=source, observer_histories=histories, reference=reference,
                         fields=fields, plans=plans))
    return rows, kernels, planned_packets


def run(output):
    output = output.resolve()
    output.relative_to(ROOT / "results")
    command = ["git", "-c", "index.threads=1", "-c", "core.preloadIndex=false", "status", "--porcelain"]
    require(not subprocess.check_output(command, cwd=ROOT), "commit source before evidence")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(status="running", python=platform.python_version(),
                  revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  sources={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES},
                  claims=dict(general_proof_executed=False, novelty=False, neural_quality=False,
                              target_energy=False, target_cycles=False, device_implementation=False))
    try:
        table, comparisons = restriction_table()
        families, kernels, packets = native_families()
        pieces = {"tuples.json": dict(alphabet=ALPHABET, rows=table), "restriction.json": comparisons,
                  "controls.json": controls(), "families.json": families, "kernels.json": kernels}
        for name, value in pieces.items():
            (output / name).write_text(json.dumps(encode(value), separators=(",", ":")) + "\n")
        report.update(status="complete", counts=dict(tuples=len(table), subwindows=comparisons["comparisons"],
                      retained_coordinates=comparisons["retained_coordinates"], families=len(families),
                      plans=sum(len(row["plans"]) for row in families), planned_packets=packets,
                      unique_kernels=len(kernels), native_steps=sum(item["physical_coordinates"] for item in kernels.values())))
    except Exception as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        report["files"] = {p.name: dict(bytes=p.stat().st_size, sha256=sha256(p.read_bytes()).hexdigest())
                           for p in sorted(output.glob("*.json")) if p.name != "report.json"}
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)

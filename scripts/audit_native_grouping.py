"""Independent codebook/FP32-bit audit; no producer or numerical-helper imports."""

import argparse
from collections import Counter
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import struct
import subprocess

ROOT = Path(__file__).resolve().parents[1]
ALPHABET = tuple(Fraction(v) for v in (-7, -6, -1)) + (Fraction(-1, 2), Fraction(0),
            Fraction(1, 2), Fraction(1), Fraction(6), Fraction(7))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rat(value):
    return Fraction(*value) if isinstance(value, list) else Fraction(value)


def pair(value):
    return [value.numerator, value.denominator]


def power(exponent):
    return Fraction(2 ** exponent) if exponent >= 0 else Fraction(1, 2 ** -exponent)


def decode_fp32(word):
    sign, exponent, fraction = word >> 31, (word >> 23) & 255, word & ((1 << 23) - 1)
    if exponent == 0 and fraction == 0:
        return Fraction(0)
    require(0 < exponent < 255, "outside the normal finite FP32 audit domain")
    return (-1 if sign else 1) * ((1 << 23) + fraction) * power(exponent - 150)


def fp32_bits(value):
    value = Fraction(value)
    if not value:
        return 0
    magnitude = abs(value)
    require(power(-126) <= magnitude <= (2 - power(-23)) * power(127), "FP32 range not admitted")
    estimate = int.from_bytes(struct.pack(">f", float(magnitude)), "big")
    candidates = (estimate - 1, estimate, estimate + 1)
    nearest = min(candidates, key=lambda word: (abs(magnitude - decode_fp32(word)), word & 1))
    require(nearest == estimate, "host estimate is not the exact nearest-even FP32 neighbor")
    return estimate | ((1 << 31) if value < 0 else 0)


def fp32(value):
    return decode_fp32(fp32_bits(value))


def integer_quantization(values, scale=None):
    if scale is None:
        maximum = max(map(abs, values))
        scale = Fraction(1) if not maximum else next(
            power(exponent) for exponent in range(-4, 6) if 7 * power(exponent) >= maximum)
    require(scale > 0 and all(abs(v) <= 7 * scale for v in values), "INT4 range not admitted")
    codes = tuple(min(range(-7, 8), key=lambda code: (abs(value - code * scale), code % 2))
                  for value in values)
    reconstructed = tuple(code * scale for code in codes)
    return scale, codes, reconstructed


def audit_quant(item, values):
    scale, codes, reconstructed = integer_quantization(values)
    quotients = tuple(fp32(value / scale) for value in values)
    errors = tuple(abs(x - y) for x, y in zip(values, reconstructed, strict=True))
    require(tuple(map(rat, item["source"])) == values and rat(item["scale"]) == scale,
            "tuple source or covering scale changed")
    require(tuple(item["codes"]) == codes and tuple(map(rat, item["reconstructed"])) == reconstructed
            and tuple(map(rat, item["errors"])) == errors
            and tuple(map(rat, item["quotients"])) == quotients, "tuple numerical graph changed")
    for value in (*values, scale, *quotients, *reconstructed, *errors):
        require(fp32(value) == value, "tuple intermediate is not FP32-exact")
    require(all(fp32_bits(value) & 65535 == 0 for value in values), "tuple source is not exact BF16")
    return errors


def audit_tuples(data, restriction):
    require(tuple(map(rat, data["alphabet"])) == ALPHABET and len(data["rows"]) == 7380,
            "tuple coverage changed")
    lookup = {}
    cursor = 0
    for size in range(1, 5):
        for indices in product(range(9), repeat=size):
            item = data["rows"][cursor]
            require(tuple(item["indices"]) == indices, "tuple order or identity changed")
            values = tuple(ALPHABET[index] for index in indices)
            lookup[indices] = audit_quant(item, values)
            cursor += 1
    digest, histogram = sha256(), Counter()
    comparisons = coordinates = 0
    for indices, parent in lookup.items():
        for start in range(len(indices)):
            for end in range(start + 1, len(indices) + 1):
                child = lookup[indices[start:end]]
                slack = min(a - b for a, b in zip(parent[start:end], child, strict=True))
                require(slack >= 0, "restriction increased absolute error")
                row = [list(indices), start, end, pair(slack)]
                digest.update((json.dumps(row, separators=(",", ":")) + "\n").encode())
                histogram[str(slack)] += 1
                comparisons += 1
                coordinates += end - start
    expected = dict(comparisons=comparisons, retained_coordinates=coordinates,
                    row_sha256=digest.hexdigest(),
                    minimum_slack_histogram=dict(sorted(histogram.items(), key=lambda x: Fraction(x[0]))))
    require(restriction == expected and comparisons == 70236, "restriction coverage/hash changed")


def norm_trace(values):
    trace = [Fraction(0)]
    for value in values:
        trace.append(fp32(trace[-1] + fp32(value * value)))
    return trace


def audit_controls(data):
    require(len(data["relative"]) == 2, "relative pair missing")
    for index, values in enumerate(((Fraction(7), Fraction(7), Fraction(1, 2)),
                                    (Fraction(7), Fraction(1, 2)))):
        item = data["relative"][index]
        audit_quant(item, values)
        reconstructed = tuple(map(rat, item["reconstructed"]))
        source_norm = norm_trace(values)
        error_norm = norm_trace(tuple(x - y for x, y in zip(values, reconstructed, strict=True)))
        accepted = error_norm[-1] <= fp32(source_norm[-1] / 256)
        require(list(map(rat, item["source_squared_norm"])) == source_norm
                and list(map(rat, item["error_squared_norm"])) == error_norm
                and item["accepted"] == accepted == (index == 0), "relative acceptance changed")
    for name, native in (("ideal_absmax", False), ("native_absmax", True), ("inherited", True)):
        records = [data[name]] if name == "inherited" else data[name]
        require(len(records) == (1 if name == "inherited" else 2), "absmax control incomplete")
        for index, item in enumerate(records):
            values = tuple(map(Fraction, (6, 1) if name == "inherited" or index else (7, 6, 1)))
            rounding = fp32 if native else Fraction
            scale = Fraction(1) if name == "inherited" else rounding(max(values) / 7)
            quotients = tuple(rounding(value / scale) for value in values)
            codes = tuple(min(range(-7, 8), key=lambda code: (abs(q - code), code % 2)) for q in quotients)
            reconstructed = tuple(rounding(code * scale) for code in codes)
            errors = tuple(abs(rounding(x - y)) for x, y in zip(values, reconstructed, strict=True))
            require(tuple(map(rat, item["source"])) == values and rat(item["scale"]) == scale
                    and tuple(map(rat, item["quotients"])) == quotients
                    and tuple(item["codes"]) == codes
                    and tuple(map(rat, item["reconstructed"])) == reconstructed
                    and tuple(map(rat, item["errors"])) == errors
                    and item["accepted"] == (max(errors) <= Fraction(1, 8))
                    and item["accepted"] == (name == "inherited" or index == 0), "absmax graph changed")
            if native:
                expected_bits = dict(scale=fp32_bits(scale), quotients=[fp32_bits(v) for v in quotients],
                                     reconstructed=[fp32_bits(v) for v in reconstructed],
                                     errors=[fp32_bits(v) for v in errors])
                require(item["bits"] == expected_bits, "stored FP32 words changed")


def fp8_codebook():
    result = {0: Fraction(0)}
    for mantissa in range(1, 8):
        result[mantissa] = mantissa * power(-9)
    for exponent in range(1, 16):
        for mantissa in range(8 if exponent < 15 else 7):
            result[(exponent << 3) | mantissa] = Fraction(8 + mantissa, 8) * power(exponent - 7)
    return result


def audit_kernel(item):
    capacity, units = item["capacity"], item["units"]
    require(capacity in (1, 2, 4) and 1 <= len(units) <= capacity
            and all(type(value) is int and value in (1, 64) for value in units), "invalid kernel source")
    values = tuple(Fraction(value) for value in units for _ in range(128))
    values += (Fraction(0),) * (128 * (capacity - len(units)))
    if capacity == 4:
        scale, codes, reconstructed = integer_quantization(values)
        trace = [0]
        for code in codes:
            trace.append(trace[-1] + code)
        require(all(abs(value) < 1 << 31 for value in trace), "integer accumulator overflow")
        partial = fp32(fp32(trace[-1]) * scale)
        observed_trace = item["accumulator"]
    else:
        scale = Fraction(1)
        if capacity == 1:
            codes = tuple(fp32_bits(value) >> 16 for value in values)
            reconstructed = tuple(decode_fp32(code << 16) for code in codes)
        else:
            book = fp8_codebook()
            codes = tuple(min(book, key=lambda code: (abs(value - book[code]), code & 1)) for value in values)
            reconstructed = tuple(book[code] for code in codes)
        trace = [Fraction(0)]
        for value in reconstructed:
            trace.append(fp32(trace[-1] + fp32(value * 1)))
        partial = trace[-1]
        observed_trace = list(map(rat, item["accumulator"]))
    require(rat(item["scale"]) == scale and tuple(item["codes"]) == codes
            and tuple(map(rat, item["reconstructed"])) == reconstructed == values
            and observed_trace == trace and rat(item["partial"]) == partial,
            "physical packet arithmetic changed")
    require(item["accumulator_kind"] == ("int32" if capacity == 4 else "fp32")
            and item["physical_coordinates"] == 128 * capacity
            and item["valid_coordinates"] == 128 * len(units)
            and item["payload_bytes"] == 256 and item["identical_rhs_columns"] == 128,
            "physical packet ledger changed")
    return partial


def reconstructed_choices(source, states, underfilled, alignment):
    result = []
    for start in range(len(source)):
        row = []
        for capacity in (1, 2, 4):
            if capacity == 4 and alignment != "free" and start % 4:
                continue
            if capacity == 2 and alignment == "both" and start % 2:
                continue
            lengths = range(1, capacity + 1) if underfilled else (capacity,)
            for valid in lengths:
                if start + valid > len(source):
                    continue
                window = tuple(Fraction(value) for value in source[start:start + valid])
                if capacity == 2 and states[start] > 64:
                    continue
                if capacity == 4:
                    _, _, decoded = integer_quantization(window)
                    if any(abs(x - y) > Fraction(1, 4) for x, y in zip(window, decoded, strict=True)):
                        continue
                row.append([valid, capacity])
        result.append(sorted(row))
    return result


def audit_families(rows, kernels, partials):
    require(len(rows) == 32, "source family coverage incomplete")
    configurations = (("full", False, "free"), ("underfilled", True, "free"),
                      ("aligned4", False, "four"), ("aligned24", False, "both"))
    referenced = set()
    total_plans = total_packets = 0
    for size, item in enumerate(rows, start=1):
        source = [64]
        for block in range(size):
            source.extend([1 if block % 2 == 0 else 64] * 4)
        require(item["m"] == size and item["units"] == source, "native source identity changed")
        histories = [[initial, *map(Fraction, source)] for initial in (Fraction(64), Fraction(129, 2))]
        require([[rat(v) for v in row] for row in item["observer_histories"]] == histories,
                "logical observer history changed")
        require(histories[0][1:] == histories[1][1:], "observer join premise failed")
        require(all(fp32_bits(v) & 65535 == 0 for row in histories for v in row), "observer not exact BF16")
        reference = Fraction(128 * sum(source))
        require(rat(item["reference"]) == reference <= 1056768 < 1 << 24,
                "reference or FP32 exact-integer admission changed")
        require(len(item["fields"]) == 8, "field/configuration pair missing")
        all_options = []
        for configuration_index, (name, underfilled, alignment) in enumerate(configurations):
            for initial_index, history in enumerate(histories):
                field = item["fields"][2 * configuration_index + initial_index]
                expected = reconstructed_choices(source, history, underfilled, alignment)
                endpoints = [i + max(row)[0] for i, row in enumerate(expected)]
                require(field == dict(name=name, initial_index=initial_index, choices=expected, endpoints=endpoints),
                        "source-derived eligibility or field metadata changed")
                if underfilled:
                    require(endpoints == sorted(endpoints), "underfilled endpoint map not monotone")
                all_options.append(expected)
        first, second = all_options[:2]
        require([i for i in range(len(source)) if first[i] != second[i]] == [0],
                "full-only discrepancy is not localized")
        for start, row in enumerate(first):
            if [4, 4] in row:
                require(all([2, 2] in first[j] for j in range(start, start + 3)), "safe nesting failed")
        expected_ids = [(field_index, policy) for field_index, field in enumerate(item["fields"])
                        for policy in (("greedy", "optimal", "lookahead") if field["name"] == "full"
                                       else ("greedy",))]
        require(len(item["plans"]) == len(expected_ids) == 12, "plan coverage incomplete")
        for result, (field_index, policy) in zip(item["plans"], expected_ids, strict=True):
            require(result["field_index"] == field_index and result["policy"] == policy,
                    "plan identity or order changed")
            options = all_options[field_index]
            cursor = 0
            combined = [Fraction(0)]
            for packet in result["packets"]:
                require(isinstance(packet, list) and len(packet) == 4, "invalid packet record")
                start, valid, capacity, key = packet
                require(start == cursor and cursor < len(source) and [valid, capacity] in options[cursor],
                        "packet does not cover the next eligible source interval")
                if policy != "optimal":
                    expected = max(options[cursor])
                    if (policy == "lookahead" and [4, 4] not in options[cursor]
                            and cursor + 1 < len(source) and [4, 4] in options[cursor + 1]):
                        expected = [1, 1]
                    require([valid, capacity] == expected, "greedy/lookahead policy changed")
                units = source[start:start + valid]
                expected_key = str(capacity) + ":" + ",".join(map(str, units))
                require(key == expected_key and key in kernels
                        and kernels[key]["capacity"] == capacity and kernels[key]["units"] == units,
                        "packet/kernel source binding changed")
                combined.append(fp32(combined[-1] + partials[key]))
                referenced.add(key)
                cursor += valid
            require(cursor == len(source), "source not fully covered")
            count = len(result["packets"])
            name, initial_index = item["fields"][field_index]["name"], item["fields"][field_index]["initial_index"]
            if name == "full" and policy == "greedy":
                expected_count = 2 * size + 1 if initial_index == 0 else size + 1
            elif name == "aligned4":
                expected_count = 2 * size + 1
            elif name == "aligned24":
                expected_count = 2 * size + 1 + initial_index
            else:
                expected_count = size + 1
            require(count == expected_count and rat(result["final"]) == combined[-1] == reference
                    and list(map(rat, result["vector_add_trace"])) == combined
                    and result["lhs_payload_bytes"] == 256 * count, "count, result or named payload changed")
            if policy == "optimal":
                require(count == (len(source) + 3) // 4, "optimal plan misses the maximum-length lower bound")
            total_plans += 1
            total_packets += count
    require(referenced == set(kernels), "missing or unreferenced physical kernel")
    return total_plans, total_packets


def rejected(function, value):
    try:
        function(value)
    except ValueError:
        return
    raise ValueError("corrupted evidence was accepted")


def run(folder):
    report = json.loads((folder / "report.json").read_text())
    require(report["status"] == "complete", "producer incomplete")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    require(report["revision"] == revision, "source revision changed")
    for name, digest in report["sources"].items():
        require(sha256((ROOT / name).read_bytes()).hexdigest() == digest, "source file changed")
    for name, metadata in report["files"].items():
        data = (folder / name).read_bytes()
        require(len(data) == metadata["bytes"] and sha256(data).hexdigest() == metadata["sha256"],
                "evidence bytes changed")
    read = lambda name: json.loads((folder / name).read_text())
    tuples, restriction = read("tuples.json"), read("restriction.json")
    audit_tuples(tuples, restriction)
    controls = read("controls.json")
    audit_controls(controls)
    kernels = read("kernels.json")
    partials = {name: audit_kernel(item) for name, item in kernels.items()}
    families = read("families.json")
    plans, packets = audit_families(families, kernels, partials)
    rejected(lambda data: audit_tuples(data, restriction), {**tuples, "rows": tuples["rows"][:-1]})
    key = next(iter(kernels))
    corrupt_kernel = deepcopy(kernels[key])
    corrupt_kernel["partial"][0] += 1
    rejected(audit_kernel, corrupt_kernel)
    corrupt_family = deepcopy(families[0])
    corrupt_family["observer_histories"][0][1][0] += 1
    rejected(lambda data: audit_families(data, kernels, partials), [corrupt_family, *families[1:]])
    corrupt_control = deepcopy(controls)
    corrupt_control["relative"][0]["accepted"] = False
    rejected(audit_controls, corrupt_control)
    counts = dict(tuples=len(tuples["rows"]), subwindows=restriction["comparisons"],
                  retained_coordinates=restriction["retained_coordinates"], families=len(families),
                  plans=plans, planned_packets=packets, unique_kernels=len(kernels),
                  native_steps=sum(item["physical_coordinates"] for item in kernels.values()))
    require(report["counts"] == counts, "producer coverage metadata changed")
    result = dict(status="passed", revision=revision, producer_imported=False, helper_imported=False,
                  oracle_imported=False, counts=counts, expected_rejections=4,
                  fp32_method="stored bits and exact adjacent-neighbor comparison",
                  int4_method="finite 15-code nearest-neighbor and explicit covering-scale enumeration",
                  general_proof_executed=False, device_implementation=False, target_energy=False)
    (folder / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder.resolve())

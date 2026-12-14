"""Independent rational/bitfield audit; imports no packing or producer module."""

import argparse
import base64
from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path


SPECS = (
    ("e4_pair128", "e4m3fn", 2, 128, 3, 3, 12, False, "hadamard", True, False),
    ("e5_pair128_shared", "e5m2", 2, 128, 3, 3, 12, True, "shared", True, False),
    ("e4_triple85", "e4m3fn", 3, 85, 1, 1, 8, False, "hadamard", True, False),
    ("e5_triple85", "e5m2", 3, 85, 1, 1, 8, True, "hadamard", True, False),
    ("e4_pair32_w4a4", "e4m3fn", 2, 32, 7, 7, 12, False, "hadamard", True, False),
    ("e4_sparse128", "e4m3fn", 2, 128, 3, 7, 9, False, "sparse", True, False),
    ("e4_accumulator_loss", "e4m3fn", 2, 128, 3, 7, 13, False, "loss", False, True),
    ("e4_triple85_ftz", "e4m3fn", 3, 85, 1, 1, 8, True, "hadamard", False, True),
    ("e5_six7", "e5m2", 6, 7, 1, 1, 4, True, "hadamard", True, False),
    ("e4_six7", "e4m3fn", 6, 7, 1, 1, 4, False, "hadamard", False, False),
)
FIELDS = ("name", "format_name", "jobs", "length", "activation_bound", "weight_bound",
          "base_bits", "ftz", "kind", "expected_admit", "unchecked_negative")
EXPECTED = {row[0]: dict(zip(FIELDS, row)) for row in SPECS}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def power(exponent):
    return Fraction(1 << exponent, 1) if exponent >= 0 else Fraction(1, 1 << -exponent)


def fp8(word, name, ftz=False):
    bits, bias = (3, 7) if name == "e4m3fn" else (2, 15)
    exponent = (word & 127) >> bits
    fraction = word & ((1 << bits) - 1)
    if (name == "e4m3fn" and (word & 127) == 127) or (name == "e5m2" and exponent == 31):
        return None
    if exponent == 0:
        numerator = 0 if ftz else fraction
        shift = 1 - bias - bits
    else:
        numerator, shift = (1 << bits) | fraction, exponent - bias - bits
    return (-1 if word >> 7 else 1) * numerator * power(shift)


def fp32(word):
    require(type(word) is int and 0 <= word < 2**32, "Invalid FP32 word")
    exponent, fraction = (word >> 23) & 255, word & ((1 << 23) - 1)
    require(exponent != 255, "Nonfinite FP32 result")
    numerator = fraction if exponent == 0 else (1 << 23) | fraction
    return (-1 if word >> 31 else 1) * numerator * power(-149 if exponent == 0 else exponent - 150)


def rn_integer(numerator):
    magnitude = abs(numerator)
    step = 1 << max(0, magnitude.bit_length() - 24)
    quotient, remainder = divmod(magnitude, step)
    if 2 * remainder > step or (2 * remainder == step and quotient & 1):
        quotient += 1
    return (-1 if numerator < 0 else 1) * quotient * step


def original(spec):
    vectors, matrices = [], []
    for job in range(spec["jobs"]):
        vector, matrix = [], []
        matrix_job = 0 if spec["kind"] == "shared" else job
        for index in range(spec["length"]):
            value = (5 * index + (job + 1) * (index**2 + 3) + (index + job) // 3)
            vector.append(value % (2 * spec["activation_bound"] + 1) - spec["activation_bound"])
            row = []
            for column in range(128):
                amplitude = 1 + (index + matrix_job) % spec["weight_bound"]
                if spec["length"] < 128 and spec["weight_bound"] > 1:
                    amplitude = 1 + (index + matrix_job + column // 32) % spec["weight_bound"]
                parity = bin(index & (column ^ ((matrix_job * 17) & 127))).count("1") % 2
                coefficient = amplitude * (1 if parity == 0 else -1)
                if spec["length"] == 7:
                    coefficient = (column + 1 + 131 * job) // 3**index % 3 - 1
                row.append(coefficient)
            matrix.append(row)
        if spec["kind"] == "sparse":
            vector = [3] * 8 + [0] * (spec["length"] - 8)
            matrix = [[7] * 128 for _ in vector]
        if spec["kind"] == "loss":
            vector = ([1] + [0] * 127) if job == 0 else [3] * 128
            matrix = ([[1] * 128] + [[0] * 128 for _ in range(127)]) if job == 0 else [[7] * 128 for _ in range(128)]
        vectors.append(vector)
        matrices.append(matrix)
    return vectors, matrices


def encoded_segment(values, shift, name):
    table = {}
    for code in range(256):
        value = fp8(code, name)
        if value is not None and value not in table:
            table[value] = code
    result = []
    for value in values:
        code = table.get(value * power(-shift))
        if code is None:
            return None
        result.append(code)
    return bytes(result)


def has_subnormal(words, name):
    limit = 8 if name == "e4m3fn" else 4
    return any(0 < (code & 127) < limit for code in words)


def audit_case(record):
    spec = EXPECTED[record["spec"]["name"]]
    require(record["spec"] == spec, "Frozen case specification changed")
    inputs, matrices = original(spec)
    require(record["inputs"] == inputs and record["weights"] == matrices, "Original codes changed")
    jobs, length, bits = spec["jobs"], spec["length"], spec["base_bits"]
    total_shift, base = (jobs - 1) * bits, 1 << bits
    left_shifts = [(total_shift - index * bits) // 2 for index in range(jobs)]
    right_shifts = [total_shift - index * bits - left_shifts[index] for index in range(jobs)]
    maxima = [max(abs(value) for row in matrix for value in row) for matrix in matrices]
    columns = [max(sum(abs(row[column]) for row in matrix) for column in range(128)) for matrix in matrices]
    source_max = [max(map(abs, vector)) for vector in inputs]
    source_l1 = [sum(map(abs, vector)) for vector in inputs]
    bounds = [min(source_max[index] * columns[index], source_l1[index] * maxima[index]) for index in range(jobs)]
    mass = sum(bound * base**index for index, bound in enumerate(bounds))
    right_parts, left_parts, static, dynamic = [], [], [], []
    for index in range(jobs):
        right = encoded_segment([value for row in matrices[index] for value in row], right_shifts[index], spec["format_name"])
        left = encoded_segment(inputs[index], left_shifts[index], spec["format_name"])
        for part, side, collection, reasons in [(right, "rhs", right_parts, static), (left, "lhs", left_parts, dynamic)]:
            if part is None:
                reasons.append(f"{side}_unrepresentable:{index}")
            else:
                collection.append(part)
                if spec["ftz"] and has_subnormal(part, spec["format_name"]):
                    reasons.append(f"{side}_flushed:{index}")
    rhs = b"".join(right_parts) + bytes((256 - jobs * length) * 128) if len(right_parts) == jobs else None
    lhs = b"".join(left_parts) + bytes(256 - jobs * length) if len(left_parts) == jobs else None
    require(record["rhs_base64"] == (base64.b64encode(rhs).decode() if rhs is not None else None), "RHS frame differs")
    require(record["lhs_base64"] == (base64.b64encode(lhs).decode() if lhs is not None else None), "LHS frame differs")
    prepared = dict(format_name=spec["format_name"], lengths=[length] * jobs, base_bits=bits, ftz=spec["ftz"],
                    lhs_shifts=left_shifts, rhs_shifts=right_shifts, weight_maxima=maxima,
                    column_l1_maxima=columns, static_refusals=static)
    require(record["prepared"] == prepared, "Prepared state differs")
    reasons = static + dynamic
    if 2 * max(bounds) >= base:
        reasons.append("digit_range")
    if mass > 2**24:
        reasons.append("fp32_mass")
    if total_shift > 126:
        reasons.append("fp32_exponent")
    guard = dict(source_maxima=source_max, source_l1=source_l1, bounds=bounds,
                 max_only_bounds=[source_max[index] * columns[index] for index in range(jobs)],
                 numerator_mass=mass, source_elements_scanned=jobs * length,
                 refusals=reasons, admitted=not reasons)
    require(record["guard"] == guard and guard["admitted"] == spec["expected_admit"], "Guard evidence differs")
    require(max(bounds) <= 2**24, "Direct integer reference lacks an exact partial-sum bound")
    for vector, matrix in zip(inputs, matrices):
        require(encoded_segment(vector, 0, spec["format_name"]) is not None, "Direct input is not native")
        require(encoded_segment([value for row in matrix for value in row], 0, spec["format_name"]) is not None,
                "Direct weights are not native")
    references = [[sum(inputs[job][index] * matrices[job][index][column] for index in range(length))
                   for column in range(128)] for job in range(jobs)]
    require(len(record["references"]) == jobs, "Missing reference job")
    for reference, integers in zip(record["references"], references):
        require(reference["integers"] == integers and len(reference["output_words"]) == 128, "Reference output truncated or changed")
        require(all(fp32(word) == integer and (integer != 0 or word == 0)
                    for word, integer in zip(reference["output_words"], integers)), "Reference FP32 words differ")
    candidate = record["candidate"]
    if not guard["admitted"] and not spec["unchecked_negative"]:
        require(candidate is None, "Refused template has an undeclared execution")
        return
    require(lhs is not None and rhs is not None, "Executed frame is not representable")
    require(candidate is not None and candidate["unchecked_negative"] == spec["unchecked_negative"], "Candidate provenance differs")
    require(len(candidate["output_words"]) == 128, "Native return truncated")
    table = [fp8(code, spec["format_name"], spec["ftz"]) for code in range(256)]
    decoded = [[] for _ in range(jobs)]
    for column, output_word in enumerate(candidate["output_words"]):
        current = 0
        for index in range(256):
            product = table[lhs[index]] * table[rhs[index * 128 + column]] * (1 << total_shift)
            require(product.denominator == 1, "A product left the declared numerator grid")
            current = rn_integer(current + rn_integer(int(product)))
        require(fp32(output_word) * (1 << total_shift) == current, "Independent FP32 trace differs")
        require(current != 0 or output_word == 0, "Unexpected signed zero")
        residual = current
        for job in range(jobs - 1):
            quotient, remainder = divmod(residual, base)
            if 2 * remainder > base or (2 * remainder == base and quotient & 1):
                quotient += 1
            decoded[job].append(residual - quotient * base)
            residual = quotient
        decoded[-1].append(residual)
    require(candidate["decoded"] == decoded, "Decoded words differ")
    agrees = decoded == references
    require(candidate["agrees_with_reference"] == agrees == guard["admitted"], "Positive/negative consequence differs")
    if spec["name"] == "e4_accumulator_loss":
        require(references[0] == [1] * 128 and decoded[0] == [0] * 128, "Low-unit loss witness failed")
    if spec["name"] == "e4_sparse128":
        require(2 * max(guard["max_only_bounds"]) >= base and 2 * max(bounds) < base,
                "L1 versus maximum-only control failed")


def reject_mutation(record, mutate):
    damaged = deepcopy(record)
    mutate(damaged)
    try:
        audit_case(damaged)
    except (ValueError, KeyError, TypeError, IndexError):
        return
    raise ValueError("An injected evidence corruption was accepted")


def validate_manifest(manifest, protocol):
    require(manifest["protocol_sha256"] == protocol, "Protocol binding differs")
    require(manifest["cases"] == list(EXPECTED) and manifest["native_shape"] == [256, 128], "Case set differs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    manifest = json.loads((args.directory / "manifest.json").read_text())
    validate_manifest(manifest, args.protocol_sha256)
    records = {name: json.loads((args.directory / (name + ".json")).read_text()) for name in EXPECTED}
    for record in records.values():
        audit_case(record)
    safe = records["e4_pair128"]
    for field in ["lhs_base64", "rhs_base64"]:
        def change_bytes(record, key=field):
            data = bytearray(base64.b64decode(record[key]))
            data[0] ^= 1
            record[key] = base64.b64encode(data).decode()
        reject_mutation(safe, change_bytes)
    reject_mutation(safe, lambda record: record["candidate"]["output_words"].__setitem__(0, record["candidate"]["output_words"][0] ^ 1))
    reject_mutation(safe, lambda record: record["guard"]["bounds"].__setitem__(0, record["guard"]["bounds"][0] - 1))
    reject_mutation(safe, lambda record: record["spec"].__setitem__("ftz", True))
    reject_mutation(records["e4_accumulator_loss"], lambda record: record["guard"].__setitem__("admitted", True))
    reject_mutation(safe, lambda record: record["references"][0]["output_words"].pop())
    damaged_manifest = deepcopy(manifest)
    damaged_manifest["cases"].pop()
    try:
        validate_manifest(damaged_manifest, args.protocol_sha256)
    except ValueError:
        pass
    else:
        raise ValueError("Missing-case corruption accepted")
    admitted = sum(record["guard"]["admitted"] for record in records.values())
    executed = sum(record["candidate"] is not None for record in records.values())
    reference_jobs = sum(len(record["references"]) for record in records.values())
    require((admitted, executed, reference_jobs) == (7, 9, 31), "Coverage totals differ")
    result = {"status": "PASSED", "cases": len(records), "admitted": admitted, "refused": len(records) - admitted,
              "unchecked_negative_executions": executed - admitted, "native_return_words": executed * 128,
              "reference_words": reference_jobs * 128, "fault_rejections": 8,
              "scope": "declared FP8/FP32 software model; no device performance or neural quality"}
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()

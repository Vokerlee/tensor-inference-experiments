"""Independent codebook-membership and whole-frame audit; no production imports."""

import argparse
import base64
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path

from audit_segmented_radix_returns import (
    EXPECTED as LEGACY_SPECS, fp8, fp32, original, power, require, rn_integer,
)


ROWS = (
    ("e4_triple_free", "e4_triple85_ftz", "e4m3fn", "free", None, True, True, False),
    ("e4_six_free", "e4_six7", "e4m3fn", "free", None, True, True, False),
    ("e4_pair_cachedraw", "e5_pair128_shared", "e4m3fn", "cached", [0, 0], True, True, False),
    ("e4_triple_cachedraw", "e4_triple85_ftz", "e4m3fn", "cached", [0, 0, 0], False, False, False),
    ("e4_precision_loss", "e4_accumulator_loss", "e4m3fn", "free", None, True, False, True),
    ("e4_cached_invalid", "e5_pair128_shared", "e4m3fn", "cached", [7, 0], False, False, False),
    ("e4_pair_normal", "e4_pair32_w4a4", "e4m3fn", "normal_int4", None, True, True, False),
    ("e5_six_normal", "e5_six7", "e5m2", "normal_int4", None, True, True, False),
    ("e4_int5_free", "int5", "e4m3fn", "free", None, True, True, False),
    ("e5_int5_free", "int5", "e5m2", "free", None, False, False, False),
    ("e4_sparse_normal", "e4_sparse128", "e4m3fn", "normal_int4", None, True, True, False),
)
KEYS = ("name", "origin", "format_name", "mode", "cached_rhs", "expected_placement", "expected_admit", "unchecked_negative")
SPECS = {row[0]: dict(zip(KEYS, row)) for row in ROWS}
DOMAINS = {
    "ternary": [-1, 0, 1], "int3": list(range(-3, 4)), "int4": list(range(-7, 8)),
    "int5": list(range(-15, 16)), "powermix": [0, 2, 8, 64], "top": [0, 7, 448],
    "oddwide": [0, 31], "large": [0, 1 << 24, 7 << 24],
    "excessive_span": [0, 1, 1 << 48], "signed_sparse": [-8, 0, 16, 128],
}


@lru_cache(maxsize=None)
def native_book(name, ftz):
    return {value for code in range(256) if (value := fp8(code, name, ftz)) is not None}


@lru_cache(maxsize=None)
def shifts(values, name, ftz):
    return frozenset(shift for shift in range(-48, 49)
                     if all(value * power(-shift) in native_book(name, ftz) for value in values))


def interval(valid):
    if not valid:
        return None
    low, high = min(valid), max(valid)
    require(valid == set(range(low, high + 1)), "Exact shift set is unexpectedly disconnected")
    return {"lower": low, "upper": high}


def check_intervals(payload):
    expected = []
    for name, values in DOMAINS.items():
        for format_name in ("e4m3fn", "e5m2"):
            for ftz in (False, True):
                expected.append({"name": name, "values": values, "format_name": format_name,
                                 "ftz": ftz, "interval": interval(shifts(tuple(values), format_name, ftz))})
    require(payload == {"domains": expected, "zero_only": "explicitly_rejected"}, "Interval oracle differs")


def data_for(spec):
    if spec["origin"] == "int5":
        source = dict(jobs=2, length=8, activation_bound=15, weight_bound=15, base_bits=12, kind="hadamard")
    else:
        source = {key: LEGACY_SPECS[spec["origin"]][key] for key in
                  ["jobs", "length", "activation_bound", "weight_bound", "base_bits", "kind"]}
    inputs, matrices = original(source)
    if spec["origin"] == "int5":
        for vector, matrix in zip(inputs, matrices):
            vector[0] = 15
            matrix[0] = [15] * 128
    return inputs, matrices, source


def encoded(values, shift, format_name):
    codes = {}
    for code in range(256):
        value = fp8(code, format_name)
        if value is not None and value not in codes:
            codes[value] = code
    result = []
    for value in values:
        found = codes.get(value * power(-shift))
        if found is None:
            return None
        result.append(found)
    return bytes(result)


def bf16_word(value):
    if value == 0:
        return 0
    magnitude = abs(value)
    exponent = magnitude.bit_length() - 1
    require(exponent <= 7, "The finite baseline encoder only covers small integer codes")
    return ((value < 0) << 15) | ((exponent + 127) << 7) | ((magnitude - (1 << exponent)) << (7 - exponent))


def baseline_bytes(vector, matrix, format_name):
    def half(values):
        return b"".join(bf16_word(value).to_bytes(2, "little") for value in values)
    bf_left = half(vector) + bytes((128 - len(vector)) * 2)
    bf_right = half(value for row in matrix for value in row) + bytes((128 - len(matrix)) * 128 * 2)
    left = encoded(vector, 0, format_name)
    right = encoded([value for row in matrix for value in row], 0, format_name)
    fp = None if left is None or right is None else (left + bytes(256 - len(vector)), right + bytes((256 - len(matrix)) * 128))
    return (bf_left, bf_right), fp


def b64(data):
    return base64.b64encode(data).decode() if data is not None else None


def placement_oracle(source_domains, weight_domains, spec, bits):
    names = spec["format_name"]
    sources = [shifts(tuple(domain), names, True) for domain in source_domains]
    weights = [shifts(tuple(domain), names, True) for domain in weight_domains]
    result = dict(format_name=names, ftz=True, base_bits=bits,
                  source_intervals=[interval(valid) for valid in sources],
                  weight_intervals=[interval(valid) for valid in weights],
                  offset_interval=None, common_shift=None, lhs_shifts=[], rhs_shifts=[], refusal=None, feasible=False)
    if any(not valid for valid in sources):
        result["refusal"] = "source_domain_has_no_exact_shift"
        return result
    if any(not valid for valid in weights):
        result["refusal"] = "weight_domain_has_no_exact_shift"
        return result
    cached, total = spec["cached_rhs"], (len(sources) - 1) * bits
    if cached is not None and any(value not in valid for value, valid in zip(cached, weights)):
        result["refusal"] = "cached_rhs_shift_is_not_legal"
        return result
    choices = {}
    for common in range(-128, 129):
        lefts = []
        for index, (left_set, right_set) in enumerate(zip(sources, weights)):
            position = total - index * bits + common
            legal = sorted(value for value in left_set if position - value in right_set
                           and (cached is None or position - value == cached[index]))
            if not legal:
                break
            lefts.append(legal[0])
        if len(lefts) == len(sources):
            choices[common] = lefts
    if not choices:
        result["refusal"] = "empty_common_offset"
        return result
    if spec["mode"] == "normal_int4":
        common = -12
        require(common in choices, "The fixed normal construction is infeasible")
        left = [(total - index * bits + common) // 2 for index in range(len(sources))]
        offset = {"lower": -12, "upper": -12}
    else:
        common = min(choices, key=lambda value: abs(value))
        left = choices[common]
        offset = interval(set(choices))
    right = [total - index * bits + common - value for index, value in enumerate(left)]
    require(all(value in allowed for value, allowed in zip(left, sources)) and
            all(value in allowed for value, allowed in zip(right, weights)), "Chosen shift is not native")
    result.update(offset_interval=offset, common_shift=common, lhs_shifts=left, rhs_shifts=right, feasible=True)
    return result


def audit_case(record):
    spec = SPECS[record["spec"]["name"]]
    require(record["spec"] == spec, "Frozen frame specification changed")
    inputs, matrices, source = data_for(spec)
    require(record["data_spec"] == source and record["inputs"] == inputs and record["weights"] == matrices, "Original data differ")
    jobs, length, bits = source["jobs"], source["length"], source["base_bits"]
    source_domain = list(range(-7, 8)) if spec["mode"] == "normal_int4" else list(range(-source["activation_bound"], source["activation_bound"] + 1))
    sources = [source_domain for _ in range(jobs)]
    weights = [list(range(-7, 8)) for _ in range(jobs)] if spec["mode"] == "normal_int4" else [sorted({value for row in matrix for value in row}) for matrix in matrices]
    require(record["source_domains"] == sources and record["weight_domains"] == weights, "Declared domains differ")
    plan = placement_oracle(sources, weights, spec, bits)
    require(record["placement"] == plan and plan["feasible"] == spec["expected_placement"], "Placement differs from enumerated native oracle")
    cache = None
    if spec["cached_rhs"] is not None:
        parts = [encoded([value for row in matrix for value in row], shift, spec["format_name"])
                 for matrix, shift in zip(matrices, spec["cached_rhs"])]
        if all(part is not None for part in parts):
            cache = b"".join(parts) + bytes((256 - jobs * length) * 128)
    require(record["cached_rhs_base64"] == b64(cache), "Cached bank changed")
    references = []
    require(len(record["references"]) == jobs, "Missing reference job")
    for vector, matrix, stored in zip(inputs, matrices, record["references"]):
        integers = [sum(vector[index] * matrix[index][column] for index in range(length)) for column in range(128)]
        require(stored["integers"] == integers, "Reference integers changed")
        require(max(sum(abs(vector[index] * matrix[index][column]) for index in range(length))
                    for column in range(128)) <= 2**24, "Direct reference has no exact partial-sum bound")
        bf, direct_fp8 = baseline_bytes(vector, matrix, spec["format_name"])
        for name, buffers in [("bf16", bf), ("fp8", direct_fp8)]:
            actual = stored[name]
            if buffers is None:
                require(actual is None, "A nonexact direct FP8 baseline was fabricated")
                continue
            require(actual is not None and actual["lhs_base64"] == b64(buffers[0]) and actual["rhs_base64"] == b64(buffers[1]), "Reference operand bytes changed")
            require(len(actual["output_words"]) == 128, "Reference output truncated")
            require(all(fp32(word) == integer and (integer != 0 or word == 0)
                        for word, integer in zip(actual["output_words"], integers)), "Reference FP32 words differ")
        references.append(integers)
    if not plan["feasible"]:
        require(all(record[key] is None for key in ["prepared", "guard", "lhs_base64", "rhs_base64", "candidate"]), "Refused placement was executed")
        return
    maxima = [max(abs(value) for row in matrix for value in row) for matrix in matrices]
    columns = [max(sum(abs(row[column]) for row in matrix) for column in range(128)) for matrix in matrices]
    left = b"".join(encoded(vector, shift, spec["format_name"]) for vector, shift in zip(inputs, plan["lhs_shifts"])) + bytes(256 - jobs * length)
    right = b"".join(encoded([value for row in matrix for value in row], shift, spec["format_name"])
                     for matrix, shift in zip(matrices, plan["rhs_shifts"])) + bytes((256 - jobs * length) * 128)
    require(record["lhs_base64"] == b64(left) and record["rhs_base64"] == b64(right), "Candidate frame changed")
    if cache is not None:
        require(right == cache, "Fixed cached RHS was silently regenerated to different values")
    prepared = dict(format_name=spec["format_name"], lengths=[length] * jobs, base_bits=bits, ftz=True,
                    lhs_shifts=plan["lhs_shifts"], rhs_shifts=plan["rhs_shifts"], weight_maxima=maxima,
                    column_l1_maxima=columns, static_refusals=[], common_shift=plan["common_shift"])
    require(record["prepared"] == prepared, "Prepared state differs")
    source_max = [max(map(abs, vector)) for vector in inputs]
    source_l1 = [sum(map(abs, vector)) for vector in inputs]
    bounds = [min(source_max[index] * columns[index], source_l1[index] * maxima[index]) for index in range(jobs)]
    base, effective = 1 << bits, (jobs - 1) * bits + plan["common_shift"]
    mass = sum(bound * base**index for index, bound in enumerate(bounds))
    reasons = []
    if 2 * max(bounds) >= base:
        reasons.append("digit_range")
    if mass > 2**24:
        reasons.append("fp32_mass")
    if effective > 126:
        reasons.append("fp32_exponent")
    guard = dict(source_maxima=source_max, source_l1=source_l1, bounds=bounds,
                 max_only_bounds=[source_max[index] * columns[index] for index in range(jobs)],
                 numerator_mass=mass, source_elements_scanned=jobs * length, refusals=reasons, admitted=not reasons)
    require(record["guard"] == guard and guard["admitted"] == spec["expected_admit"], "Admission evidence differs")
    candidate = record["candidate"]
    require(candidate is not None and candidate["unchecked_negative"] == spec["unchecked_negative"] and
            candidate["effective_shift"] == effective and len(candidate["output_words"]) == 128, "Candidate provenance differs")
    decoded = [[] for _ in range(jobs)]
    for column, output_word in enumerate(candidate["output_words"]):
        current = 0
        for index in range(256):
            product = fp8(left[index], spec["format_name"], True) * fp8(right[index * 128 + column], spec["format_name"], True) * power(effective)
            require(product.denominator == 1, "A candidate product left the numerator grid")
            current = rn_integer(current + rn_integer(int(product)))
        require(fp32(output_word) * power(effective) == current and (current != 0 or output_word == 0), "Independent FP32 trace differs")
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
    if spec["name"] == "e4_precision_loss":
        require(references[0] == [1] * 128 and decoded[0] == [0] * 128, "Recentered low-unit loss did not occur")


def rejected(call):
    try:
        call()
    except (ValueError, KeyError, TypeError, IndexError):
        return
    raise ValueError("An injected evidence corruption was accepted")


def validate_manifest(manifest, protocol):
    require(manifest["protocol_sha256"] == protocol and manifest["cases"] == list(SPECS), "Manifest differs")
    require(manifest["native_fp8"] == [256, 128] and manifest["native_bf16_reference"] == [128, 128], "Native interface changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    manifest = json.loads((args.directory / "manifest.json").read_text())
    validate_manifest(manifest, args.protocol_sha256)
    intervals = json.loads((args.directory / "intervals.json").read_text())
    check_intervals(intervals)
    records = {name: json.loads((args.directory / (name + ".json")).read_text()) for name in SPECS}
    for record in records.values():
        audit_case(record)
    damaged = deepcopy(intervals)
    damaged["domains"][0]["interval"]["upper"] += 1
    rejected(lambda: check_intervals(damaged))
    def mutate(name, action):
        record = deepcopy(records[name])
        action(record)
        rejected(lambda: audit_case(record))
    mutate("e4_triple_free", lambda record: record["placement"].__setitem__("common_shift", record["placement"]["common_shift"] + 1))
    mutate("e4_pair_cachedraw", lambda record: record["spec"]["cached_rhs"].__setitem__(0, 1))
    def corrupt_bytes(record, section, key):
        parent = record if section is None else record[section]
        raw = bytearray(base64.b64decode(parent[key]))
        raw[0] ^= 1
        parent[key] = b64(raw)
    mutate("e4_triple_free", lambda record: corrupt_bytes(record, None, "lhs_base64"))
    def corrupt_bf(record):
        raw = bytearray(base64.b64decode(record["references"][0]["bf16"]["rhs_base64"]))
        raw[0] ^= 1
        record["references"][0]["bf16"]["rhs_base64"] = b64(raw)
    mutate("e4_triple_free", corrupt_bf)
    mutate("e4_triple_free", lambda record: record["candidate"]["output_words"].__setitem__(0, record["candidate"]["output_words"][0] ^ 1))
    mutate("e4_precision_loss", lambda record: record["guard"].__setitem__("admitted", True))
    damaged_manifest = deepcopy(manifest)
    damaged_manifest["cases"].pop()
    rejected(lambda: validate_manifest(damaged_manifest, args.protocol_sha256))
    admitted = sum(bool(record["guard"] and record["guard"]["admitted"]) for record in records.values())
    executions = sum(record["candidate"] is not None for record in records.values())
    bf16_jobs = sum(len(record["references"]) for record in records.values())
    fp8_jobs = sum(item["fp8"] is not None for record in records.values() for item in record["references"])
    require((admitted, executions, bf16_jobs, fp8_jobs) == (7, 8, 32, 30), "Coverage totals differ")
    result = {"status": "PASSED", "cases": len(records), "interval_shift_checks": len(intervals["domains"]) * 97,
              "admitted": admitted, "refused": len(records) - admitted, "unchecked_negative_executions": executions - admitted,
              "native_return_words": executions * 128, "bf16_reference_words": bf16_jobs * 128,
              "fp8_reference_words": fp8_jobs * 128, "fault_rejections": 8,
              "scope": "declared finite software contract; no device performance, neural quality or generic priority"}
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()

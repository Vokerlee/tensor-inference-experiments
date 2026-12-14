"""Whole-frame scale-placement evidence under a declared FP8/FP32 contract."""

import argparse
import base64
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import struct

from probe_segmented_radix_returns import CASES as LEGACY_CASES
from probe_segmented_radix_returns import Case, execute_declared_model, f32, original_jobs, word
from radix_scale_placement import (
    exact_shift_interval, normal_int4_placement, place_scales, prepare_shifted_weights,
)
from segmented_radix_returns import encode_inputs, encode_values, exact_codebook, unpack_integer


@dataclass(frozen=True)
class FrameCase:
    name: str
    origin: str
    format_name: str
    mode: str
    cached_rhs: tuple[int, ...] | None = None
    expected_placement: bool = True
    expected_admit: bool = True
    unchecked_negative: bool = False


CASES = (
    FrameCase("e4_triple_free", "e4_triple85_ftz", "e4m3fn", "free"),
    FrameCase("e4_six_free", "e4_six7", "e4m3fn", "free"),
    FrameCase("e4_pair_cachedraw", "e5_pair128_shared", "e4m3fn", "cached", (0, 0)),
    FrameCase("e4_triple_cachedraw", "e4_triple85_ftz", "e4m3fn", "cached", (0, 0, 0), False, False),
    FrameCase("e4_precision_loss", "e4_accumulator_loss", "e4m3fn", "free", None, True, False, True),
    FrameCase("e4_cached_invalid", "e5_pair128_shared", "e4m3fn", "cached", (7, 0), False, False),
    FrameCase("e4_pair_normal", "e4_pair32_w4a4", "e4m3fn", "normal_int4"),
    FrameCase("e5_six_normal", "e5_six7", "e5m2", "normal_int4"),
    FrameCase("e4_int5_free", "int5", "e4m3fn", "free"),
    FrameCase("e5_int5_free", "int5", "e5m2", "free", None, False, False),
    FrameCase("e4_sparse_normal", "e4_sparse128", "e4m3fn", "normal_int4"),
)
DOMAINS = {
    "ternary": [-1, 0, 1], "int3": list(range(-3, 4)),
    "int4": list(range(-7, 8)), "int5": list(range(-15, 16)),
    "powermix": [0, 2, 8, 64], "top": [0, 7, 448], "oddwide": [0, 31],
    "large": [0, 1 << 24, 7 << 24], "excessive_span": [0, 1, 1 << 48],
    "signed_sparse": [-8, 0, 16, 128],
}


def data_for(case):
    if case.origin == "int5":
        legacy = Case(case.name, case.format_name, 2, 8, 15, 15, 12, True)
    else:
        legacy = replace(next(item for item in LEGACY_CASES if item.name == case.origin),
                         name=case.name, format_name=case.format_name, ftz=True)
    inputs, matrices = original_jobs(legacy)
    if case.origin == "int5":
        for vector, matrix in zip(inputs, matrices):
            vector[0] = 15
            matrix[0] = [15] * 128
    data_spec = {name: getattr(legacy, name) for name in
                 ["jobs", "length", "activation_bound", "weight_bound", "base_bits", "kind"]}
    return inputs, matrices, data_spec


def bf16_frame(vector, matrix):
    def encoded(values):
        return b"".join(struct.pack("<H", word(value) >> 16) for value in values)
    lhs = encoded(vector) + bytes((128 - len(vector)) * 2)
    rhs = encoded(value for row in matrix for value in row) + bytes((128 - len(matrix)) * 128 * 2)
    left = [struct.unpack("<f", struct.pack("<I", value[0] << 16))[0]
            for value in struct.iter_unpack("<H", lhs)]
    right = [struct.unpack("<f", struct.pack("<I", value[0] << 16))[0]
             for value in struct.iter_unpack("<H", rhs)]
    outputs = []
    for column in range(128):
        accumulator = f32(0)
        for index in range(128):
            accumulator = f32(accumulator + f32(left[index] * right[index * 128 + column]))
        outputs.append(word(accumulator))
    return {"lhs_base64": base64.b64encode(lhs).decode(), "rhs_base64": base64.b64encode(rhs).decode(),
            "output_words": outputs}


def references(inputs, matrices, format_name):
    result, book = [], exact_codebook(format_name)
    for vector, matrix in zip(inputs, matrices):
        record = {"integers": [sum(value * row[column] for value, row in zip(vector, matrix)) for column in range(128)],
                  "bf16": bf16_frame(vector, matrix), "fp8": None}
        left = encode_values(vector, 0, book)
        right = encode_values((value for row in matrix for value in row), 0, book)
        if left is not None and right is not None:
            lhs = left + bytes(256 - len(vector))
            rhs = right + bytes((256 - len(matrix)) * 128)
            record["fp8"] = {"lhs_base64": base64.b64encode(lhs).decode(), "rhs_base64": base64.b64encode(rhs).decode(),
                              "output_words": execute_declared_model(lhs, rhs, format_name, True)}
        result.append(record)
    return result


def populate_case(case, record):
    inputs, matrices, data_spec = data_for(case)
    domain = range(-7, 8) if case.mode == "normal_int4" else range(-data_spec["activation_bound"], data_spec["activation_bound"] + 1)
    sources = [list(domain) for _ in inputs]
    weights = [list(range(-7, 8)) for _ in inputs] if case.mode == "normal_int4" else [sorted({value for row in matrix for value in row}) for matrix in matrices]
    record.update(spec=asdict(case), data_spec=data_spec, inputs=inputs, weights=matrices,
                  source_domains=sources, weight_domains=weights, references=[], cached_rhs_base64=None,
                  placement=None, prepared=None, guard=None, lhs_base64=None, rhs_base64=None, candidate=None)
    if case.cached_rhs is not None:
        parts = [encode_values((value for row in matrix for value in row), shift, exact_codebook(case.format_name))
                 for matrix, shift in zip(matrices, case.cached_rhs)]
        if all(part is not None for part in parts):
            raw = b"".join(parts) + bytes((256 - sum(map(len, inputs))) * 128)
            record["cached_rhs_base64"] = base64.b64encode(raw).decode()
    plan = normal_int4_placement(len(inputs), data_spec["base_bits"], case.format_name) if case.mode == "normal_int4" else place_scales(
        sources, weights, format_name=case.format_name, base_bits=data_spec["base_bits"], ftz=True,
        cached_rhs_shifts=case.cached_rhs)
    record["placement"] = {**asdict(plan), "feasible": plan.feasible}
    record["references"] = references(inputs, matrices, case.format_name)
    if not plan.feasible:
        return
    prepared = prepare_shifted_weights(matrices, plan)
    encoded = encode_inputs(inputs, prepared)
    record["prepared"] = {key: value for key, value in asdict(prepared).items() if key != "rhs_words"}
    record["guard"] = {key: value for key, value in encoded.items() if key != "lhs_words"}
    lhs, rhs = encoded["lhs_words"], prepared.rhs_words
    if lhs is not None:
        record["lhs_base64"] = base64.b64encode(lhs).decode()
    if rhs is not None:
        record["rhs_base64"] = base64.b64encode(rhs).decode()
    if encoded["admitted"] or case.unchecked_negative:
        outputs = execute_declared_model(lhs, rhs, case.format_name, True)
        record["candidate"] = {"unchecked_negative": case.unchecked_negative, "output_words": outputs,
                               "effective_shift": prepared.total_shift}
        decoded = [[] for _ in inputs]
        for output in outputs:
            value = struct.unpack("<f", struct.pack("<I", output))[0]
            scaled = math.ldexp(value, prepared.total_shift)
            integer = int(scaled)
            if scaled != integer:
                raise ValueError("Candidate output left its declared integer quantum")
            digits = unpack_integer(integer, base_bits=data_spec["base_bits"], jobs=len(inputs))
            for index, digit in enumerate(digits):
                decoded[index].append(digit)
        record["candidate"].update(decoded=decoded, agrees_with_reference=decoded == [item["integers"] for item in record["references"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    intervals = []
    for name, values in DOMAINS.items():
        for format_name in ("e4m3fn", "e5m2"):
            for ftz in (False, True):
                interval = exact_shift_interval(values, format_name, ftz=ftz)
                intervals.append({"name": name, "values": values, "format_name": format_name,
                                  "ftz": ftz, "interval": asdict(interval) if interval else None})
    try:
        exact_shift_interval([0], "e4m3fn", ftz=True)
    except ValueError:
        zero_only = "explicitly_rejected"
    else:
        zero_only = "unexpected_acceptance"
    (args.output / "intervals.json").write_text(json.dumps({"domains": intervals, "zero_only": zero_only}, separators=(",", ":")) + "\n")
    for case in CASES:
        record = {"spec": asdict(case)}
        try:
            populate_case(case, record)
        except Exception as error:
            record["producer_error"] = repr(error)
            raise
        finally:
            (args.output / (case.name + ".json")).write_text(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
        print(json.dumps({"case": case.name, "placement": record["placement"]["feasible"],
                          "admitted": bool(record["guard"] and record["guard"]["admitted"])}), flush=True)
    manifest = {"protocol_sha256": args.protocol_sha256, "cases": [case.name for case in CASES],
                "native_fp8": [256, 128], "native_bf16_reference": [128, 128], "device_time_or_energy": "not measured"}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()

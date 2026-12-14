"""Bounded whole-frame FP8/FP32 model evidence; no target timing or energy."""

import argparse
import base64
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import struct

from segmented_radix_returns import (
    NATIVE_K, NATIVE_N, decode_operand, encode_inputs, encode_values,
    exact_codebook, prepare_weights, unpack_integer,
)


@dataclass(frozen=True)
class Case:
    name: str
    format_name: str
    jobs: int
    length: int
    activation_bound: int
    weight_bound: int
    base_bits: int
    ftz: bool = False
    kind: str = "hadamard"
    expected_admit: bool = True
    unchecked_negative: bool = False


CASES = (
    Case("e4_pair128", "e4m3fn", 2, 128, 3, 3, 12),
    Case("e5_pair128_shared", "e5m2", 2, 128, 3, 3, 12, True, "shared"),
    Case("e4_triple85", "e4m3fn", 3, 85, 1, 1, 8),
    Case("e5_triple85", "e5m2", 3, 85, 1, 1, 8, True),
    Case("e4_pair32_w4a4", "e4m3fn", 2, 32, 7, 7, 12),
    Case("e4_sparse128", "e4m3fn", 2, 128, 3, 7, 9, False, "sparse"),
    Case("e4_accumulator_loss", "e4m3fn", 2, 128, 3, 7, 13, False, "loss", False, True),
    Case("e4_triple85_ftz", "e4m3fn", 3, 85, 1, 1, 8, True, "hadamard", False, True),
    Case("e5_six7", "e5m2", 6, 7, 1, 1, 4, True),
    Case("e4_six7", "e4m3fn", 6, 7, 1, 1, 4, False, "hadamard", False),
)


def original_jobs(case: Case):
    inputs, matrices = [], []
    for job in range(case.jobs):
        vector = [((index * 5 + (job + 1) * (index * index + 3) + (index + job) // 3)
                   % (2 * case.activation_bound + 1))
                  - case.activation_bound for index in range(case.length)]
        matrix_job = 0 if case.kind == "shared" else job
        matrix = [[(1 + (index + matrix_job) % case.weight_bound)
                   * (-1 if (index & (column ^ ((matrix_job * 17) & 127))).bit_count() & 1 else 1)
                   for column in range(NATIVE_N)] for index in range(case.length)]
        if case.length == 7:
            # Distinct ternary coefficient columns, not eight aliased Hadamard columns.
            matrix = [[((column + 1 + job * 131) // (3 ** index)) % 3 - 1
                       for column in range(NATIVE_N)] for index in range(case.length)]
        elif case.length < 128 and case.weight_bound > 1:
            matrix = [[(1 + (index + matrix_job + column // 32) % case.weight_bound)
                       * (-1 if (index & (column ^ ((matrix_job * 17) & 127))).bit_count() & 1 else 1)
                       for column in range(NATIVE_N)] for index in range(case.length)]
        if case.kind == "sparse":
            vector = [3 if index < 8 else 0 for index in range(case.length)]
            matrix = [[7] * NATIVE_N for _ in range(case.length)]
        elif case.kind == "loss":
            vector = [int(index == 0) for index in range(case.length)] if job == 0 else [3] * case.length
            matrix = [[int(index == 0)] * NATIVE_N for index in range(case.length)] if job == 0 else [[7] * NATIVE_N for _ in range(case.length)]
        inputs.append(vector)
        matrices.append(matrix)
    return inputs, matrices


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def word(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def execute_declared_model(lhs: bytes, rhs: bytes, format_name: str, ftz: bool):
    """Explicit FP32 product/add rounding; this is not a hardware benchmark."""
    table = [decode_operand(code, format_name, ftz=ftz) for code in range(256)]
    if len(lhs) != NATIVE_K or len(rhs) != NATIVE_K * NATIVE_N:
        raise ValueError("An entire native frame is required")
    output = []
    for column in range(NATIVE_N):
        accumulator = f32(0)
        for index in range(NATIVE_K):
            left, right = table[lhs[index]], table[rhs[index * NATIVE_N + column]]
            if left is None or right is None:
                raise ValueError("Nonfinite operand encoding is outside the contract")
            accumulator = f32(accumulator + f32(left * right))
        output.append(word(accumulator))
    return output


def direct_references(inputs, weights, case):
    book = exact_codebook(case.format_name)
    records = []
    for vector, matrix in zip(inputs, weights):
        lhs = encode_values(vector, 0, book) + bytes(NATIVE_K - len(vector))
        rhs = encode_values((value for row in matrix for value in row), 0, book)
        rhs += bytes((NATIVE_K - len(matrix)) * NATIVE_N)
        integers = [sum(vector[index] * matrix[index][column] for index in range(len(vector)))
                    for column in range(NATIVE_N)]
        records.append({"integers": integers, "output_words": execute_declared_model(lhs, rhs, case.format_name, case.ftz)})
    return records


def case_record(case):
    inputs, weights = original_jobs(case)
    prepared = prepare_weights(weights, format_name=case.format_name, base_bits=case.base_bits, ftz=case.ftz)
    encoded = encode_inputs(inputs, prepared)
    record = {"spec": asdict(case), "inputs": inputs, "weights": weights,
              "prepared": {key: value for key, value in asdict(prepared).items() if key != "rhs_words"},
              "guard": {key: value for key, value in encoded.items() if key != "lhs_words"},
              "references": direct_references(inputs, weights, case), "candidate": None,
              "lhs_base64": None, "rhs_base64": None}
    if encoded["admitted"] != case.expected_admit:
        raise ValueError(f"Unexpected sufficient-predicate decision in {case.name}")
    lhs, rhs = encoded["lhs_words"], prepared.rhs_words
    if lhs is not None:
        record["lhs_base64"] = base64.b64encode(lhs).decode()
    if rhs is not None:
        record["rhs_base64"] = base64.b64encode(rhs).decode()
    if encoded["admitted"] or case.unchecked_negative:
        outputs = execute_declared_model(lhs, rhs, case.format_name, case.ftz)
        decoded = [[] for _ in range(case.jobs)]
        for output in outputs:
            value = struct.unpack("<f", struct.pack("<I", output))[0]
            integer = int(value * (1 << prepared.total_shift))
            if integer != value * (1 << prepared.total_shift):
                raise ValueError("A candidate return is outside the claimed integer grid")
            for index, digit in enumerate(unpack_integer(integer, base_bits=case.base_bits, jobs=case.jobs)):
                decoded[index].append(digit)
        agrees = decoded == [item["integers"] for item in record["references"]]
        if agrees != encoded["admitted"]:
            raise ValueError(f"The declared positive/negative result failed in {case.name}")
        record["candidate"] = {"unchecked_negative": case.unchecked_negative, "output_words": outputs,
                               "decoded": decoded, "agrees_with_reference": agrees}
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for case in CASES:
        record = case_record(case)
        (args.output / (case.name + ".json")).write_text(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
        print(json.dumps({"case": case.name, "admitted": record["guard"]["admitted"], "refusals": record["guard"]["refusals"]}), flush=True)
    manifest = {"protocol_sha256": args.protocol_sha256, "cases": [case.name for case in CASES],
                "native_shape": [NATIVE_K, NATIVE_N], "device_time_or_energy": "not measured"}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()

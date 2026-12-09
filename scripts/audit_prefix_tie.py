"""Independent integer toy audit and native ordered-sum/admission/timing replay."""

import argparse
from fractions import Fraction
import gzip
import io
import json
from pathlib import Path
import statistics

import numpy as np


def nearest_ratio(numerator: int, denominator: int) -> int:
    lower, remainder = divmod(numerator, denominator)
    return lower + int(2 * remainder > denominator or
                       (2 * remainder == denominator and lower & 1))


def audit_math(report: dict) -> dict:
    accepted, naive_differences = 0, 0
    assert len(report["records"]) == 8 * 9**4
    identities = set()
    for row in report["records"]:
        initial, terms = row["initial_code"], row["quarter_unit_terms"]
        identities.add((initial, *terms))
        state, physical, base_total = initial, 4 * initial, 0
        grid, physical_values, bases = [], [], []
        ties, odd_ties, corrections = 0, 0, 0
        for index, term in enumerate(terms):
            lower, residual = divmod(term, 4)
            base = lower + int(residual > 2)
            base_total += base
            bases.append(base_total)
            next_state = nearest_ratio(4 * state + term, 4)
            if residual == 2:
                ties |= 1 << index
                odd_ties |= (base_total & 1) << index
                corrections |= (next_state - state - base) << index
            state = next_state
            grid.append(state)
            unrounded = physical + term
            quantum = 1 << max(0, unrounded.bit_length() - 4)
            physical = nearest_ratio(unrounded, quantum) * quantum
            physical_values.append(str(Fraction(physical, 32)))
        assert row["prefix_codes"] == grid and row["physical_prefixes"] == physical_values
        assert row["base_prefixes"] == bases and row["tie_mask"] == ties
        assert row["odd_tie_mask"] == odd_ties and row["correction_mask"] == corrections
        valid = all(8 < value < 16 for value in grid)
        assert row["accepted"] == valid
        naive = initial + sum(nearest_ratio(term, 4) for term in terms)
        assert row["naive_final_code"] == naive
        if valid:
            assert [str(Fraction(value, 8)) for value in grid] == physical_values
            accepted += 1
            naive_differences += naive != grid[-1]
    assert len(identities) == 8 * 9**4
    assert report["accepted"] == accepted
    assert report["naive_differences_on_accepted"] == naive_differences
    return {"cases": len(identities), "accepted": accepted,
            "naive_differences_on_accepted": naive_differences}


def native_reference(words: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    results, masks, chunks = [], [], []
    for index, row in enumerate(words.view(np.float32)):
        state, mask = np.float32(0), 0
        for offset in range(0, 256, 32):
            initial = state
            initial_bits = int(initial.view(np.uint32))
            exponent = (initial_bits >> 23) & 255
            sign = initial_bits >> 31
            normal = 0 < exponent < 255
            domain, ties, naive_change = normal, 0, 0
            prefix_states = []
            unit = Fraction(2)**(exponent - 150)
            for term in row[offset:offset + 32]:
                state = np.add(state, term, dtype=np.float32)
                prefix_states.append(int(state.view(np.uint32)))
                if normal and np.isfinite(term):
                    ratio = Fraction(float(term)) * (-1 if sign else 1) / unit
                    increments = [round(ratio + parity) - parity for parity in (0, 1)]
                    domain &= all(abs(value) < 2**23 for value in increments)
                    ties += (ratio - ratio.numerator // ratio.denominator) == Fraction(1, 2)
                    naive_change += round(ratio)
                else:
                    domain = False
            interior = all(((bits >> 23) & 255) == exponent and bits >> 31 == sign
                           and bits & 0x7fffff for bits in prefix_states)
            accepted = bool(domain and interior)
            mask |= int(accepted) << (offset // 32)
            initial_code = 0x800000 | (initial_bits & 0x7fffff)
            final_code = 0x800000 | (prefix_states[-1] & 0x7fffff)
            chunks.append({"trajectory": index, "offset": offset,
                           "initial_bits": initial_bits, "final_bits": prefix_states[-1],
                           "accepted": accepted, "ties": ties,
                           "identity": all(bits == initial_bits for bits in prefix_states),
                           "naive_wrong_when_accepted": accepted and initial_code + naive_change != final_code})
        results.append(state.view(np.uint32))
        masks.append(mask)
    return np.array(results, np.uint32), np.array(masks, np.uint32), chunks


def audit_gpu(report: dict, input_bytes: bytes, native: dict[str, bytes], stdout: dict[str, str]) -> dict:
    records, chunks, output_words, mask_words = report["records"], {}, 0, 0
    inputs = np.load(io.BytesIO(input_bytes))
    for name in ("frozen_pv", "constructed_ties"):
        expected, admission_masks, cohort_chunks = native_reference(inputs[name])
        chunks[name] = cohort_chunks
        words = np.frombuffer(native[name], dtype="<u4")
        position = 0
        for count in (144, 1152, 9216):
            for method in range(5):
                actual = words[position:position + count]
                assert np.array_equal(actual, np.tile(expected, count // 144))
                output_words += count
                position += count
            assert np.array_equal(words[position:position + count], np.tile(admission_masks, count // 144))
            mask_words += count
            position += count
        assert position == words.size
        samples = {}
        for line in stdout[name].splitlines():
            if line.startswith("sample "):
                _, count, method, round_index, milliseconds = line.split()
                samples[(int(count), int(method), int(round_index))] = float(milliseconds)
        assert len(samples) == 3 * 5 * 7
        methods = ("direct_rows", "direct_columns", "warp_serial", "packed_tree", "prefix_tie_mask")
        for count in (144, 1152, 9216):
            medians = [statistics.median(samples[(count, method, r)] for r in range(7)) for method in range(5)]
            best = min(medians[:3])
            for method, method_name in enumerate(methods):
                row = next(row for row in records if row["cohort"] == name and row["trajectories"] == count and row["method"] == method_name)
                assert row["median_microseconds"] == 1000 * medians[method]
                assert row["ratio_to_best_exact_control"] == medians[method] / best
                assert row["samples"] == [{"round": r, "milliseconds": samples[(count, method, r)]} for r in range(7)]
    return {"output_words": output_words, "admission_words": mask_words, "chunks": chunks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--math", type=Path, required=True)
    parser.add_argument("--gpu", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    math = audit_math(json.loads(gzip.decompress(args.math.read_bytes())))
    gpu = args.gpu
    native = {name: (gpu / (name + "-outputs.bin")).read_bytes() for name in ("frozen_pv", "constructed_ties")}
    stdout = {name: (gpu / (name + "-stdout.txt")).read_text() for name in native}
    result = {"status": "complete", "math": math,
              "gpu": audit_gpu(json.loads((gpu / "report.json").read_text()),
                               (gpu / "inputs.npz").read_bytes(), native, stdout)}
    with args.output.open("xb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as stream:
            stream.write((json.dumps(result, indent=2) + "\n").encode())
    print(json.dumps({"status": "complete", "math": math,
                      "native_output_words": result["gpu"]["output_words"],
                      "admission_words": result["gpu"]["admission_words"],
                      "accepted_chunks": {name: sum(row["accepted"] for row in rows)
                                          for name, rows in result["gpu"]["chunks"].items()}}))


if __name__ == "__main__":
    main()

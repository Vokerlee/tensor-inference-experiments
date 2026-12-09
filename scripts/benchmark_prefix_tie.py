"""Compile and measure a complete conditional ordered-sum primitive, not NPU time."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

import numpy as np

from experiment_evidence import source_provenance

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("direct_rows", "direct_columns", "warp_serial", "packed_tree", "prefix_tie_mask", "transpose_columns")
COUNTS = (144, 1152, 9216)


def input_payload(words: np.ndarray) -> bytes:
    header = f"{words.shape[0]} {words.shape[1]}\n"
    return (header + "\n".join(" ".join(map(str, row)) for row in words) + "\n").encode()


def parse_timing(stdout: str) -> list[dict]:
    samples = defaultdict(list)
    for line in stdout.splitlines():
        if line.startswith("sample "):
            _, count, method, round_index, milliseconds = line.split()
            samples[(int(count), int(method))].append(
                {"round": int(round_index), "milliseconds": float(milliseconds)})
    assert len(samples) == len(COUNTS) * len(METHODS)
    records = []
    for count in COUNTS:
        medians = {}
        for method in range(len(METHODS)):
            values = samples[(count, method)]
            assert sorted(value["round"] for value in values) == list(range(7))
            medians[method] = statistics.median(value["milliseconds"] for value in values)
        best = min(medians[method] for method in (0, 1, 2, 5))
        row_input_best = min(medians[method] for method in (0, 2, 5))
        for method, name in enumerate(METHODS):
            records.append({"trajectories": count, "method": name,
                            "median_microseconds": 1000 * medians[method],
                            "ratio_to_best_exact_control": medians[method] / best,
                            "ratio_to_best_row_input_control": medians[method] / row_input_best,
                            "samples": samples[(count, method)]})
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="Existing frozen 144x256 uint32 product tape in text format.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "benchmark_prefix_tie.cu", "ordered_sum_controls.cuh",
               "prefix_tie_mask.cuh", "ordered_sum_transpose.cuh", "experiment_evidence.py", "array_evidence_audit.py"))
    payload = args.input.read_bytes()
    values = np.fromstring(payload.decode(), dtype=np.uint32, sep=" ")
    assert tuple(values[:2]) == (144, 256) and values.size == 2 + 144 * 256
    original = values[2:].reshape(144, 256)
    rng = np.random.default_rng(2026120913)
    favorable = (rng.integers(-63, 64, size=(144, 256)) * 2.0**-24).astype(np.float32)
    favorable[:, 0] = np.where(np.arange(144) & 1, 1.5, -1.5)
    cohorts = {"frozen_pv": original, "constructed_ties": favorable.view(np.uint32)}
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "inputs.npz", **cohorts)
    (output / "original-input.txt").write_bytes(payload)
    compiler = ROOT / "deps/tensor-inference-engine/.toolchains/cuda-12.8.1/bin/nvcc"
    assert compiler.is_file(), "Use the existing pinned CUDA toolchain; do not download another."
    binary = output / "benchmark"
    command = [str(compiler), "-std=c++20", "-O3", "-arch=sm_89", "--ftz=false", "--fmad=false",
               "-Xcompiler=-fno-fast-math,-ffp-contract=off", "-Xptxas=-v",
               str(ROOT / "scripts/benchmark_prefix_tie.cu"), "-o", str(binary)]
    compiled = subprocess.run(command, capture_output=True, timeout=120)
    (output / "compile.log").write_bytes(compiled.stdout + compiled.stderr)
    compiled.check_returncode()
    records = []
    for name, words in cohorts.items():
        native = output / (name + "-outputs.bin")
        run = subprocess.run([str(binary), str(native)], input=input_payload(words),
                             capture_output=True, timeout=120)
        (output / (name + "-stdout.txt")).write_bytes(run.stdout)
        (output / (name + "-stderr.txt")).write_bytes(run.stderr)
        run.check_returncode()
        stdout = run.stdout.decode()
        assert stdout.splitlines()[-1] == "complete"
        records.extend({"cohort": name, **row} for row in parse_timing(stdout))
        assert native.stat().st_size == sum(COUNTS) * 7 * 4
    result = {"status": "complete", **provenance, "records": records, "methods": METHODS,
              "original_input_sha256": hashlib.sha256(payload).hexdigest(),
              "compile_command": command,
              "toolchain": subprocess.check_output([str(compiler), "--version"], text=True),
              "device": stdout.splitlines()[0],
              "limitations": ["Prepared product tape; product generation and host transfers excluded equally.",
                              "Prepared-column control excludes conversion; row-input comparison charges the tiled transpose.",
                              "Constructed favorable cohort is not measured neural prevalence.",
                              "Larger batches repeat the same 144 original trajectories.",
                              "Full candidate decode, scan, masks, guards and fallback timed.",
                              "Seven rotated rounds; active desktop GPU, small differences inconclusive.",
                              "GPU simulator primitive timing, not whole GEMM, network speed or NPU time/energy."]}
    (output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": "complete", "records": len(records),
                      "prefix_ratios": [{key: value for key, value in row.items() if key != "samples"}
                                        for row in records if row["method"] == "prefix_tie_mask"]}))


if __name__ == "__main__":
    main()

"""Audit the full row-input contract, including timed transposition."""

import argparse
import json
from pathlib import Path
import statistics

import numpy as np

from audit_prefix_tie import native_reference

METHODS = ("direct_rows", "direct_columns", "warp_serial", "packed_tree",
           "prefix_tie_mask", "transpose_columns")


def audit(report: dict, inputs, outputs: dict, stdout: dict) -> dict:
    assert tuple(report["methods"]) == METHODS
    output_words, mask_words, results = 0, 0, []
    for cohort in ("frozen_pv", "constructed_ties"):
        expected, admission_masks, _ = native_reference(inputs[cohort])
        words = np.frombuffer(outputs[cohort], dtype="<u4")
        position = 0
        for count in (144, 1152, 9216):
            for _ in METHODS:
                assert np.array_equal(words[position:position + count], np.tile(expected, count // 144))
                output_words += count
                position += count
            assert np.array_equal(words[position:position + count], np.tile(admission_masks, count // 144))
            mask_words += count
            position += count
        assert position == words.size
        timings = {}
        for line in stdout[cohort].splitlines():
            if line.startswith("sample "):
                _, count, method, round_index, milliseconds = line.split()
                timings[(int(count), int(method), int(round_index))] = float(milliseconds)
        assert len(timings) == 3 * len(METHODS) * 7
        for count in (144, 1152, 9216):
            medians = [statistics.median(timings[(count, method, r)] for r in range(7))
                       for method in range(len(METHODS))]
            free_best = min(medians[method] for method in (0, 1, 2, 5))
            row_best = min(medians[method] for method in (0, 2, 5))
            for method, name in enumerate(METHODS):
                row = next(row for row in report["records"] if row["cohort"] == cohort
                           and row["trajectories"] == count and row["method"] == name)
                assert row["median_microseconds"] == 1000 * medians[method]
                assert row["ratio_to_best_exact_control"] == medians[method] / free_best
                assert row["ratio_to_best_row_input_control"] == medians[method] / row_best
                assert row["samples"] == [{"round": r, "milliseconds": timings[(count, method, r)]}
                                           for r in range(7)]
            results.append({"cohort": cohort, "trajectories": count,
                            "prefix_microseconds": 1000 * medians[4],
                            "transpose_and_sum_microseconds": 1000 * medians[5],
                            "row_control_method": METHODS[min((0, 2, 5), key=medians.__getitem__)],
                            "ratio_to_best_row_input_control": medians[4] / row_best,
                            "ratio_to_prepared_control": medians[4] / free_best})
    return {"status": "complete", "native_output_words": output_words,
            "admission_words": mask_words, "cases": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    folder = args.gpu
    names = ("frozen_pv", "constructed_ties")
    result = audit(json.loads((folder / "report.json").read_text()),
                   np.load(folder / "inputs.npz"),
                   {name: (folder / (name + "-outputs.bin")).read_bytes() for name in names},
                   {name: (folder / (name + "-stdout.txt")).read_text() for name in names})
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()

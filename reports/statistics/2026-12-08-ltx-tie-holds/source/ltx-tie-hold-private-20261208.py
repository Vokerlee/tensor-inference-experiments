"""Nearest-only tie preference and conditional multiplier holds on old inputs."""

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from numpy_archive_prefix import read_prefix


def encode_pot(values, width):
    maximum = np.max(np.abs(values), axis=-1)
    limit = (1 << (width - 1)) - 1
    _, exponent = np.frexp(maximum)
    exponent = exponent - (width - 1)
    exponent += maximum > np.ldexp(np.full_like(maximum, limit), exponent)
    exponent = np.where(maximum > 0, exponent, 0).astype(np.int32)
    normalized = np.ldexp(values.astype(np.float64), -exponent[:, None])
    codes = np.rint(normalized).astype(np.int16)
    assert np.abs(codes).max(initial=0) <= limit
    return normalized, codes, exponent


def episode(normalized, codes):
    candidate = codes.copy()
    ties = normalized - np.floor(normalized) == 0.5
    for row in range(1, len(codes)):
        previous = candidate[row - 1]
        reuse = ties[row] & (np.abs(normalized[row] - previous) == 0.5)
        reuse &= (codes[row] != 0) & (previous != 0)
        candidate[row] = np.where(reuse, previous, codes[row])
    original_error = normalized - codes
    changed_error = normalized - candidate
    np.testing.assert_array_equal(original_error ** 2, changed_error ** 2)
    np.testing.assert_array_equal(candidate == 0, codes == 0)
    base_hold = (codes[1:] == codes[:-1]) & (codes[1:] != 0)
    changed_hold = (candidate[1:] == candidate[:-1]) & (candidate[1:] != 0)
    baseline_work = int(np.count_nonzero(codes)) - int(base_hold.sum())
    candidate_work = int(np.count_nonzero(candidate)) - int(changed_hold.sum())
    return dict(
        values=codes.size, source_rows=len(codes), episodes=1,
        nonzero_values=int(np.count_nonzero(codes)), zeros=int((codes == 0).sum()),
        tie_values=int(ties.sum()), changed_values=int((candidate != codes).sum()),
        baseline_nonzero_holds=int(base_hold.sum()), candidate_nonzero_holds=int(changed_hold.sum()),
        gained_holds=int((changed_hold & ~base_hold).sum()),
        lost_holds=int((base_hold & ~changed_hold).sum()),
        baseline_multiplier_updates=baseline_work, candidate_multiplier_updates=candidate_work,
        incremental_multiplier_updates_avoided=baseline_work - candidate_work,
        code_comparisons_shared_across_n=(len(codes) - 1) * codes.shape[1],
        code_state_bytes=codes.shape[1],
    )


def main():
    root = Path.cwd()
    output = root / "results/ltx-tie-hold-private-20261208"
    output.mkdir(exist_ok=False)
    report = dict(status="running", **source_provenance(root, ["numpy_archive_prefix.py", "array_evidence_audit.py"]),
                  prototype_sha256=digest(Path(__file__)), k_group=256, cohort=16,
                  scope=[
                      "Twelve pre-existing contiguous BF16 input archives, all128 tokens and separate CFG branches; no model, weights, capture, or output tensors.",
                      "Matched current-row containing POT grids at4/6/8 bits; not the previous continuous-amax RNE127 grid. Only exact nearest ties may change; RNE zeros remain unchanged. No activation calibration.",
                      "Conditional weight-stationary raw integer product reuse, same weight version and external row scaling; not existing FP8 hardware or guaranteed analog semantics.",
                      "Update counts assume nonzero weights and a gateable multiplier register/pipeline. Natural nonzero holds and zeros credited to baseline. Accumulations, moves, outputs and all ordinary row products remain required. No chip cycles or energy claim.",
                      "Source squared errors match elementwise; directions and bias can change. No receiving-product, trajectory, or end-task quality guarantee. Detection, state, enables, synchronization and possible K-bit sideband remain charged obligations.",
                  ], operators=[])
    save_report(output / "report.json", report)
    totals = {str(width): Counter() for width in (4, 6, 8)}
    for capture in ("ltx-contiguous-block0-20261207", "ltx-contiguous-depth-20261207"):
        parent_path = root / "results" / capture / "report.json"
        parent = json.loads(parent_path.read_text())
        assert parent["status"] == "complete"
        for call in parent["calls"]:
            path = parent_path.parent / call["arrays"]
            assert digest(path) == call["arrays_sha256"]
            words, prefix = read_prefix(path, "bf16_bits", 2)
            assert words.dtype == np.uint16 and list(words.shape) == call["input_shape"]
            assert words.shape[:2] == (2, 128) and call["batch_boundaries"] == [0, 128, 256]
            assert call["anchors_match_bytes"] and prefix["full_payload_bytes"] <= 8 * 1024**2
            assert hashlib.sha256(words.tobytes()).hexdigest() == call["bf16_bits_identity"]["sha256"]
            values = (words.astype(np.uint32) << 16).view(np.float32)
            assert np.isfinite(values).all()
            operator = dict(capture=capture, parent_sha256=digest(parent_path),
                            arrays=str(path.relative_to(root)), arrays_sha256=digest(path),
                            block=call["block"], step=call["step"], operation=call["operation"],
                            shape=list(words.shape), policies={})
            for width in (4, 6, 8):
                counts = Counter()
                families = []
                for branch in range(2):
                    for start in range(0, words.shape[-1], 256):
                        normalized, codes, exponents = encode_pot(values[branch, :, start:start + 256], width)
                        for token in range(0, 128, 16):
                            row = episode(normalized[token:token + 16], codes[token:token + 16])
                            row.update(cfg_branch=branch, k_start=start, token_start=token)
                            families.append(row)
                            counts.update({key: value for key, value in row.items()
                                           if key not in ("cfg_branch", "k_start", "token_start", "code_state_bytes")})
                operator["policies"][str(width)] = dict(totals=dict(counts), families=families)
                totals[str(width)].update(counts)
                print("TIE_HOLD", call["block"], call["step"], call["operation"], width, dict(counts), flush=True)
            report["operators"].append(operator)
            save_report(output / "report.json", report)
    report.update(status="complete", totals={key: dict(value) for key, value in totals.items()})
    save_report(output / "report.json", report)
    print("TOTAL", report["totals"], flush=True)


if __name__ == "__main__":
    main()

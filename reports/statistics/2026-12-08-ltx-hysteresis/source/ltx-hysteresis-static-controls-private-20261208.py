"""Current-grid deadband hold curves on existing contiguous LTX inputs."""

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from numpy_archive_prefix import read_prefix
from tie_hold_reference_private_20261208 import greedy, held_updates
from ltx_tie_hold_grid_import_private_20261208 import encode_pot


CAPS = (.5,)


def episode(normalized, codes, exponents, cap):
    candidate = codes.copy()
    last = np.full(codes.shape[1], 1000, dtype=np.int16)
    for row in range(len(codes)):
        active = codes[row] != 0
        reuse = active & (np.abs(normalized[row] - last) <= cap)
        candidate[row] = np.where(reuse, last, codes[row])
        last = np.where(active, candidate[row], last)
    np.testing.assert_array_equal(candidate == 0, codes == 0)
    assert np.abs(normalized - candidate).max() <= cap
    if cap == .5:
        np.testing.assert_array_equal(candidate, greedy(normalized, codes))
    base = int(held_updates(codes).sum())
    changed = int(held_updates(candidate).sum())
    base_error = np.ldexp(normalized - codes, exponents[:, None])
    error = np.ldexp(normalized - candidate, exponents[:, None])
    return dict(values=codes.size, source_rows=len(codes), episodes=1,
                nonzero_values=int(np.count_nonzero(codes)), zeros=int((codes == 0).sum()),
                baseline_multiplier_updates=base, candidate_multiplier_updates=changed,
                incremental_multiplier_updates_avoided=base - changed,
                changed_values=int(np.count_nonzero(candidate != codes)),
                baseline_source_sse=float(np.sum(base_error ** 2)), candidate_source_sse=float(np.sum(error ** 2)),
                baseline_signed_source_error=float(base_error.sum()), candidate_signed_source_error=float(error.sum()),
                baseline_source_l1=float(np.abs(base_error).sum()), candidate_source_l1=float(np.abs(error).sum()))


def main():
    root = Path.cwd()
    output = root / "results/ltx-hysteresis-static-controls-private-20261208"
    output.mkdir(exist_ok=False)
    ops = Path(__file__).resolve().parent
    report = dict(status="running", **source_provenance(root, ["numpy_archive_prefix.py", "array_evidence_audit.py"]),
                  prototype_sha256=digest(Path(__file__)), helper_hashes={name: digest(ops / name) for name in (
                      "tie_hold_reference_private_20261208.py", "ltx_tie_hold_grid_import_private_20261208.py")},
                  cohort=16, k_group=256, caps=list(CAPS), operators=[], scope=[
                      "Known hysteresis/deadband idea; current-row containing POT grids, last-nonzero-code state, exact zero bypass and cohort resets. No learned statistics or activation calibration.",
                      "Same twelve old contiguous LTX inputs, independent CFG branches, all128 stored tokens; no model, weights, receiving product, new capture or tensor-output archive.",
                      "Caps are normalized error limits, not relative source-SSE or task-error guarantees. Scale changes outside raw integer products. Both baseline and candidate include natural holds across zero bypass.",
                      "Conditional multiplier-input change counts only; no gateable pipeline, valid retained product, unchanged psum, physical energy or current FP8 support assumed. All ordinary matrix rows and outputs remain required.",
                      "Prototype uses FP64 to evaluate binary exact source/code distances and errors. A live finite hardware predicate, sideband/ports and receiving/trajectory quality are separate unimplemented obligations."])
    save_report(output / "report.json", report)
    totals = {f"{width}/{cap}": Counter() for width in (2, 3, 5, 7) for cap in CAPS}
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
            assert hashlib.sha256(words.tobytes()).hexdigest() == call["bf16_bits_identity"]["sha256"]
            values = (words.astype(np.uint32) << 16).view(np.float32)
            assert np.isfinite(values).all()
            operator = dict(capture=capture, parent_sha256=digest(parent_path),
                            arrays=str(path.relative_to(root)), arrays_sha256=digest(path),
                            block=call["block"], step=call["step"], operation=call["operation"], policies={})
            for width in (2, 3, 5, 7):
                all_counts = {str(cap): Counter() for cap in CAPS}
                all_families = {str(cap): [] for cap in CAPS}
                for branch in range(2):
                    for start in range(0, words.shape[-1], 256):
                        normalized, codes, exponents = encode_pot(values[branch, :, start:start + 256], width)
                        for token in range(0, 128, 16):
                            for cap in CAPS:
                                row = episode(normalized[token:token + 16], codes[token:token + 16], exponents[token:token + 16], cap)
                                all_counts[str(cap)].update(row)
                                row.update(cfg_branch=branch, k_start=start, token_start=token)
                                all_families[str(cap)].append(row)
                for cap in CAPS:
                    key = f"{width}/{cap}"
                    counts = dict(all_counts[str(cap)])
                    operator["policies"][key] = dict(totals=counts, families=all_families[str(cap)])
                    totals[key].update(counts)
                    print("HYSTERESIS", call["block"], call["step"], call["operation"], key, counts, flush=True)
            report["operators"].append(operator)
            save_report(output / "report.json", report)
    report.update(status="complete", totals={key: dict(value) for key, value in totals.items()})
    save_report(output / "report.json", report)
    print("TOTAL", report["totals"], flush=True)


if __name__ == "__main__":
    main()

"""Source-only exact code-delta screen on old contiguous LTX inputs."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from numpy_archive_prefix import read_prefix
from one_sided_post_precision import encode_limit


def aligned_bytes(width, bits):
    return ((width * bits + 7) // 8 + 31) // 32 * 32


def episode(codes, token_start):
    counts = Counter(source_rows=len(codes), episodes=1)
    counts["baseline_mode_bytes"] = (2 * len(codes) + 7) // 8
    counts["candidate_mode_bytes"] = (3 * len(codes) + 7) // 8
    rows = []
    deltas = np.diff(codes.astype(np.int16), axis=0)
    for index, code in enumerate(codes):
        peak = int(np.abs(code).max())
        # Current-amax normalization reaches127 for each nonzero K group.
        assert peak in (0, 127)
        base_mode = "ZERO" if not peak else "RAW8"
        if index and peak:
            if np.array_equal(code, codes[index - 1]):
                base_mode = "REPEAT+"
            elif np.array_equal(code, -codes[index - 1]):
                base_mode = "REPEAT-"
        baseline = aligned_bytes(len(code), 8) if base_mode == "RAW8" else 0
        mode, size = base_mode, baseline
        delta_peak = None if index == 0 else int(np.abs(deltas[index - 1]).max())
        if index and baseline:
            assert delta_peak > 0
            for bits in (4, 6):
                candidate_size = aligned_bytes(len(code), bits)
                if delta_peak <= (1 << (bits - 1)) - 1 and candidate_size < size:
                    mode, size = f"DELTA{bits}", candidate_size
        counts["baseline_body_bytes"] += baseline
        counts["candidate_body_bytes"] += size
        counts["zero_rows"] += int(base_mode == "ZERO")
        counts["repeat_rows"] += int(base_mode.startswith("REPEAT"))
        counts["product_requests_per_n_panel"] += int(base_mode == "RAW8")
        counts["delta_rows"] += int(mode.startswith("DELTA"))
        counts[mode + "_rows"] += 1
        rows.append(dict(token=token_start + index, raw_max_abs=peak,
                         delta_max_abs=delta_peak, baseline_mode=base_mode, mode=mode))
    counts["baseline_total_bytes"] = counts["baseline_body_bytes"] + counts["baseline_mode_bytes"]
    counts["candidate_total_bytes"] = counts["candidate_body_bytes"] + counts["candidate_mode_bytes"]
    counts["incremental_bytes_saved"] = counts["baseline_total_bytes"] - counts["candidate_total_bytes"]
    # Offline code reconstruction, not another runtime product or a quality test.
    recovered = None
    for index, row in enumerate(rows):
        mode = row["mode"]
        if mode.startswith("DELTA"):
            recovered = recovered + deltas[index - 1]
        elif mode == "REPEAT-":
            recovered = -recovered
        elif mode != "REPEAT+":
            recovered = codes[index].copy()
        np.testing.assert_array_equal(recovered, codes[index])
    return dict(token_start=token_start, rows=rows, counts=dict(counts),
                delta_max_histogram=np.bincount(np.abs(deltas).max(axis=1), minlength=255).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, choices=(32, 128), default=32)
    args = parser.parse_args()
    root = Path.cwd()
    output = root / "results" / f"ltx-code-delta-{args.tokens}-private-20261208"
    output.mkdir(exist_ok=False)
    modules = sorted({Path(module.__file__).name for module in tuple(sys.modules.values())
                      if getattr(module, "__file__", None)
                      and Path(module.__file__).resolve().parent == root / "scripts"})
    report = dict(status="running", **source_provenance(root, modules),
                  prototype_sha256=digest(Path(__file__)), tokens_per_cfg_branch=args.tokens,
                  k_group=256, cohort=16, operators=[], limitations=[
                      "Old contiguous BF16 input operands only; no model, weights, new capture or tensor archive. Both CFG branches reset independently. Token order is native stored order, not a proved spatial/frame-neighbor order.",
                      "Current per-row/K256 containing-FP32 amax scale and RNE signed127 codes. Exact differences target those SAME codes; no activation calibration. No source-grid quality comparison or actual receiving products.",
                      "Strong baseline ZERO/RAW8/REPEAT+/REPEAT- uses2bit modes. Candidate addsDELTA4/6 using3bit modes,32B body alignment. Narrow mode only if body smaller. State reset each16rows/Kgroup/CFGbranch/call. Baseline repeat capacity is not incremental delta capacity.",
                      "No incremental matrix-call elision versus repeat baseline. Prefix raw integer add, current scale application, source differences/range reduction, physical memory traffic, ports and return ordering remain unpaid. Fixed256B input/128FP32 outputs unchanged; INT8 is proposed and not FP8 hardware.",
                      "Differential hardware already exists. This tests exact-code locality, not novelty, native finite receiver, full-network accuracy, cycles or energy. Mode metadata is a declared minimal packed format, not a delivered packet implementation.",
                  ])
    save_report(output / "report.json", report)
    totals = Counter()
    for name in ("ltx-contiguous-block0-20261207", "ltx-contiguous-depth-20261207"):
        parent_path = root / "results" / name / "report.json"
        parent = json.loads(parent_path.read_text())
        assert parent["status"] == "complete"
        for call in parent["calls"]:
            path = parent_path.parent / call["arrays"]
            assert digest(path) == call["arrays_sha256"]
            assert call["anchors_match_bytes"] and call["input_shape"][:2] == [2, 128]
            assert call["batch_boundaries"] == [0, 128, 256]
            bits, prefix = read_prefix(path, "bf16_bits", 2)
            assert bits.dtype == np.uint16 and list(bits.shape) == call["input_shape"]
            assert prefix["full_payload_bytes"] <= 8 * 1024**2
            assert hashlib.sha256(bits.tobytes()).hexdigest() == call["bf16_bits_identity"]["sha256"]
            values = (bits[:, :args.tokens].astype(np.uint32) << 16).view(np.float32)
            assert np.isfinite(values).all()
            operator = dict(capture=name, parent_report_sha256=digest(parent_path),
                            source_arrays=str(path.relative_to(root)),
                            source_arrays_sha256=call["arrays_sha256"], step=call["step"],
                            block=call["block"], operation=call["operation"],
                            input_shape=call["input_shape"], prefix=prefix, families=[])
            counts = Counter()
            for branch in range(2):
                for first in range(0, values.shape[-1], 256):
                    encoding = encode_limit(values[branch, :, first:first + 256], 127)
                    codes = encoding.codes.astype(np.int16)
                    for token in range(0, args.tokens, 16):
                        family = episode(codes[token:token + 16], token)
                        family.update(cfg_branch=branch, k_start=first, width=codes.shape[1],
                                      code_sha256=hashlib.sha256(codes[token:token + 16].tobytes()).hexdigest())
                        operator["families"].append(family)
                        counts.update(family["counts"])
            operator["totals"] = dict(counts)
            totals.update(counts)
            report["operators"].append(operator)
            save_report(output / "report.json", report)
            print("LTX_DELTA", call["step"], call["block"], call["operation"], dict(counts), flush=True)
    report.update(status="complete", totals=dict(totals))
    save_report(output / "report.json", report)
    print("TOTAL", dict(totals), flush=True)


if __name__ == "__main__":
    main()

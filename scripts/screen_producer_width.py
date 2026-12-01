#!/usr/bin/env python3
"""Screen lossless source-code widths on deduplicated native video samples.

This estimates explicitly described containers, without implementing a
variable-width codec or attributing byte counts to chip energy or cycles.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from continuation_codec import encode
from activation_pilot import ROOT, revision
from report_winograd import write_table


def required_widths(codes):
    """Minimum two's-complement width per32 values; zero groups use width0."""
    if codes.dtype != torch.int8 or codes.shape[-1] != 32:
        raise ValueError("INT8 child groups of32 values required")
    low, high = codes.int().amin(-1), codes.int().amax(-1)
    widths = torch.zeros_like(low)
    for bits in range(1, 9):
        missing = (widths == 0) & ((low != 0) | (high != 0))
        fits = (low >= -(1 << (bits - 1))) & (high < (1 << (bits - 1)))
        widths[missing & fits] = bits
    return widths


def sampled_pixels(row, data, *, maximum_frame=None):
    """Deduplicate complete producer pixels within one native call.

    Captured windows have channel-major order. Geometric spatial and causal
    padding are separated before aggregation; neither is data sparsity.
    """
    if maximum_frame is not None and (not isinstance(maximum_frame, int) or isinstance(maximum_frame, bool) or maximum_frame < 1):
        raise ValueError("positive optional temporal source prefix required")
    batch, channels, _, height, width = row["padded_shape"]
    values, positions = data["source"], data["positions"]
    if (values.ndim != 4 or values.shape[1] != 4 or values.shape[2] != len(positions)
            or values.shape[-1] != channels * 9 or len(set(positions.tolist())) != len(positions)
            or np.any(positions < 0) or np.any(positions >= batch * (height - 2) * (width - 2))):
        raise ValueError("bounded paired native windows and unique positions required")
    tensors = torch.from_numpy(values.copy())
    if not torch.isfinite(tensors).all() or not torch.equal(tensors, tensors.bfloat16().float()):
        raise ValueError("native sample must contain exact finite BF16 values")
    values = values.reshape(*values.shape[:3], channels, 3, 3).transpose(0, 1, 2, 4, 5, 3)
    pixels = {}
    for pair, frame, spatial, ky, kx in np.ndindex(*values.shape[:-1]):
        image, position = divmod(int(positions[spatial]), (height - 2) * (width - 2))
        top, left = divmod(position, width - 2)
        key = image, 2 * pair + frame, top + ky, left + kx
        vector = values[pair, frame, spatial, ky, kx]
        if key in pixels:
            if vector.tobytes() != pixels[key].tobytes():
                raise ValueError("overlapping native source samples disagree")
        else:
            pixels[key] = vector.copy()
    groups = {name: [] for name in ("interior", "temporal_padding", "spatial_padding")}
    front = max(0, 2 - (row["cache_shape"][2] if row.get("cache_shape") else 0))
    for (_, frame, y, x), vector in pixels.items():
        if maximum_frame is not None and frame >= maximum_frame:
            continue
        scope = ("spatial_padding" if y in (0, height - 1) or x in (0, width - 1)
                 else "temporal_padding" if frame < front else "interior")
        if scope != "interior" and np.any(vector != 0):
            raise ValueError("geometric padding is not zero")
        groups[scope].append(vector)
    return {scope: torch.from_numpy(np.stack(rows)).bfloat16()
            for scope, rows in groups.items() if rows}


def storage_counts(values):
    if (values.dtype != torch.bfloat16 or values.ndim != 2 or not values.numel()
            or values.shape[-1] % 256):
        raise ValueError("nonempty complete BF16 pixel vectors with C divisible256 required")
    codes = encode(values, group=256, with_continuation=False).codes.reshape(-1, 8, 32)
    widths = required_widths(codes)
    code_bytes = 4 * widths.sum(-1)
    side_bytes = 4 * (widths != 0).sum(-1)
    # Eight child-width nibbles and a32-bit pointer per coarse256 group.
    block_bytes = code_bytes + side_bytes + 8
    header_bytes = 3 * ((codes.shape[0] + 1) // 2)
    return {"pixels": len(values), "source_values": values.numel(),
            "child_width_histogram": torch.bincount(widths.flatten(), minlength=9).tolist(),
            "fixed_continuation_bytes": values.numel() + values.numel() // 8 + header_bytes,
            "fixed_plain_bytes": values.numel() + header_bytes,
            "variable_code_side_descriptor_offset_header_bytes": int(block_bytes.sum()) + header_bytes,
            "variable_per_block_32B_aligned_plus_header_bytes": int(((block_bytes + 31) // 32 * 32).sum()) + header_bytes,
            "raw_bf16_bytes": 2 * values.numel(), "all_zero_children": int((widths == 0).sum())}


def screen(capture, output):
    report_path = capture / "report.json"
    report = json.loads(report_path.read_text())
    if report["status"] != "complete" or not report["capture_matches_native"]:
        raise ValueError("complete native-preserving capture required")
    calls, skipped, rows = [], [], []
    for number, row in enumerate(report["calls"]):
        if "arrays" not in row:
            continue
        if row["padded_shape"][1] % 256:
            skipped.append({"call": number, "layer": row["layer"], "channels": row["padded_shape"][1]})
            continue
        sample = capture / row["arrays"]
        if hashlib.sha256(sample.read_bytes()).hexdigest() != row["arrays_sha256"]:
            raise ValueError("native sample hash changed")
        with np.load(sample, allow_pickle=False) as data:
            groups = sampled_pixels(row, data)
        counts = {scope: storage_counts(values) for scope, values in groups.items()}
        calls.append({"call": number, "layer": row["layer"], "sample_sha256": row["arrays_sha256"], "groups": counts})
        rows.extend({"call": number, "layer": row["layer"], "scope": scope,
                     **{key: value for key, value in counts[scope].items() if key != "child_width_histogram"},
                     **{f"width{b}_groups": count for b, count in enumerate(counts[scope]["child_width_histogram"])}}
                    for scope in counts)
    aggregate = {}
    for scope in ("interior", "temporal_padding", "spatial_padding"):
        scoped = [call["groups"][scope] for call in calls if scope in call["groups"]]
        if not scoped:
            continue
        totals = {key: sum(row[key] for row in scoped) for key in scoped[0] if key != "child_width_histogram"}
        totals["child_width_histogram"] = [sum(row["child_width_histogram"][b] for row in scoped) for b in range(9)]
        aggregate[scope] = totals
    sources = ("screen_producer_width.py", "continuation_codec.py", "range_class_headers.py",
               "winograd_input_encoding.py")
    result = {"schema": 1, "kind": "sampled-producer-lossless-width-screen",
              "experiments": revision(ROOT), "torch": torch.__version__, "numpy": np.__version__,
              "source_sha256": {name: hashlib.sha256((ROOT / "scripts" / name).read_bytes()).hexdigest()
                                for name in sources},
              "capture_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
              "calls": calls, "skipped_non256_calls": skipped, "aggregate": aggregate,
              "limitations": [
                  "Only deterministic captured spatial rows from native paired calls; not a full-network width census",
                  "Deduplicated within each native call, not across graph or persistent temporal caches",
                  "Only C divisible256 is evaluated; spatial/temporal padding is not data sparsity",
                  "Estimated containers include child descriptors,32-bit offsets and globally paired12-bit range headers",
                  "The32-byte scenario aligns each code/side/descriptor/offset block; headers remain a separate packed stream",
                  "No variable-width codec, modified full-model output, bank timing or energy result is established",
              ]}
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    write_table(output / "calls.csv", rows)
    print(json.dumps(aggregate))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    screen(args.capture, args.output)


if __name__ == "__main__":
    main()

"""Conditional fixed-K issue counts for dense 3x3 spatial/video convolutions.

Each executed causal chunk is counted independently. These are primitive issue
and full transformed-weight payload counts, not timing or energy. Transform
work, ports, scale metadata and partial-output storage remain separate costs.
"""

import argparse
import json
from pathlib import Path

from report_winograd import write_table


def ceiling(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def mappings(call: dict, *, block: int = 256, columns: int = 128) -> list[dict]:
    dimensions = call["dimensions"]
    kernel = call["kernel"]
    if (dimensions not in (2, 3) or call["groups"] != 1
            or kernel[-2:] != [3, 3] or any(s != 1 for s in call["stride"])
            or any(d != 1 for d in call["dilation"]) or block not in (128, 256)
            or columns < 1 or (dimensions == 3 and kernel[0] not in (1, 3))):
        return []
    batch, outputs, *spatial = call["output_shape"]
    time, height, width = spatial if dimensions == 3 else (1, *spatial)
    channels = call["channels"]
    if min(batch, outputs, time, height, width, channels) < 1:
        raise ValueError("nonempty convolution geometry required")
    temporal = kernel[0] if dimensions == 3 else 1
    output_windows = ceiling(outputs, columns)
    schemes = [("packed-implicit", time * height * width, temporal * 9 * channels,
                1, temporal * 9),
               ("spatial-f2", time * ceiling(height, 2) * ceiling(width, 2),
                temporal * channels, 16, temporal * 16),
               ("spatial-f4", time * ceiling(height, 4) * ceiling(width, 4),
                temporal * channels, 36, temporal * 36)]
    if dimensions == 3 and temporal == 3:
        schemes.append(("full-3d-f2", ceiling(time, 2) * ceiling(height, 2) * ceiling(width, 2),
                        channels, 64, 64))
    rows = []
    for name, patches, reduction, planes, weight_expansion in schemes:
        groups = ceiling(reduction, block)
        issued = batch * patches * planes * groups * output_windows
        padded_slots = issued * block * columns
        rows.append({
            "mapping": name, "K": block, "N": columns,
            "input_channels": channels, "output_channels": outputs,
            "output_shape": json.dumps(call["output_shape"], separators=(",", ":")),
            "temporal_kernel": temporal, "planes": planes,
            "source_patches": batch * patches, "logical_reduction_per_plane": reduction,
            "K_groups_per_plane": groups, "output_windows": output_windows,
            "issued_partial_vectors": issued,
            "physical_multiply_slots": padded_slots,
            "original_convolution_macs": batch * time * height * width * outputs * channels * temporal * 9,
            "logical_transformed_weights": weight_expansion * channels * outputs,
            "padded_operand_weight_values": planes * groups * block * output_windows * columns,
            "chunk_temporal_output_positions": time,
        })
    return rows


def profile(document: dict) -> list[dict]:
    rows = []
    for index, call in enumerate(document["geometry"]["convolution_calls"]):
        for block in (128, 256):
            rows.extend({"model": document["model"], "call_index": index,
                         "layer": call["name"], **row} for row in mappings(call, block=block))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [row for path in args.profile for row in profile(json.loads(path.read_text()))]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_table(args.output, rows)
    print(f"Counted {len(rows)} mapping/physical-K cases across executed chunks")


if __name__ == "__main__":
    main()

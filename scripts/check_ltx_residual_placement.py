"""Price descriptor-free static ingress and explicit relocation of a live residual."""

import argparse
import json
from pathlib import Path

from check_ltx_exact_ingress_fifo import CAPTURE
from check_ltx_ingress_geometry_transfer import compare, load
from ltx_direct_ring_capture import CONTROL, PRIOR
from ltx_spatial_pair_service import ARENA, BF16_BYTES, VECTOR_LANES, WIDTH, div_up


def run(frontier):
    control, control_hash = load(CONTROL)
    archive, archive_hash = load(PRIOR)
    report, capture_hash = load(CAPTURE / "report.json.gz")
    assert frontier["archive_sha256"] == archive_hash
    assert frontier["control_sha256"] == control_hash
    assert frontier["capture_sha256"] == capture_hash
    assert frontier["capacity"] == ARENA and frontier["passes"] == 4
    evidence = next(row for row in archive["evidence"] if row["resolution"] == 256)
    spatial = next(row for row in evidence["configurations"] if row["case"] == "spatial-sfc46")
    baseline = min((row for row in frontier["rows"] if row["packed"]), key=lambda row: row["result"])
    assert not baseline["fits_argument"]
    # One independently addressed beat in result SRAM for restoring
    # the relocated residual through the existing vector consumer.
    spill = WIDTH + div_up(baseline["result_relief"], WIDTH) * WIDTH
    assert spill < frontier["residual"]
    rows = []
    for relocation in (0, spill):
        for fixed_geometry in (False, True):
            delays = (1,) if fixed_geometry else (None, 1)
            layers = [
                compare(report["calls"][i], spatial["calls"][i],
                        control["transform_ticks"], control["inverse_terms"], ARENA,
                        latencies=delays, result_relocation=relocation, fixed_geometry=fixed_geometry)
                for i in (12, 13)
            ]
            output = layers[0]["output"]
            residual = output * BF16_BYTES
            assert residual == frontier["residual"] == layers[1]["residual"]
            bridge = div_up(6 * output, VECTOR_LANES) + div_up(2 * residual, WIDTH)
            join = div_up(output, VECTOR_LANES) + div_up(3 * residual, WIDTH)
            # Issue the copy before the first convolution and reload
            # after the second. Charge read and write as separate beats
            # on a shared 256 B/tick service in each transfer.
            copy = 2 * div_up(relocation, WIDTH)
            pair = []
            for a, b in zip(*(layer["plans"] for layer in layers), strict=True):
                first = copy + a["finish"] + bridge
                final = first + b["finish"] + copy + join
                for plan in (a, b):
                    assert all(record["result_reserved"] <= ARENA for record in plan["records"])
                    assert all(record["reserved_argument"] <= ARENA for record in plan["records"])
                pair.append(dict(delay=a["delay"], bridge_ready=first, finish=final,
                                 loads=[a["loads"], b["loads"]]))
            rows.append(dict(fixed_geometry=fixed_geometry, relocation=relocation,
                             extra_dma_ticks=2 * copy, pair=pair, layers=layers))
            print(fixed_geometry, relocation, pair, flush=True)
    return dict(rows=rows, capacity=ARENA, retained_head_bytes=32,
                archive_sha256=archive_hash, control_sha256=control_hash, capture_sha256=capture_hash)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frontier", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(json.loads(args.frontier.read_bytes())), separators=(",", ":")) + "\n")

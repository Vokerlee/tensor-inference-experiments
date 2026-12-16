"""Obtain the exact per-copy relaxation from four independent 9-tap windows."""

import argparse
import gzip
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import zipfile

from bf16_common_lattice import grouped
from conv_budgeted_issues import biases, blocks, weights
from conv_joint_relu import block_support
from conv_shared_source_decisions import load_sources
from conv_shared_spatial_residual import archive


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-independent-window-optimum-20261216/protocol.json"


def vectors(records):
    """Expand all signed contribution sums and sort by saved issues."""
    rows = [(0, (0,) * len(records[0]))]
    for index, record in enumerate(records):
        rows += [(mask | (1 << index), tuple(a + b for a, b in zip(row, record, strict=True)))
                 for mask, row in rows]
    return sorted(rows, key=lambda row: (-row[0].bit_count(), row[0]))


def choose(window, cap, reference, amplitude, denominator):
    def passing(delta, robust):
        if robust:
            return all(max(max(0, z + high) - max(0, z), max(0, z) - max(0, z + low))
                       * denominator <= amplitude
                       for z, low, high in zip(cap, delta[1::3], delta[2::3], strict=True))
        return all(abs(max(0, z + change) - max(0, z)) * denominator <= amplitude
                   for z, change in zip(reference, delta[0::3], strict=True))

    return [next(mask for mask, delta in window if passing(delta, robust))
            for robust in (True, False)]


def solve(case, source, raw, owner_certs, group):
    filters = weights(256, source["active_outputs"], case["family"])
    windows, heads = [[] for _ in range(4)], [[] for _ in range(4)]
    for packet, block in enumerate(blocks(raw, filters, source["active_outputs"], "im2col")):
        site = packet // 9
        recorded = case["records"][packet]
        box = block_support(*block, case["bits"], group, 1, recorded["header"])
        coord = range(site, len(case["reference"]), 4)
        head = [box["source"][index] for index in coord]
        heads[site].append(head)
        delta = [value for index in coord for value in (recorded["error"][index],
                                                        box["lower"][index], box["upper"][index])]
        windows[site].append(delta)
    candidates = [vectors(window) for window in windows]
    cap = [list(map(sum, zip(*head, strict=True))) for head in heads]
    result = {}
    for (receiver, bias), denominator in product(
        biases(case["reference"]).items(), source["budget_denominators"]
    ):
        choices = [choose(window, [head + offset for head, offset in zip(cap[site], bias[site::4],
                                                                        strict=True)],
                          [z + b for z, b in zip(case["reference"][site::4], bias[site::4],
                                                 strict=True)],
                          case["amplitude"], denominator)
                   for site, window in enumerate(candidates)]
        scope = f"{receiver}/{denominator}"
        result[scope] = {}
        for mode, masks in zip(("safe", "realized"), zip(*choices, strict=True), strict=True):
            count = sum(mask.bit_count() for mask in masks)
            assert count >= owner_certs["selected"][scope][mode]["copies"]
            result[scope][mode] = dict(copies=count, masks=masks)
    return dict(**{name: case[name] for name in ("key", "path", "family", "bits")},
                choices=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    owner_spec = json.loads(archive(spec, "owner_protocol"))
    source, expected, _ = load_sources(owner_spec)
    with zipfile.ZipFile(BytesIO(archive(spec, "owner_evidence"))) as box:
        owners = json.loads(gzip.decompress(box.read("summary.json.gz")))["cases"]
    raw = {key: [(a >> 16, b >> 16) for a, b in values]
           for capture in source["archives"] for key, values in grouped(capture, source)}
    direct = [case for case in expected if case["path"] == "im2col"]
    results = []
    for case, owner in zip(direct, owners, strict=True):
        assert all(case[key] == owner[key] for key in ("key", "bits", "family", "path"))
        results.append(solve(case, source, raw[tuple(case["key"])], owner,
                             owner_spec["range_lanes"]))
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), cases=results)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report, separators=(",", ":")).encode() + b"\n", mtime=0))
    print(f"Optimized independent window choices on {len(results)} archived cases", flush=True)


if __name__ == "__main__":
    main()

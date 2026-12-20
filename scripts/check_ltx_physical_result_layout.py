"""Audit page placement and exact last-read reuse in the first LTX upsampling block."""

import argparse
from functools import lru_cache, partial
import gzip
from hashlib import sha256
import json
from pathlib import Path

from check_ltx_exact_ingress_fifo import CAPTURE, HEAD, WORD
from check_ltx_ingress_geometry_transfer import compare, load
from ltx_direct_ring_capture import CONTROL, PRIOR
from ltx_spatial_pair_service import ARENA, BF16_BYTES, FP32_BYTES, RHS, VECTOR_LANES, WIDTH, div_up


REPORT = PRIOR.parent.parent / "2026-12-20-ltx-ingress-result-cut/placement.json.gz"
PAGE = 4096
QUEUE = PAGE
CASES = {
    "frozen": (True, 213248, False, WIDTH, 0),
    "physical_raw": (False, 0, False, PAGE, QUEUE),
    "physical_separate": (True, 217088, False, PAGE, QUEUE),
    "physical_larger_spill": (True, 221184, False, PAGE, QUEUE),
    "physical_reuse": (True, 0, True, PAGE, QUEUE),
    "physical_raw_reuse": (False, 0, True, PAGE, QUEUE),
}


def allocate(regions):
    end = 0
    result = []
    for name, length, alignment in regions:
        if length == 0:
            continue
        start = div_up(end, alignment) * alignment
        end = start + length
        result.append((name, start, end))
    assert all(a[2] <= b[1] for a, b in zip(result, result[1:]))
    return tuple(result), end


@lru_cache(maxsize=None)
def result_layout(size, planes, channels, residual, spill, reuse, grain, queue):
    plane_patch = planes * channels * FP32_BYTES
    spatial_patch = 16 * channels * FP32_BYTES
    assert spatial_patch <= plane_patch
    regions, extent = allocate((
        ("transformed_planes", size * plane_patch, grain),
        ("spatial_first" if reuse else "spatial_all", (1 if reuse else size) * spatial_patch, grain),
        ("retained_residual", residual - spill, grain),
        ("relocation_stage", WIDTH if spill else 0, WIDTH),
        ("neighbor_queue", queue, grain),
    ))
    _, planes_base, _ = regions[0]
    _, spatial_base, _ = regions[1]
    wave = {i: (planes_base + i * plane_patch, planes_base + (i + 1) * plane_patch) for i in range(size)}
    outputs = []
    for patch in range(size):
        if reuse and patch:
            # The entire previous patch's ordered inverse has retired.
            address = planes_base + (patch - 1) * plane_patch
        else:
            address = spatial_base + (0 if reuse else patch * spatial_patch)
        span = address, address + spatial_patch
        assert span[0] % WIDTH == 0
        assert all(span[1] <= low or span[0] >= high for low, high in (*wave.values(), *outputs))
        wave.pop(patch)
        outputs.append(span)
    assert not wave
    return regions, extent, tuple(outputs)


def argument_parts(components, fifo, packing, grain):
    ring, captured, encoded, stage = components
    if packing is None:
        return [(name, size, grain) for name, size in (ring, captured, encoded, ("raw_ingress", fifo), stage)]
    payload = div_up(packing["queue_peak"], WIDTH) * WIDTH
    staging = div_up(packing["temporary_peak"], WIDTH) * WIDTH
    descriptor = div_up(packing["metadata_peak"], WORD) * WORD
    assert payload + staging + descriptor + HEAD == fifo
    return [(name, size, grain) for name, size in (ring, captured, encoded, ("fifo_payload", payload))] + [
        ("fifo_staging", staging, WIDTH), ("fifo_descriptor", descriptor, WORD), ("fifo_head", HEAD, WORD),
        (stage[0], stage[1], WIDTH),
    ]


def address_plan(components, fifo, packing, size, planes, channels, residual, spill, argument_cap,
                 *, reuse, grain, queue):
    if spill:
        assert spill % WIDTH == 0
    result, peak, outputs = result_layout(size, planes, channels, residual, spill, reuse, grain, queue)
    if peak > ARENA:
        return None
    if grain == WIDTH and not queue:
        # Keep the published abstract trace as a reproduction control.
        fixed = sum(length for _, length in components) + fifo
        credit = (argument_cap - fixed) // RHS
        if credit < 2:
            return None
        return dict(credit=credit, minimum_argument=fixed + 2 * RHS, reserved_argument=fixed + credit * RHS,
                    result_reserved=peak)
    parts = argument_parts(components, fifo, packing, grain)
    args, minimum = allocate((*parts, ("rhs0", RHS, grain), ("rhs1", RHS, grain)))
    if minimum > argument_cap:
        return None
    credit, end = 2, minimum
    while (start := div_up(end, grain) * grain) + RHS <= argument_cap:
        args += ((f"rhs{credit}", start, start + RHS),)
        end = start + RHS
        credit += 1
    # Charge one output-range update per patch for the aliased layout.
    return dict(credit=credit, minimum_argument=minimum, reserved_argument=end, result_reserved=peak,
                address_ticks=size if reuse else 0, argument_layout=args, result_layout=result, spatial_outputs=outputs)


def run(case):
    fixed_geometry, spill, reuse, grain, queue = CASES[case]
    archived_bytes = REPORT.read_bytes()
    archived = json.loads(gzip.decompress(archived_bytes))
    archive, archive_hash = load(PRIOR)
    control, control_hash = load(CONTROL)
    report, capture_hash = load(CAPTURE / "report.json.gz")
    assert [archive_hash, control_hash, capture_hash] == [
        archived["archive_sha256"], archived["control_sha256"], archived["capture_sha256"],
    ]
    evidence = next(r for r in archive["evidence"] if r["resolution"] == 256)
    spatial = next(r for r in evidence["configurations"] if r["case"] == "spatial-sfc46")
    # The normalized incoming operands and padding are checked independently
    # on both captured convolutions, although their resource models agree.
    layout = partial(address_plan, reuse=reuse, grain=grain, queue=queue)
    layers = [compare(report["calls"][i], spatial["calls"][i], control["transform_ticks"],
                      control["inverse_terms"], ARENA, latencies=(1,) if fixed_geometry else (None,),
                      result_relocation=spill, fixed_geometry=fixed_geometry, address_plan=layout)
              for i in (12, 13)]
    first, second = [layer["plans"][0] for layer in layers]
    output = layers[0]["output"]
    residual = output * BF16_BYTES
    assert residual == layers[1]["residual"]
    bridge = div_up(6 * output, VECTOR_LANES) + div_up(2 * residual, WIDTH)
    join = div_up(output, VECTOR_LANES) + div_up(3 * residual, WIDTH)
    copy = 2 * div_up(spill, WIDTH)
    pair = dict(bridge_ready=copy + first["finish"] + bridge,
                finish=2 * copy + first["finish"] + bridge + second["finish"] + join,
                loads=[first["loads"], second["loads"]])
    # Optional conservative materialization: write every FP32 spatial
    # patch to backing, then bring it back for the already priced reader.
    # These are counted on both endpoints, with no overlap.
    explicit_handoff = 4 * div_up(output * FP32_BYTES, WIDTH)
    pair["serialized_handoff"] = dict(bridge_ready=pair["bridge_ready"] + explicit_handoff,
                                       finish=pair["finish"] + 2 * explicit_handoff)
    if case == "frozen":
        old = next(row for row in archived["rows"] if row["fixed_geometry"] and row["relocation"] == spill)
        for actual, expected in zip(layers, old["layers"], strict=True):
            assert actual["plans"] == expected["plans"]
        assert {k: pair[k] for k in ("bridge_ready", "finish", "loads")} == {
            k: v for k, v in old["pair"][0].items() if k != "delay"
        }
    return dict(case=case, grain=grain, queue=queue, spill=spill, reuse=reuse, pair=pair, layers=layers,
                source_sha256=sha256(archived_bytes).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.case), separators=(",", ":")) + chr(10), encoding="utf-8")

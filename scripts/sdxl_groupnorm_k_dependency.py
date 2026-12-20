"""Extract GroupNorm-to-K dependencies and price map-wide early partial state."""

import argparse
import gzip
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
import struct

from sdxl_shortcut_retention_frontier import ARCHIVE, MIB, PANEL, ROOT, TILE, shortcuts


BARRIER = ROOT / "reports/statistics/2026-12-20-sdxl-barrier-allocation/result.json"
PHYSICAL_GLOBAL = 64 * MIB
NORM_EVENTS = {512: (106, 109), 256: (136, 139)}
QUOTAS = (0, 32, 64)


def supports(channels, groups, order, spatial):
    """List group and producer panel prerequisites in each fixed K order."""
    width = channels // groups
    assert width * groups == channels and PANEL % width == 0
    if order == "channel_first":
        channel_stream = [channel for channel in range(channels) for _ in range(spatial)]
    else:
        channel_stream = list(range(channels)) * spatial
    assert len(channel_stream) % PANEL == 0
    mapping = []
    for i in range(0, len(channel_stream), PANEL):
        emitted = channel_stream[i:i+PANEL]
        group_ids = sorted({c // width for c in emitted})
        producer_panels = sorted({c // PANEL for c in emitted})
        mapping.append(dict(k_panel=i // PANEL, group_ids=group_ids, producer_panels=producer_panels))
    partial = []
    for produced in range(1, channels // PANEL + 1):
        prefix = 0
        for consumer in mapping:
            if max(consumer["producer_panels"]) >= produced:
                break
            prefix += 1
        partial.append(prefix)
    return dict(order=order, groups_per_producer_panel=PANEL // width, panels=mapping,
                issuable_prefix_by_producer_panels=partial)


def reconstruct_source():
    record = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    events = {e["id"]: e for e in record["events"]}
    cases = []
    for cut in shortcuts(record):
        norm_id, conv_id = NORM_EVENTS[cut["k"]]
        norm, conv = events[norm_id], events[conv_id]
        assert norm["operation"] == "aten.group_norm.default" and conv["operation"] == "aten.conv2d.default"
        channels = norm["inputs"][0]["shape"][1]
        outgoing, incoming, kh, kw = conv["inputs"][1]["shape"]
        assert outgoing == incoming == channels == cut["n"] and (kh, kw) == (3, 3)
        assert events[norm_id+1]["operation"] == "aten.silu.default"
        assert not events[norm_id+2]["operator_options"]["train"]
        # Storage IDs derive from the traced tensors through these vector events.
        previous = norm
        for event_id in range(norm_id+1, conv_id+1):
            event = events[event_id]
            assert event["inputs"][0]["storage"] == previous["outputs"][0]["storage"]
            previous = event
        groups = norm["operator_options"]["num_groups"]
        cases.append(dict(k=cut["k"], channels=channels, rows=cut["rows"], groups=groups,
                          norm=norm_id, conv=conv_id, kernels=kh * kw,
                          contracts=[supports(channels, groups, order, kh * kw)
                                     for order in ("channel_first", "spatial_first")]))
    return cases


def archive_dma(profiles, plan):
    return sum(link["count"] * profiles[link["tile_case"]]["service_by_resource"]["dma"]
               for link in plan["tile_counts"])


def retained_feedback_floor(cut, recorded, dma):
    """Charge one exact FP32 handoff over a fixed inherited DMA inventory."""
    result = []
    eligible = any(row["issuable_prefix_by_producer_panels"][0] > 0
                   and len(row["issuable_prefix_by_producer_panels"]) > 1 for row in cut["contracts"])
    for profile in recorded["profiles"]:
        if profile["quota_mib"] not in QUOTAS:
            continue
        baseline = profile["pooled"]
        reservation = baseline["persistent_bytes"]
        # Grant all free global memory to feedback. Working result RAM
        # can retain one additional tile panel, already charged baseline.
        free = PHYSICAL_GLOBAL - reservation + TILE * PANEL * 4
        dma_ticks = archive_dma(recorded["candidates"], baseline)
        room = baseline["ticks"] - dma_ticks
        assert room >= 0
        for active_panels in sorted({1, cut["channels"] // PANEL}):
            fp32_row = active_panels * PANEL * 4
            state = fp32_row * cut["rows"]
            minimum_spill = max(0, state - free)
            assert minimum_spill % dma == 0
            extra_backing = 2 * minimum_spill
            floor = dma_ticks + extra_backing // dma
            # This rounds towards a larger admissible upper bound and
            # grants ideal overlap of all non-DMA work.
            rows_upper = min(cut["rows"], (free + room * dma // 2) // fp32_row)
            result.append(dict(shortcut_mib=profile["quota_mib"], active_panels=active_panels,
                               early_logically_allowed=eligible, reference=baseline["ticks"],
                               inherited_dma_ticks=dma_ticks, retained_shortcut_bytes=reservation,
                               optimistic_free_feedback_bytes=free, map_fp32_bytes=state,
                               minimum_additional_backing_bytes=extra_backing,
                               excludes_map_resident_without_backing=bool(minimum_spill), dma_floor=floor,
                               no_strict_gain_at_fixed_inventory=floor >= baseline["ticks"],
                               maximum_rows_to_match_reference_under_dma_bound=rows_upper))
    return result


def same_order_control():
    """Check continuation and a K reassociation witness in declared FP32."""
    def f32(x):
        return struct.unpack("<f", struct.pack("<f", x))[0]

    def reduce(values, initial=0.0):
        for value in values:
            initial = f32(initial + value)
        return initial

    # These three terms individually fit in BF16. FP32 accumulation is
    # rounded after every update; the serialized continuation is FP32.
    values = (2**24, 1, -(2**24))
    unbroken = reduce(values)
    restored = reduce(values[2:], f32(reduce(values[:2])))
    changed = reduce((values[0], values[2], values[1]))
    assert unbroken == restored == 0 and changed == 1
    # Two independent GroupNorm groups, each with two channels at two
    # positions. The first group's normalized output can be computed
    # before the other group when its own spatial reduction is complete.
    def normalize(group):
        center = f32(sum(group) / len(group))
        var = f32(sum(f32((x - center) ** 2) for x in group) / len(group))
        return tuple(f32((x - center) / sqrt(var + 1e-6)) for x in group)

    first = (0.25, 1.0, -0.75, 2.0)
    second = (-1.0, 0.125, 3.0, -2.0)
    early = normalize(first)
    delayed = [normalize(group) for group in (first, second)]
    assert early == delayed[0]
    assert normalize(first[:2]) != early[:2]
    return dict(continuous=unbroken, continued_fp32=restored, changed_order=changed,
                group_release_matches=True, incomplete_spatial_group_changes_output=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inherited = BARRIER.read_bytes()
    baseline = json.loads(inherited)
    for cut in (cases := reconstruct_source()):
        record = next(row for row in baseline["results"] if row["k"] == cut["k"] and not row["reader"])
        cut["paid_feedback_floor"] = retained_feedback_floor(cut, record, baseline["dma"])
        print(cut["k"], [(c["order"], c["issuable_prefix_by_producer_panels"]) for c in cut["contracts"]],
              cut["paid_feedback_floor"], flush=True)
    output = dict(status="complete", source_sha256=sha256(ARCHIVE.read_bytes()).hexdigest(),
                  baseline_sha256=sha256(inherited).hexdigest(), cases=cases, finite=same_order_control())
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(output, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()

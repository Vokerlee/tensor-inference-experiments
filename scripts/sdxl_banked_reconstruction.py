"""Compare addressed SDXL tile feeds and compose their spatial-barrier forecasts."""

import argparse
from collections import Counter
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path

from sdxl_barrier_allocation import PhaseCalendar, QUOTAS, allocation_frontier, serialize
from sdxl_groupnorm_shared_source import CONTROL, candidate, graph_contract
from sdxl_groupnorm_stream import BANKS, CHANNELS, ROLLING_WORDS, STRIDE_WORDS, WORD, bank_window
from sdxl_shortcut_layer_calendar import CHUNK, HALO, SIDE, replay
from sdxl_shortcut_retention_frontier import ARCHIVE, MIB, PANEL, ROOT, TILE, ceil_div, shortcuts


MAP = ROOT / "reports/statistics/2026-12-20-sdxl-barrier-allocation/result.json"
PREVIOUS = ROOT / "reports/statistics/2026-12-20-sdxl-groupnorm-shared-source/result.json"
COUNTS = ("early", "projected_resident", "raw_resident")
MODES = ("shortcut-first", "rematerialize-fused", "rematerialize-staged", "rematerialize-locked")


class AddressedPhase(PhaseCalendar):
    def simulate(self, policy, capture_rows=False):
        result = super().simulate(policy, capture_rows)
        return dict(**result, conv1=self.conv1)

    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        parent, = next(task[3] for task in self.tasks if task[2] == "norm2_statistics")
        self.conv1 = finished[parent]
        assert self.conv1 <= self.fence_tick


@lru_cache(maxsize=None)
def gather(shortcut, block, index, rows, origin):
    if not shortcut:
        assert origin == 0
        return bank_window(block, index, rows)[0]

    # One spatial point and eight 16-channel words. A late contiguous
    # source part may be packed independently, but rotating all eight
    # equally leaves the same conflicts for that position.
    service = 0
    for pixel in range(origin + index * CHUNK, origin + index * CHUNK + rows):
        y, x = divmod(pixel, SIDE)
        position = (y + 1) * HALO + x + 1
        slab = block * (PANEL // CHANNELS)
        words = [(slab + group) * STRIDE_WORDS + position for group in range(PANEL // CHANNELS)]
        assert len(set(words)) == PANEL // CHANNELS
        banks = Counter(word % BANKS for word in words)
        assert sorted(banks.values()) == [1] * BANKS
        service += max(banks.values())
    return service


def bank_reservation(cut):
    # A single working halo in the first phase. Conv2 can coexist
    # with a separately packed late shortcut in the second phase.
    halo = (STRIDE_WORDS - HALO**2) * WORD
    interior = (ceil_div(SIDE**2, BANKS) * BANKS + 1 - SIDE**2) * WORD
    padded = max(cut["k"] // CHANNELS * halo,
                 cut["n"] // CHANNELS * halo + cut["k"] // CHANNELS * interior)
    return padded + ROLLING_WORDS * WORD


def static_tile(cut, dma, plan, reader, *, banked):
    args = dict(zip(COUNTS, plan["static_counts"], strict=True))
    row = replay(cut, dma, reader, plan["reserved"], args, plan["order"], plan["late_runs_first"],
                 calendar_type=AddressedPhase, gather=gather if banked else None,
                 gather_bytes=bank_reservation(cut) if banked else 0)
    if row is not None:
        row["mode"] = "archived"
    return row


def new_tile(cut, dma, quota, groups, *, mode):
    row = candidate(cut, dma, 0, quota, groups, mode, gather=gather, gather_bytes=bank_reservation(cut))
    if row is None:
        return None
    marks = row["markers"]
    return dict(**row, mode=mode, reserved=row["shortcut_local"], conv1=marks["main1_completed"],
                before_fence=marks["norm2_root"], after_fence=row["finish"] - marks["norm2_root"])


def best(rows):
    return min(rows, key=lambda x: (x["finish"], x["before_fence"], x["reserved"]))


def paired(static, trials):
    return best([static, *(row for row in trials if row["reserved"] <= static["reserved"]
                            and all(row[m] <= static[m] for m in ("conv1", "before_fence", "after_fence")))])


def map_summary(static, trial, cohorts):
    cap = max(QUOTAS) * MIB
    _, control = allocation_frontier(static, cohorts, cap)
    full_menu = static + trial
    _, exploratory = allocation_frontier(full_menu, cohorts, cap)
    profiles = []
    for quota in QUOTAS:
        limit = quota * MIB
        base = serialize(min((p for p in control if p.bytes <= limit), key=lambda p: (p.ticks, p.before, p.bytes)),
                         static)
        proposed = serialize(min((p for p in exploratory if p.bytes <= limit),
                                  key=lambda p: (p.ticks, p.before, p.bytes)), full_menu)

        def first(selection, menu):
            return selection["before_fence"] + min(menu[row["tile_case"]]["after_fence"]
                                                     for row in selection["tile_counts"])

        base["first"] = first(base, static)
        proposed["first"] = first(proposed, full_menu)
        base_pairs = [(static[group["tile_case"]], group["count"]) for group in base["tile_counts"]]
        replacements = [(paired(row, trial), count) for row, count in base_pairs]
        before = sum(count * v["before_fence"] for v, count in replacements)
        total = sum(count * v["finish"] for v, count in replacements)
        initial = before + min(v["after_fence"] for v, _ in replacements)
        latest_conv1 = max(sum(n * v["before_fence"] for v, n in replacements[:i])
                           + (count - 1) * row["before_fence"] + row["conv1"]
                           for i, (row, count) in enumerate(replacements))
        old_conv1 = max(sum(n * v["before_fence"] for v, n in base_pairs[:i])
                        + (count - 1) * row["before_fence"] + row["conv1"]
                        for i, (row, count) in enumerate(base_pairs))
        used = sum(count * v["reserved"] for v, count in replacements)
        assert total <= base["ticks"] and before <= base["before_fence"] and initial <= base["first"]
        assert used <= base["persistent_bytes"] and total >= proposed["ticks"] and latest_conv1 <= old_conv1
        base["last_conv1"] = old_conv1
        profiles.append(dict(quota_mib=quota, static=base, exploratory=proposed,
                             preserved=dict(ticks=total, before_fence=before, first=initial,
                                            last_conv1=latest_conv1, persistent_bytes=used,
                                            modes=[(v["mode"], count, v["reserved"]) for v, count in replacements])))
    return profiles


def aligned_halos(channels):
    def lines(oy, ox):
        # 32 B of BF16 = 16 elements on each NCHW row.
        return {(y, x) for y in range(oy - 1, oy + SIDE + 1)
                for x in range((ox - 1) // 16, (ox + SIDE) // 16 + 1)}

    windows = [lines(y, x) for y in (32, 64) for x in (32, 64)]
    assert len(set.union(*windows)) < sum(map(len, windows))
    return dict(tiles=4, own_dma_bytes=sum(map(len, windows)) * channels * WORD,
                unique_dma_bytes=len(set.union(*windows)) * channels * WORD)


def run():
    data = {p: p.read_bytes() for p in (ARCHIVE, CONTROL, MAP, PREVIOUS)}
    native = json.loads(gzip.decompress(data[ARCHIVE]))
    graph = graph_contract(native)
    original = json.loads(data[CONTROL])
    full, = (r for r in json.loads(data[MAP])["results"] if r["k"] == 512 and r["reader"] == 0)
    cut, = (c for c in shortcuts(native) if c["name"] == original["cut"])
    assert full["cohorts"] == cut["rows"] // TILE and (cut["k"], cut["n"]) == (512, 256)
    groups = graph[0]["options"]["num_groups"]
    static = {}
    alternatives = {}
    for dma in (32, 128):
        archived = full["candidates"] if dma == 32 else [
            r for c in original["cases"] if c["reader"] == 0 and c["dma"] == dma for r in c["candidates"]]
        old = min(archived, key=lambda r: r["finish"])
        control = static_tile(cut, dma, old, 0, banked=False)
        assert control["completions_sha256"] == old["completions_sha256"]
        prior = json.loads(data[PREVIOUS])
        reference = next(row for row in prior["profiles"] if row["dma"] == dma and row["reader"] == 0
                         and row["quota"] == 512 * 1024)["candidates"]["rematerialize-fused"]
        unbanked = candidate(cut, dma, 0, 512 * 1024, groups, "rematerialize-fused")
        assert unbanked["completions_sha256"] == reference["completions_sha256"]
        physical = [row for plan in archived if (row := static_tile(cut, dma, plan, 0, banked=True)) is not None]
        quotas = sorted({row["reserved"] for row in physical} | {0, 128 * 1024, 512 * 1024})
        proposed = [row for quota in quotas for mode in MODES
                    if (row := new_tile(cut, dma, quota, groups, mode=mode)) is not None]
        static[dma], alternatives[dma] = physical, proposed
        for quota in (0, 128 * 1024, 512 * 1024):
            rows = [r for r in physical if r["reserved"] <= quota]
            if rows:
                baseline = best(rows)
                trial = best(rows + [r for r in proposed if r["reserved"] <= quota])
                print(dma, quota, baseline["finish"], trial["finish"], trial["mode"], flush=True)
    return dict(status="complete", inputs={p.parent.name: sha256(value).hexdigest() for p, value in data.items()},
                bank_reservation=bank_reservation(cut), halos=aligned_halos(cut["k"]),
                static=static, alternatives=alternatives,
                mapped=map_summary(static[32], alternatives[32], full["cohorts"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

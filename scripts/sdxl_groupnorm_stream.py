"""Price group-ready SDXL halo preparation without assuming a shared skip operand."""

import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import gzip
import json
from pathlib import Path

from residual_k_service_calendar import PRIORITIES
from sdxl_groupnorm_prefix_window import DEPENDENCY, ROOT, TailCalendar, replay
from sdxl_shortcut_layer_calendar import CHUNK, HALO, HALO_BACKING_COLUMNS, PANEL, SIDE
from sdxl_shortcut_retention_frontier import ARCHIVE, ceil_div


CONTROL = ROOT / "reports/statistics/2026-12-20-sdxl-groupnorm-prefix-window/result.json"
CHANNELS = 16
ROW_BAND = 4
WORD = 32
BANKS = 8
BUFFERS = 2
SLICES = PANEL // CHANNELS
SLICE_WORDS = HALO**2
STRIDE_WORDS = ceil_div(SLICE_WORDS, BANKS) * BANKS + 1
SLOT_BYTES = ROW_BAND * CHANNELS * 2 * (HALO_BACKING_COLUMNS + HALO)
PANEL_PAD = SLICES * (STRIDE_WORDS - SLICE_WORDS) * WORD
MODES = ("chunked", "early_fused", "fused")
ROLLING_WORDS = 2 * 3 * 3


@lru_cache(maxsize=None)
def bank_window(k_block, batch, rows):
    """Count legal rolling-window reads for one channel-outer K128 batch."""
    terms = [divmod(i, 9) for i in range(k_block * PANEL, (k_block + 1) * PANEL)]
    assert len({channel // PANEL for channel, _ in terms}) == 1
    retained = set()
    service = 0
    traffic = 0
    peak = 0
    for pixel in range(batch * CHUNK, batch * CHUNK + rows):
        y, x = divmod(pixel, SIDE)
        needed = set()
        for channel, tap in terms:
            group = channel % PANEL // CHANNELS
            dy, dx = divmod(tap, 3)
            needed.add(group * STRIDE_WORDS + (y + dy) * HALO + x + dx)
        added = needed - retained
        per_bank = Counter(word % BANKS for word in added)
        service += max(per_bank.values(), default=0)
        traffic += len(added)
        peak = max(peak, len(needed))
        # Last uses are known from the fixed window before reading the
        # next one. Only the intersection needs to remain in scratch.
        retained = needed
    assert peak <= ROLLING_WORDS
    return service, traffic, peak


class StreamCalendar(TailCalendar):
    def __init__(self, dma, result, rhs):
        super().__init__(dma, result, rhs)
        self.scratch = [[] for _ in range(BUFFERS)]
        self.phase_roots = []
        self.prepared_chunks = []

    def simulate(self, policy, capture_rows=False):
        result = super().simulate(policy, capture_rows)
        return dict(**result, bytes=dict(self.bytes))

    def audit(self, started, finished, work):
        super().audit(started, finished, work)
        for spans in self.scratch:
            windows = [(min(started[i] for i in loads), finished[release]) for loads, release in spans]
            assert all(end <= begin for (_, end), (begin, _) in zip(windows, windows[1:]))
        assert all(finished[root] <= started[op] for root, op in self.phase_roots)
        self.markers["output_ready"] = [finished[i] for i, t in enumerate(self.tasks) if t[2] == "row_ready"]
        self.markers["panel_ready"] = [
            [label, finished[root], finished[join]] for label, root, join in self.prepared_chunks
        ]


class PanelPreparation:
    # Parent peak covers the whole halo. Reserve padding for three live
    # panels and two transport/packing slots within the existing 2 MiB.
    extra_argument_bytes = BUFFERS * SLOT_BYTES + 3 * PANEL_PAD

    def __init__(self, cal, mode, banked):
        self.cal = cal
        self.mode = mode
        self.banked = banked
        self.extra_argument_bytes += ROLLING_WORDS * WORD if banked else 0
        self.free = [None] * BUFFERS
        self.next_slot = 0

    def gather_cost(self, first_block):
        if not self.banked:
            return None

        def cost(block, batch, rows):
            ticks, words, _ = bank_window(first_block + block, batch, rows)
            self.cal.bytes["conv2_halo_gather"] += words * WORD
            return ticks

        return cost

    def acquire(self):
        slot = self.next_slot % BUFFERS
        self.next_slot += 1
        return slot, self.free[slot]

    def release(self, slot, loads, end):
        self.free[slot] = end
        self.cal.scratch[slot].append((loads, end))

    def __call__(self, release, root, label, *, late):
        fuse = self.mode == "fused" or self.mode == "early_fused" and not late
        cal = self.cal
        raw_chunks = []
        out = []
        words = []
        for lane in range(SLICES):
            for start in range(0, HALO, ROW_BAND):
                rows = min(ROW_BAND, HALO - start)
                raw = rows * HALO_BACKING_COLUMNS * CHANNELS * 2
                useful = rows * HALO * CHANNELS * 2
                values = useful // 2
                pack = ceil_div(useful, cal.rates["vector"])
                arithmetic = 3 * ceil_div(values, 128)
                assert raw + useful <= SLOT_BYTES and CHANNELS * 2 == WORD
                address = lane * STRIDE_WORDS + start * HALO
                words.extend(range(address, address + useful // WORD))
                slot, free = self.acquire()
                copied = cal.add("dma", raw, label + "_source", release, free)
                if fuse:
                    ready = cal.add("vector", useful, label + "_pack_activate", copied, root,
                                    ticks=pack + arithmetic)
                    cal.phase_roots.append((root, ready))
                    tag = label + "_normalized_store"
                else:
                    ready = cal.add("vector", useful, label + "_nchw_pack", copied, ticks=pack)
                    tag = label + "_raw_stage"
                staged = cal.add("argument", useful, tag, ready)
                self.release(slot, (copied,), staged)
                if fuse:
                    out.append(staged)
                else:
                    raw_chunks.append((staged, useful, arithmetic))
        assert len(set(words)) == len(words) == SLICES * HALO**2
        # The in-place route can prefetch raw chunks before the root;
        # normalization later reads and replaces the same ranges.
        for staged, useful, arithmetic in raw_chunks:
            slot, free = self.acquire()
            fetched = cal.add("argument", useful, label + "_normalize_read", staged, root, free)
            activated = cal.add("vector", useful, label + "_activate", fetched, ticks=arithmetic)
            cal.phase_roots.append((root, activated))
            written = cal.add("argument", useful, label + "_normalized_store", activated)
            self.release(slot, (fetched,), written)
            out.append(written)
        finished = cal.join(*out)
        cal.prepared_chunks.append((label, root, finished))
        return finished


def trace_contract(source):
    events = {e["id"]: e for e in source["events"]}
    conv1, norm1, norm2, conv2, shortcut, add = (events[i] for i in (105, 103, 106, 109, 110, 111))
    input_storage = norm1["inputs"][0]["storage"]
    raw_panel = conv1["outputs"][0]["storage"]
    assert input_storage == shortcut["inputs"][0]["storage"] != raw_panel
    assert raw_panel == norm2["inputs"][0]["storage"]
    assert norm2["operator_options"]["num_groups"] == 32
    assert norm2["inputs"][0]["shape"] == [1, 256, 512, 512]
    assert set(x["storage"] for x in add["inputs"]) == {
        conv2["outputs"][0]["storage"], shortcut["outputs"][0]["storage"]}
    readers = [e["id"] for e in events.values() if not e["alias_only"]
               and raw_panel in {v["storage"] for v in e["inputs"]}]
    assert readers == [106]
    assert HALO**2 == SLICE_WORDS and STRIDE_WORDS % BANKS == 1
    assert SLICES == BANKS and CHANNELS == 2 * (256 // 32)
    return dict(raw_storage=raw_panel, shortcut_storage=input_storage, raw_readers=readers,
                group_count=32, channels_per_group=8, relative_stride_words=STRIDE_WORDS,
                extra_argument_bytes=PanelPreparation.extra_argument_bytes)


def run(dma, tails, banked):
    documents = {p: p.read_bytes() for p in (CONTROL, DEPENDENCY, ARCHIVE)}
    recorded = json.loads(documents[CONTROL])
    dependency = json.loads(documents[DEPENDENCY])
    source = json.loads(gzip.decompress(documents[ARCHIVE]))
    graph = trace_contract(source)
    cut = next(c for c in dependency["cases"] if c["k"] == 512)
    contract = next(c for c in cut["contracts"] if c["order"] == "channel_first")
    assert contract["issuable_prefix_by_producer_panels"] == [9, 18]
    case = next(row for row in recorded["results"] if (row["dma"], row["tails"]) == (dma, tails))
    control = min(case["calendars"], key=lambda r: (r["finish"], r["first_full_row"]))

    def realize(row, **kwargs):
        return replay(contract, dma, tails, tuple(row["admissions"]), tuple(row["spilled"]),
                      row["prepared"], row["shortcut_before"], row["early_shortcut"], row["compact"],
                      **kwargs)

    assert json.dumps(realize(control)) == json.dumps(control)
    # Preserve the complete archive menu. A profile holds producer count
    # and DMA fixed while every source preparation mode gets the same
    # sequence, checkpoint policy and dispatch priorities.
    options = []
    for mode in MODES:
        for index, row in enumerate(case["calendars"]):
            result = realize(row, calendar_type=StreamCalendar,
                             prepare_panel=lambda cal: PanelPreparation(cal, mode, banked))
            if result is None:
                continue
            assert result["bytes"]["output_store"] == 2 * 1024 * 256 * 2
            assert result["bytes"].get("checkpoint_reload", 0) == 1024 * 512 * sum(row["spilled"])
            assert result["bytes"].get("checkpoint_spill", 0) == 1024 * 512 * sum(row["spilled"])
            new_dma = sum(v for k, v in result["bytes"].items()
                          if k.startswith(("first_input_", "low_input_", "high_input_")) and k.endswith("_source"))
            assert new_dma == 4 * HALO * HALO_BACKING_COLUMNS * PANEL * 2
            assert bool(result["bytes"].get("conv2_halo_gather", 0)) == banked
            options.append(dict(mode=mode, prior_index=index, source_bytes=new_dma, **result))
    by_mode = {}
    for mode in MODES:
        group = [r for r in options if r["mode"] == mode]
        protected = [r for r in group if r["first_full_row"] <= control["first_full_row"]]
        key = lambda row: (row["finish"], row["first_full_row"])
        by_mode[mode] = dict(best=min(group, key=key, default=None),
                             protected=min(protected, key=key, default=None))
    print(dma, tails, "static", (control["finish"], control["first_full_row"]),
          {mode: {k: (r["finish"], r["first_full_row"]) if r else None for k, r in item.items()}
           for mode, item in by_mode.items()}, flush=True)
    return dict(dma=dma, tails=tails, banked=banked, graph=graph, control=control, best=by_mode, options=options,
                inputs={p.name: sha256(value).hexdigest() for p, value in documents.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dma", type=int, choices=(32, 256), required=True)
    parser.add_argument("--tails", type=int, choices=(2, 4), required=True)
    parser.add_argument("--banked", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.dma, args.tails, args.banked), separators=(",", ":")))


if __name__ == "__main__":
    main()

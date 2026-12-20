"""Preserve an exact late BF16 reader behind a native early E4M3 payload."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass
from functools import cache
import gzip
from hashlib import sha256
import json
from itertools import combinations_with_replacement
from pathlib import Path
import struct

import numpy as np

from gradient_streamed_landing import exact_source, independent_source
from ltx_inplace_format_handoff import (
    ARCHIVE, CHANNELS, FIXTURE_PROTOCOL, LEVELS, MASK, PANEL, PROTOCOL, ROOT, load_calls, native_codes,
)
from ltx_native_silu_order import round_bf16
from residual_k_service_calendar import Calendar, PRIORITIES
from retained_bf16_packet import exception_tail, pack, patch_layout, unpack


LINE = 32
RAW = 2 * PANEL
PREFIX = 1 + PANEL
SCRATCH = 2 * LINE
WORDS = struct.Struct("<128H")
GRADIENT = ROOT / "reports/statistics/2026-12-20-gradient-line-ownership/result.json.gz"
MODES = ("raw", "exponent", "mirror", "mirror_exponent", "split_rank", "split_delta",
         "joint_rank", "joint_delta")


def align(value):
    return (value + LINE - 1) // LINE * LINE


@cache
def bf16_lattice(grid_bits):
    def value(word):
        exponent = word >> 7
        significant = (word & 127) + (128 if exponent else 0)
        return significant << (grid_bits + max(exponent, 1) - 134)

    assert grid_bits >= 133
    return tuple(value(word) for word in range(0x7f80))


@cache
def rank_table(header, grid_bits):
    """BF16 preimages of nearest-even magnitudes at a published scale."""
    grid = bf16_lattice(grid_bits)
    scale = 1 << (header - 128 + grid_bits)
    levels = [v * (scale >> 9) for v in LEVELS[1]]
    doubled = [2 * x for x in grid]
    ends = [0]
    for index, (left, right) in enumerate(zip(levels, levels[1:])):
        tie = bisect_right if index % 2 == 0 else bisect_left
        ends.append(tie(doubled, left + right))
    ends.append(bisect_right(grid, levels[-1]))
    return [(lo, hi - lo, max(0, hi - lo - 1).bit_length()) for lo, hi in zip(ends, ends[1:])]


def encode_rank(words, prefix, grid_bits):
    table = rank_table(prefix[0], grid_bits)
    bits = 0
    count = 0
    for word, code in zip(words, prefix[1:], strict=True):
        base, length, width = table[code & 127]
        rank = (word & 0x7fff) - base
        assert 0 <= rank < length
        bits |= rank << count
        count += width
        if word & 0x7fff == 0 and not code & 128:
            # The early native carrier maps an original minus zero to
            # plus zero. Preserve that bit without changing the prefix.
            bits |= (word >> 15) << count
            count += 1
        else:
            assert word >> 15 == code >> 7
    return bits.to_bytes((count + 7) // 8, "little")


def decode_rank(prefix, side, grid_bits):
    table = rank_table(prefix[0], grid_bits)
    bits = int.from_bytes(side, "little")
    words = []
    for code in prefix[1:]:
        base, length, width = table[code & 127]
        rank = bits & ((1 << width) - 1)
        bits >>= width
        assert rank < length
        magnitude = base + rank
        sign = code >> 7
        if magnitude == 0 and not sign:
            sign = bits & 1
            bits >>= 1
        words.append(magnitude | (sign << 15))
    assert bits == 0
    return tuple(words)


def delta_side(words, predicted):
    # The signed BF16 word delta also retains zero sign changes. The
    # fallback bitmap and full words use the established packet layout.
    deltas = [int(x) - int(y) for x, y in zip(words, predicted, strict=True)]
    best = None
    for width in range(17):
        base = -(1 << width) // 2 if width else 0
        kept, escapes, mask = patch_layout(deltas, base, width)
        mask_bytes = PANEL // 8 if escapes else 0
        size = 1 + mask_bytes + (len(kept) * width + 7) // 8 + 2 * len(escapes)
        if best is None or size < len(best):
            best = (bytes((width | (128 if escapes else 0),))
                    + mask.to_bytes(mask_bytes, "little") + pack(kept, width)
                    + exception_tail(words, escapes))
    return best


def decode_delta(blob, predicted):
    width, header = blob[0] & 127, 1 + (PANEL // 8 if blob[0] & 128 else 0)
    mask = int.from_bytes(blob[1:header], "little")
    escaped = mask.bit_count()
    count = PANEL - escaped
    end = header + (count * width + 7) // 8
    values = iter(unpack(blob[header:end], count, width))
    raw = iter(struct.unpack(f"<{escaped}H", blob[end:]))
    base = -(1 << width) // 2 if width else 0
    return tuple(next(raw) if (mask >> index) & 1 else guess + base + next(values)
                 for index, guess in enumerate(predicted))


def exponent_size(words):
    # Exact exponent/fraction layout with the established bitmap and
    # exception menu, sized to the same N128 transaction as the prefix.
    exponents = [word >> 7 & 255 for word in words]
    counts = sorted(Counter(exponents).items())
    best = (RAW, None)
    for width in range(8):
        for base, _ in counts:
            n = sum(count for exponent, count in counts if base <= exponent < base + (1 << width))
            size = 3 + n + (n * width + 7) // 8 + (PANEL // 8 if n < PANEL else 0) + 2 * (PANEL - n)
            if size < best[0]:
                best = (size, (width, base))
    if best[1] is not None:
        width, base = best[1]
        kept, escapes, bitmap = patch_layout(exponents, base, width)
        fields = bytes((word & 127) | (word >> 8 & 128)
                       for index, word in enumerate(words) if not (bitmap >> index & 1))
        bins = pack(kept, width)
        record = (bytes((2 if escapes else 1, width, base))
                  + bitmap.to_bytes(PANEL // 8 if escapes else 0, "little")
                  + fields + bins + exception_tail(words, escapes))
        assert len(record) == best[0]
        offset = 3 + (PANEL // 8 if escapes else 0)
        out_fields = iter(record[offset:offset + len(kept)])
        out_bins = iter(unpack(record[offset + len(kept):len(record) - 2*len(escapes)], len(kept), width))
        raw = iter(struct.unpack(f"<{len(escapes)}H", record[len(record) - 2*len(escapes):]))
        rebuilt = []
        for i in range(PANEL):
            if bitmap >> i & 1:
                rebuilt.append(next(raw))
            else:
                fraction = next(out_fields)
                rebuilt.append((fraction & 128) << 8 | ((base + next(out_bins)) << 7) | (fraction & 127))
        assert rebuilt == list(words)
    return best[0]


@dataclass(frozen=True)
class Sizes:
    exponent: int
    rank: int
    delta: int


def inspect_panel(values, bits):
    words = tuple(int(word) for word in (values.astype(np.float32).view(np.uint32) >> 16))
    prefix, _, output = native_codes(values, bits)
    decoded = np.asarray([x / (1 << bits) for x in output], dtype=np.float32)
    predicted = tuple(int(v) for v in (round_bf16(decoded).view(np.uint32) >> 16))
    rank = encode_rank(words, prefix, bits)
    delta = delta_side(words, predicted)
    assert decode_rank(prefix, rank, bits) == words
    assert decode_delta(delta, predicted) == words
    return Sizes(exponent_size(words), len(rank), len(delta))


@dataclass
class Work:
    local: int = 0
    external: int = 0
    vector: int = 0

    def add(self, local=0, external=0, vector=0):
        self.local += local
        self.external += external
        self.vector += vector

    def result(self, bandwidth):
        service = [self.local // LINE, (self.external + bandwidth - 1) // bandwidth, self.vector]
        return dict(local=self.local, backing=self.external, vector=self.vector, serial=sum(service),
                    overlap_floor=max(service))


def ledger(panels, late, mode, remote, bandwidth, *, trace=False, placement=None):
    """Three service phases with stable slots and one reusable raw capture."""
    phases = {name: Work() for name in ("producer", "first", "late")}
    stored = 2 * RAW  # unchanged first and final panels, same in all cases
    remote_bytes = scratch_raw = 0
    stages = []
    default = mode, remote
    for i, size in enumerate(panels):
        mode, remote = default if placement is None else placement[i]
        # Expose per-panel commands without changing the service ledger.
        previous = {key: (w.local, w.external, w.vector) for key, w in phases.items()}
        capture = False
        raw_read = 0
        # The exact read request is declared possible only for these
        # panels. Its actual occurrence is unknown during production.
        exact = i in late
        body = align(PREFIX)
        original = align(size.exponent) if mode in ("exponent", "mirror_exponent") else RAW
        late_vector = 4 if original < RAW else 0
        if not exact:
            stored += body
            scratch_raw = RAW
            phases["producer"].add(local=RAW + body, vector=4)
            phases["first"].add(local=body)
            capture = True
            raw_read = RAW
        elif mode in ("raw", "exponent", "mirror", "mirror_exponent"):
            # Plan once. With a mirror, forward the cached early codes;
            # otherwise serve them on demand from the exact representation.
            mirror = mode.startswith("mirror")
            if remote:
                remote_bytes += original
            else:
                stored += original
            if mirror:
                stored += body
            compressed = original < RAW
            capture = mirror or compressed or remote
            if capture:
                scratch_raw = RAW
                raw_read = RAW
                phases["producer"].add(local=RAW + (0 if remote else original) + (body if mirror else 0),
                                       external=original if remote else 0,
                                       vector=(4 if mirror else 0) + (8 if compressed else 0))
            else:
                phases["producer"].add(local=RAW)
            if mirror:
                phases["first"].add(local=body)
            else:
                phases["first"].add(local=0 if remote else original,
                                    external=original if remote else 0, vector=4 + late_vector)
            phases["late"].add(local=0 if remote else original, external=original if remote else 0,
                               vector=late_vector)
        else:
            method = mode.split("_")[1]
            side = getattr(size, method)
            if mode.startswith("joint"):
                assert not remote
                residue = align(PREFIX + side) - body
            else:
                residue = align(side)
            stored += body + (0 if remote else residue)
            remote_bytes += residue if remote else 0
            scratch_raw = RAW
            capture = True
            raw_read = RAW
            phases["producer"].add(local=RAW + body + (0 if remote else residue),
                                   external=residue if remote else 0, vector=12 if method == "delta" else 8)
            phases["first"].add(local=body)
            phases["late"].add(local=body + (0 if remote else residue), external=residue if remote else 0,
                               vector=4)
        if trace:
            stages.append(dict(capture=capture, raw_read=raw_read, exact=exact,
                               **{key: tuple(value - was for value, was in
                                             zip((w.local, w.external, w.vector), previous[key], strict=True))
                                  for key, w in phases.items()}))

    # Common raw endpoint writes and reads. Ingress provides exact RMS
    # and panel maxima to every mode. Common receiver work cancels.
    phases["producer"].add(local=2 * RAW)
    phases["first"].add(local=2 * RAW)
    phase = {name: work.result(bandwidth) for name, work in phases.items()}
    result = dict(local=stored, backing=remote_bytes, reserved=stored + SCRATCH + scratch_raw,
                  early_ticks=phase["producer"]["serial"] + phase["first"]["serial"],
                  late_ticks=phase["late"]["serial"], phases=phase)
    if trace:
        result["stages"] = stages
    return result


def summarize(rows, late):
    candidates = []
    for remote in (False, True):
        for bandwidth in ((4, 32) if remote else (32,)):
            for mode in MODES:
                if remote and mode.startswith("joint"):
                    continue
                ledgers = [ledger(panels, late, mode, remote, bandwidth) for panels in rows]
                totals = {key: sum(record[key] for record in ledgers)
                          for key in ("local", "backing", "reserved", "early_ticks", "late_ticks")}
                candidates.append(dict(mode=mode, remote=remote, bandwidth=bandwidth,
                                       mean={key: total / len(rows) for key, total in totals.items()},
                                       maximum={key: max(r[key] for r in ledgers) for key in totals},
                                       fits_1632=sum(r["reserved"] <= 1632 for r in ledgers),
                                       fits_2048=sum(r["reserved"] <= 2048 for r in ledgers)))
    return candidates


def calendar(ledger_row, bandwidth, *, producer_hold=False, decoder_price=1,
             leased_panels=None, measure_lease=False, late_indices=None, disclose_after=None,
             dispatch=None):
    """Read both representations through their paid ports on a row DAG."""
    cal = Calendar(bandwidth, LINE, 256)
    cal.rates["ingress"] = LINE
    panels = ledger_row["stages"]

    def receive(service, available, consumer, extra=0):
        local, backing, vector = service
        read = cal.add("result", local, consumer + "_local", available)
        restore = cal.add("dma", backing, consumer + "_backing", available)
        return cal.add("vector", 0, consumer, read, restore, ticks=vector + extra)

    first_raw = cal.add("ingress", RAW, "raw_endpoint")
    producer_free = previous = first_raw
    data = []
    leases = []
    disclosure = None
    if disclose_after is not None:
        assert 0 < disclose_after < len(panels) and late_indices is not None
    for i, panel in enumerate(panels):
        # Raw-only storage can be written directly to its permanent
        # slot. Other formats reuse one released capture at a time.
        captured = panel["capture"]
        reserved = captured and leased_panels is not None and i in leased_panels
        hold = captured and (producer_hold if leased_panels is None else reserved)
        # A finite producer lease waits for the existing publications,
        # then fences younger producers until its own publication.
        if i == disclose_after:
            disclosure = cal.add("vector", 0, "reader_disclosure", *data, ticks=2)
            previous = disclosure
        drained = cal.join(*data, disclosure) if reserved else None
        raw = cal.add("ingress", RAW, f"source_{i}", previous, producer_free if captured else None, drained)
        local, backing, vector = panel["producer"]
        read = cal.add("result", panel["raw_read"] if not hold else 0, "capture_read", raw)
        encoded = cal.add("vector", 0, "encode", read, ticks=vector)
        # One capture cannot be reused until both published portions
        # have been written. Persistent slots are separate.
        here = cal.add("result", local - panel["raw_read"], "store", encoded)
        elsewhere = cal.add("dma", backing, "backing_store", encoded)
        published = cal.join(here, elsewhere)
        data.append(published)
        previous = published if reserved else raw
        if reserved or measure_lease and hold:
            leases.append((i, raw, published))
        if captured:
            producer_free = published
    final_raw = cal.add("ingress", RAW, "raw_endpoint", previous)
    root = cal.join(final_raw, *data)
    early_reads = [cal.add("result", 2 * RAW, "early_endpoints", root)]
    for panel in panels:
        early_reads.append(receive(panel["first"], root, "early_read"))
    early_end = cal.add("vector", 0, "early_consumer", *early_reads, ticks=96)
    last_reads = []
    for i, panel in enumerate(panels):
        if panel["exact"] and (late_indices is None or i in late_indices):
            last_reads.append(receive(panel["late"], early_end, "late_read",
                                      (decoder_price - 1) * panel["late"][2]))
    cal.add("vector", 0, "row_ready", early_end, *last_reads, ticks=0)

    scores, dwell, prefixes, boundaries = [], [], [], []
    original = cal.audit

    def audit(started, finished, work):
        original(started, finished, work)
        scores.append((finished[early_end], max(finished)))
        if measure_lease:
            dwell.append({i: finished[stop] - finished[start] for i, start, stop in leases})
        if late_indices is not None:
            cutoff = finished[early_end] if disclosure is None else finished[disclosure]
            boundaries.append(cutoff)
            seen = [(task[:3], s, e) for task, s, e in zip(cal.tasks, started, finished, strict=True)
                    if s < cutoff]
            prefixes.append(sha256(str(seen).encode()).hexdigest())

    cal.audit = audit
    priorities = PRIORITIES if late_indices is None else ("fifo",)
    if dispatch is not None:
        assert dispatch in PRIORITIES
        priorities = (dispatch,)
    results = [cal.simulate(p) for p in priorities]
    winner = min(range(len(scores)), key=lambda i: (scores[i], results[i]["policy"]))
    early, finish = scores[winner]
    outcome = dict(early=early, finish=finish, policy=results[winner]["policy"])
    if measure_lease:
        outcome["dwell"] = dwell[winner]
    if late_indices is not None:
        outcome["prefix_sha256"] = prefixes[winner]
        if disclosure is not None:
            outcome["disclosed"] = boundaries[winner]
    return outcome


def schedule_controls(rows):
    results = []
    for selection in ("one", "all"):
        possible = frozenset((5,)) if selection == "one" else frozenset(range(6))
        for bandwidth in (4, 32):
            for producer_hold in (False, True):
                for mode in ("raw", "exponent", "mirror", "mirror_exponent", "split_rank", "split_delta"):
                    for slow_decoder in ((1, 2) if mode.startswith("split") else (1,)):
                        cases = []
                        for row in rows:
                            record = ledger(row, possible, mode, True, bandwidth, trace=True)
                            replay = calendar(record, bandwidth, producer_hold=producer_hold, decoder_price=slow_decoder)
                            cases.append(replay)
                        results.append(dict(late=selection, bandwidth=bandwidth, mode=mode,
                                            producer_hold=producer_hold, decoder=slow_decoder,
                                            early=sum(r["early"] for r in cases) / len(cases),
                                            finish=sum(r["finish"] for r in cases) / len(cases)))
    return results


def compiled_controls(rows):
    """Test mixed local/backed exact plans against the same SRAM cap."""
    recipes = tuple((mode, remote) for mode in ("raw", "exponent", "mirror", "mirror_exponent")
                    for remote in (False, True))
    capacities = (1536, 1792)
    ceiling = [Sizes(max(row[j].exponent for row in rows),
                     max(row[j].rank for row in rows), max(row[j].delta for row in rows))
               for j in range(6)]
    results = []
    for subset in ("one", "all"):
        possible = frozenset((5,)) if subset == "one" else frozenset(range(6))
        for bandwidth in (4, 32):
            for producer_hold in (False, True):
                held = RAW if producer_hold else 0
                winners = {cap: {} for cap in capacities}
                considered = {cap: 0 for cap in capacities}
                for selected in combinations_with_replacement(recipes, len(possible)):
                    # Compare early-first and late-first arrangement of
                    # the same multiplicities with one fixed descriptor.
                    for sequence in sorted({selected, selected[::-1]}):
                        proposal = iter(sequence)
                        placed = tuple(next(proposal) if j in possible else recipes[0] for j in range(6))
                        model = ledger(ceiling, possible, "raw", False, bandwidth,
                                       trace=True, placement=placed)
                        local_extent = model["reserved"] - min(held, model["reserved"] - model["local"] - SCRATCH)
                        allowed_caps = [cap for cap in capacities if local_extent <= cap]
                        if not allowed_caps:
                            continue
                        outcome = calendar(model, bandwidth, producer_hold=producer_hold)
                        early_key = (outcome["early"], outcome["finish"], local_extent, placed)
                        finish_key = (outcome["finish"], outcome["early"], local_extent, placed)
                        for cap in allowed_caps:
                            considered[cap] += 1
                            for metric, score in (("early", early_key), ("finish", finish_key)):
                                if metric not in winners[cap] or score < winners[cap][metric][0]:
                                    winners[cap][metric] = (score, placed, local_extent)
                model = ledger(ceiling, possible, "split_rank", True, bandwidth, trace=True)
                layered_bytes = model["reserved"] - min(held, model["reserved"] - model["local"] - SCRATCH)
                evaluated = {}
                for cap, candidates in winners.items():
                    controls = {}
                    for metric, (_, placed, area) in candidates.items():
                        if placed not in evaluated:
                            simulations = []
                            for row in rows:
                                model = ledger(row, possible, "raw", False, bandwidth, trace=True, placement=placed)
                                simulations.append(calendar(model, bandwidth, producer_hold=producer_hold))
                            evaluated[placed] = dict(placement=placed, local_bytes=area,
                                                     early=sum(r["early"] for r in simulations) / len(rows),
                                                     finish=sum(r["finish"] for r in simulations) / len(rows))
                        controls[metric] = evaluated[placed]
                    print("matched", subset, bandwidth, producer_hold, cap, considered[cap], controls, flush=True)
                    results.append(dict(late=subset, bandwidth=bandwidth, producer_hold=producer_hold,
                                        cap=cap, considered=considered[cap], controls=controls,
                                        layered_bytes=layered_bytes, layered_fits=layered_bytes <= cap))
    return results


def ltx_rows():
    protocol = json.loads(PROTOCOL.read_bytes())
    grid_bits = json.loads(FIXTURE_PROTOCOL.read_bytes())["grid_bits"]
    archive = json.loads(ARCHIVE.read_bytes())
    rows, counts = [], []
    for resolution in (128, 256):
        data, digests = load_calls(resolution, (0, 1, 2, 3))
        assert digests == archive["archives"][str(resolution)]
        for spec in protocol["calls"]:
            prior = next(r for r in archive["results"] if r["resolution"] == resolution
                         and r["cut"] == spec["name"])
            assert prior["fixed_oracle"]["mask"] == list(MASK[:-1]) and prior["valid_native_reference"]
            first, *rest = [data[i][1] for i in spec["sources"]]
            source = (first if not rest else round_bf16(first + rest[0])).reshape(-1, CHANNELS)
            assert len(source) == prior["fixed_oracle"]["rows"]
            cohort = [[inspect_panel(row[i * PANEL:(i + 1) * PANEL], grid_bits)
                       for i in range(1, 7)] for row in source]
            rows.extend(cohort)
            counts.append(dict(resolution=resolution, cut=spec["name"], rows=len(cohort)))
    return rows, counts


def gradient_control():
    baseline = json.loads(gzip.decompress(GRADIENT.read_bytes()))
    reference = baseline["cases"][0]
    inputs, _ = exact_source([reference["offset"]])
    independent, _ = independent_source()
    cases = []
    for source, case in ((inputs[0], reference), (independent, baseline["cases"][-1])):
        sizes = []
        for row in source:
            for start in range(0, len(row), PANEL):
                words = np.asarray(row[start:start + PANEL], dtype=np.uint32)
                values = (words << 16).view(np.float32)
                sizes.append(inspect_panel(values, 180))
        old = next(r["best_shared"] for r in case["widths"] if r["width"] == 512)
        cases.append(dict(label=case["offset"], packets=len(sizes),
                          raw=RAW * len(sizes), exponent=sum(align(s.exponent) for s in sizes),
                          rank=sum(align(PREFIX + s.rank) for s in sizes),
                          delta=sum(align(PREFIX + s.delta) for s in sizes),
                          exact_archive={key: old[key] for key in ("finish", "reused_assembly_peak")}))
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, counts = ltx_rows()
    all_panels = [panel for row in rows for panel in row]
    codecs = [dict(exponent=panel.exponent, rank=panel.rank, delta=panel.delta) for panel in all_panels]
    profiles = {key: summarize(rows, possible)
                for key, possible in (("one", frozenset((5,))), ("all", frozenset(range(6))))}
    result = dict(counts=counts, codecs=codecs, profiles=profiles, schedules=schedule_controls(rows),
                  matched=compiled_controls(rows), gradients=gradient_control())
    args.output.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    for key, candidates in profiles.items():
        for c in candidates:
            print(key, c["mode"], c["remote"], c["bandwidth"], c["mean"], c["fits_2048"], flush=True)
    print(result["gradients"], flush=True)


if __name__ == "__main__":
    main()

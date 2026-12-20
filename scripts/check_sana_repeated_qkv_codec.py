"""Price one exact codec write and repeated QKV reads under a fixed capacity."""

import argparse
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
from zipfile import ZipFile

from residual_k_service_calendar import PRIORITIES, Shape
from residual_layer_placement import ARGUMENT_CAPACITY, BANK_WORD, RHS_BLOCK, ceil_div
from retained_bf16_packet import decode, encode_exponent
from sana_native_receiver import CAPTURE, NativeBridge, phased_tail
from sana_ordered_consumer import CAPACITY, INPUT, REPORTS, TIMED
from sana_qkv_lease_reuse import MODES, ObservedCalendar, candidate
from sana_qkv_stat_rematerialization import SAMPLES, array, bf16, normalized, stats
from sana_retained_qkv import PARENT, TILE, projection_reservation, qkv_calendar


RETAINED = REPORTS / "2026-12-20-sana-retained-qkv/result.json"
LEASE = REPORTS / "2026-12-20-sana-qkv-lease-reuse/result.json.gz"
PACKET = 128
ALIGN = 32


def get(p):
    data = p.read_bytes()
    return json.loads(gzip.decompress(data) if p.suffix == ".gz" else data)


def exact_codec(shape, eps):
    """Check all copies of the declared-LayerNorm BF16 operand, including fallback."""
    source = get(CAPTURE / "report.json.gz")
    assert source["read_only_capture_matches_native_bytes"]
    evidence = []
    for call_idx in SAMPLES:
        call = source["calls"][call_idx]
        blob = (CAPTURE / call["arrays"]).read_bytes()
        assert sha256(blob).hexdigest() == call["arrays_sha256"]
        with ZipFile(io.BytesIO(blob)) as archive:
            projection = array(archive, "native_projection_rows", (16, shape.n))
            skip = array(archive, "skip_rows", (16, shape.n))
            gate = array(archive, "gate", (1, shape.n))
        # Preserve the rematerialization archive's finite normalization
        # and fixed modulation fixture. Native next-block modulation
        # is not present in the capture.
        gain = tuple(1 + ((i % 7) - 3) / 32 for i in range(shape.n))
        bias = tuple(((i % 11) - 5) / 64 for i in range(shape.n))
        raw_n = 2 * shape.n
        for index in (0, 7, 15):
            lane = slice(index * shape.n, (index + 1) * shape.n)
            values = tuple(bf16(bf16(z * g) + s)
                           for z, g, s in zip(projection[lane], gate, skip[lane], strict=True))
            normed = normalized(values, stats(values, eps), gain, bias)
            fp32 = struct.pack(f"<{shape.n}f", *normed)
            words = tuple(x >> 16 for x, in struct.iter_unpack("<I", fp32))
            packets = [encode_exponent(words[p:p + PACKET]) for p in range(0, len(words), PACKET)]
            # Two length bytes per individually reversible packet.
            payload = b"".join(struct.pack("<H", len(part)) + part for part in packets)
            aligned = ceil_div(len(payload) + 1, ALIGN) * ALIGN
            for _ in range(5):
                recovered = []
                cursor = 0
                while cursor < len(payload):
                    size, = struct.unpack_from("<H", payload, cursor)
                    cursor += 2
                    recovered.extend(decode(payload[cursor:cursor + size], lanes=PACKET))
                    cursor += size
                assert tuple(recovered) == words

            raw = struct.pack(f"<{shape.n}H", *words)
            assert len(raw) == raw_n and struct.unpack(f"<{shape.n}H", raw) == words
            evidence.append(dict(call=call_idx, row=index, input_sha256=call["arrays_sha256"],
                                 aligned=aligned, exact_five_reads=True))
    return evidence


class EncodedBridge(NativeBridge):
    def __init__(self, shape, plan, cal, sizes, local, work, attempted):
        super().__init__(shape, plan, cal, eager=True)
        self.sizes = sizes
        self.local = local
        self.work = work
        self.attempted = attempted
        self.last = None

    def normalize(self, ready):
        i = len(self.prepared)
        norm = self.cal.add("vector", 0, "layernorm_and_modulation", ready, ticks=self.norm_ticks)
        if self.attempted[i]:
            norm = self.cal.add("vector", 0, "encode_norm_row", norm, self.last, ticks=self.work)
        kind = "retained_norm_store" if self.local[i] else "bridge_norm_store"
        resource = "result" if self.local[i] else "dma"
        store = self.cal.add(resource, self.sizes[i], kind, norm)
        if self.attempted[i]:
            self.last = store
        return store


def simulate(shape, plan, priced, profile, tail, seed, size, mode, cost, placement, codec_ticks, width, keep, fallback_period=0, static=False, forced_slots=None):
    route = MODES[mode]
    lhs_tiles = max(1, route.get("lhs_reuse", 0))
    argument, downstream = projection_reservation(TILE, width, shape.panels, lhs_tiles)
    raw = shape.panels * BANK_WORD
    # Serial encode and decode phases reuse the same scratch.
    raw_only = size == raw
    flags = ceil_div(shape.rows, 8) if fallback_period and not static and not raw_only else 0
    scratch = 0 if raw_only else 2 * raw + flags
    capacity = CAPACITY - max(downstream, plan["result_bytes"] + seed["quota"] * raw) - scratch
    assert capacity >= 0 and argument + flags <= ARGUMENT_CAPACITY
    slots = min(shape.rows, capacity // size) if keep else 0
    if forced_slots is not None:
        assert raw_only and keep and forced_slots <= shape.rows
        slots = forced_slots
    target = slots if placement == "local" else shape.rows
    accept = [not fallback_period or (i + 1) % fallback_period != 0 for i in range(shape.rows)]
    fits = [not raw_only and i < target and accept[i] for i in range(shape.rows)]
    attempted = [not raw_only and i < target and (not static or fits[i]) for i in range(shape.rows)]
    local = [i < slots and (accept[i] if raw_only else fits[i]) for i in range(shape.rows)]
    retained = sum(local)
    reserved_slots = retained if raw_only else slots
    assert reserved_slots * size <= capacity
    sizes = [size if fit else raw for fit in fits]
    quota = seed["quota"]
    rates = (profile[k] for k in ("dma_B_per_tick", "result_B_per_tick", "rhs_B_per_tick"))
    cal = ObservedCalendar(*rates, quota)
    bridge = EncodedBridge(shape, plan, cal, sizes, local, codec_ticks, attempted)
    bridge.build()
    phase = cal.join(*range(len(cal.tasks)))
    if flags:
        stored = cal.add("result", flags, "codec_flags_store", phase)
        phase = cal.add("result", flags, "codec_flags_read", stored)

    reads = {"result": 0, "dma": 0}
    last_decoder = phase

    def load(first, last, release):
        nonlocal last_decoder
        parts = [None, None]
        for t, port in enumerate(("result", "dma")):
            indices = [i for i in range(first, last) if local[i] == (port == "result")]
            if not indices:
                continue
            coded = sum(fits[i] for i in indices)
            amount = sum(sizes[i] for i in indices)
            reads[port] += amount
            name = "retained_norm_load" if port == "result" else "qkv_lhs"
            if coded:
                bandwidth = cal.rates[port]
                transfer = ceil_div(coded * size, bandwidth)
                sink = ceil_div(coded * raw, 256)
                # The codec is fused with transport into the existing
                # dense LHS slot. "free" is an unchanged-inventory
                # lower-price control. The stream and serial profiles
                # price the same three services in different orders.
                ticks = transfer if cost == "free" else (
                    max(transfer, sink, coded * codec_ticks) if cost == "stream" else
                    transfer + sink + coded * codec_ticks)
                decode_job = cal.add(port, coded * size, name, release, last_decoder,
                                     ticks=ticks)
                if cost != "free":
                    cal.exclusive_accesses[decode_job] = ("vector",)
                last_decoder = decode_job
            else:
                decode_job = None
            raw_read = cal.add(port, (len(indices) - coded) * raw, name, release) if len(indices) > coded else None
            parts[t] = cal.join(decode_job, raw_read) if decode_job is not None and raw_read is not None else (decode_job if decode_job is not None else raw_read)
        return tuple(parts)

    qkv_calendar(cal, shape, slots, phase, TILE, width, input_loader=load, **route)
    assert cal.bytes["retained_norm_load"] == reads["result"] and cal.bytes["qkv_lhs"] == reads["dma"]
    assert sum(n for n, flag in zip(sizes, local, strict=True) if flag) == cal.bytes["retained_norm_store"]
    assert sum(n for n, flag in zip(sizes, local, strict=True) if not flag) == cal.bytes["bridge_norm_store"]
    for key, value in priced["bytes"].items():
        assert cal.bytes[key] == value
    assert cal.bytes["qkv_rhs"] == 3 * shape.panels**2 * RHS_BLOCK
    assert cal.bytes["qkv_issue"] == shape.rows * 3 * shape.panels**2 * BANK_WORD
    suffix = tail["phases"]["qk_dma"] + tail["phases"]["qk_vector"]
    outcomes = [cal.simulate(p) for p in PRIORITIES]
    for row in outcomes:
        row["export"] = row["finish"] + suffix
        work = row["service_by_resource"]
        row["lower"] = suffix + max(row["critical_path"], *work.values())
        assert row["lower"] <= row["export"]
    return dict(order=plan["order"], mode=mode, quota=quota, placement=placement, cost=cost,
                size=size, retained=retained, encoded=sum(fits), raw_fallback=sum(attempted) - sum(fits),
                fallback_period=fallback_period, static=static, forced_slots=forced_slots, scratch=scratch,
                result_reserved=CAPACITY-capacity+reserved_slots*size, bytes=dict(cal.bytes), schedules=outcomes)


def run(ports):
    legacy = get(RETAINED)
    native = get(PARENT)
    timed = get(TIMED)
    source = get(INPUT)
    shape = Shape(**next(row["shape"] for row in source["results"]["sana"]
                         if row["core_vectors"] == TILE and row["dma_profile"] == "rolling_lhs"))
    profile = next(r for r in timed["results"] if r["ports"] == ports)
    tail = phased_tail(shape, native["geometry"], profile)
    body = {p["order"]: p for p in timed["plans"]}
    prices = {p["order"]: p for p in profile["comparison"]}
    old_plans = next(p["candidates"] for p in legacy["profiles"] if p["ports"] == ports)
    shelf = next(p for p in get(LEASE)["results"] if p["ports"] == ports)
    raw_deadline = shelf["findings"]["tile_zero_deadline"]
    mode_limit = shelf["double_width"]
    reference = min((r for r in shelf["findings"]["deadline_eligible"].values() if r is not None),
                    key=lambda r: r["export"])
    sources = []
    for order in body:
        family = [(r, s) for r in shelf["records"] if r["order"] == order for s in r["calendars"]]
        eligible = [(r, s) for r, s in family if s["tile_zero"] <= raw_deadline]
        archived, expected = min(eligible or family, key=lambda a: a[1]["export"])
        mode = archived["mode"]
        old = next(r for r in old_plans if (r["order"], r["quota"], r["retained"]) ==
                   (archived["order"], archived["quota"], archived["retained"]))
        replay = candidate(shape, body[order], prices[order], profile, tail, old, mode, mode_limit)
        assert json.loads(json.dumps(replay["calendars"])) == archived["calendars"]
        sources.append((order, mode, old, expected))
    fixture = exact_codec(shape, get(PARENT.parent / "transformer-config.json")["norm_eps"])
    worst = max(r["aligned"] for r in fixture)
    assert worst < shape.panels * BANK_WORD
    outputs = []
    for order, mode, seed, expected in sources:
        width = mode_limit if mode.startswith("two_tile") or mode == "reduced_rhs_control" else tail["panel_group"]
        for size, base_cost, placement, keep, fallback_period in (
                (worst, "free", "all", True, 0), (worst, "stream", "local", True, 0),
                (worst, "stream", "all", True, 0), (worst, "stream", "all", False, 0),
                (worst, "serial", "all", True, 0),
                (worst, "stream", "all", True, 8), (worst, "stream", "all", True, 2),
                (shape.panels * BANK_WORD // 2, "free", "all", True, 0)):
            ticks = 0 if base_cost == "free" else shape.panels
            row = simulate(shape, body[order], prices[order], profile, tail, seed, size, mode,
                           base_cost, placement, ticks, width, keep, fallback_period)
            row["matched_raw"] = {key: expected[key] for key in ("export", "tile_zero", "policy")}
            outputs.append(row)
        if order == reference["order"]:
            slot_count = (CAPACITY - max(projection_reservation(TILE, width, shape.panels)[1],
                                         body[order]["result_bytes"] + seed["quota"] * shape.panels * BANK_WORD)
                          - 2 * shape.panels * BANK_WORD - ceil_div(shape.rows, 8)) // worst
            raw_size = shape.panels * BANK_WORD
            for period in (8, 2):
                predicted = simulate(shape, body[order], prices[order], profile, tail, seed, worst, mode,
                                     "stream", "all", shape.panels, width, True, period, static=True)
                predicted["matched_raw"] = expected
                outputs.append(predicted)
                max_raw = (CAPACITY - max(projection_reservation(TILE, width, shape.panels)[1],
                                           body[order]["result_bytes"] + seed["quota"] * raw_size)) // raw_size
                count = min(shape.rows, slot_count)
                while count - count // period > max_raw:
                    count -= 1
                raw = simulate(shape, body[order], prices[order], profile, tail, seed, raw_size, mode,
                               "raw", "all", 0, width, True, period, static=True, forced_slots=count)
                raw["matched_raw"] = expected
                outputs.append(raw)
            for slots in range(TILE, min(shape.rows, max_raw) + 1, TILE):
                raw = simulate(shape, body[order], prices[order], profile, tail, seed, raw_size, mode,
                               "raw", "all", 0, width, True, static=True, forced_slots=slots)
                raw["matched_raw"] = expected
                outputs.append(raw)
    return dict(ports=ports, reference=reference, raw_deadline=raw_deadline, fixture=fixture,
                size=worst, rows=outputs, hashes={p.parent.name: sha256(p.read_bytes()).hexdigest()
                                                 for p in (RETAINED, LEASE, PARENT, TIMED, INPUT)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ports", choices=("narrow", "wide"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.ports), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()

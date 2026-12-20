"""Price exact corrections to an already available BF16 residual."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import struct
from zipfile import ZipFile

import numpy as np

from array_evidence_audit import round_bf16
from ltx_lowering_receiver_comparison import load_array
from ltx_rms_prefix import PROTOCOL
from retained_bf16_packet import decode, encode_exponent, encode_prefix, pack, raw_record, unpack
from sana_residual_bank_last_read import LANES, PANELS, ROOT, WORD, panel_arrays


REPORTS = ROOT / "reports/statistics"
CAPTURE = REPORTS / "2026-12-02-sana-causal-projection-risk/sana-projection-capture-20261202"
SANA = REPORTS / "2026-12-20-sana-residual-bank-last-read/result.json"
NATIVE = REPORTS / "2026-12-20-normalization-state-words/result-ltx.json"
CALLS = (0, 7, 14, 21, 28, 35, 42, 49)
REQUEST = (0, 8, 17)
DISCLOSE = 23
WIDTHS = (0, 2, 4, 8)
RAW = 0x7f
LINE = 32
CODE_TICKS = 2


def align(size, line):
    return ((size + line - 1) // line) * line


def ordered(word):
    return word ^ (0xffff if word & 0x8000 else 0x8000)


def restored(key):
    return key ^ (0x8000 if key & 0x8000 else 0xffff)


def code_delta(delta):
    return 2 * delta if delta >= 0 else -2 * delta - 1


def decode_delta(value):
    return -(value // 2 + 1) if value & 1 else value // 2


def relative_packet(words, predicted):
    assert len(words) == len(predicted) == LANES
    values = [code_delta(ordered(word) - ordered(base)) for word, base in zip(words, predicted, strict=True)]
    best = bytes([RAW]) + struct.pack(f"<{LANES}H", *words)
    for width in WIDTHS:
        mask = 0
        kept, escapes = [], []
        for i, value in enumerate(values):
            if value < 1 << width:
                kept.append(value)
            else:
                mask |= 1 << i
                escapes.append(words[i])
        size = 1 + (LANES // 8 if mask else 0) + (len(kept) * width + 7) // 8 + 2 * len(escapes)
        if size < len(best):
            best = (bytes([width | (128 if mask else 0)]) + mask.to_bytes(LANES // 8 if mask else 0, "little")
                    + pack(kept, width) + struct.pack(f"<{len(escapes)}H", *escapes))
    return best


def relative_decode(payload, predicted):
    flag = payload[0]
    if flag == RAW:
        return struct.unpack(f"<{LANES}H", payload[1:])
    width = flag & 127
    head = 1 + (LANES // 8 if flag & 128 else 0)
    mask = int.from_bytes(payload[1:head], "little")
    count = LANES - mask.bit_count()
    tail = head + (count * width + 7) // 8
    values = iter(unpack(payload[head:tail], count, width))
    escaped = iter(struct.unpack(f"<{LANES - count}H", payload[tail:]))
    return tuple(next(escaped) if mask & (1 << i) else restored(ordered(base) + decode_delta(next(values)))
                 for i, base in enumerate(predicted))


def codes(values):
    arr = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    assert not np.any(arr & 0xffff)
    return (arr >> 16).astype(np.uint16)


def independent(words):
    record = min((encode_exponent(words), encode_prefix(words)), key=len)
    assert decode(record, lanes=len(words)) == words
    return record


def measures(original, result, addend):
    assert original.shape == result.shape == addend.shape and original.shape[-1] == LANES
    words = codes(original).reshape(-1, LANES)
    residual = codes(result).reshape(-1, LANES)
    predecessor = codes(round_bf16(result - addend)).reshape(-1, LANES)
    update = codes(addend).reshape(-1, LANES)
    stats = []
    for x, y, undo, u in zip(words.tolist(), residual.tolist(), predecessor.tolist(), update.tolist(), strict=True):
        x = tuple(x)
        independent_record = independent(x)
        addend_record = independent(tuple(u))
        direct = relative_packet(x, y)
        subtract = relative_packet(x, undo)
        assert relative_decode(direct, y) == relative_decode(subtract, undo) == x
        stats.append(dict(independent=len(independent_record), result=len(direct), subtract=len(subtract),
                          addend=len(addend_record), result_dep=direct[0] != RAW,
                          subtract_dep=subtract[0] != RAW, arithmetic_mismatches=sum(a != b for a, b in zip(x, undo))))
    return words, stats


def contexts():
    return ("raw", "independent", "result", "subtract_live", "subtract_paid")


def emitted(row, mode, line, *, pin_result=False):
    old = min(WORD, align(row["independent"], line))
    if mode == "raw":
        return WORD, False, False
    if mode == "independent":
        return old, False, False
    if mode == "result":
        depends = row["result_dep"]
        size = align(row["result"], line) + (WORD if depends and pin_result else 0)
        return (size, depends, False) if size < old else (old, False, False)
    depends = row["subtract_dep"]
    extra = 0 if mode == "subtract_live" else min(WORD, align(row["addend"], line))
    size = align(row["subtract"], line) + (extra if depends else 0) + (WORD if depends and pin_result else 0)
    return (size, depends, depends and mode == "subtract_paid") if size < old else (old, False, False)


def summarize(rows):
    result = {}
    for line in (32, 256):
        modes = {}
        for mode in contexts():
            values = [emitted(row, mode, line) for row in rows]
            modes[mode] = dict(
                total=sum(x[0] for x in values), different=sum(x[0] < WORD for x in values),
                relative_records=sum(x[1] for x in values), charged_addends=sum(x[2] for x in values),
                hist=dict(sorted(Counter(x[0] for x in values).items())),
            )
        result[line] = modes
    return dict(packets=len(rows), wrong_without_correction=sum(r["arithmetic_mismatches"] for r in rows),
                escaped_result=sum(not r["result_dep"] for r in rows),
                escaped_subtract=sum(not r["subtract_dep"] for r in rows), sizes=result)


def address_timeline(record):
    alias = min((p for p in record["plans"] if p["feasible"] and p["alias"] and p["banks"] == 2
                 and p["interval"] == 1 and p["drains"] and p["queue_limit"] == 2),
                key=lambda p: (p["ticks"], sum(p["per_bank_bytes"]) + p["pending_vector_bytes"]))
    markers = {op: {} for op in ("read", "write", "drain")}
    pending = []
    live = 0
    for tick, events in enumerate(alias["events"]):
        for op, panel in events:
            markers[op][panel] = tick
            live += (op == "read") - (op == "write")
        pending.append(live * WORD)
    assert alias["ticks"] == 32 and live == 0
    assert all(markers["write"][i] < DISCLOSE for i in REQUEST)
    return markers, pending


def support_case(words, records, timeline, pending):
    outcomes = {}
    subset = [records[i] for i in REQUEST]
    coalesced = len(independent(tuple(words[list(REQUEST)].ravel().tolist())))
    free_stream = {
        "independent": min(3 * WORD, coalesced),
        "result": min(coalesced, sum(min(r["result"], r["independent"], WORD) for r in subset)),
        "subtract_live": min(coalesced, sum(min(r["subtract"], r["independent"], WORD) for r in subset)),
    }
    packed = {mode: {line: align(size, line) + line for line in (32, 256)} for mode, size in free_stream.items()}
    for mode in contexts():
        available = [emitted(records[i], mode, LINE) for i in REQUEST]
        pinned = [emitted(records[i], mode, LINE, pin_result=timeline["drain"][i] < DISCLOSE) for i in REQUEST]
        settled = sum(x[0] for x in available)
        with_drain = sum(x[0] for x in pinned)
        needed = {panel: size for panel, (size, _, _) in zip(REQUEST, available, strict=True)}
        during_prefix = max(live + sum(needed[i] for i in REQUEST if timeline["read"][i] <= tick < DISCLOSE)
                            for tick, live in enumerate(pending[:DISCLOSE]))
        requires_tail = [panel for panel in REQUEST if timeline["write"][panel] - timeline["read"][panel] < CODE_TICKS + 1]
        operations = dict(
            changed_records=sum(size != WORD for size, _, _ in available),
            extra_predictor_reads=sum(use for _, use, _ in available),
            addend_retained=sum(use for _, _, use in available),
            encoded_writes_32B=sum(align(size, LINE) // LINE for size, _, _ in available),
            reconstruct_passes_if_dependent=2,
        )
        outcomes[mode] = dict(settled=settled, charged_predictor=with_drain, prefix_peak_free_pack=during_prefix,
                              options=available, durable_options=pinned, short_capture_gaps=requires_tail,
                              operations=operations)
    return dict(modes=outcomes, coalesced_independent_bytes=coalesced, packed_including_line=packed)


def sana():
    raw = (CAPTURE / "report.json.gz").read_bytes()
    archived_bytes = SANA.read_bytes()
    archive = json.loads(archived_bytes)
    assert sha256(raw).hexdigest() == archive["archive_sha256"]
    source = json.loads(gzip.decompress(raw))
    assert source["read_only_capture_matches_native_bytes"]
    markers, pending = address_timeline(archive)
    all_rows = []
    all_cases = []
    for index in CALLS:
        item = source["calls"][index]
        old, projection, gate = panel_arrays(CAPTURE, item)
        addend = round_bf16(projection * gate)
        result = round_bf16(old + addend)
        words, rows = measures(old, result, addend)
        all_rows.extend(rows)
        stride = 2 * PANELS
        assert len(rows) % stride == 0
        all_cases.extend(dict(call=index, first_row=offset // PANELS,
                              **support_case(words[offset:offset + stride], rows[offset:offset + stride], markers, pending))
                         for offset in range(0, len(rows), stride))
    print("SANA", len(all_rows), len(all_cases), flush=True)
    return dict(archive_sha256=sha256(archived_bytes).hexdigest(), source_sha256=sha256(raw).hexdigest(),
                timeline={op: {i: row[i] for i in REQUEST} for op, row in markers.items()},
                disclose=DISCLOSE, measured=summarize(all_rows), support=all_cases)


def ltx():
    spec = json.loads(PROTOCOL.read_bytes())
    match = json.loads(NATIVE.read_bytes())
    results = []
    for resolution in (128, 256):
        arrays = {}
        for call in (0, 2):
            stem = (REPORTS / "2026-12-02-ltx-native-convolution-captures"
                    / f"ltx-bitchecked-native{resolution}-20261202" / f"call{call:03d}.npz")
            assert sha256(stem.read_bytes()).hexdigest() == spec["archives"][str(stem.relative_to(ROOT))]["sha256"]
            with ZipFile(stem) as archive:
                shape, values = load_array(archive, "native_regions", "<f4")
                assert shape[1] == 1024
            with np.load(stem, allow_pickle=False) as archive:
                offsets = archive["positions"]
            vectors = np.moveaxis(np.asarray(values).reshape(shape), 1, -1).reshape(-1, LANES)
            arrays[call] = vectors, offsets
        old, offsets = arrays[0]
        update, other = arrays[2]
        assert old.shape == update.shape and np.array_equal(offsets, other)
        control = next(x for x in match["records"] if x["resolution"] == resolution and x["cut"] == "residual_to_silu")
        assert control["cases"]["existing_replay"]["changed"] == 0
        _, rows = measures(old, round_bf16(old + update), update)
        results.append(dict(resolution=resolution, **summarize(rows)))
        print("LTX", resolution, len(rows), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=("sana", "ltx"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    control = tuple(([0x8000, 0, 0xbf80, 0x3f80] * 64))
    for lanes in (128, 256, 384):
        words = (control * 2)[:lanes]
        for record in (raw_record(words), encode_exponent(words), encode_prefix(words)):
            assert decode(record, lanes=lanes) == words
        if lanes == LANES:
            assert relative_decode(relative_packet(words, words[::-1]), words[::-1]) == words
    evidence = sana() if args.case == "sana" else ltx()
    args.output.write_text(json.dumps(dict(status="complete", evidence=evidence), separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

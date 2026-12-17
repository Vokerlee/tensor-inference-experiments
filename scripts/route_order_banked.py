"""Generate mode-independent raw tile releases from a declared banked feeder."""

from collections import Counter
from functools import lru_cache
import gzip
from hashlib import sha256
import json

from conv_bank_deadlines import bank_of
from ltx_banked_lowering_schedule import (
    BANKS, COMPACT, LHS_BYTES, MODES, OPERAND_BYTES, RHS_BYTES, WORD_BYTES, WORD_VALUES,
    packet_groups, source,
)
from ltx_lowering_receiver_comparison import ARCHIVE
from route_order_frontier import Service


def checked_dimensions():
    index = json.loads((ARCHIVE / "index.json").read_bytes())
    payload = (ARCHIVE / COMPACT).read_bytes()
    identity = sha256(payload).hexdigest()
    assert any(row["archive"] == COMPACT and row["archive_sha256"] == identity for row in index["files"])
    ledger = json.loads(gzip.decompress(payload))
    return {row["operator"]: (row["channels"], (row["outputs"] + 127) // 128) for row in ledger["operators"]}


@lru_cache(maxsize=24)
def neutral_releases(channels, shared, write_gap):
    chunks = channels // WORD_VALUES
    assert chunks * WORD_VALUES == channels
    layout = "aligned"
    birth, overwrite, ingress = source(chunks, layout, write_gap)
    tiles = []
    for mode in MODES:
        tiles.append(tuple(frozenset(word for _, words in group for word in words)
                           for group in packet_groups(mode, chunks)))
    direct, wino = tiles
    assert direct == wino and set().union(*direct) == set(birth)
    reads = {}
    next_slot = [0] * BANKS
    for word in sorted(birth, key=birth.__getitem__):
        bank = bank_of(word, BANKS, layout)
        slot = max(birth[word], next_slot[bank])
        if shared:
            while slot in ingress[bank]:
                slot += 1
        if overwrite[word] is not None and slot >= overwrite[word]:
            return None
        reads[word] = slot
        next_slot[bank] = slot + 1
    assert len({(bank_of(word, BANKS, layout), slot) for word, slot in reads.items()}) == len(reads)
    if shared:
        assert all(slot not in ingress[bank_of(word, BANKS, layout)] for word, slot in reads.items())
    release = tuple(max(reads[word] for word in record) + 1 for record in direct)
    last = {word: max(release[i] for i, record in enumerate(direct) if word in record) for word in reads}
    live = peak = 0
    events = Counter()
    for word, slot in reads.items():
        events[slot + 1] += WORD_BYTES
        events[last[word]] -= WORD_BYTES
    for time in sorted(events):
        live += events[time]
        assert live >= 0
        peak = max(peak, live)
    assert live == 0
    uses = Counter()
    for i, record in enumerate(direct):
        for word in record:
            uses[word] |= 1 << i
    combined = Counter((slot + 1, uses[word]) for word, slot in reads.items())
    footprints = tuple(sorted((tick, mask, count * WORD_BYTES) for (tick, mask), count in combined.items()))
    return dict(release=release, raw_copy_peak=peak, raw_reads=len(reads), shared=shared,
                write_gap=write_gap, footprints=footprints)


def banked_service(feeder, panels, work, result_capacity, raw_capacity=None):
    assert work[0] % 4 == 0 and all(count % panels == 0 for count in work)
    blocks = work[0] // 4, work[1]
    bank_bytes = tuple(count * RHS_BYTES for count in blocks)
    reserve = max(work) // panels * LHS_BYTES
    assert OPERAND_BYTES - reserve >= RHS_BYTES
    capacity = 4 if raw_capacity is None else raw_capacity
    footprints = () if raw_capacity is None else feeder["footprints"]
    return Service(feeder["release"], (1,) * 8, capacity, work, (16 * panels, 22 * panels), result_capacity,
                   1, tuple(-(-size // 4096) for size in bank_bytes), 2,
                   result_sizes=(2048 * panels, 10240 * panels), rhs_sizes=bank_bytes,
                   rhs_capacity=OPERAND_BYTES - reserve, inverse_adds=(0, 24 * panels), footprints=footprints)

"""Price reversible Wan history preparation between its two readers."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from replay_wan_retained_packets import align, cases
from retained_bf16_packet import (
    LANES, PREFIX, PREFIX_BYTES, RAW_BYTES, encode_exponent, encode_prefix,
)


BEAT = 32
BUDGETS = (12 * 1024, 13 * 1024, 14 * 1024)
PORTS = (32, 128)
SLOTS = 2 * RAW_BYTES
PACK_SCRATCH = RAW_BYTES
METADATA = 64
FORMATS = ("raw", "exponent", "prefix")
REQUESTS = ("wide", "narrow", "both")
SETUP = ("exponent", "prefix", "either")


def ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


@dataclass(frozen=True)
class Option:
    name: str
    resident: int
    prepare: int
    prepare_port: int
    wide: int
    narrow: int


def archived_packets(spec):
    """Reuse the archived codecs and bind their records to the preceding audit."""
    with ZipFile(spec) as archive:
        manifest = json.loads(archive.read("packets.json"))
    records = {(r["call"], r["pair"], r["position"]): r for r in manifest["records"]}
    for (call, pair, position), frames in cases():
        history = frames[1] + frames[2]
        packets = [(encode_exponent(words), encode_prefix(words)) for words in history]
        previous = records.pop((call, pair, position))
        for index, name in enumerate(FORMATS[1:]):
            sha = sha256(b"".join(packet[index] for packet in packets)).hexdigest()
            if sha != previous["formats"][name]["digest"]:
                raise ValueError(f"{name} packet sequence changed")
        if len(packets) != 2 * len(frames[3]):
            raise ValueError("the archived two-frame history geometry changed")
        yield (call, pair, position), packets, len(frames[3])
    if records:
        raise ValueError("missing archived windows")


def options(packets, port):
    raw_read = ceil_div(RAW_BYTES, port)
    raw = Option("raw", RAW_BYTES, 0, 0, raw_read + 1, raw_read + 2)
    result = []
    for records in packets:
        available = [raw]
        for name, record in zip(FORMATS[1:], records, strict=True):
            resident = align(len(record), BEAT)
            if resident >= RAW_BYTES:
                continue
            read = ceil_div(resident, port)
            prepare_port = raw_read + read
            # One lane pass for an unencoded record at optimistic 256 lanes/tick.
            # All late requests use at least one issue tick after the packet.
            narrow = ceil_div(align(PREFIX_BYTES, BEAT), port) + 1 if (
                name == "prefix" and record[0] == PREFIX
            ) else read + 2
            available.append(Option(name, resident, prepare_port + 1, prepare_port,
                                    read + 2, narrow))
        result.append(tuple(available))
    return raw, result


def meets(delta_wide, delta_narrow, request):
    return ((request == "narrow" or delta_wide <= 0)
            and (request == "wide" or delta_narrow <= 0))


def dp(packets, raw, allowed):
    """Exact frontier of saved bytes and late service deltas for this model."""
    # Cost and port-only lower bound can come from different assignments.
    frontier = {(0, 0, 0): (0, (), 0)}
    for alternatives in packets:
        next_state = {}
        for (saved, wide, narrow), (prep, path, port_only) in frontier.items():
            for opt in alternatives:
                if opt.name not in allowed:
                    continue
                key = (saved + RAW_BYTES - opt.resident,
                       wide + opt.wide - raw.wide, narrow + opt.narrow - raw.narrow)
                serial = prep + opt.prepare
                bound = port_only + opt.prepare_port
                old = next_state.get(key)
                if old is None:
                    next_state[key] = (serial, path + (opt,), bound)
                elif serial < old[0]:
                    next_state[key] = (serial, path + (opt,), min(old[2], bound))
                else:
                    next_state[key] = (old[0], old[1], min(old[2], bound))
        frontier = next_state
    return frontier


def certificate(path, pack_ticks, raw, incoming):
    live = len(path) * RAW_BYTES + METADATA
    peak = live
    wide = narrow = 0
    packed = []
    for opt in path:
        if opt.name != "raw":
            peak = max(peak, live + PACK_SCRATCH + opt.resident)
            live += opt.resident - RAW_BYTES
        packed.append(opt.name)
        wide += opt.wide
        narrow += opt.narrow
    # Reserve two 512-byte slots in both modes. Keep the newly arrived
    # BF16 frame live while history is read, and charge its own issues.
    peak = max(peak, live + incoming * RAW_BYTES + SLOTS)
    return dict(preparation=pack_ticks, peak=peak, settled_history=live,
                late_wide=wide + incoming * raw.wide,
                late_narrow=narrow + incoming * raw.narrow, layout=packed)


def optimal(frontier, raw, requirement, request, incoming, budget):
    candidates = [(s, w, n, cost, path, bound)
                  for (s, w, n), (cost, path, bound) in frontier.items()
                  if s >= requirement and meets(w, n, request)]
    if not candidates:
        return None
    s, w, n, cost, path, _ = min(candidates, key=lambda row: (row[3], -row[0], row[1], row[2]))
    if cost != sum(opt.prepare for opt in path):
        raise ValueError("mismatched assignment/witness")
    result = certificate(path, cost, raw, incoming)
    if result["peak"] > budget:
        raise ValueError("preparation scratch exceeds the declared arena")
    result["port_only_lower"] = min(row[-1] for row in candidates)
    return result


def online(packets, raw, requirement, request, incoming, budget, choice, port):
    """Use only the current packet; scans of rejected packets still consume service."""
    path = [raw] * len(packets)
    seen = 0
    saved = 0
    pack_ticks = 0
    for i, alternatives in enumerate(packets):
        if saved >= requirement:
            break
        seen += 1
        pack_ticks += ceil_div(RAW_BYTES, port) + (2 if choice == "either" else 1)
        compact = [opt for opt in alternatives if (choice == "either" or choice == opt.name)
                   and opt.name != "raw" and meets(opt.wide - raw.wide, opt.narrow - raw.narrow, request)]
        if not compact:
            continue
        selected = min(compact, key=lambda opt: (opt.resident, opt.wide + opt.narrow))
        path[i] = selected
        saved += RAW_BYTES - selected.resident
        pack_ticks += ceil_div(selected.resident, port)
    if saved < requirement:
        return None
    result = certificate(path, pack_ticks, raw, incoming)
    if result["peak"] > budget:
        raise ValueError("causal policy overflowed the arena")
    return dict(result, inspected=seen)


def run(archive):
    windows = []
    for case, packets, incoming in archived_packets(archive):
        for port in PORTS:
            raw, available = options(packets, port)
            raw_peak = (len(packets) + incoming) * RAW_BYTES + SLOTS + METADATA
            if len(packets) * RAW_BYTES + METADATA + 2 * RAW_BYTES > min(BUDGETS):
                raise ValueError("proof of packing-phase peak no longer covers these budgets")
            frontiers = {rule: dp(available, raw, frozenset(FORMATS if rule == "either"
                         else ("raw", rule))) for rule in SETUP}
            policies = []
            for budget in BUDGETS:
                for request in REQUESTS:
                    need = max(0, raw_peak - budget)
                    for rule in SETUP:
                        best = optimal(frontiers[rule], raw, need, request, incoming, budget)
                        causal = online(available, raw, need, request, incoming, budget, rule, port)
                        if causal and (not best or causal["preparation"] < best["preparation"]):
                            raise ValueError("causal policy beat its offline relaxation")
                        policies.append(dict(budget=budget, request=request, rule=rule,
                                             oracle=best, causal=causal))
            windows.append(dict(case=case, port=port, raw_peak=raw_peak,
                                raw_wide=(len(packets) + incoming) * raw.wide,
                                raw_narrow=(len(packets) + incoming) * raw.narrow,
                                frontier_sizes={k: len(v) for k, v in frontiers.items()},
                                policies=policies))
    return windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    windows = run(args.archive)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "result.json").write_text(json.dumps(dict(
        status="complete", archive_sha256=sha256(args.archive.read_bytes()).hexdigest(),
        source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        beat_bytes=BEAT, staging_bytes=SLOTS, pack_scratch_bytes=PACK_SCRATCH,
        metadata_bytes=METADATA, windows=windows), indent=2) + "\n")


if __name__ == "__main__":
    main()

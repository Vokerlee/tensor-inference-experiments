"""Preserve every fixed grouped stream and its explicit logical-access trace."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import chain, permutations, product
import json
import lzma
from pathlib import Path
import struct
import subprocess

from causal_range_state import Layout, Stream, ZERO, encode, ratio, steps
from dyadic_continuation import nearest


ROOT = Path(__file__).resolve().parents[1]
HEADER = struct.Struct("<Hhh")
VOCABULARY = (0x0000, 0x3F40, 0xBFA0, 0x4281, 0x437E)
SOURCES = ("causal_range_state.py", "probe_causal_range_state.py",
           "audit_causal_range_state.py", "dyadic_continuation.py",
           "research_log_capsule.py")


class LegacyDigest:
    """Regenerate the first run's gzip bytes without retaining another copy."""

    name = "streams.jsonl.gz"

    def __init__(self):
        self.hash = sha256()
        self.bytes = 0

    def write(self, data):
        self.hash.update(data)
        self.bytes += len(data)
        return len(data)

    def flush(self):
        pass


def small_cases():
    for family in range(1, 128):
        masks = [mask for mask in range(1, 8) if family & (1 << (mask - 1))]
        covered = 0
        for mask in masks:
            covered |= mask
        if covered != 7:
            continue
        groups = [tuple(i for i in range(3) if mask & (1 << i)) for mask in masks]
        for assignment, words in enumerate(product(VOCABULARY, repeat=3)):
            for permutation, order in enumerate(permutations(range(3))):
                yield dict(name=f"small/{family}/{assignment}/{permutation}",
                           words=words, groups=groups, order=order, capacity=32)


def structured_cases():
    for channels in (1, 32):
        size = 16 * channels
        groups = [tuple((4 * r + c) * channels + k for c in range(4)
                        for k in range(channels)) for r in range(4)]
        groups += [tuple((4 * r + c) * channels + k for r in range(4)
                         for k in range(channels)) for c in range(4)]
        yield from ordered_cases(f"rows-columns/{channels}", size, groups)
    windows = [tuple(p * 8 + k for p in range(start, start + 3) for k in range(8))
               for start in range(14)]
    yield from ordered_cases("windows/8", 128, windows)
    yield from ordered_cases("single-group/256", 256, [tuple(range(256))])
    # All concrete words/orders below are fixed before first execution.
    controls = (
        ("midpoint-positive", (0x3FA0, 0x42FE, 0x437E), ((0, 1, 2),)),
        ("midpoint-companion", (0x3F40, 0x42FE, 0x437E), ((0, 1, 2),)),
        ("int4-only", (0x42E0, 0x42E2), ((0, 1),)),
        ("extremes", (0, 1, 0x8001, 0x7F7F, 0xFF7F), ((0, 1, 2, 3, 4),)),
        ("owner-ties", (0x3FA0, 0x42FE, 0x437E, 0x43FE, 0x447E),
         ((0, 1, 3), (0, 2, 4))),
        ("three-owners", (0, 0x3F40, 0x3FA0, 0x42FE, 0x437E, 0x43FE),
         ((0, 1, 2, 3), (0, 1, 2, 4), (0, 1, 2, 5))),
        ("reactivation", (1, 0x7F7F, 0x3F40, 0, 0xFF7F), ((0, 1, 2, 3, 4),)),
    )
    for name, words, groups in controls:
        yield dict(name=name, words=words, groups=groups,
                   order=tuple(range(len(words))), capacity=32)


def ordered_cases(name, size, groups):
    words = tuple(VOCABULARY[(i // 3) % len(VOCABULARY)] for i in range(size))
    for label, order in (
        ("forward", tuple(range(size))),
        ("reverse", tuple(reversed(range(size)))),
        ("interleaved", tuple(range(0, size, 2)) + tuple(range(1, size, 2))),
    ):
        yield dict(name=name + "/" + label, words=words, groups=groups,
                   order=order, capacity=32)


def inventory(layout):
    d, m, h = layout.size, len(layout.groups), len(layout.atoms)
    pointer = h.bit_length()  # ceil(log2(H+1)), including the null sentinel.
    coordinate_bits = max(1, (d - 1).bit_length())
    group_bits = max(1, (m - 1).bit_length())
    incidence = sum(map(len, layout.groups))
    atom_incidence = sum(map(len, layout.atom_groups))
    common = dict(group_coordinate_ids=incidence * coordinate_bits,
                  group_lengths=m * (d + 1).bit_length(),
                  coordinate_group_ids=incidence * group_bits,
                  coordinate_degrees=d * (m + 1).bit_length(),
                  arrival_order=d * coordinate_bits)
    extra = dict(atom_coordinate_ids=d * coordinate_bits,
                 atom_lengths=h * (d + 1).bit_length(),
                 atom_group_ids=atom_incidence * group_bits,
                 atom_degrees=h * (m + 1).bit_length(),
                 coordinate_atom_positions=d * (pointer + 5))
    working = dict(old_header=10, incoming_word=16, incoming_header=10,
                   detached_cursor=pointer, saved_next=pointer,
                   atom_index=pointer, coordinate_index=coordinate_bits,
                   group_index=group_bits, owner_index=group_bits,
                   bitmap_word=32, changed_bitmap=32, scalar_state=9,
                   new_scalar_state=9, old_exponent=9, new_exponent=9,
                   shift=9, arrival_position=(d + 1).bit_length(),
                   bit_position=5, current_minimum=9 + group_bits,
                   previous_minimum=9 + group_bits)
    raw_working = dict(incoming_word=16, incoming_header=10, old_header=10,
                       coordinate_index=coordinate_bits, group_index=group_bits,
                       arrival_position=(d + 1).bit_length(), query_exponent=9,
                       query_code=8)
    naive_working = dict(raw_working, scalar_state=9, new_scalar_state=9,
                         previous_minimum=9 + group_bits, current_minimum=9 + group_bits,
                         member_index=coordinate_bits, shift=9)
    batch_working = dict(raw_working, scalar_state=9, minimum=9 + group_bits)
    arrays = 10 * d + 10 * m + (h + m) * pointer
    return dict(size=d, groups=m, atoms=h, pointer_bits=pointer, incidences=incidence,
                common_layout_fields=common, indexed_layout_fields=extra,
                indexed_working_fields=working, raw_working_fields=raw_working,
                naive_working_fields=naive_working, batch_working_fields=batch_working,
                indexed_arrays=arrays, indexed_bitmap_aligned_arrays=arrays - d + 32 * h,
                raw_arrays=16 * d + 10 * m, batch_raw_arrays=16 * d + 10 * m,
                batch_final_arrays=9 * d + 10 * m,
                naive_arrays=9 * d + 10 * m,
                naive_extra_arrival_rank=d * coordinate_bits,
                indexed_events_bound=8 * sum(len(a) * len(g) for a, g in
                                             zip(layout.atoms, layout.atom_groups)),
                indexed_search_bound=8 * sum(len(a) * len(g)**2 for a, g in
                                             zip(layout.atoms, layout.atom_groups)),
                scalar_recodes_bound=8 * d)


def trace(case):
    layout = Layout(len(case["words"]), case["groups"], case["order"], case["capacity"])
    indexed, scanning = Stream(layout), Stream(layout, indexed=False)
    stages, counts, naive_counts = [], Counter(), Counter()
    for i in layout.order:
        left, right = indexed.arrive(case["words"][i]), scanning.arrive(case["words"][i])
        for (kind, item, state), (other_kind, other_item, other) in zip(left, right, strict=True):
            if (kind, item, state["headers"], state["states"]) != (
                    other_kind, other_item, other["headers"], other["states"]):
                raise ValueError("indexed and scanning states disagree")
            naive_operations = other["operations"]
            counts.update(op[0] for op in state["operations"])
            naive_counts.update(op[0] for op in naive_operations)
            stages.append((kind, item, state, naive_operations))
    outputs, final = indexed.consume()
    naive_outputs, other = scanning.consume()
    if outputs != naive_outputs:
        raise ValueError("consumer codes disagree")
    raw_outputs, raw_roundings = [], 0
    for c, group in enumerate(layout.groups):
        row = []
        for i in group:
            if indexed.headers[c] == ZERO:
                row.append((0, 0))
            else:
                row.append(tuple(nearest(*ratio(case["words"][i], e))
                                 for e in indexed.headers[c]))
                raw_roundings += 2
        raw_outputs.append(row)
    if outputs != raw_outputs:
        raise ValueError("raw-source direct codes disagree")
    counts.update(op[0] for op in final["operations"])
    naive_counts.update(op[0] for op in other["operations"])
    batch = []
    for i, word in enumerate(case["words"]):
        base = min((indexed.headers[c][0] for c in layout.incident[i]
                    if indexed.headers[c] != ZERO), default=None)
        state = encode(*ratio(word, base)) if base is not None else encode(0, 1)
        batch.append((state.code, state.bit))
    if batch != [(s.code, s.bit) for s in indexed.states]:
        raise ValueError("batch and causal carrier states disagree")
    return dict(case=case, atoms=layout.atoms, stages=stages, outputs=outputs,
                final=final, naive_final_operations=other["operations"],
                batch_states=batch, raw_outputs=raw_outputs,
                counts=dict(counts), naive_counts=dict(naive_counts),
                inventory=inventory(layout), baseline_inventory=dict(
                    raw_source_writes=layout.size,
                    raw_range_contributions=sum(map(len, layout.groups)),
                    raw_consumer_source_reads=sum(map(len, layout.groups)),
                    raw_consumer_header_reads=len(layout.groups),
                    raw_source_step_pairs=layout.size,
                    raw_header_writes=counts.get("hw", 0),
                    raw_consumer_scalar_roundings=raw_roundings,
                    batch_source_writes=layout.size, batch_source_reads=layout.size,
                    batch_minimum_contributions=sum(map(len, layout.groups)),
                    batch_encodes=layout.size, batch_carrier_writes=layout.size))


def produce(output):
    output.mkdir(parents=True, exist_ok=False)
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise ValueError("commit the complete experiment source first")
    headers = bytearray()
    pairs, normal_pairs = set(), set()
    for word in range(0x7F80):
        pair = steps(word)
        pairs.add(pair)
        if word == 0 or word >= 0x80:
            normal_pairs.add(pair)
        headers.extend(HEADER.pack(word, *(value if value is not None else -32768
                                           for value in pair)))
    (output / "headers.bin").write_bytes(headers)
    aggregate = Counter()
    structured = []
    legacy = LegacyDigest()
    with lzma.open(output / "streams.jsonl.xz", "wb", preset=3) as compressed:
        with gzip.GzipFile(fileobj=legacy, mode="wb", mtime=0) as original_format:
            for case in chain(small_cases(), structured_cases()):
                record = trace(case)
                line = (json.dumps(record, separators=(",", ":")) + "\n").encode()
                compressed.write(line)
                original_format.write(line)
                aggregate["streams"] += 1
                aggregate["stages"] += len(record["stages"])
                aggregate["owner_events"] += record["counts"].get("owner", 0)
                aggregate["recodes"] += record["counts"].get("recode", 0)
                aggregate["naive_scans"] += record["naive_counts"].get("scan", 0)
                if not case["name"].startswith("small/"):
                    structured.append(dict(name=case["name"], counts=record["counts"],
                                           naive_counts=record["naive_counts"],
                                           inventory=record["inventory"]))
    if legacy.bytes != 10955294 or legacy.hash.hexdigest() != "98c3533950a0afd299a23348ce8ed9b8651f7f09d90131926a75d7aa959bef47":
        raise ValueError("the complete fixed trace differs from the first hosted run")
    report = dict(status="complete", source_commit=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        sources={name: sha256((ROOT / "scripts" / name).read_bytes()).hexdigest()
                 for name in SOURCES}, header_pairs=len(pairs),
        normal_header_pairs=len(normal_pairs), aggregate=dict(aggregate),
        structured=structured, members={name: dict(bytes=(output / name).stat().st_size,
                   sha256=sha256((output / name).read_bytes()).hexdigest())
                   for name in ("headers.bin", "streams.jsonl.xz")},
        first_run_legacy_gzip=dict(bytes=legacy.bytes, sha256=legacy.hash.hexdigest(),
                                   run=49030294039, exact_byte_match=True),
        scope="Logical exact-code/access model; no packing, device time, energy or NN quality claim.")
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("source_commit", "header_pairs", "normal_header_pairs", "aggregate", "members")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    produce(parser.parse_args().output)

"""Independent original-BF16 oracle and list-model replay of grouped evidence.

No producer, header, carrier, grouping or numerical update module is imported.
The reference uses Python lists for owners and exact original-source queries.
"""

import argparse
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import chain, permutations, product, zip_longest
import json
import lzma
from pathlib import Path
import struct


ZERO = [None, None]
VOCABULARY = (0, 0x3F40, 0xBFA0, 0x4281, 0x437E)


def require(condition, message="grouped evidence failed independent replay"):
    if not condition:
        raise ValueError(message)


@lru_cache(maxsize=1024)
def power(exponent):
    return Fraction(2)**exponent


@lru_cache(maxsize=65536)
def value(word):
    require(type(word) is int and 0 <= word <= 65535 and word & 0x7F80 != 0x7F80)
    exponent, fraction = (word >> 7) & 255, word & 127
    result = (128 + fraction) * power(exponent - 134) if exponent else fraction * power(-133)
    return -result if word >> 15 else result


@lru_cache(maxsize=32768)
def header(word):
    magnitude = abs(value(word))
    if not magnitude:
        return (None, None)
    result = []
    for bound in (127, 7):
        left, right = -140, 128
        while left < right:
            middle = (left + right) // 2
            if bound * power(middle) >= magnitude:
                right = middle
            else:
                left = middle + 1
        result.append(left)
    return tuple(result)


@lru_cache(maxsize=65536)
def state(word, exponent):
    if exponent is None:
        require(value(word) == 0)
        return [0, 0]
    normalized = value(word) / power(exponent)
    require(abs(normalized) <= 127)
    code = round(normalized)
    if not code:
        return [0, 0]
    critical = (abs(code) & -abs(code)).bit_length()
    lower = code // (2**critical)
    bit = round(normalized / (2**critical)) - lower
    require(bit in (0, 1))
    return [code, bit]


def cases():
    for family in range(1, 128):
        groups = [tuple(i for i in range(3) if subset & (1 << i))
                  for subset in range(1, 8) if family & (1 << (subset - 1))]
        if set().union(*map(set, groups)) != {0, 1, 2}:
            continue
        for assignment, words in enumerate(product(VOCABULARY, repeat=3)):
            for permutation, order in enumerate(permutations(range(3))):
                yield dict(name=f"small/{family}/{assignment}/{permutation}",
                           words=list(words), groups=[list(g) for g in groups],
                           order=list(order), capacity=32)
    for channels in (1, 32):
        size = channels * 16
        groups = [[i for i in range(size) if i // channels // 4 == row] for row in range(4)]
        groups += [[i for i in range(size) if i // channels % 4 == column] for column in range(4)]
        yield from ordered(f"rows-columns/{channels}", size, groups)
    groups = [[i for i in range(128) if start <= i // 8 < start + 3] for start in range(14)]
    yield from ordered("windows/8", 128, groups)
    yield from ordered("single-group/256", 256, [list(range(256))])
    controls = (
        ("midpoint-positive", [0x3FA0, 0x42FE, 0x437E], [[0, 1, 2]]),
        ("midpoint-companion", [0x3F40, 0x42FE, 0x437E], [[0, 1, 2]]),
        ("int4-only", [0x42E0, 0x42E2], [[0, 1]]),
        ("extremes", [0, 1, 0x8001, 0x7F7F, 0xFF7F], [[0, 1, 2, 3, 4]]),
        ("owner-ties", [0x3FA0, 0x42FE, 0x437E, 0x43FE, 0x447E], [[0, 1, 3], [0, 2, 4]]),
        ("three-owners", [0, 0x3F40, 0x3FA0, 0x42FE, 0x437E, 0x43FE],
         [[0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 2, 5]]),
        ("reactivation", [1, 0x7F7F, 0x3F40, 0, 0xFF7F], [[0, 1, 2, 3, 4]]),
    )
    for name, words, groups in controls:
        yield dict(name=name, words=words, groups=groups,
                   order=list(range(len(words))), capacity=32)


def ordered(name, size, groups):
    words = [VOCABULARY[(i // 3) % 5] for i in range(size)]
    for label, order in (("forward", list(range(size))),
                         ("reverse", list(reversed(range(size)))),
                         ("interleaved", list(range(0, size, 2)) + list(range(1, size, 2)))):
        yield dict(name=name + "/" + label, words=words, groups=groups, order=order, capacity=32)


class Reference:
    def __init__(self, case, *, indexed):
        self.case, self.indexed = case, indexed
        self.d, self.m = len(case["words"]), len(case["groups"])
        self.incident = [[c for c, group in enumerate(case["groups"]) if i in group]
                         for i in range(self.d)]
        signatures = []
        for i in range(self.d):
            if self.incident[i] not in signatures:
                signatures.append(self.incident[i])
        classes = []
        for signature in signatures:
            members = [i for i in range(self.d) if self.incident[i] == signature]
            classes.extend(members[j:j + case["capacity"]]
                           for j in range(0, len(members), case["capacity"]))
        self.atoms = classes
        self.locations = {i: (a, bit) for a, atom in enumerate(classes)
                          for bit, i in enumerate(atom)}
        self.headers = [ZERO.copy() for _ in range(self.m)]
        self.states = [[0, 0] for _ in range(self.d)]
        self.masks = [0] * len(classes)
        self.owners = [[] for _ in range(self.m)]
        self.prefix = set()
        self.position = 0
        self.events = Counter()
        self.recodes = Counter()
        self.counts = Counter()
        self.ops = []

    def emit(self, *operation):
        self.ops.append(list(operation))

    def minimum(self, incident, old_group=None, old_pair=None):
        for c in incident:
            self.emit("mr", c, self.headers[c])
        active = [(self.headers[c][0], c) for c in incident if self.headers[c] != ZERO]
        earlier = [(old_pair if c == old_group else self.headers[c], c) for c in incident]
        earlier = [(h[0], c) for h, c in earlier if h != ZERO]
        return min(active, default=(None, incident[0])), min(earlier, default=(None, incident[0]))

    def insert(self, a, owner):
        head = self.owners[owner][0] if self.owners[owner] else -1
        self.emit("pr", owner, head)
        self.emit("nw", a, head)
        self.emit("pw", owner, a)
        self.owners[owner].insert(0, a)

    def write_state(self, i, base):
        self.states[i] = state(self.case["words"][i], base)
        self.emit("sw", i, *self.states[i])

    def header_stage(self, c, incoming_word):
        old = self.headers[c]
        self.emit("hr", c, old)
        self.emit("incoming", c)
        members = self.prefix | {self.case["order"][self.position]}
        maximum = max((abs(value(self.case["words"][i])), self.case["words"][i] & 0x7FFF)
                      for i in self.case["groups"][c] if i in members)[1]
        new = list(header(maximum))
        if new != old:
            self.headers[c] = new
            self.emit("hw", c, new)
            if old != ZERO and new[0] > old[0]:
                if self.indexed:
                    detached, self.owners[c] = self.owners[c], []
                    self.emit("pr", c, detached[0] if detached else -1)
                    self.emit("pw", c, -1)
                    for index, a in enumerate(detached):
                        self.emit("nr", a, detached[index + 1] if index + 1 < len(detached) else -1)
                        self.emit("nw", a, -1)
                        (base, owner), _ = self.minimum(self.incident[self.atoms[a][0]])
                        self.emit("owner", a, c, old[0], base)
                        self.events[a] += 1
                        self.emit("br", a, self.masks[a])
                        if base > old[0]:
                            self.emit("bitmap_scan", a)
                            changed = self.masks[a]
                            for bit, i in enumerate(self.atoms[a]):
                                if self.masks[a] & (1 << bit):
                                    self.emit("sr", i, *self.states[i])
                                    self.emit("recode", i, base - old[0])
                                    self.recodes[i] += 1
                                    self.write_state(i, base)
                                    if not self.states[i][0]:
                                        changed &= ~(1 << bit)
                            self.masks[a] = changed
                            self.emit("bw", a, changed)
                        if self.masks[a]:
                            self.insert(a, owner)
                else:
                    for i in self.case["groups"][c]:
                        self.emit("scan", i)
                        if i not in self.prefix:
                            continue
                        self.emit("sr", i, *self.states[i])
                        if not self.states[i][0]:
                            continue
                        (base, _), (previous, _) = self.minimum(self.incident[i], c, old)
                        if base > previous:
                            self.emit("recode", i, base - previous)
                            self.write_state(i, base)

    def arrival_stage(self, i):
        (base, owner), _ = self.minimum(self.incident[i])
        self.emit("encode", i, base)
        self.write_state(i, base)
        if self.indexed:
            a, bit = self.locations[i]
            old_mask = self.masks[a]
            self.emit("br", a, old_mask)
            if self.states[i][0]:
                self.masks[a] |= 1 << bit
                self.emit("bw", a, self.masks[a])
                if not old_mask:
                    self.insert(a, owner)
        self.prefix.add(i)
        self.position += 1

    def snapshot(self):
        heads = [items[0] if items else -1 for items in self.owners]
        links = [-1] * len(self.atoms)
        for items in self.owners:
            for a, following in zip(items, items[1:] + [-1]):
                links[a] = following
        result = dict(position=self.position, headers=self.headers.copy(),
                      states=self.states.copy(), masks=self.masks.copy() if self.indexed else [],
                      heads=heads if self.indexed else [], next=links if self.indexed else [],
                      operations=self.ops)
        self.counts.update(op[0] for op in self.ops)
        self.ops = []
        return result

    def invariant(self):
        for i in self.prefix:
            base = min((self.headers[c][0] for c in self.incident[i]
                        if self.headers[c] != ZERO), default=None)
            require(self.states[i] == state(self.case["words"][i], base), "prefix source invariant")
        if self.indexed:
            found = []
            for c, items in enumerate(self.owners):
                for a in items:
                    found.append(a)
                    require(c in self.incident[self.atoms[a][0]])
                    require(self.masks[a] != 0)
                    require(self.headers[c][0] == min(self.headers[g][0] for g in self.incident[self.atoms[a][0]]))
            require(len(set(found)) == len(found))
            require(set(found) == {a for a, mask in enumerate(self.masks) if mask})
            for a, atom in enumerate(self.atoms):
                expected = sum(1 << bit for bit, i in enumerate(atom)
                               if i in self.prefix and self.states[i][0])
                require(expected == self.masks[a])

    def consume(self):
        outputs = []
        for c, group in enumerate(self.case["groups"]):
            self.emit("hr", c, self.headers[c])
            codes = []
            for i in group:
                self.emit("sr", i, *self.states[i])
                if self.states[i][0]:
                    self.minimum(self.incident[i])
                    self.emit("query_pair", i, c)
                else:
                    self.emit("zero_pair", i, c)
                codes.append([round(value(self.case["words"][i]) / power(e))
                              if e is not None else 0 for e in self.headers[c]])
            outputs.append(codes)
        return outputs, self.snapshot()


def verify_record(record, expected):
    require(record["case"] == expected, "frozen case changed")
    indexed, scanning = Reference(expected, indexed=True), Reference(expected, indexed=False)
    require(record["atoms"] == indexed.atoms, "membership atoms changed")
    stages = iter(record["stages"])
    for i in expected["order"]:
        indexed.emit("source_pair", i)
        scanning.emit("source_pair", i)
        for c in indexed.incident[i]:
            indexed.header_stage(c, expected["words"][i])
            scanning.header_stage(c, expected["words"][i])
            indexed.invariant()
            scanning.invariant()
            actual = next(stages, None)
            require(actual == ["header", c, indexed.snapshot(), scanning.snapshot()["operations"]], "header stage or ledger changed")
        indexed.arrival_stage(i)
        scanning.arrival_stage(i)
        indexed.invariant()
        actual = next(stages, None)
        require(actual == ["arrival", i, indexed.snapshot(), scanning.snapshot()["operations"]], "arrival stage changed")
    require(next(stages, None) is None, "extra stage")
    outputs, final = indexed.consume()
    naive_outputs, other = scanning.consume()
    require(record["outputs"] == outputs == naive_outputs)
    require(record["raw_outputs"] == outputs)
    require(record["final"] == final)
    require(record["naive_final_operations"] == other["operations"])
    require(record["counts"] == dict(indexed.counts))
    require(record["naive_counts"] == dict(scanning.counts))
    require(record["batch_states"] == indexed.states)
    require(all(count <= 8 for count in indexed.recodes.values()))
    for a, count in indexed.events.items():
        require(count <= 8 * len(indexed.atoms[a]) * len(indexed.incident[indexed.atoms[a][0]]))
    verify_inventory(record, indexed)
    return indexed.counts


def verify_inventory(record, model):
    inv = record["inventory"]
    d, m, h = model.d, model.m, len(model.atoms)
    p = h.bit_length()
    cb, gb = max(1, (d - 1).bit_length()), max(1, (m - 1).bit_length())
    incidence = sum(map(len, model.case["groups"]))
    ai = sum(len(model.incident[atom[0]]) for atom in model.atoms)
    expected = dict(size=d, groups=m, atoms=h, pointer_bits=p, incidences=incidence,
        common_layout_fields=dict(group_coordinate_ids=incidence * cb, group_lengths=m * (d + 1).bit_length(), coordinate_group_ids=incidence * gb, coordinate_degrees=d * (m + 1).bit_length(), arrival_order=d * cb),
        indexed_layout_fields=dict(atom_coordinate_ids=d * cb, atom_lengths=h * (d + 1).bit_length(), atom_group_ids=ai * gb, atom_degrees=h * (m + 1).bit_length(), coordinate_atom_positions=d * (p + 5)),
        indexed_working_fields=dict(old_header=10, incoming_word=16, incoming_header=10, detached_cursor=p, saved_next=p, atom_index=p, coordinate_index=cb, group_index=gb, owner_index=gb, bitmap_word=32, changed_bitmap=32, scalar_state=9, new_scalar_state=9, old_exponent=9, new_exponent=9, shift=9, arrival_position=(d + 1).bit_length(), bit_position=5, current_minimum=9 + gb, previous_minimum=9 + gb),
        raw_working_fields=dict(incoming_word=16, incoming_header=10, old_header=10, coordinate_index=cb, group_index=gb, arrival_position=(d + 1).bit_length(), query_exponent=9, query_code=8),
        naive_working_fields=dict(incoming_word=16, incoming_header=10, old_header=10, coordinate_index=cb, group_index=gb, arrival_position=(d + 1).bit_length(), query_exponent=9, query_code=8, scalar_state=9, new_scalar_state=9, previous_minimum=9 + gb, current_minimum=9 + gb, member_index=cb, shift=9),
        batch_working_fields=dict(incoming_word=16, incoming_header=10, old_header=10, coordinate_index=cb, group_index=gb, arrival_position=(d + 1).bit_length(), query_exponent=9, query_code=8, scalar_state=9, minimum=9 + gb),
        indexed_arrays=10 * d + 10 * m + (h + m) * p,
        indexed_bitmap_aligned_arrays=9 * d + 32 * h + 10 * m + (h + m) * p,
        raw_arrays=16 * d + 10 * m, batch_raw_arrays=16 * d + 10 * m,
        batch_final_arrays=9 * d + 10 * m, naive_arrays=9 * d + 10 * m,
        naive_extra_arrival_rank=d * cb,
        indexed_events_bound=8 * sum(len(a) * len(model.incident[a[0]]) for a in model.atoms),
        indexed_search_bound=8 * sum(len(a) * len(model.incident[a[0]])**2 for a in model.atoms),
        scalar_recodes_bound=8 * d)
    require(inv == expected, "state or bound inventory changed")
    baseline = dict(raw_source_writes=d, raw_range_contributions=incidence,
                    raw_consumer_source_reads=incidence, raw_consumer_header_reads=m,
                    raw_source_step_pairs=d, raw_header_writes=model.counts.get("hw", 0),
                    raw_consumer_scalar_roundings=2 * sum(len(group) for c, group in enumerate(model.case["groups"]) if model.headers[c] != ZERO),
                    batch_source_writes=d,
                    batch_source_reads=d, batch_minimum_contributions=incidence,
                    batch_encodes=d, batch_carrier_writes=d)
    require(record["baseline_inventory"] == baseline, "baseline inventory changed")


def audit(directory):
    report = json.loads((directory / "report.json").read_text())
    require(report["status"] == "complete")
    for name, item in report["members"].items():
        require(name in ("headers.bin", "streams.jsonl.xz"))
        data = (directory / name).read_bytes()
        require(len(data) == item["bytes"] and sha256(data).hexdigest() == item["sha256"])
    require(set(report["members"]) == {"headers.bin", "streams.jsonl.xz"})
    require(report["first_run_legacy_gzip"] == dict(
        bytes=10955294, sha256="98c3533950a0afd299a23348ce8ed9b8651f7f09d90131926a75d7aa959bef47",
        run=49030294039, exact_byte_match=True))
    rows = (directory / "headers.bin").read_bytes()
    require(len(rows) == 6 * 0x7F80)
    pairs, normals = set(), set()
    for expected_word, (word, first, second) in enumerate(struct.iter_unpack("<Hhh", rows)):
        require(word == expected_word)
        pair = tuple(None if e == -32768 else e for e in (first, second))
        require(pair == header(word), "header word changed")
        pairs.add(pair)
        if word == 0 or word >= 0x80:
            normals.add(pair)
    require(len(pairs) == report["header_pairs"] == 521)
    require(len(normals) == report["normal_header_pairs"] == 510)
    totals, structured, families = Counter(), [], set()
    with lzma.open(directory / "streams.jsonl.xz", "rt") as stream:
        for expected, line in zip_longest(cases(), stream):
            require(expected is not None and line is not None, "truncated or extra stream")
            record = json.loads(line)
            counts = verify_record(record, expected)
            totals.update(streams=1, stages=len(record["stages"]),
                          owner_events=counts.get("owner", 0), recodes=counts.get("recode", 0),
                          naive_scans=record["naive_counts"].get("scan", 0))
            if expected["name"].startswith("small/"):
                families.add(expected["name"].split("/")[1])
            else:
                structured.append(dict(name=expected["name"], counts=record["counts"],
                                       naive_counts=record["naive_counts"], inventory=record["inventory"]))
    require(len(families) == 109)
    require(totals["streams"] == 81750 + 19)
    require(dict(totals) == report["aggregate"])
    require(structured == report["structured"])
    root = Path(__file__).resolve().parents[1]
    for name, digest in report["sources"].items():
        require(Path(name).name == name)
        require(sha256((root / "scripts" / name).read_bytes()).hexdigest() == digest)
    result = dict(status="passed", header_words=0x7F80, header_pairs=len(pairs),
                  normal_header_pairs=len(normals), families=len(families), **dict(totals),
                  method="original Fraction queries; Python-list owners; complete primitive-event replay")
    (directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    audit(parser.parse_args().directory)

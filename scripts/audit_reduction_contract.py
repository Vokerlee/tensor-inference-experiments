"""Verify exact normalization statistics with a reduction order selected late."""

import argparse
import gzip
from hashlib import sha256
from itertools import product
import json
from math import frexp, fsum, ldexp, sqrt
from pathlib import Path
import struct
from zipfile import ZipFile

from ltx_common_mode_gate import checked_file, read_files
from ltx_lowering_receiver_comparison import ARCHIVE, CAPTURE, ROOT, SCHEMES, load_array


GRN = ROOT / "reports/statistics/2026-12-04-spatial-grn-transport/spatial-grn-native224-20261204"
CHUNK = 32
U32 = struct.Struct("<I")
F32 = struct.Struct("<f")


def bits(x):
    return U32.unpack(F32.pack(x))[0]


def real(word):
    return F32.unpack(U32.pack(word))[0]


def fl(x):
    return F32.unpack(F32.pack(x))[0]


def bf16(x):
    word = bits(x)
    return real((word + 0x7fff + ((word >> 16) & 1)) & 0xffff0000)


def paired(xs, combine):
    layer = list(xs)
    assert layer
    while len(layer) > 1:
        layer = [combine(a, b) for a, b in zip(layer[::2], layer[1::2])] + (layer[-1:] if len(layer) % 2 else [])
    return layer[0]


def linear(xs, combine):
    result, *tail = xs
    for x in tail:
        result = combine(result, x)
    return result


def add(a, b):
    return fl(a + b)


def plan(count):
    """Hash-cons identical additions for three topologies over the same leaves."""
    nodes = {}

    def combine(a, b):
        return nodes.setdefault(tuple(sorted((a, b))), count + len(nodes))

    leaves = tuple(range(count))
    serial = linear(leaves, combine)
    balanced = paired(leaves, combine)
    stripe = paired([linear(leaves[i::4], combine) for i in range(min(count, 4))], combine)
    return tuple(nodes), (balanced, serial, stripe)


def apply_plan(values, program):
    nodes, roots = program
    computed = list(values)
    for left, right in nodes:
        computed.append(add(computed[left], computed[right]))
    return tuple(computed[index] for index in roots)


def exact_grid(values):
    """Exact common power-of-two grid of nonnegative finite binary32 leaves."""
    terms = []
    for item in values:
        word = bits(item)
        assert word < 0x7f800000
        if word:
            exponent = (word >> 23) & 255
            sig = (word & 0x7fffff) + ((1 << 23) if exponent else 0)
            zeros = (sig & -sig).bit_length() - 1
            terms.append((sig >> zeros, max(1, exponent) - 150 + zeros))
    if not terms:
        return 0, 0
    smallest = min(power for _, power in terms)
    return sum(significand << (power - smallest) for significand, power in terms), smallest


def round_grid(total, quantum):
    """Round the exact nonnegative sum once to binary32, with ties to even."""
    shift = max(0, total.bit_length() - 24, -149 - quantum)
    denominator = 1 << shift
    retained, rest = divmod(total, denominator)
    return ldexp(retained + (rest * 2 > denominator or rest * 2 == denominator and retained & 1),
                 quantum + shift)


def quantized_squares(values, width, group):
    """POT scale selected per group; one global group is an oracle contrast."""
    bound = (1 << (width - 1)) - 1
    output = []
    summary = []
    for start in range(0, len(values), group):
        part = values[start:start + group]
        peak = max(map(abs, part))
        p = frexp(peak)[1] - width + 1 if peak else 0
        while round(ldexp(peak, -p)) > bound:
            p += 1
        codes = [round(ldexp(x, -p)) for x in part]
        squares = [q * q for q in codes]
        # All captured sums are finite and these scaled integer terms
        # are individually exact in binary32 before any reduction.
        assert 2 * p >= -149 and 2 * p + 2 * width < 128
        output.extend(ldexp(x, 2 * p) for x in squares)
        summary.append((2 * p, len(part), max(squares), sum(squares)))
    lowest = min(record[0] for record in summary)
    caps, norms, observed = 0, 0, 0
    for power, count, peak, energy in summary:
        caps += (count * bound * bound) << (power - lowest)
        norms += (count * peak) << (power - lowest)
        observed += energy << (power - lowest)
    assert 0 <= observed <= norms <= caps
    return output, (caps <= 1 << 24, norms <= 1 << 24, observed <= 1 << 24)


def deltas(base, target):
    """Verify exact whole-vector indexing with a local width and literal escapes."""
    result = []
    for first in range(0, len(base), 16):
        references = base[first:first + 16]
        answers = target[first:first + 16]
        difference = tuple(answer - ref for ref, answer in zip(references, answers, strict=True))
        if not any(difference):
            result.append(b"\0")
            continue
        choices = []
        for width in (2, 4, 8, 16):
            marker = (1 << width) - 1
            codes = [2 * abs(delta) - (delta < 0) for delta in difference]
            body = sum(min(code, marker) << (width * i) for i, code in enumerate(codes))
            literals = [answer for code, answer in zip(codes, answers, strict=True) if code >= marker]
            choices.append(bytes((width,)) + body.to_bytes((len(codes) * width + 7) // 8, "little")
                           + struct.pack(f"<{len(literals)}I", *literals))
        packet = min(choices, key=len)
        width = packet[0]
        marker = (1 << width) - 1
        size = (len(references) * width + 7) // 8
        body = int.from_bytes(packet[1:1 + size], "little")
        tail = (word for word, in struct.iter_unpack("<I", packet[1 + size:]))
        restored = []
        for index, ref in enumerate(references):
            code = (body >> (width * index)) & marker
            if code == marker:
                restored.append(next(tail))
            else:
                restored.append(ref + (-(code + 1) // 2 if code & 1 else code // 2))
        assert tuple(restored) == tuple(answers) and next(tail, None) is None
        result.append(packet)
    return sum(map(len, result))


def descriptors(rows, kind, length):
    result = []
    for energies in zip(*rows, strict=True):
        if kind == "grn":
            roots = [fl(sqrt(x)) for x in energies]
            normalizer = fl(fl(paired(roots, add) / len(roots)) + fl(1e-6))
            result.append(tuple(bits(fl(x / normalizer)) for x in roots))
        else:
            result.append(tuple(bits(fl(1 / fl(sqrt(fl(fl(x / length) + fl(1e-8)))))) for x in energies))
    return result


def corpus_report(cases, kind):
    count = len(cases[0])
    assert all(len(row) == count for row in cases)
    num_chunks = -(-count // CHUNK)
    upper = plan(num_chunks)
    stats = {}
    for variant, width, shared in (("bf16", 0, False), ("int8-block", 8, False),
                                   ("int8-shared", 8, True), ("int4-block", 4, False),
                                   ("int4-shared", 4, True)):
        energy_roots = []
        unchunked = []
        exact_cases = same = exact_matches = 0
        whole_guards = [0, 0, 0]
        squared_difference = baseline_norm = 0.0
        for row in cases:
            wide = [fl(x * x) for x in row]
            if width:
                squares, guards = quantized_squares(row, width, count if shared else CHUNK)
                for i, passes in enumerate(guards):
                    whole_guards[i] += int(passes)
            else:
                squares = wide
            blocks = [paired(squares[start:start + CHUNK], add) for start in range(0, count, CHUNK)]
            roots = apply_plan(blocks, upper)
            energy_roots.append(roots)
            exact, quantum = exact_grid(blocks)
            exact_cases += int(exact.bit_length() <= 24)
            if exact.bit_length() <= 24:
                assert roots == (round_grid(exact, quantum),) * len(roots)
            same += int(len(set(roots)) == 1)
            exact_matches += int(roots[0] == round_grid(exact, quantum))
            unchunked.append(paired(squares, add))
            if width and guards[-1]:
                assert roots == (unchunked[-1],) * len(roots)
            norm = sqrt(fsum(wide))
            approximation = sqrt(fsum(squares))
            squared_difference += (approximation - norm) ** 2
            baseline_norm += norm ** 2
        vectors = descriptors(energy_roots, kind, count)
        energy_words = [tuple(bits(row[mode]) for row in energy_roots) for mode in range(3)]
        changed_relations = [(ref_e != alt_e, ref_d != alt_d)
                             for mode in (1, 2)
                             for ref_e, alt_e, ref_d, alt_d in zip(energy_words[0], energy_words[mode],
                                                                   vectors[0], vectors[mode], strict=True)]
        stats[variant] = dict(certified_any_upper_tree=exact_cases, equal_three_energy_roots=same,
                              balanced_correctly_rounded_block_sum=exact_matches,
                              balances_equal_unchunked=sum(row[0] == whole for row, whole in zip(energy_roots, unchunked, strict=True)),
                              relative_rms_energy_norm=sqrt(squared_difference / baseline_norm),
                              equal_three_coefficients=sum(len(set(group)) == 1 for group in zip(*vectors, strict=True)),
                              equal_energy_changed_descriptor=changed_relations.count((False, True)),
                              changed_energy_equal_descriptor=changed_relations.count((True, False)),
                              energy_descriptor_bytes=4 * len(cases) + sum(deltas(energy_words[0], other)
                                                                           for other in energy_words[1:]),
                              descriptor_bytes=4 * len(cases) + sum(deltas(vectors[0], alternative) for alternative in vectors[1:]),
                              max_coefficient_ulp=max(max(abs(b - c) for b in group for c in group)
                                                      for group in zip(*vectors, strict=True)))
        if width:
            stats[variant]["certified_any_leaf_tree"] = dict(zip(("scale_and_width", "observed_max_codes", "observed_energy"),
                                                                 whole_guards, strict=True))
    return dict(vectors=len(cases), length=count, chunk=CHUNK, chunk_state_bytes=4 * num_chunks * len(cases),
                raw_bf16_bytes=2 * count * len(cases), three_root_bytes=12 * len(cases),
                one_upper_adds=num_chunks - 1, shared_three_upper_adds=len(upper[0]), variants=stats)


def controls():
    cases = 0
    for size in range(1, 13):
        for subset in product((1.0, 2.0 ** 24), repeat=min(size, 5)):
            values = tuple(subset[i % len(subset)] for i in range(size))
            patched = apply_plan(values, plan(size))
            literal = (paired(values, add), linear(values, add),
                       paired([linear(values[i::4], add) for i in range(min(size, 4))], add))
            assert patched == literal
            exact, quantum = exact_grid(values)
            assert round_grid(exact, quantum) == fl(sum(values))
            if exact.bit_length() <= 24:
                assert patched == (fl(sum(values)),) * 3
            cases += 1
    h = 2 ** 24
    left = (h, 1, 1, 1)
    right = (1, h, 1, 1)
    for index in (0, 2):
        assert paired(left[index:index + 2], add) == paired(right[index:index + 2], add)
    assert exact_grid(left) == exact_grid(right)
    order = (0, 2, 1, 3)
    left_answer = linear([left[x] for x in order], add)
    right_answer = linear([right[x] for x in order], add)
    assert (left_answer, right_answer) == (h, h + 4)
    assert (linear((h, 1, -h), add), linear((h, -h, 1), add)) == (0, 1)
    for width, n in product((4, 8), (32, 127, 3136)):
        peak = 1 << (width - 1)
        source = (float(peak - 1),) * n
        values, guards = quantized_squares(source, width, n)
        assert all(g == (n * (peak - 1) ** 2 <= 1 << 24) for g in guards)
        assert all(x == (peak - 1) ** 2 for x in values)
        cases += 1
    for offset in (-256, -8, -1, 0, 1, 8, 256, 1 << 17):
        assert deltas((0x3f800000,) * 20, (0x3f800000 + offset,) * 20) > 0
        cases += 1
    return dict(cases=cases + 2, crossing_tree_answers=(left_answer, right_answer))


def experiment():
    manifest = json.loads(gzip.decompress((GRN / "report.json.gz").read_bytes()))
    assert manifest["status"] == "complete"
    records = {}
    for index in (0, 1, 2):
        layer = f"stages.0.blocks.{index}.mlp.grn"
        capture, = (r for r in manifest["calls"] if r["layer"] == layer)
        path = GRN / (layer + ".npz")
        assert sha256(path.read_bytes()).hexdigest() == capture["arrays_sha256"]
        with ZipFile(path) as archive:
            dims, values = load_array(archive, "source", "<f4")
        assert dims == (1, 56, 56, 384)
        rows = [tuple(map(bf16, values[channel::384])) for channel in range(384)]
        records[f"convnext-grn/{index}"] = corpus_report(rows, "grn")

    evidence = read_files(ARCHIVE)
    for operator, mode in product((1, 23), SCHEMES):
        relative = f"{CAPTURE}/operator{operator:03d}-outputs.npz"
        with ZipFile(checked_file(ARCHIVE, relative, evidence)) as archive:
            dims, activation = load_array(archive, mode + "__output", "<f4")
        regions, channels, time, height, width = dims
        span = time * height * width
        assert span == 32
        rows = [tuple(bf16(activation[(region * channels + lane) * span + position]) for lane in range(channels))
                for region, position in product(range(min(regions, 2)), range(span))]
        records[f"ltx-rms/{operator}/{mode}"] = corpus_report(rows, "rms")
    return dict(controls=controls(), records=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    result = experiment()
    payload = json.dumps(result, sort_keys=True, allow_nan=False).encode()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(f"Verified {result['controls']['cases']} reduction and descriptor controls on {len(result['records'])} corpora.")


if __name__ == "__main__":
    main()

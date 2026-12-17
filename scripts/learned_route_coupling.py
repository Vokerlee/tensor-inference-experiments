"""Evaluate source-visible route differences before learned matrix products."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from binary_receiver_cut import gauge
from contrast_operand_lowering import cover, quantize
from gemm_receiver_route_selection import MODES, PARENT, graph
from learned_gemm_causal_scales import PROTOCOL, captured, chunks, compile_kernel, encode, exact_norm_accept, output
from receiver_sign_information import parity_graph, robust_cut
from route_coupling_certificate import certificate, compile_with_gram, controls, dot, row_gram, sign_set
from route_coupling_payment import ledger, tail_control
from wan_route_coupling import study as wan


COUNTS = (0, 2, 4, 8, 16)
POLICIES = ("norm", "deletion")
MULTIPLIERS = (0, 256, 4096, 65536, 1048576)


def decoded_source(values, shifts):
    return tuple(code << shift for block, shift in zip(chunks(values, 256), shifts, strict=True)
                 for code in encode(block, shift))


def bank_source(weights, q, name):
    """Choose one exact factorization of W1*q1-W0*q0 before the products."""
    w0, w1 = weights
    q0, q1 = q
    if name == "separate":
        rows = [tuple(b) + tuple(-v for v in a) for a, b in zip(w0, w1, strict=True)]
        return rows, [(tuple(b) + tuple(a)) for a, b in zip(q0, q1, strict=True)], 1, 0
    delta = [tuple(b - a for a, b in zip(left, right, strict=True))
             for left, right in zip(w0, w1, strict=True)]
    power = 0
    if name == "balanced":
        first = sum(dot(row, row) for row in w1)
        second = sum(dot(row, row) for row in delta)
        power = min(12, max(0, (first.bit_length() - second.bit_length()) // 2)) if second else 0
    else:
        assert name == "factored"
    rows = [tuple(row) + tuple(value << power for value in correction)
            for row, correction in zip(w1, delta, strict=True)]
    sources = [tuple((b - a) << power for a, b in zip(left, right, strict=True)) + tuple(left)
               for left, right in zip(q0, q1, strict=True)]
    return rows, sources, 1 << power, power


def dataset():
    payload = (PARENT / "evidence.zip").read_bytes()
    identity = sha256(payload).hexdigest()
    manifest = json.loads((PARENT / "index.json").read_bytes())
    assert any(item["archive"] == "evidence.zip" and item["sha256"] == identity for item in manifest["files"])
    with ZipFile(PARENT / "evidence.zip") as archive:
        saved = json.loads(gzip.decompress(archive.read("learned-gemm-causal-scales.json.gz")))
    protocol = PROTOCOL.read_bytes()
    assert sha256(protocol).hexdigest() == saved["sha"]
    weights, inputs, bias, epsilon, metadata = captured(json.loads(protocol))
    assert metadata == saved["source"]
    records = {(r["row"], r["mode"]): r for r in saved["rows"] if r["width"] == 23}
    kernels = {name: compile_kernel(weights, name) for name in MODES}
    q = [[], []]
    deltas, reference = [], []
    all_outputs = []
    for index, values in enumerate(inputs):
        want = [dot(row, values) + offset for row, offset in zip(weights, bias, strict=True)]
        outputs = []
        for i, name in enumerate(MODES):
            archived = records[index, name]
            q[i].append(decoded_source(values, archived["solution"]))
            result = output(kernels[name], values, archived["solution"], bias)
            assert [exact_norm_accept(want, result, epsilon, k) for k in (16, 32, 64)] == archived["passes_original"]
            outputs.append(result)
        deltas.append(tuple(b - a for a, b in zip(*outputs, strict=True)))
        reference.append(want)
        all_outputs.append(tuple(outputs))
    return [kernels[name].matrix for name in MODES], q, deltas, reference, all_outputs, identity


def interactions(cases, bank, sources, deltas):
    """The full outputs are supplied solely to audit interval inclusion."""
    for x, y in zip(sources, deltas, strict=True):
        assert tuple(dot(row, x) for row in bank.rows) == tuple(bank.gain * v for v in y)
    projected = [bank.sketch(x) for x in sources]
    squares = [dot(x, x) for x in sources]
    records = []
    for i, j in cases:
        moments = squares[i], squares[j], dot(sources[i], sources[j])
        gold = 2 * dot(deltas[i], deltas[j]) * bank.gain**2
        profiles = []
        for count in bank.upper:
            first = certificate(bank, projected[i], projected[j], moments, count)
            early = certificate(bank, projected[i], projected[j], moments, count, dyadic=True)
            assert early[0] <= first[0] <= gold <= first[1] <= early[1]
            tail_lo, tail_hi, guess = tail_control(deltas[i], deltas[j], projected[i], projected[j], count, bank.gain)
            assert tail_lo <= gold <= tail_hi
            profiles.append(dict(lanes=count, exact=first, dyadic=early,
                                 oracle_tail=(tail_lo, tail_hi), partial_guess=guess))
        records.append(dict(edge=(i, j), gold=gold, intervals=profiles))
    return records


def receiver_norm(reference, edges):
    return sum(dot(row, row) for row in reference) + sum(
        sum((a - b)**2 for a, b in zip(reference[i], reference[j], strict=True)) for i, j in edges)


def graph_controls(reference, records, bank):
    controls = []
    for mode in ("exact", "dyadic"):
        for count in bank.upper:
            for mult in MULTIPLIERS:
                for group in range(len(reference) // 8):
                    rows = reference[group * 8:(group + 1) * 8]
                    selected = [rec for rec in records if rec["edge"][0] // 8 == group]
                    norm = receiver_norm(rows, [(i % 8, j % 8) for i, j in (rec["edge"] for rec in selected)])
                    threshold = 2 * norm * bank.gain**2
                    gold, choices = [], []
                    for rec in selected:
                        i, j = (edge % 8 for edge in rec["edge"])
                        lo, hi = next(item[mode] for item in rec["intervals"] if item["lanes"] == count)
                        true = -(6 * mult * rec["gold"] + threshold)
                        possible = sign_set(-(6 * mult * hi + threshold), -(6 * mult * lo + threshold))
                        assert ((true > 0) - (true < 0)) in possible
                        choices.append((i, j, possible))
                        gold.append((i, j, true))
                    assert len(choices) == 12
                    exact_cut = gauge(8, parity_graph(gold))[0] is not None
                    robust = robust_cut(8, choices)
                    assert exact_cut or not robust
                    controls.append(dict(group=group, multiplier=mult, lanes=count, radius=mode,
                                         resolved=sum(len(signs) == 1 for _, _, signs in choices),
                                         regular=exact_cut, certified=robust))
    return controls


def gemm():
    from route_coupling_scope import supports

    weights, q, deltas, reference, outputs, identity = dataset()
    _, edges = graph()
    pairs = [(offset + i, offset + j) for offset in range(0, len(deltas), 8) for i, j, _, _ in edges]
    study = []
    for name in ("separate", "factored", "balanced"):
        rows, sources, gain, power = bank_source(weights, q, name)
        gram = row_gram(rows)
        for policy in POLICIES:
            bank = compile_with_gram(rows, gram, COUNTS, policy, gain)
            reports = interactions(pairs, bank, sources, deltas)
            study.append(dict(representation=name, policy=policy, scale_power=power, dimension=len(rows[0]),
                              upper=bank.upper, gain=gain, order=bank.order, edges=reports,
                              graph=graph_controls(reference, reports, bank)))
        if name == "balanced":
            expanded = COUNTS + (32, 64, 128)
            bank = compile_with_gram(rows, gram, expanded, "deletion", gain)
            frontier = interactions(pairs, bank, sources, deltas)
            dimension = len(rows[0])
            payments = ledger(8, 12, dimension, 8 * 128 * 768, expanded)
            groups = [(reference[i:i + 8], *map(tuple, zip(*outputs[i:i + 8], strict=True)))
                      for i in range(0, len(outputs), 8)]
            scope = supports(groups, frontier, gain, [(i, j) for i, j, _, _ in edges], (3, 6), MULTIPLIERS)
    return dict(capture=identity, rows=len(deltas), edges=len(pairs), variants=study,
                expanded_pilots=frontier, payments=payments, scope=scope)


def packing_witness():
    """Exhibit opposite signs from identical joint histograms under live scales."""
    a, b = (-4, -3, 112), (-4, 3, 112)
    first = a, b
    second = tuple((row[1], row[0], row[2]) for row in first)
    assert sorted(zip(*first, strict=True)) == sorted(zip(*second, strict=True))
    written = []
    for case in (first, second):
        assert all((cover(x, 8), cover(x, 4)) == (0, 4) for x in case)
        residual = [tuple(q4 - q8 for q4, q8 in zip(quantize(row, 4), quantize(row, 8), strict=True)) for row in case]
        x, y = residual
        gram = dot(x, x), dot(y, y), dot(x, y)
        assert gram == (25, 25, 7)
        outputs = [dot((3, 0, 0), row) for row in residual]
        written.append(dict(source=case, residual=residual, gram=gram, interaction=outputs[0] * outputs[1]))
    assert [row["interaction"] for row in written] == [144, -81]
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    results = dict(controls=controls(), packing_witness=packing_witness(), gemm=gemm(), wan=wan(interactions))
    target.mkdir(parents=True, exist_ok=False)
    (target / "report.json.gz").write_bytes(gzip.compress(json.dumps(results, allow_nan=False).encode(), mtime=0))
    print("Verified", results["gemm"]["edges"], "learned GEMM edges.", flush=True)


if __name__ == "__main__":
    main()

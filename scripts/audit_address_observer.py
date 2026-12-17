"""Replay static address contrasts, certificates, and exact equal-message counterexamples."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_receiver_partitions import fixtures, positions
from dyadic_address_observer import AddressReceiver, split_on_address
from dyadic_partition_receiver import PartitionReceiver, relative_risk
from dyadic_signed_observer import exact_outputs, prepare, square_norm
from packet_residual_envelope import partition
from quantizer_cell_reflections import alternate, reflect
from receiver_column_partitions import Partition, worst_window_load


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "reports/statistics/2026-12-17-quantizer-cell-risk"
MODES = ("base", "parity", "selected-bit", "minimax-bit", "split-parity")
BUDGETS = (0, 24)
FORMATS = (8, 4)
DIVISORS = (16, 32, 64, 128)


def controls():
    count = 0
    for columns in (((1, 0), (0, 3), (2, -2), (-1, 4), (0, 1)),
                    ((2, 2), (-2, -2), (1, -3), (4, 1), (-2, 0))):
        matrix = np.asarray(columns, dtype=object).T
        gram = matrix @ matrix.T
        signs = np.asarray((1, -1, 1, -1, 1))
        sizes = (5,)
        for layout in (Partition((((0, 1, 2, 3, 4),),)), Partition((((0, 1, 3), (2, 4)),))):
            part = split_on_address(layout, sizes, (0,))
            refined = PartitionReceiver.compile(matrix, gram, part, signs, 0)
            for mode in ("parity", "selected-bit", "minimax-bit"):
                plan = AddressReceiver.compile(matrix, gram, layout, signs, 0, sizes, mode)
                for src in product((-3, -1, 0, 2), repeat=5):
                    delta = np.asarray(src, dtype=object)
                    actual = square_norm(matrix @ delta)
                    sums, remaining = plan.observe(delta)
                    for probe, value in zip(plan.contrasts, sums[len(layout.groups):], strict=True):
                        assert value == probe.centered @ (delta[probe.span]*signs[probe.span])
                    for bound, scale in plan.base.bounds(sums, remaining).values():
                        assert actual * scale <= bound
                        count += 1
                    for bound, scale in refined.bounds(*refined.observe(delta, square_norm(delta))).values():
                        assert actual * scale <= bound
                        count += 1
    # Keep both group sums and one global parity moment despite changing
    # the parity sums and energy of the individual groups.
    before = (0, 2, 0, 0)
    after = reflect(before, (1, -1, -1, 1))
    assert after == (1, 1, -1, 1)
    assert tuple(sum(after[j:j+2]) for j in (0, 2)) == (2, 0)
    assert after[0]-after[1]+after[2]-after[3] == before[0]-before[1]+before[2]-before[3]
    return count + 3


def identity_key(case):
    if isinstance(case, dict):
        return (case["domain"], case["route"], case["receiver"], json.dumps(case["identity"]))
    return (case.domain, case.route, case.receiver, json.dumps(case.identity))


def frozen_layouts():
    index = json.loads((PARENT / "index.json").read_bytes())
    capsule = (PARENT / "evidence.zip").read_bytes()
    file, = [item for item in index["files"] if item["archive"] == "evidence.zip"]
    assert file["sha256"] == sha256(capsule).hexdigest()
    with ZipFile(PARENT / "evidence.zip") as archive:
        result = json.loads(gzip.decompress(archive.read("report.json.gz")))
    return {identity_key(case): case for case in result["cases"]}


def frozen_partition(groups, sizes):
    packets = [[] for _ in sizes]
    owner = np.repeat(np.arange(len(sizes)), sizes)
    for group in groups:
        packet = owner[group[0]]
        assert all(owner[lane] == packet for lane in group)
        packets[packet].append(tuple(group))
    assert tuple(sum(map(len, packet)) for packet in packets) == sizes
    return Partition(tuple(tuple(packet) for packet in packets))


def compile_observer(matrix, gram, sizes, signs, layout, exponent, mode):
    if mode in ("parity", "selected-bit", "minimax-bit"):
        address = AddressReceiver.compile(matrix, gram, layout, signs, exponent, sizes, mode)
        bits = [0]*len(sizes)
        for contrast in address.contrasts:
            bits[contrast.packet] = contrast.bit
        return address.base, address.observe, layout, tuple(bits), address.contrasts
    active = split_on_address(layout, sizes, (0,)*len(sizes)) if mode == "split-parity" else layout
    base = PartitionReceiver.compile(matrix, gram, active, signs, exponent)
    return base, lambda values: base.observe(values, square_norm(values)), active, None, ()


def model(base, active, addresses, width, lanes, packets, mode):
    groups = len(active.groups)
    observed = len(base.factors)
    metadata = (width*((max(map(len, active.packets))-1).bit_length()+1)+7)//8
    metadata += observed*(observed+1)
    if mode in ("selected-bit", "minimax-bit"):
        metadata += (3*packets+7)//8
    probe_peak = max((min(c.span.stop, start+32) - max(c.span.start, start)
                      for c in addresses for start in range(0, width, 32)), default=0)
    return dict(observed=observed, groups=groups, static_bytes=metadata,
                window_peak=worst_window_load(active, width, 32),
                probe_window_peak=probe_peak,
                source_slots=4*width + sum(c.span.stop-c.span.start for c in addresses) + 3*observed,
                vector_slots=2*lanes + 2*observed**2 + 4*packets,
                orthogonal_scale_bits=base.common.bit_length())


def exact_search(case, matrix, exponent, signs, active, spans, bits, y, encoded, direction, mode, budget, row):
    if case.domain != "gemm-fixed" or budget != 24 or mode == "base":
        return None
    return alternate(matrix, exponent, signs, active, spans, case.inputs[row], encoded, 8, y,
                     20261217 + row, 12, axis=direction, address_bits=bits)


def assess(case, frozen, counters):
    weights = case.exact_weights if case.exact_weights is not None else case.weights
    matrix, exponent, gram = prepare(weights, allow_wide=weights.shape[0] <= 4)
    signs = np.asarray(frozen["signs"])
    sizes = partition(case.scale_groups, matrix.shape[1], 256)
    spans = positions(sizes)
    offset = np.asarray(case.exact_bias or (0,)*matrix.shape[0], dtype=object)
    scale = 1 << exponent
    reference = exact_outputs(matrix, case.inputs) * scale + offset
    code = {bits: case.encode(bits) for bits in FORMATS}
    observed = {bits: exact_outputs(matrix, items) * scale + offset for bits, items in code.items()}
    prior = {(record["budget"], record["row"]): record["reflection"]["candidate"]
             for record in frozen["records"] if record["reflection"] and record["reflection"]["candidate"] is not None}
    results = []
    for budget in BUDGETS:
        layout = frozen_partition(frozen["layouts"][str(budget)], sizes)
        for mode in MODES:
            base, observe, active, address_bits, contrasts = compile_observer(matrix, gram, sizes, signs, layout,
                                                                            exponent, mode)
            costs = model(base, active, contrasts, matrix.shape[1], matrix.shape[0], len(sizes), mode)
            rows = []
            for bits in FORMATS:
                for i, (q, y, r) in enumerate(zip(code[bits], observed[bits], reference, strict=True)):
                    error = square_norm(y-r)
                    signal, candidate_energy = square_norm(r), square_norm(y)
                    residual = np.asarray(q, dtype=object) - case.inputs[i]
                    measurement, remaining = observe(residual)
                    upper, denominator = base.bounds(measurement, remaining)["packed16"]
                    assert error*denominator <= upper
                    diagnostic = base.diagnostic(measurement, remaining, y, candidate_energy)
                    known = prior.get((budget, i)) if bits == 8 else None
                    separated = None
                    if known is not None:
                        difference = np.asarray(q, dtype=object) - known
                        other, _ = observe(difference)
                        separated = not np.array_equal(other, measurement)
                    collision = exact_search(case, matrix, exponent, signs, active, spans, address_bits, y, q,
                                             base.adverse_axis, mode, budget, i) if bits == 8 else None
                    if collision is not None and collision["candidate"] is not None:
                        alternate_residual = np.asarray(q, dtype=object)-collision["candidate"]
                        alternate_message, _ = observe(alternate_residual)
                        assert np.array_equal(alternate_message, measurement)
                        collision.update(original=case.inputs[i], codes=q)
                    tests = {}
                    for k in DIVISORS:
                        true = error*k**2 <= signal
                        accepted = (k+1)**2 * upper <= candidate_energy*denominator
                        assert true or not accepted
                        risk = relative_risk(diagnostic, k) if diagnostic is not None else None
                        full = risk is not None and risk[0] < -1e-9
                        assert not full or true
                        assert not (accepted and collision and collision["error"]*k**2 > collision["signal"])
                        prefix = f"{case.domain}/{case.route}/{case.receiver}/{budget}/{mode}/{bits}/{k}"
                        for label, decision in (("cases", 1), ("actual", true), ("packed16", accepted),
                                                ("ellipsoid", full), ("old-separated", separated),
                                                ("old-examples", known is not None),
                                                ("new-collision", true and collision is not None and
                                                 collision["error"]*k**2 > collision["signal"])):
                            counters[f"{prefix}/{label}"] += int(bool(decision))
                        if case.domain != "sana":
                            counters[f"{prefix}/wide_ticks"] += case.K128
                            for rate in (512, 2048):
                                cost = (-(-costs["source_slots"]//rate) + -(-costs["vector_slots"]//rate)
                                        + case.K256 + (0 if accepted else case.K128))
                                counters[f"{prefix}/{rate}/serial_ticks"] += cost
                        tests[k] = (bool(true), bool(accepted), bool(full), risk)
                    rows.append(dict(bits=bits, row=i, error=error, signal=signal, bounds=(upper, denominator),
                                     tested=tests, separated=separated, collision=collision))
            results.append(dict(budget=budget, mode=mode, costs=costs, address_bits=address_bits,
                                groups=active.groups, rows=rows))
    return dict(domain=case.domain, route=case.route, receiver=case.receiver, identity=case.identity, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    checked = controls()
    frozen, counters = frozen_layouts(), Counter()
    cases = [assess(case, frozen[identity_key(case)], counters) for case in fixtures()]
    assert len(cases) == len(frozen) == 199
    report = dict(controls=checked, cases=cases, counters=counters, numpy=np.__version__)
    payload = json.dumps(report, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(f"{checked} address controls and {len(cases)} learned geometry cases", flush=True)


if __name__ == "__main__":
    main()

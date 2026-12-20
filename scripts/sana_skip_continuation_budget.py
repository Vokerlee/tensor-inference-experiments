"""Audit early SANA skip retention under a late rounded residual addition."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest, round_bf16
from retained_bf16_packet import decode, encode_exponent
from sana_residual_bank_last_read import LANES, PANELS, ROOT, WORD, panel_arrays


ARCHIVE = (ROOT / "reports/statistics/2026-12-02-sana-causal-projection-risk"
           / "sana-projection-capture-20261202")
CALL_INDICES = tuple(range(0, 56, 7))
FORMATS = ("raw", "int8", "int4")
DIVISORS = (128, 256)
ADDEND_CAPS = (0.25, 1.0, 4.0, 16.0)
LINE = 32
SIZES = (WORD, 130, 66)
ALIGNED = tuple((size + LINE - 1) // LINE * LINE for size in SIZES)


def lattice():
    bits = np.arange(65536, dtype=np.uint32) << 16
    finite = bits[(bits & 0x7F800000) != 0x7F800000].view(np.float32)
    return finite[np.argsort(abs(finite), kind="stable")]


def quantize(skip, cap):
    largest = np.max(np.abs(skip), axis=-1, keepdims=True)
    safe = np.maximum(largest.astype(np.float64), 2.0**-126)
    scale = np.exp2(np.ceil(np.log2(safe / cap)))
    codes = np.clip(np.rint(skip / scale), -cap, cap)
    return round_bf16(codes * scale)


def rounded_gap(left, right, future):
    return abs(round_bf16(left + future).astype(np.float64)
               - round_bf16(right + future).astype(np.float64))


def continued_bound(skip, quantized, continuations, caps=ADDEND_CAPS):
    before = (skip.view(np.uint32) >> 16).astype(np.uint32)
    after = quantized.view(np.uint32) >> 16
    unique, inverse = np.unique((before << 16) | after, return_inverse=True)
    changes = unique[(unique >> 16) != (unique & 65535)]
    absolute = abs(continuations)
    ends = [np.searchsorted(absolute, cap, side="right") for cap in caps]
    assert 0 < ends[0] < ends[-1] < len(continuations)
    edge = [0, *ends]
    maxima = [{} for _ in range(len(ends) + 1)]
    chunk_size = 24
    for start in range(0, len(changes), chunk_size):
        batch = changes[start:start + chunk_size]
        left = (batch & 0xFFFF0000).view(np.float32)[:, None]
        right = (batch << 16).view(np.float32)[:, None]
        gaps = rounded_gap(left, right, continuations[None, :])
        segment = np.maximum.reduceat(gaps, edge, axis=1)
        for values, bucket in zip(np.maximum.accumulate(segment, axis=1).T, maxima, strict=True):
            bucket.update(zip(batch.tolist(), values.tolist(), strict=True))
    result = [np.array([bucket.get(pair, 0.0) for pair in unique.tolist()])[inverse].reshape(skip.shape)
              for bucket in maxima]
    return result, len(changes)


def choose(energies, budget):
    """Minimum aligned payload in the frozen panel menu."""
    frontier = {0: (0.0, ())}
    for panel in energies:
        expanded = {}
        for used, (spent, path) in frontier.items():
            for mode, error in enumerate(panel):
                amount, total = used + ALIGNED[mode], spent + error
                if total <= budget and (amount not in expanded or total < expanded[amount][0]):
                    expanded[amount] = (total, path + (mode,))
        frontier = {}
        best = float("inf")
        for amount, (spent, path) in sorted(expanded.items()):
            if spent < best:
                frontier[amount] = spent, path
                best = spent
    return min(frontier.items())


def reversible_state(row):
    """Coalesce adjacent BF16 panels, retaining the odd tail as raw."""
    aligned = transport = scratch = 0
    for first in range(0, PANELS - 1, 2):
        words = tuple((row[first:first + 2].view(np.uint32) >> 16).flatten().tolist())
        record = encode_exponent(words)
        assert tuple(decode(record)) == words
        physical = (len(record) + LINE - 1) // LINE * LINE
        if physical < 2 * WORD:
            aligned += physical
            transport += 2 * physical
            scratch = WORD
        else:
            aligned += 2 * WORD
            transport += 2 * WORD
    return dict(aligned=aligned + WORD, transport_floor=transport + WORD, extra_panel_scratch=scratch)


def study(skip, product, continuations):
    assert skip.shape == product.shape and skip.shape[1:] == (PANELS, LANES)
    decoded = [skip, quantize(skip, 127), quantize(skip, 7)]
    full = [[np.zeros(skip.shape)] for _ in (*ADDEND_CAPS, None)]
    unique = []
    observed = [np.zeros(skip.shape)]
    zero = [np.zeros(skip.shape)]
    for proposal in decoded[1:]:
        bound, pairs = continued_bound(skip, proposal, continuations)
        actual = rounded_gap(skip, proposal, product)
        prejoin = abs(skip.astype(np.float64) - proposal)
        assert np.all(bound[-1] >= actual)
        for cap, category, upper in zip((*ADDEND_CAPS, None), full, bound, strict=True):
            assert np.all(upper >= prejoin)
            if cap is not None:
                check = abs(product) <= cap
                assert np.all(upper[check] >= actual[check])
            category.append(upper)
        observed.append(actual)
        zero.append(prejoin)
        unique.append(pairs)
    energies = [np.stack([np.sum(e * e, axis=-1) for e in errors], axis=-1)
                for errors in (*full, observed, zero)]
    policy_names = [f"cap_{cap:g}" for cap in ADDEND_CAPS] + ["continuation", "future_oracle", "zero_addend"]
    policies = dict(zip(policy_names, energies, strict=True))
    witness = policies["future_oracle"]
    peak = np.max(abs(product), axis=(1, 2))
    source_energy = np.sum(skip.astype(np.float64)**2, axis=(1, 2))
    receiver_energy = np.sum(round_bf16(skip + product).astype(np.float64)**2, axis=(1, 2))
    results = []
    for row in range(len(skip)):
        reversible = reversible_state(skip[row])
        for divisor in DIVISORS:
            budget = source_energy[row] / (divisor**2)
            limit = budget * (1.0 - 2.0**-32)
            paths = {}
            for name, charges in policies.items():
                aligned, (bound_sq, path) = choose(charges[row], limit)
                achieved = sum(witness[row, k, f] for k, f in enumerate(path))
                if name == "continuation" or (name.startswith("cap_")
                                              and peak[row] <= float(name[4:])):
                    assert achieved <= budget
                # One write and one late read for each transformed panel. Assume
                # its exact first use feeds encoding free of any additional read.
                transport = sum(WORD if f == 0 else 2 * ALIGNED[f] for f in path)
                paths[name] = dict(formats=[FORMATS[f] for f in path], aligned=aligned,
                                   standalone_bytes=sum(SIZES[f] for f in path),
                                   transport_floor=transport, charged_sq=float(bound_sq),
                                   observed_sq=float(achieved))
            results.append(dict(row=row, divisor=divisor, source_sq=float(source_energy[row]),
                                receiver_sq=float(receiver_energy[row]), future_peak=float(peak[row]),
                                reversible=reversible, policies=paths))
    return dict(pairs=unique, rows=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = ARCHIVE / "report.json.gz"
    source = ARCHIVE / "installed_sana_transformer.py"
    graph = source.read_text()
    assert graph.index("norm_hidden_states = self.norm2(hidden_states)") < graph.index(
        "ff_output = self.ff(norm_hidden_states)") < graph.index(
        "hidden_states = hidden_states + gate_mlp * ff_output")
    with gzip.open(report, "rt") as file:
        archive = json.load(file)
    frozen = lattice()
    cases = []
    for index in CALL_INDICES:
        case = archive["calls"][index]
        skip, projection, gate = panel_arrays(ARCHIVE, case)
        projection = round_bf16(projection * gate)
        assert np.array_equal(skip.view(np.uint32), round_bf16(skip).view(np.uint32))
        rows = study(skip, projection, frozen)
        cases.append(dict(index=index, input_sha256=case["arrays_sha256"], **rows))
        print(index, len(skip), rows["pairs"], flush=True)
    data = dict(status="complete", source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                archive_sha256=digest(report), graph_sha256=digest(source),
                finite_continuations=len(frozen), conditional_addend_caps=ADDEND_CAPS,
                raw_bytes=PANELS * WORD, aligned_sizes=ALIGNED, cases=cases)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()

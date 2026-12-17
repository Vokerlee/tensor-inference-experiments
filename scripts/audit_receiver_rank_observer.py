"""Audit how much directional observation learned matrix residuals require."""

import argparse
from collections import Counter
import gzip
from itertools import product
import json
from pathlib import Path

import numpy as np

from learned_rank_geometry_inputs import gemm, sana, wan
from receiver_rank_observer import BLOCK_RANKS, RANKS, canonical, controls, meters, packet_energy, side_information


ROOT = Path(__file__).resolve().parents[1]
DIVISORS = (16, 32, 64, 128)
RATES = (512, 2048)
BITS = (8, 4)


def energy(values):
    return np.einsum("ij,ij->i", values, values)


def qualify(bound, cap):
    # Numerical control on finite source arrays; no machine rounding
    # allowance or verified eigenspectrum is claimed.
    return bound <= cap


def first_rank(ladder, field, caps):
    acceptable = [rank for rank in sorted(ladder) if ladder[rank][field] <= caps]
    return min(acceptable, default=None)


def mean_score(cost, high, low, accepted, rate):
    probe = -(-cost // rate)
    guarded = [probe + (low if allow else high) for allow in accepted]
    return dict(probe_ticks=probe, guarded_ticks=sum(guarded), baseline_ticks=len(accepted) * high,
                ideal_overlap_ticks=sum(max(probe, low) if allow else high + probe for allow in accepted))


def judge(case, bits, totals):
    errors, ref, observed = case.finite(bits)
    true = energy(observed - ref)
    ref_energy, visible = energy(ref), energy(observed)
    count, width = errors.shape
    out_lanes = case.weights.shape[0]
    ranks = range(out_lanes + 1)
    spectrum, vectors, ladder = canonical(case.weights, errors, ranks)
    for rank in ranks:
        assert np.all(true <= ladder[rank]["bound"] + np.maximum(ref_energy, 1.0) * 1e-11)
    signs = np.where(vectors[0] >= 0.0, 1.0, -1.0) if len(vectors) else np.ones(width)
    reports = []
    per_row = []
    series = {}
    for mode in ("canonical", "unsigned", "signed"):
        if mode == "canonical":
            for rank in set(min(out_lanes, k) for k in RANKS):
                series[mode, rank] = ladder[rank]
        else:
            for rank in BLOCK_RANKS:
                if rank <= width:
                    series[mode, rank] = side_information(case.weights, errors, rank,
                                                         signs if mode == "signed" else np.ones(width))
    widths = tuple(min(256, n - start) for n in (case.scale_groups or (width,)) for start in range(0, n, 256))
    series["packet-energy", 0] = packet_energy(case.weights, errors, widths)
    for divisor in DIVISORS:
        known = ref_energy / divisor**2
        runtime = visible / (divisor + 1)**2
        realized = qualify(true, known)
        for i in range(count):
            values = {r: {field: float(s[field][i]) for field in ("bound", "zero_message")}
                      for r, s in ladder.items()}
            minima = dict(oracle=bool(realized[i]),
                          with_reference=first_rank(values, "bound", known[i]),
                          visible=first_rank(values, "bound", runtime[i]),
                          zero_message=first_rank(values, "zero_message", runtime[i]))
            totals[f"{case.domain}/{case.route}/{case.receiver}/{bits}/{divisor}/samples"] += 1
            if minima["oracle"]:
                totals[f"{case.domain}/{case.route}/{case.receiver}/{bits}/{divisor}/oracle"] += 1
            per_row.append([divisor, i, float(true[i]), float(ref_energy[i]), float(visible[i]), minima])
        for (mode, rank), result in sorted(series.items()):
            arrived = qualify(result["bound"], runtime)
            assert np.all(~arrived | realized)
            prefix = f"{case.domain}/{case.route}/{case.receiver}/{bits}/{divisor}/{mode}/{rank}"
            totals[f"{prefix}/cases"] += count
            totals[f"{prefix}/accepted"] += int(np.count_nonzero(arrived))
            certificate = result["bound"]
            # Positive skipped error modes are measurable even when the
            # stage currently cannot guarantee a lower reference magnitude.
            scale = np.maximum(true, np.finfo(np.float64).tiny)
            ratios = certificate[true > 0] / scale[true > 0]
            if mode == "packet-energy":
                pricing = dict(scalar_operations=result["arithmetic"], static_coefficient_bytes=result["static_bytes"],
                               observation_values=result["actual"], output_lanes=out_lanes)
            else:
                pricing = meters(mode, result["actual"], width, out_lanes, selection=result.get("selection_madds", 0))
            priced = {}
            if case.domain != "sana":
                for rate in RATES:
                    total = mean_score(pricing["scalar_operations"], case.K128, case.K256, arrived, rate)
                    priced[str(rate)] = total
                    totals[f"{prefix}/{rate}/guarded-ticks"] += total["guarded_ticks"]
                    totals[f"{prefix}/{rate}/baseline-ticks"] += total["baseline_ticks"]
                    totals[f"{prefix}/{rate}/ideal-overlap-ticks"] += total["ideal_overlap_ticks"]
            reports.append(dict(mode=mode, rank=rank, actual_rank=result["actual"], divisor=divisor,
                                accepted=int(np.count_nonzero(arrived)),
                                error_over_true_median=float(np.median(ratios)) if len(ratios) else None,
                                **pricing, modeled_ticks=priced))
    return dict(domain=case.domain, identity=case.identity, route=case.route, receiver=case.receiver, bits=bits,
                coordinates=width, lanes=out_lanes, spectrum=np.sqrt(spectrum).tolist(), rows=per_row, observers=reports)


def run():
    checked = controls()
    results, counters = [], Counter()
    for source in (gemm, wan, sana):
        number = 0
        for case in source():
            for bits in BITS:
                results.append(judge(case, bits, counters))
                number += 1
        print(f"{source.__name__}: {number} representation and format cases", flush=True)
    return dict(controls=checked, cases=results, counters=counters, numpy=np.__version__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    result = run()
    args.output.mkdir(parents=True, exist_ok=False)
    payload = json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    (args.output / "report.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(f'{result["controls"]} directional controls and {len(result["cases"])} learned representation cases',
          flush=True)


if __name__ == "__main__":
    main()

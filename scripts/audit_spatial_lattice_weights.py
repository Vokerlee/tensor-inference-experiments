"""Exact rational nearest-lattice lower bounds for every saved filter sample.

No quantizer, decoder or numerical-screen implementation is imported. Enumerate
parity patterns from four free bits and decode each D9 coset with Python integer
arithmetic. This checks an offline fixed-scale distortion bound, not inference.
"""

import argparse
from fractions import Fraction
from itertools import product
import json
from math import lcm
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators


ROOT = Path(__file__).resolve().parents[1]
G2 = np.array([[2, 0, 0], [1, 1, 1], [1, -1, 1], [0, 0, 2]], np.int64)


def patterns():
    result = []
    for a, b, c, d in product((0, 1), repeat=4):
        result.append((a, b, a ^ b, c, d, c ^ d, a ^ c, b ^ d, a ^ b ^ c ^ d))
    return result


def rational_target(weight, step):
    target = [Fraction(float(x)) / Fraction(float(step)) for x in weight.ravel()]
    denominator = lcm(*(x.denominator for x in target))
    return [x.numerator * (denominator // x.denominator) for x in target], denominator


def nearest_cost(numerators, denominator):
    """Return exact SSE numerator over denominator**2, without a U box."""
    best = None
    for parity in patterns():
        q = []
        for value, p in zip(numerators, parity):
            low, rem = divmod(value - p * denominator, 2 * denominator)
            if rem > denominator or (rem == denominator and low % 2):
                low += 1
            q.append(p + 2 * low)
        residual = [value - denominator * code for value, code in zip(numerators, q)]
        cost = sum(x * x for x in residual)
        if sum(q) % 4:
            correction = min(
                4 * denominator * denominator - 4 * denominator * abs(x)
                for x in residual
            )
            assert correction >= 0
            cost += correction
        best = cost if best is None else min(best, cost)
    return best


def kernel_cost(numerators, denominator, codes):
    return sum(
        (n - denominator * int(q)) ** 2 for n, q in zip(numerators, codes.ravel())
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "frozen_spatial_inputs.py",
            "experiment_evidence.py",
            "array_evidence_audit.py",
        ),
    )
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete"
    pp = ROOT / source["parent_report"]
    assert digest(pp) == source["parent_report_sha256"]
    parent = json.loads(pp.read_text())
    work = ROOT / parent["work_report"]
    assert digest(work) == parent["work_report_sha256"]
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        operators=[],
        limitations=[
            "Exact fixed-scale coefficient/impulse distortion only; no task result, best-scale claim or target energy.",
            "Unbounded lattice minimum is a lower bound with a transformed box; equal attained cost proves optimality for that particular filter.",
        ],
    )
    total_lower = Fraction(0)
    total_actual = Fraction(0)
    total_old = Fraction(0)
    for identity, _, weights, _ in operators(ROOT, work):
        if identity["capture"] != 0:
            break
        index = len(report["operators"])
        row = source["operators"][index]
        old = parent["operators"][index]
        assert all(row[k] == old[k] == v for k, v in identity.items())
        opath = ROOT / old["arrays"]
        npath = ROOT / row["arrays"]
        assert (
            digest(opath) == old["arrays_sha256"]
            and digest(npath) == row["arrays_sha256"]
        )
        with np.load(opath, allow_pickle=False) as before, np.load(
            npath, allow_pickle=False
        ) as after:
            w = weights[before["output_indices"], before["channel_indices"]]
            steps = before["common8"]
            u = after["transformed"].astype(np.int64)
            q = after["spatial"].astype(np.int64)
            assert np.abs(u).max() <= 127
            np.testing.assert_array_equal(G2 @ q @ G2.T, 4 * u)
            # Recover the old spatial kernel independently, avoiding L U L^T.
            old_u = before["compatible8_codes"].astype(np.int64)
            oq = np.stack(
                (
                    old_u[:, 0, 0],
                    old_u[:, 0, 1] - old_u[:, 0, 2],
                    old_u[:, 0, 3],
                    old_u[:, 1, 0] - old_u[:, 2, 0],
                    old_u[:, 1, 1] - old_u[:, 1, 2] - old_u[:, 2, 1] + old_u[:, 2, 2],
                    old_u[:, 1, 3] - old_u[:, 2, 3],
                    old_u[:, 3, 0],
                    old_u[:, 3, 1] - old_u[:, 3, 2],
                    old_u[:, 3, 3],
                ),
                axis=1,
            ).reshape(-1, 3, 3)
            np.testing.assert_array_equal(G2 @ oq @ G2.T, 4 * old_u)
            lower = Fraction(0)
            actual = Fraction(0)
            previous = Fraction(0)
            attained = 0
            gaps = []
            new_errors = []
            old_errors = []
            for weight, step, new_q, old_q in zip(w, steps, q, oq):
                n, d = rational_target(weight, step)
                minimum = nearest_cost(n, d)
                candidate = kernel_cost(n, d, new_q)
                baseline = kernel_cost(n, d, old_q)
                assert minimum <= candidate <= baseline
                attained += int(minimum == candidate)
                scale = Fraction(float(step)) ** 2 / Fraction(d * d)
                lower += minimum * scale
                actual += candidate * scale
                previous += baseline * scale
                gaps.append(float((candidate - minimum) * scale))
                new_errors.append(float(candidate * scale))
                old_errors.append(float(baseline * scale))
            metrics = row["metrics"]
            assert np.isclose(
                float(4 * actual), metrics["sum_squared_error"], rtol=2e-15, atol=0
            )
            np.testing.assert_allclose(
                new_errors, after["new_filter_sse"], rtol=2e-15, atol=0
            )
            np.testing.assert_allclose(
                old_errors, after["original_filter_sse"], rtol=2e-15, atol=0
            )
            path = output / f"operator{index:03d}.npz"
            np.savez_compressed(path, filter_unbounded_gap=np.array(gaps))
            total_lower += lower
            total_actual += actual
            total_old += previous
            report["operators"].append(
                dict(
                    layer=identity["layer"],
                    filters=len(w),
                    attained_unbounded_lower_bound=attained,
                    impulse_lower_bound_sse=float(4 * lower),
                    impulse_actual_sse=float(4 * actual),
                    impulse_old_sse=float(4 * previous),
                    arrays=str(path.relative_to(ROOT)),
                    arrays_sha256=digest(path),
                )
            )
        save_report(output / "report.json", report)
        print(
            f"exact layer {index+1}: {identity['layer']}, optimum attained {attained}/{len(w)}",
            flush=True,
        )
    assert len(report["operators"]) == 24
    energy = source["pooled"]["reference_squared_energy"]
    report.update(
        status="complete",
        filters=sum(o["filters"] for o in report["operators"]),
        attained_unbounded_lower_bound=sum(
            o["attained_unbounded_lower_bound"] for o in report["operators"]
        ),
        pooled=dict(
            impulse_lower_bound_sse=float(4 * total_lower),
            impulse_actual_sse=float(4 * total_actual),
            impulse_old_sse=float(4 * total_old),
            reference_squared_energy=energy,
            lower_bound_relative_l2=float(np.sqrt(float(4 * total_lower) / energy)),
            actual_relative_l2=float(np.sqrt(float(4 * total_actual) / energy)),
        ),
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)
    print(json.dumps(report["pooled"], indent=2), flush=True)


if __name__ == "__main__":
    main()

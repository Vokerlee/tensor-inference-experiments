"""Check an early source residual cap with one useful wide Wan output panel."""

import argparse
from collections import Counter
import gzip
import json
from math import frexp, ldexp
from pathlib import Path

import numpy as np

from audit_paired_activation_rounding import FORMATS, encode, packets
from coordinate_protection import conditioned_chord
from learned_rank_geometry_inputs import wan
from ltx_norm2_lowering_comparison import EPSILON, compare, energy
from paired_activation_metric import prepare
from protected_normalization_radius import point_limit


TOLERANCES = (8, 16, 32, 64, 128)
PANEL = 128


def study():
    records = []
    summaries = Counter()
    for case in wan(outputs=2*PANEL):
        spans = packets(case)
        exponent = frexp(float(np.max(np.abs(case.weights))))[1]
        weights = np.ldexp(case.weights, -exponent)
        halves = weights[:PANEL], weights[PANEL:]
        spectral_upper = tuple(prepare(half, ()).spectral_upper for half in halves)
        assert not np.any(case.bias)
        for raw_index, raw in enumerate(case.inputs):
            scale = max(1.0, float(max(map(abs, raw))))
            wide = weights @ (np.asarray(raw, dtype=float) / scale)
            assert len(wide) == 2*PANEL
            for fmt in FORMATS:
                source, codes, _, shift, _ = encode(raw, spans, [()] * len(spans), fmt)
                unit = ldexp(1.0, -shift) / scale
                residual = tuple(q-x for q, x in zip(codes, source, strict=True))
                cap = sum(v*v for v in residual)*unit**2
                narrow = weights @ (np.asarray(codes, dtype=float)*unit)
                aggregate_error = {}
                mixed_controls = {}
                for head in range(2):
                    tail = 1-head
                    blocks = slice(head*PANEL, (head+1)*PANEL)
                    mixed = narrow.copy()
                    mixed[blocks] = wide[blocks]
                    actual = compare(wide, mixed)[1] / len(wide)
                    bound = spectral_upper[tail]*cap
                    delta = energy(mixed-wide)
                    floor_square = energy(wide[blocks])+len(wide)*EPSILON
                    assert delta <= bound*(1.0+1e-10)
                    assert actual <= point_limit(floor_square, delta)+1e-12
                    narrow_tail = energy(narrow[tail*PANEL:(tail+1)*PANEL])
                    late_source = conditioned_chord(floor_square, narrow_tail, bound)
                    late_oracle = conditioned_chord(floor_square, narrow_tail, delta)
                    assert actual <= late_oracle + 1e-12
                    assert late_source <= point_limit(floor_square, bound) + 1e-12
                    assert late_oracle <= point_limit(floor_square, delta) + 1e-12
                    choices = {}
                    for divisor in TOLERANCES:
                        budget = 1.0/divisor**2
                        decision = dict(actual=bool(actual <= budget),
                                        source_cap=point_limit(floor_square, bound) <= budget,
                                        oracle_energy=point_limit(floor_square, delta) <= budget,
                                        conditioned_source_cap=late_source <= budget,
                                        conditioned_oracle=late_oracle <= budget)
                        assert decision["actual"] or not any(decision.values())
                        for method, passed in decision.items():
                            if passed:
                                summaries.update([f"{case.route}/{fmt}/{head}/{divisor}/{method}"])
                        choices[str(divisor)] = decision
                    aggregate_error[str(head)] = dict(observed=[float(x) for x in wide[blocks]],
                                                       floor_square=floor_square)
                    mixed_controls[str(head)] = dict(observed=actual, tail_energy=delta, tail_bound=bound,
                                                     narrow_tail=narrow_tail, conditioned_source_cap=late_source,
                                                     conditioned_oracle=late_oracle, decisions=choices)
                records.append(dict(identity=case.identity, row=raw_index, route=case.route, format=fmt,
                                    moments=aggregate_error, outcomes=mixed_controls, encoded_source_energy=cap,
                                    source_terms=len(raw)))
    assert len(records) == 48
    return dict(records=records, counts=summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(Path.cwd()/"results")
    result = study()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"report.json.gz").write_bytes(
        gzip.compress(json.dumps(result, allow_nan=False).encode(),mtime=0))
    print(json.dumps(result["counts"],sort_keys=True),flush=True)
    print(f"Checked {len(result['records'])} two-panel Wan comparisons.",flush=True)


if __name__ == "__main__":
    main()

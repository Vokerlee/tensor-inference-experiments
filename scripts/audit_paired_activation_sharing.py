"""Compare a single activation encoding shared by two full output panels."""

import argparse
from collections import Counter
import gzip
import json
from math import frexp, ldexp
from pathlib import Path

import numpy as np

from audit_paired_activation_rounding import FORMATS, encode, packets, quality
from learned_rank_geometry_inputs import wan
from ltx_norm2_lowering_comparison import energy
from paired_activation_metric import locate_pairs, prepare


PROFILES = ("shared", "panel0", "panel1")
MODES = ("rne", *PROFILES, "independent")


def study():
    records = []
    summary = Counter()
    for case in wan(outputs=256):
        spans = packets(case)
        exponent = frexp(float(np.max(np.abs(case.weights))))[1]
        weights = np.ldexp(case.weights, -exponent)
        halves = weights[:128], weights[128:]
        assert all(half.shape[0] == 128 for half in halves)
        assert not np.any(case.bias)
        layouts = {profile: locate_pairs(bank, spans, 8)
                   for profile,bank in zip(PROFILES,(weights,*halves),strict=True)}
        packets_by_profile = {
            profile: [tuple(pair for pair in pairs if start <= pair[0] < end) for start,end in spans]
            for profile,pairs in layouts.items()
        }
        bounds = {profile: tuple(prepare(half, pairs) for half in halves)
                  for profile,pairs in layouts.items()}
        bounds["rne"] = tuple(prepare(half, ()) for half in halves)
        for raw_index, raw in enumerate(case.inputs):
            scale = max(1., float(max(map(abs, raw))))
            wide = (weights @ np.asarray(raw, dtype=float))/scale
            for fmt in FORMATS:
                encoded = {}
                base = None
                for profile in PROFILES:
                    source, nearest, codes, lattice, _ = encode(raw, spans, packets_by_profile[profile], fmt)
                    if base is not None:
                        assert (source, nearest, lattice) == (base[0], base[1], base[2])
                    base = source, nearest, lattice
                    encoded[profile] = codes

                source, nearest, lattice = base
                encoded["rne"] = nearest
                choices = {mode: (mode,mode) for mode in ("rne",*PROFILES)}
                choices["independent"] = ("panel0","panel1")
                results = {}
                for mode in MODES:
                    candidate, radii = [], []
                    left, right = choices[mode]
                    for half, profile in enumerate((left,right)):
                        codes = encoded[profile]
                        delta = tuple(q-x for q,x in zip(codes,source,strict=True))
                        metric = bounds[profile][half]
                        unit = ldexp(1.,-lattice)/scale
                        candidate.extend(halves[half] @ (np.asarray(codes,dtype=float)*unit))
                        radii.append(metric.spectral_upper*metric.residual_energy(delta)*unit**2)
                    error = energy(np.asarray(candidate)-wide)
                    assert error <= sum(radii)*(1+1e-10)
                    row = quality(candidate,wide,sum(radii))
                    assert set(row["admissions"]) <= set(row["realized"])
                    results[mode] = row | dict(caps=radii, energy=error)
                    for key in ("admissions","realized"):
                        summary.update(f"{case.route}/{fmt}/{mode}/{key}/{k}" for k in row[key])
                differences = sum(a!=b for a,b in zip(encoded["panel0"],encoded["panel1"],strict=True))
                records.append(dict(identity=case.identity, row=raw_index, route=case.route,
                                    format=fmt, records=results, code_disagreements=differences,
                                    shared_payloads=1, independent_payloads=1+int(differences>0),
                                    unique_source_lanes=len(raw), bound_geometry="sum of two N128 caps"))
    assert len(records) == 48
    return dict(records=records, counts=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = study()
    args.output.resolve().relative_to(Path.cwd()/"results")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"report.json.gz").write_bytes(
        gzip.compress(json.dumps(result,allow_nan=False).encode(),mtime=0))
    print("Checked 48 two-panel Wan comparisons with matched input and receiving cuts.",flush=True)


if __name__ == "__main__":
    main()

"""Transfer the conditional RMS test to fixed-W8 GEMM and Wan temporal outputs."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

from audit_ltx_coordinate_repair import site
from learned_rank_geometry_inputs import gemm, wan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = [next(gemm()), *wan()]
    counts = Counter()
    rows = []
    for case in cases:
        for bits in (4, 8):
            _, reference, candidate = case.finite(bits)
            for index, (r, y) in enumerate(zip(reference, candidate, strict=True)):
                # The archived contractions use scaled integer lattice units.
                # Rescale with one positive per-row factor before the diagnostic
                # receiver, using the candidate alone for the scale.
                scale = max(abs(float(value)) for value in y)
                assert scale > 0
                decisions, worsened, signal, error = site(
                    tuple(float(value)/scale for value in r),
                    tuple(float(value)/scale for value in y),
                    divisors=(8, 16, 32, 64),
                )
                inventory = dict(domain=case.domain, identity=case.identity, row=index,
                                 bits=bits, route=case.route, signal=signal, sse=error,
                                 worsened=worsened, decisions=decisions)
                rows.append(inventory)
                for key, group in decisions.items():
                    prefix = f"{case.domain}/{case.route}/{bits}/{key}"
                    for label, (bound, actual) in zip(("keep", "repair", "best"), group[:3], strict=True):
                        counts[f"{prefix}/{label}/certified"] += int(bound < -1e-12)
                        counts[f"{prefix}/{label}/realized"] += int(actual <= 0)

    assert len(rows) == 120
    args.output.resolve().relative_to(Path.cwd()/"results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(records=rows, counts=counts)
    (args.output/"report.json.gz").write_bytes(
        gzip.compress(json.dumps(report, allow_nan=False).encode(), mtime=0))
    print(f"Checked {len(rows)} frozen fixed-weight rows across two encodings.", flush=True)


if __name__ == "__main__":
    main()

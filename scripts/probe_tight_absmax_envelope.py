"""Retain the complete frozen tight-scale real envelope falsification."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import platform
import subprocess

from tight_absmax_envelope import worst_error

ROOT = Path(__file__).resolve().parents[1]
FILES = ("scripts/tight_absmax_envelope.py", "tests/test_tight_absmax_envelope.py",
         "scripts/probe_tight_absmax_envelope.py", "scripts/audit_tight_absmax_envelope.py",
         ".github/workflows/tight-absmax-envelope.yml", "scripts/research_log_capsule.py",
         "scripts/common_k_precision.py", "scripts/producer_affine_quant.py")


def save(path, value):
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    signed = [F(-2), F(-1), F(-1, 2), F(0), F(1, 2), F(1), F(2)]
    positive = [F(0), F(1, 2), F(1)]
    intervals = lambda points: [(a, b) for a in points for b in points if a <= b]
    specs = dict(q=[1, 2, 3, 7, 127], signed=[str(x) for x in signed],
                 positive=[str(x) for x in positive], relation="cartesian-real",
                 native_q=[1, 2, 3, 7, 127, 255], native_exponents=[-126, -20, 0, 20, 110])
    save(output / "inputs.json", specs)
    boxes = []
    for q in specs["q"]:
        for size in (1, 2, 3):
            base = intervals(signed if size < 3 else positive)
            boxes.extend((f"grid-{q}-{size}-{j}", q, box)
                         for j, box in enumerate(product(base, repeat=size)))
    boxes.extend((
        ("interior-real", 7, ((1, 1), (F(11, 10), F(13, 10)))),
        ("nested-child", 127, ((1, F(129, 128)), (2, 2))),
        ("nested-parent", 127, ((1, F(129, 128)), (2, 2), (127, 127))),
        ("width128", 127, ((0, 1),) * 128),
        ("unique-large-owner", 127, ((0, 1),) * 127 + ((127, 127),)),
    ))
    rows = []
    for identifier, q, box in boxes:
        result = worst_error(box, q)
        maximum = max(max(abs(F(a)), abs(F(b))) for a, b in box)
        rows.append(dict(id=identifier, q=q, relation=specs["relation"],
                         intervals=[[str(F(a)), str(F(b))] for a, b in box],
                         error=str(result.error), witness=list(map(str, result.witness)),
                         endpoint_residuals=result.endpoint_residuals,
                         midpoint_tests=result.midpoint_tests, halfstep=str(maximum / (2 * q))))
    assert len(rows) == 5145
    save(output / "envelopes.json", rows)
    report = dict(source_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  python=platform.python_version(), rows=len(rows), grid_rows=5140, directed=5,
                  strict_halfstep_improvements=sum(F(row["error"]) < F(row["halfstep"]) for row in rows),
                  endpoint_residuals=sum(row["endpoint_residuals"] for row in rows),
                  midpoint_tests=sum(row["midpoint_tests"] for row in rows),
                  source_sha256={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES},
                  not_claimed=["universal proof", "native box exactness", "NumPy conformance", "receiver error",
                               "quality", "hardware energy", "device or simulator speed", "priority"])
    save(output / "report.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

"""Preserve every frozen native-record/feeder comparison compilation case."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import platform
import subprocess

from packing_comparison import compile_comparison, occurrences, point_profile, record_bytes, record_id

ROOT = Path(__file__).resolve().parents[1]
GEOMETRIES = [(3, 3, 128, 128), (3, 4, 128, 128), (4, 4, 128, 128),
              (4, 5, 256, 128), (5, 5, 512, 128), (4, 4, 384, 128),
              (4, 4, 256, 256), (4, 5, 512, 256), (5, 5, 1024, 256), (4, 4, 768, 256)]
PATTERNS = ["all-merge-a", "window-swap", "occurrence-cycle"]
FILES = ["scripts/packing_comparison.py", "tests/test_packing_comparison.py",
         "scripts/probe_packing_comparison.py", "scripts/audit_packing_comparison.py",
         ".github/workflows/packing-comparison.yml", "scripts/research_log_capsule.py",
         "scripts/finite_window_feeder.py", "scripts/common_k_precision.py", "scripts/producer_affine_quant.py"]


def save(path, value):
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    save(output / "inputs.json", dict(geometries=GEOMETRIES, patterns=PATTERNS, fillers=["ones", "zeros"],
                                     header_bytes=16, code_bound=127, source_words=["427e", "427f"]))
    local = []
    for cell, filler in product((128, 256), ("ones", "zeros")):
        for size in (1, 2):
            for phases in product((0, 1), repeat=size):
                local.append(dict(id=record_id(cell, filler, phases), cell=cell, filler=filler, phases=phases,
                                  bytes=record_bytes(cell, filler, phases),
                                  failed=record_bytes(cell, filler, phases) > 16 + cell * size))
    save(output / "local-contracts.json", local)
    geometries, comparisons, traces = [], [], []
    for g, (height, width, channels, cell) in enumerate(GEOMETRIES):
        count = height * width * (channels // cell)
        items = occurrences(height, width, channels, cell)
        geometries.append(dict(id=g, specification=[height, width, channels, cell], count=count, occurrences=items))
        for filler, pattern in product(("ones", "zeros"), PATTERNS):
            key = f"{g}/{filler}/{pattern}"
            result = compile_comparison(items, cell, filler, pattern, count)
            comparisons.append(dict(id=key, geometry=g, filler=filler, pattern=pattern, compiled=result))
            sources = [("all0", [0] * count), ("all1", [1] * count),
                       ("index-parity", [i % 2 for i in range(count)]),
                       ("row-stripe", [(i // (channels // cell) // width) % 2 for i in range(count)]),
                       ("mod3", [int(i % 3 == 0) for i in range(count)])]
            for label in ("lower", "upper"):
                if result[label + "_witness"] is not None:
                    sources.append((label + "-witness", result[label + "_witness"]))
            for label, phases in sources:
                profile = point_profile(items, cell, filler, pattern, phases)
                predicted = result["kappa"] + result["factor"] * sum(w * (phases[a] ^ phases[b]) for a, b, w in result["weights"])
                assert predicted == profile["difference"]
                traces.append(dict(case=key, source=label, phases=phases, profile=profile))
    save(output / "geometry.json", geometries)
    save(output / "comparisons.json", comparisons)
    save(output / "traces.json", traces)
    report = dict(source_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  python=platform.python_version(), geometries=len(geometries), comparisons=len(comparisons),
                  local_cases=len(local), traces=len(traces), occurrences=sum(len(g["occurrences"]) for g in geometries),
                  exact_lower_endpoints=sum(c["compiled"]["lower_witness"] is not None for c in comparisons),
                  exact_upper_endpoints=sum(c["compiled"]["upper_witness"] is not None for c in comparisons),
                  source_sha256={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES},
                  not_claimed=["NumPy/backend conformance", "native INT MAC support", "NN prevalence", "reference acquisition gain",
                               "3D complexity", "new graph solver", "target timing or energy", "simulator speedup"])
    save(output / "report.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

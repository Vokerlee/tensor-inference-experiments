"""Check saved explicit/folded full-network integer trajectories byte for byte.

No model execution or producer import. This checks preserved evidence, not
universal FP32 equivalence or unobserved numerical domains.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]


def load(directory):
    directory = directory.resolve()
    directory.relative_to(ROOT)
    report = json.loads((directory / "report.json").read_text())
    assert report["status"] == "complete" and report["native_after_matches_bytes"]
    assert report["settings"]["product_oracle"] == "cpu-int8"
    return report


def paired(normal, folded):
    assert not normal["settings"]["fold_inverse_normalization"]
    assert folded["settings"]["fold_inverse_normalization"]
    for key in (
        "checkpoint",
        "dataset",
        "weights",
        "experiments",
        "source_sha256",
        "geometry",
    ):
        assert normal[key] == folded[key], key
    rows = []
    for candidate in folded["cases"]:
        reference = next(
            row for row in normal["cases"] if row["case"] == candidate["case"]
        )
        paths = [ROOT / row["arrays"] for row in (reference, candidate)]
        for path, row in zip(paths, (reference, candidate), strict=True):
            path.resolve().relative_to(ROOT)
            assert digest(path) == row["arrays_sha256"]
        checked = elements = 0
        with np.load(paths[0], allow_pickle=False) as left, np.load(
            paths[1], allow_pickle=False
        ) as right:
            assert set(left.files) == set(right.files)
            for key in left.files:
                a, b = left[key], right[key]
                assert (
                    a.shape == b.shape
                    and a.dtype == b.dtype
                    and a.tobytes() == b.tobytes()
                ), key
                checked += 1
                elements += a.size
        assert reference["metrics"] == candidate["metrics"]
        assert len(reference["calls"]) == len(candidate["calls"])
        for a, b in zip(reference["calls"], candidate["calls"], strict=True):
            assert set(a) == set(b)
            assert b["compiled_inverse_halves"] == 0
            for key in a:
                if key != "compiled_inverse_halves":
                    assert a[key] == b[key], key
        rows.append(
            dict(
                case=candidate["case"],
                checked_arrays=checked,
                checked_elements=elements,
                checked_calls=len(candidate["calls"]),
                logits_identity=candidate["logits_identity"],
                explicit_halves=reference["totals"]["compiled_inverse_halves"],
                folded_halves=candidate["totals"]["compiled_inverse_halves"],
                byte_identical=True,
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--explicit", type=Path, required=True)
    parser.add_argument("--folded", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "array_evidence_audit.py", "experiment_evidence.py")
    )
    cases = paired(load(args.explicit), load(args.folded))
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            parents=[
                dict(
                    report=str((p.resolve() / "report.json").relative_to(ROOT)),
                    sha256=digest(p / "report.json"),
                )
                for p in (args.explicit, args.folded)
            ],
            cases=cases,
            limitations=[
                "Observed normal-domain CPU integer trajectories only; no universal floating-point theorem, hardware guard, target cycles or energy"
            ],
        ),
    )
    print(
        sum(row["checked_arrays"] for row in cases), "arrays byte-identical", flush=True
    )


if __name__ == "__main__":
    main()

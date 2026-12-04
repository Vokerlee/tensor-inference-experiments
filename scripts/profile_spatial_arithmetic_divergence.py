"""Compare saved reconstructed-product and grouped-integer arithmetic evidence.

Separate fixed-input local arithmetic from whole-network controller feedback.
No model execution, new threshold selection or target timing/energy estimate.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]


def load(path):
    path = path.resolve()
    path.relative_to(ROOT)
    data = json.loads(path.read_text())
    assert data["status"] == "complete"
    return data


def arrays(record):
    path = (ROOT / record["arrays"]).resolve()
    path.relative_to(ROOT)
    assert digest(path) == record["arrays_sha256"]
    return np.load(path, allow_pickle=False)


def difference(a, b):
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    delta = a.astype(np.float64) - b
    norm = float(np.linalg.norm(a.astype(np.float64)))
    assert norm > 0
    return dict(
        values=a.size,
        changed_values=int(np.count_nonzero(a != b)),
        max_absolute=float(np.abs(delta).max()),
        relative_l2=float(np.linalg.norm(delta) / norm),
    )


def model(qdq, integer):
    for key in ("checkpoint", "dataset", "weights", "geometry"):
        assert qdq[key] == integer[key], key
    assert integer["settings"]["product_oracle"] == "cpu-int8"
    native_a = next(row for row in qdq["cases"] if row["case"] == "native")
    native_b = next(row for row in integer["cases"] if row["case"] == "native")
    assert native_a["logits_identity"] == native_b["logits_identity"]
    a = next(row for row in qdq["cases"] if row["case"] == "energy-t4")
    b = next(row for row in integer["cases"] if row["case"] == "energy-t4")
    assert len(a["calls"]) == len(b["calls"])
    layers = {}
    with arrays(a) as left, arrays(b) as right:
        np.testing.assert_array_equal(left["labels"], right["labels"])
        logits = difference(left["logits"], right["logits"])
        for x, y in zip(a["calls"], b["calls"], strict=True):
            assert (x["input_index"], x["layer"], x["shape"], x["trace_prefix"]) == (
                y["input_index"],
                y["layer"],
                y["shape"],
                y["trace_prefix"],
            )
            key = x["trace_prefix"] + "-widths"
            row = layers.setdefault(x["layer"], dict(changed_modes=0, modes=0))
            row["changed_modes"] += int(np.count_nonzero(left[key] != right[key]))
            row["modes"] += left[key].size
    return dict(
        case="energy-t4",
        logits=logits,
        per_layer=layers,
        changed_modes=sum(x["changed_modes"] for x in layers.values()),
        modes=sum(x["modes"] for x in layers.values()),
        qdq_metrics=a["metrics"],
        integer_metrics=b["metrics"],
    )


def local(qdq, integer):
    a, b = qdq["numerical"], integer["numerical"]
    for key in ("parent_report_sha256", "weights_sha256", "layer"):
        assert a[key] == b[key], key
    with arrays(a) as left, arrays(b) as right:
        np.testing.assert_array_equal(left["widths"], right["widths"])
        return dict(
            coefficient_products=difference(
                left["coefficient_products"], right["explicit_products"]
            ),
            inverse=difference(left["sparse_inverse"], right["explicit_inverse"]),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("qdq-model", "integer-model", "qdq-resources", "integer-resources"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "array_evidence_audit.py", "experiment_evidence.py")
    )
    paths = [
        args.qdq_model,
        args.integer_model,
        args.qdq_resources,
        args.integer_resources,
    ]
    a, b, c, d = [load(p) for p in paths]
    model_result, local_result = model(a, b), local(c, d)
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
                dict(report=str(p.resolve().relative_to(ROOT)), sha256=digest(p))
                for p in paths
            ],
            model=model_result,
            local=local_result,
            limitations=[
                "Different arithmetic can alter subsequent quantization and decisions; this comparison does not isolate a causal operator or establish a universal amplification law",
                "Observed task quality, local error and controller stability are separate axes; no accuracy, energy or novelty advantage follows",
            ],
        ),
    )
    print(
        model_result["changed_modes"],
        "of",
        model_result["modes"],
        "modes differ",
        flush=True,
    )


if __name__ == "__main__":
    main()

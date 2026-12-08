"""Independent source-header opportunity for local inverse-role aggregation.

No quantizer, compiler or product is evaluated. Ordinary array products remain
unchanged. Fewer modeled return vectors do not establish energy, physical ports,
buffering, a legal schedule or novelty of known inverse aggregation.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from packed_inverse_traffic import audit as validate_dispatches

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as stream:
        return json.load(stream)


def counts(active, mode, outlier):
    if (
        active.dtype != bool
        or active.shape != (4, *mode.shape)
        or outlier.shape != mode.shape
        or np.any((mode < 0) | (mode > 2))
        or np.any((outlier < 0) | (outlier > 3))
    ):
        raise ValueError(
            "four support flags and valid matching mode/index arrays required"
        )
    ordinary = active.sum(0)
    isolated = np.take_along_axis(active, outlier[None], axis=0)[0].astype(np.int64)
    returned = np.where(
        mode == 0,
        ordinary,
        np.where(
            mode == 1,
            np.minimum(ordinary, 2),
            isolated + np.minimum(ordinary - isolated, 2),
        ),
    )
    return ordinary, returned


def summarize(path):
    validated = validate_dispatches(path)
    report = load(path)
    selected = {c["case"]: c for c in report["cases"] if "matched_replay" in c}
    totals = {
        name: dict(
            ordinary_array_vectors=0,
            proposed_return_vectors=0,
            executed_packed_array_vectors=validated[name]["counters"]["packed"][
                "issue_vectors"
            ],
            layers={},
        )
        for name in selected
    }
    with gzip.open(path.parent / report["headers"], "rt") as stream:
        for line in stream:
            record = json.loads(line)
            label = record["case"]
            if label not in selected:
                continue
            case, total = selected[label], totals[label]
            layer = total["layers"].setdefault(
                record["layer"],
                dict(ordinary_array_vectors=0, proposed_return_vectors=0),
            )
            for group in record["groups"]:
                mode, index = (
                    np.asarray(group["mode"], np.int64),
                    np.asarray(group["outlier"], np.int64),
                )
                if case.get("prepared_weight_grid") == "fixed-isolate1" and (
                    np.any(mode != 2) or np.any(index != 1)
                ):
                    raise ValueError(
                        "isolated prepared weights cannot use other raw roles"
                    )
                flags = np.asarray(group["code_coordinate_active"], bool).reshape(
                    4, 4, -1
                )
                for panel in group["packet_panels"]:
                    active = flags & np.asarray(
                        panel["weight_coordinate_active"], bool
                    ).reshape(4, 4, 1)
                    ordinary, returned = counts(active, mode, index)
                    for destination in (total, layer):
                        destination["ordinary_array_vectors"] += int(ordinary.sum())
                        destination["proposed_return_vectors"] += int(returned.sum())
    for label, total in totals.items():
        if (
            total["ordinary_array_vectors"]
            != validated[label]["counters"]["baseline"]["issue_vectors"]
        ):
            raise ValueError("ordinary array count does not match executed reference")
        total["fixed_fp32_interface_byte_saving"] = 512 * (
            total["ordinary_array_vectors"] - total["proposed_return_vectors"]
        )
    return dict(
        report_sha256=digest(path),
        headers_sha256=report["headers_sha256"],
        cases=totals,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "packed_inverse_traffic.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    reports = {
        str(path.resolve().relative_to(ROOT)): summarize(path) for path in args.reports
    }
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            **provenance,
            reports=reports,
            limitations=[
                "Header-only opportunity under an explicit proposed placement before the wide return boundary; no implemented receiver, finite-port schedule or energy/speedup claim.",
                "Ordinary array products/valid MACs are unchanged; local prefix state, scale lifetime, sparse phases, output aliases and flushes require separate validation.",
                "Only structural source/weight zeros and signed role reuse are credited; no result-value oracle or across-K-scale merging.",
            ],
        ),
    )


if __name__ == "__main__":
    main()

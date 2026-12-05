"""Separate row compaction from known digit-F2 work using matched cohorts.

Cohort4 consists of the four adjacent F2 tiles of one saved6x6 region. Larger
cohorts concatenate recorded, potentially distant regions; they are diagnostic
orders, not a proved physical schedule or a target timing/energy estimate.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]


def cohort_costs(source_presence, weight_presence, direct, cohort):
    """Use all cohort rows for every live digit pair; no within-cohort compaction.

    The whole cohort/panel can choose direct or F2 by total vector count.
    Decision collection, mode changes and weight banks remain unpriced.
    """
    if cohort < 1 or source_presence.shape[1] != len(direct):
        raise ValueError("positive cohort and matching source rows required")
    total = forced = 0
    weight = weight_presence.sum(-1, dtype=np.int64)
    for start in range(0, len(direct), cohort):
        end = min(start + cohort, len(direct))
        source = source_presence[:, start:end].any(1).sum(-1, dtype=np.int64)
        candidate = (end - start) * (source @ weight)
        forced += int(candidate.sum())
        total += int(np.minimum(direct[start:end].sum(), candidate).sum())
    return total, forced


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "array_evidence_audit.py", "experiment_evidence.py")
    )
    source = json.loads(args.source.read_text())
    audit = json.loads(args.audit.read_text())
    assert source["status"] == audit["status"] == "complete" and audit[
        "source_report_sha256"
    ] == digest(args.source)
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        scope=__doc__,
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        independent_audit=str(args.audit.resolve().relative_to(ROOT)),
        independent_audit_sha256=digest(args.audit),
        operators=[],
        limitations=[
            "Existing audited digit presences/row costs are reused, not independently regenerated here",
            "Whole-cohort and fine-row choices both use free vector-count admission, not priced phase setup or per-bank scheduling",
            "Cohort4 is one actual adjacent region; larger recorded sample cohorts may join nonadjacent regions",
            "No modified-network, physical bank-port, target-cycle or energy result; generic digit arithmetic/zero bypass are established",
        ],
    )
    for operator in source["operators"]:
        path = ROOT / operator["arrays"]
        assert digest(path) == operator["arrays_sha256"]
        rows = []
        with np.load(path, allow_pickle=False) as data:
            for record in operator["rows"]:
                g = record["group"]
                tag = f"g{g}-{int(record['factored_endpoints'])}-{record['source_mode']}-{record['weight_mode']}-"
                lhs = data[tag + "source_digit_presence"]
                rhs = data[tag + "weight_digit_presence"]
                direct = data[f"g{g}-direct_vectors"]
                cost = data[tag + "candidate_vectors"]
                selected = data[tag + "selected"]
                assert (
                    int(np.minimum(direct[:, None], cost).sum())
                    == record["selected_core_and_fallback_vectors"]
                )
                assert np.array_equal(selected, cost < direct[:, None])
                baseline = record["direct_vectors"]
                fine = record["selected_core_and_fallback_vectors"]
                for cohort in (1, 4, 8, 16, 32, 64):
                    total, forced = cohort_costs(lhs, rhs, direct, cohort)
                    if cohort == 1:
                        assert total == fine
                    assert fine <= total
                    rows.append(
                        dict(
                            group=g,
                            factored_endpoints=record["factored_endpoints"],
                            source_mode=record["source_mode"],
                            weight_mode=record["weight_mode"],
                            cohort_rows=cohort,
                            direct_vectors=baseline,
                            fine_row_vectors=fine,
                            cohort_selected_vectors=total,
                            cohort_forced_digit_vectors=forced,
                            fine_row_saved_vectors=baseline - fine,
                            cohort_saved_vectors=baseline - total,
                            incremental_fine_row_saved_vectors=total - fine,
                        )
                    )
        report["operators"].append(
            dict(
                capture=operator["capture"],
                layer=operator["layer"],
                rows=rows,
                arrays=operator["arrays"],
                arrays_sha256=operator["arrays_sha256"],
            )
        )
    report.update(
        status="complete",
        cases=sum(len(o["rows"]) for o in report["operators"]),
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(args.output / "report.json", report)
    print(report["status"], report["cases"], "cohort comparisons", flush=True)


if __name__ == "__main__":
    main()

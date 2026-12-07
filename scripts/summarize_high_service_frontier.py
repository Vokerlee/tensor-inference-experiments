"""Compare live variants with strong direct-routing controls at fixed affine9.

Best-per-context routing is an offline oracle, not a cheap deployed policy.
All times are the producer's declared abstract ticks, not hardware timings.
"""

import argparse
import gzip
import json
from pathlib import Path

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from probe_live_high_service import scenarios

ROOT = Path(__file__).resolve().parents[1]
FIELDS = (
    "completion_ticks", "array_jobs", "sparse_update_jobs",
    "peak_temporary_payload_bytes", "materialized_fifo_write_vectors",
    "materialized_fifo_read_vectors", "live_dense_state_commits",
    "live_snapshot_copies", "receiver_state_reservation_bytes",
)


def frontier(rows):
    if not rows:
        raise ValueError("nonempty matched contexts required")
    direct_names = set(rows[0]["direct"])
    live_names = set(rows[0]["live"])
    if any(set(row["direct"]) != direct_names or set(row["live"]) != live_names for row in rows):
        raise ValueError("matched controls required in every context")
    direct_totals = {name: sum(row["direct"][name] for row in rows) for name in sorted(direct_names)}
    best_fixed = min(direct_totals.values())
    oracle = sum(min(row["direct"].values()) for row in rows)
    candidates = []
    for name in sorted(live_names):
        total = sum(row["live"][name] for row in rows)
        candidates.append(dict(
            name=name, ticks=total,
            reduction_vs_best_fixed_direct=1 - total / best_fixed,
            reduction_vs_direct_context_oracle=1 - total / oracle,
            faster_than_direct_context_oracle=sum(row["live"][name] < min(row["direct"].values()) for row in rows),
            slower_than_direct_context_oracle=sum(row["live"][name] > min(row["direct"].values()) for row in rows),
        ))
    adaptive = sum(min(*row["direct"].values(), *row["live"].values()) for row in rows)
    return dict(
        contexts=len(rows), direct_totals=direct_totals,
        best_fixed_direct_ticks=best_fixed, direct_context_oracle_ticks=oracle,
        candidates=candidates, combined_context_oracle_ticks=adaptive,
        combined_oracle_headroom=1 - adaptive / oracle,
    )


def totals(rows):
    result = {}
    for index, name in enumerate(FIELDS):
        result[name] = max(row[index] for row in rows) if name.startswith(("peak_", "receiver_")) else sum(row[index] for row in rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (Path(__file__).name, "experiment_evidence.py", "array_evidence_audit.py", "probe_live_high_service.py", "live_high_service.py"))
    contexts = {}
    sources = []
    configurations = {}
    for directory in args.source:
        parent = json.loads((directory / "report.json").read_text())
        assert parent["status"] == "complete"
        sources.append(dict(directory=str(directory), report_sha256=digest(directory / "report.json")))
        limit = parent.get("degree_limit", 4)
        mode = "references" if parent.get("reference_only") else "snapshots" if parent.get("snapshot_state") else "held-register"
        for entry in parent["entries"]:
            metadata = {}
            for summary in entry["summaries"]:
                config = summary["configuration"]
                if summary["tile"] != 128 or config["array_latency"] != 128 or summary["live_source_period"] != 1:
                    continue
                config_key = (config["vector_period"], config["join_period"], config["shared_argument_port"], config["shared_join_unit"])
                label = json.dumps(config_key, separators=(",", ":"))
                case_index = next(
                    i for i, (candidate, source_period) in enumerate(scenarios())
                    if source_period == 1 and all(
                        getattr(candidate, name) == value
                        for name, value in config.items()
                        if name not in ("snapshot_state", "reference_only")
                    )
                )
                metadata[case_index] = label
                configurations[label] = dict(array_latency=128, vector_period=config_key[0], join_period=config_key[1], shared_argument_port=config_key[2], shared_join_unit=config_key[3], live_source_period=1)
            path = directory / entry["details"]
            assert digest(path) == entry["details_sha256"]
            with gzip.open(path, "rt") as stream:
                for line in stream:
                    record = json.loads(line)
                    if record["tile"] != 128 or record["case"] not in metadata:
                        continue
                    label = metadata[record["case"]]
                    identity = (label, entry["step"], entry["block"], entry["operation"], record["batch"], record["k_group"], record["first_row"])
                    context = contexts.setdefault(identity, dict(direct={}, live={}))
                    direct = tuple(record["direct"].get(k, 0) for k in FIELDS)
                    if limit in context["direct"]:
                        assert context["direct"][limit] == direct, "same direct control changed across live variants"
                    context["direct"][limit] = direct
                    variant = f"{mode}-limit{limit}"
                    assert variant not in context["live"]
                    context["live"][variant] = tuple(record["live"].get(k, 0) for k in FIELDS)
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    entries = []
    for label, config in sorted(configurations.items()):
        matched = [row for key, row in contexts.items() if key[0] == label]
        assert all(set(row["direct"]) == {0, 1, 2, 4} for row in matched)
        score = frontier([dict(
            direct={str(k): v[0] for k, v in row["direct"].items()},
            live={k: v[0] for k, v in row["live"].items()},
        ) for row in matched])
        resources = {
            name: totals([row["live"][name] for row in matched])
            for name in matched[0]["live"]
        }
        entries.append(dict(configuration=config, frontier=score, live_resources=resources))
    with gzip.open(args.output / "contexts.jsonl.gz", "wt") as stream:
        for key, row in sorted(contexts.items()):
            json.dump(dict(context=key, direct=row["direct"], live=row["live"]), stream, separators=(",", ":"), allow_nan=False)
            stream.write("\n")
    save_report(args.output / "report.json", dict(
        status="complete", scope=__doc__, **provenance, sources=sources,
        entries=entries, fields=FIELDS, details="contexts.jsonl.gz",
        details_sha256=digest(args.output / "contexts.jsonl.gz"),
        limitations=["Oracle selection is offline evaluation, not a proposed free per-context runtime decision or global optimality proof.", "The source model assumes independent FIFO ports; candidate performance remains conditional on its unvalidated physical costs."],
    ))


if __name__ == "__main__":
    main()

"""Enumerate charged schedules keyed by operator support, not shape alone."""

import argparse
from itertools import product
import json
from pathlib import Path
import resource

from experiment_evidence import save_report, source_provenance
from joint_raw_winograd import Policy, Shape, audit_weight_trace, weight_contract
from supported_operator_contracts import bind
from supported_winograd_schedules import MODES, frontier

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "probe_supported_winograd_schedules.py",
    "supported_winograd_schedules.py",
    "supported_operator_contracts.py",
    "joint_raw_winograd.py",
    "joint_producer_winograd.py",
    "raw_winograd_retention.py",
    "operand_replacement.py",
    "archive_selective_reference_evidence.py",
    "archive_statistics.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-schedules", type=Path, required=True)
    parser.add_argument("--support-report", type=Path, required=True)
    parser.add_argument("--column-proof", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    linked = bind(ROOT, args.raw_schedules, args.support_report, args.column_proof)
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        **linked,
        profiles=[],
        limitations=[
            "Metadata-only schedules for the same pinned24operator scope. No new tensor inference, final-network quality, target clocks or physical energy is measured.",
            "Semantic support is bound to the archived recognizer/mask and frozen zero-source fingerprints for BOTH raw and producer paths. Shape alone is never used to infer support. This is not a new sparsity mechanism.",
            "Declared masks omit inactive weight programming/fetches and array products, but all16 coordinate retirements and FP32 inverse operations remain paid. Synthetic zero FP32 payload is a SUBSET of total retirement bytes, not another mandatory memory copy.",
            "Eager frontends retain all preparation. Declared-zero-elision profiles additionally model dead coordinate preparation suppression; this is a conditional ISA/control variant, not another executed numerical implementation or pipeline witness.",
            "Known support applies equally to both representations. Dense dynamic digit activity is bounded0..2 for producer and0..1 for raw after known inactive planes; sampled HIGH fractions are not extrapolated.",
            "All source/code/header/common/return/scratch/column/weight/directory/control buffers share2MiB ARG; sixFP32 result planes plus retired vector/pair/control share2MiB RES. No free extra source cache is added.",
            "Support mask uses2bytes within the reserved4096byte frontend control region. Physical instruction packing, zero synthesis, producer writer and bank service are not implemented by this inventory.",
            "Raw I8 column writes/reads and producer I16 first-stage writes/reads are explicit logical action roles. A raw column read supplies the padded LHS link: charge one SRAM read plus its wire delivery, not two SRAM reads. Logical value uses include virtual zeros and are not compulsory physical transfers.",
            "Frontiers are pruned within a fixed mode/policy/support by the established nine axes; additional mode-specific intermediate counts are constant within each such profile. No cross-mode energy price or optimum is assumed.",
            "Raw post-transform8 and producer pre-transformPOT8 have different numerical contracts. Exact producer stream/column equivalence is bound by the executed proof; cross-representation task-quality comparisons remain separate.",
            "Source lifetime/fused arrival versus separate prepass, compact C tails and live weight-program modes retain the earlier conditional assumptions. Local fit does not prove complete64MiB graph residency.",
        ]
    )
    save_report(output / "report.json", report)
    for key, contract in linked["contracts"].items():
        shape = Shape(**contract["shape"])
        mask = contract["active_planes"]
        for mode in MODES:
            producer = mode.startswith("producer-")
            for source, loop, weights, line, padded, elide in product(
                ("retained", "stripe"),
                ("cohort", "panel"),
                ("padded", "compact-expanded", "live"),
                (0, 131072),
                (False, True) if producer else (False,),
                (False, True) if sum(mask) < 16 else (False,),
            ):
                policy = Policy(
                    source=source,
                    frontend="column" if mode == "raw-column" else "stream",
                    loop=loop,
                    weights=weights,
                    cache="mru",
                )
                profile = frontier(
                    shape,
                    policy,
                    mode,
                    active_planes=mask,
                    padded_source=padded,
                    line_bytes=line,
                    elide_inactive_frontend=elide,
                )
                assert profile["frontier"]
                bank = weight_contract(shape, policy)
                for row in profile["frontier"]:
                    row["weight_replay"] = audit_weight_trace(row, policy, bank)
                profile.update(contract_key=key, weight_contract=bank)
                report["profiles"].append(profile)
        save_report(output / "report.json", report)
        print(
            json.dumps(
                dict(
                    contract=key,
                    active_planes=sum(mask),
                    profiles_so_far=len(report["profiles"]),
                )
            ),
            flush=True,
        )
    report.update(
        status="complete",
        profiles_checked=len(report["profiles"]),
        frontier_points=sum(len(p["frontier"]) for p in report["profiles"]),
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    assert report["profiles_checked"] == 2016
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()

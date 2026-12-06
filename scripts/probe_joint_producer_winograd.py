"""Price producer-coded source against the existing stronger raw schedules.

Metadata-only continuation after the executed48-operator composition gate.
All bounded frontiers retain explicit source ingress and dense two-digit bounds;
no sampled mask fraction is extrapolated to a complete generated image.
"""

import argparse
from itertools import product
import json
from pathlib import Path
import resource

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from joint_producer_winograd import Policy, Shape, frontier
from joint_raw_winograd import audit_weight_trace, weight_contract


ROOT = Path(__file__).resolve().parents[1]


def verify_composition(proof):
    if not (
        proof["status"] == "complete"
        and proof["full_48_operator_coverage"]
        and len(proof["operators"]) == proof["selected_operators"] == 48
    ):
        raise ValueError("complete48-operator composed arithmetic evidence required")
    assert proof["experiments"]["dirty"] is False
    assert proof["output_values_checked"] == sum(
        o["output_values_checked"] for o in proof["operators"]
    )
    for operator in proof["operators"]:
        for panel in operator["panels"]:
            m, n = panel["windows"], panel["outputs"]
            assert panel["six_plane_result_bytes"] == 6 * m * n * 4
            assert panel["paired_partial_bytes"] == 4 * n <= 512
            assert panel["padded_retired_interface_vector_bytes"] == 512
            assert panel["source_common_header_bytes"] == 2 * m
            assert panel["required_async_exponent_fifo_bytes"] == 2 * m
            assert panel["required_async_presence_fifo_bytes"] == (m + 3) // 4
    # This gate verifies linkage/coverage and the declared state, not a new
    # numerical proof or a physical latency/bank-throughput implementation.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-schedules", type=Path, required=True)
    parser.add_argument("--composition-proof", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "joint_producer_winograd.py",
            "joint_raw_winograd.py",
            "raw_winograd_retention.py",
            "operand_replacement.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    raw = json.loads(args.raw_schedules.read_text())
    proof = json.loads(args.composition_proof.read_text())
    assert raw["status"] == "complete"
    verify_composition(proof)
    assert raw["captured_shapes"]["sha256"] == proof["work_report_sha256"]
    shapes = {}
    for profile in raw["profiles"]:
        shapes[profile["shape_key"]] = Shape(**profile["shape"])
    assert len(shapes) == 8
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        raw_schedules=str(args.raw_schedules.resolve().relative_to(ROOT)),
        raw_schedules_sha256=digest(args.raw_schedules),
        composition_proof=str(args.composition_proof.resolve().relative_to(ROOT)),
        composition_proof_sha256=digest(args.composition_proof),
        profiles=[],
        limitations=[
            "Same captured full-layer shapes, not a new activation or whole-network quality experiment. Composition evidence links old integer/FP32 leaves; metadata verification is not another arithmetic proof.",
            "Producer source uses symmetric pixel128 codes and INT16 exponents. Padded128 source storage matches numerical grid padding; compact-live source storage requires writer packing/zero supply, not confirmed physical support.",
            "MRU cyclic equal-size read-only cache model is inherited from the strong raw control. Both source orders, weight layouts, and im2col placements retain explicit shared2MiB argument and2MiB result arenas.",
            "Six retained result planes plus one pair register and one padded retired vector are charged. Source common headers, async exponent/mask FIFO bounds, scratch, LHS staging, weights/scales/directory and controls are also charged. Async service/backpressure is not proved.",
            "All current-window header statistics and transform/normalization work are repeated for each output panel under the declared loop; no unallocated all-K header cache or materialized-T cache is assumed.",
            "Global digit issue counts remain a0..2-per-coordinate bound. Old sampled masks are not representative full-image sparsity. Both output vectors and both MAC passes remain charged in the dense maximum.",
            "Fused-arrival source writing and BF16-read/encoded-write prepass are separate conditional scenarios. Live encoding, producer layout/fanout and quantizer service are unpaid; a legal direct/bypass producer may avoid either backing store. Neither scenario establishes full64MiB graph residency.",
            "Source-value accesses are logical operand uses, not SRAM words. Range/OR/CTZ/alignment/split/header scans, metadata broadcasts and transforms have different widths from raw FP32 preparation. Extra decoder/codec queues and actual bank service require implementation.",
            "Counts preserve source/backing weights/array programming distinctions. Fixed output remains128FP32 scalars; no CPU/GPU runtime is interpreted as accelerator cycles or energy. INT8 receiver mode remains proposed.",
        ],
    )
    for key, shape in shapes.items():
        for source, loop, weights, padded, line in product(
            ("retained", "stripe"),
            ("cohort", "panel"),
            ("padded", "compact-expanded", "live"),
            (False, True),
            (0, 131072),
        ):
            policy = Policy(
                source=source,
                frontend="stream",
                loop=loop,
                weights=weights,
                cache="mru",
            )
            profile = frontier(shape, policy, padded_source=padded, line_bytes=line)
            assert profile["frontier"]
            bank = weight_contract(shape, policy)
            for row in profile["frontier"]:
                row["weight_replay"] = audit_weight_trace(row, policy, bank)
            profile.update(
                shape_key=key,
                representation="producer-pixel128-exact-digits",
                weight_contract=bank,
            )
            report["profiles"].append(profile)
        save_report(output / "report.json", report)
        print(
            f"shape {key}:48 producer profiles with explicit cache traces", flush=True
        )
    report.update(
        status="complete",
        unique_shapes=len(shapes),
        profiles_checked=len(report["profiles"]),
        frontier_points=sum(len(p["frontier"]) for p in report["profiles"]),
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()

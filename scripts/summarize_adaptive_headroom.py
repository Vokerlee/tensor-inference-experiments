"""Project independently audited source rows onto frozen dense W8 panels.

Sparse HIGH correction counts are a service opportunity, not an implemented
vector kernel. Its RHS reads and padded vector work are explicit.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = (1, 2, 4, 8)


def correction_counts(vectors, high, maxima, mask, panels):
    eligible = mask[None]
    matrix = int(vectors[mask].sum()) * panels
    result = []
    for threshold in THRESHOLDS:
        sparse = eligible & (high > 0) & (high <= threshold)
        removed = int(np.count_nonzero(sparse)) * panels
        steps = int(high[sparse].sum()) * panels
        result.append(
            dict(
                threshold=threshold,
                original_matrix_vectors=matrix,
                removed_high_matrix_vectors=removed,
                remaining_matrix_vectors=matrix - removed,
                padded_vector_correction_steps=steps,
                rhs_row_read_bytes=128 * steps,
                removed_array_operand_and_result_bytes=768 * removed,
                padded_scalar_integer_multiply_adds=128 * steps,
                maximum_correction_coefficient=int(maxima[sparse].max(initial=0)),
            )
        )
    return result


def selections(arrays, record, panels):
    shape = arrays["source_energy"].shape
    row, group = np.indices(shape)
    all_live = np.ones(shape, bool)
    for h in range(7):
        yield dict(
            key=f"fixed-h{h}",
            eligible_windows=int(all_live.size),
            fallback_windows=0,
            source_energy=float(arrays["source_energy"].sum()),
            source_sse=float(arrays["source_sse"][h].sum()),
            same_eligible_h6_vectors=int(arrays["digit_vectors"][6].sum()) * panels,
            matrix_vectors=int(arrays["digit_vectors"][h].sum()) * panels,
            sparse_high=correction_counts(
                arrays["digit_vectors"][h],
                arrays["high_nonzeros"][h],
                arrays["high_maxima"][h],
                all_live,
                panels,
            ),
        )
    for m, mode in enumerate(("compact", "wide-taps", "exponent-only")):
        for t, denominator in enumerate((200, 100, 50, 25)):
            choice = arrays["choices"][m, t]
            live = choice >= 0
            sse = arrays["source_sse"][choice.clip(0), row, group]
            vector = arrays["digit_vectors"][choice.clip(0), row, group]
            high = arrays["high_nonzeros"][
                choice.clip(0)[None],
                np.arange(16)[:, None, None],
                row[None],
                group[None],
            ]
            maxima = arrays["high_maxima"][
                choice.clip(0)[None],
                np.arange(16)[:, None, None],
                row[None],
                group[None],
            ]
            yield dict(
                key=f"{mode}-1over{denominator}",
                eligible_windows=int(live.sum()),
                fallback_windows=int((~live).sum()),
                source_energy=float(arrays["source_energy"][live].sum()),
                source_sse=float(np.where(live, sse, 0).sum()),
                same_eligible_h6_vectors=int(arrays["digit_vectors"][6][live].sum())
                * panels,
                matrix_vectors=int(vector[live].sum()) * panels,
                sparse_high=correction_counts(vector, high, maxima, live, panels),
            )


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
    assert source["status"] == audit["status"] == "complete"
    assert audit["source_report_sha256"] == digest(args.source)
    parent_path = ROOT / source["source_report"]
    assert digest(parent_path) == source["source_report_sha256"]
    parent = json.loads(parent_path.read_text())
    report = dict(
        status="complete",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        audit_report=str(args.audit.resolve().relative_to(ROOT)),
        audit_report_sha256=digest(args.audit),
        operators=[],
        captures=[],
        limitations=[
            "Same sampled old SANA source windows; no network output, held-out generalization or target timing/energy claim.",
            "Every frozen W8 panel is proven nonempty by its historical prepared-bank ledger; no weights or dot products are loaded here.",
            "Adaptive counts include eligible windows only. Original-BF16 fallback work is excluded, never treated as free.",
            "Sparse correction is hypothetical: 128-lane scalar-times-vector adds, 128B W8 row reads, index/queue/state and VPU scheduling still need implementation.",
            "Removed array bytes and added RHS row bytes are different edges, not directly subtractable energy; correction must merge into the live partial before scale retirement.",
            "Counts do not establish novelty. Mixed-precision outlier paths and sparse Winograd have substantial prior art.",
        ],
    )
    for old, current, checked in zip(
        parent["operators"], source["operators"], audit["operators"], strict=True
    ):
        identity = (current["capture"], current["layer"])
        assert (
            identity
            == (old["capture"], old["layer"])
            == (checked["capture"], checked["layer"])
            and checked["passed"]
        )
        groups = next(c for c in old["cases"] if c["key"] == "exact-producer-trim")[
            "groups"
        ]
        panels = (groups[0]["weight_codes"]["shape"][-1] + 127) // 128
        assert all(
            g["prepared_digit_bank_bytes"] == 16 * panels * 32768 for g in groups
        )
        path = ROOT / current["arrays"]
        assert digest(path) == current["arrays_sha256"]
        with np.load(path, allow_pickle=False) as archive:
            arrays = {k: archive[k] for k in archive.files}
        h6 = int(arrays["digit_vectors"][6].sum()) * panels
        assert h6 == sum(g["issued_vectors"] for g in groups)
        report["operators"].append(
            dict(
                capture=identity[0],
                layer=identity[1],
                output_panels=panels,
                old_h6_matrix_vectors=h6,
                all_prepared_weight_panels_nonempty=True,
                cases=list(selections(arrays, current, panels)),
            )
        )
    for capture in (0, 1):
        operators = [o for o in report["operators"] if o["capture"] == capture]
        cases = []
        for index in range(19):
            rows = [o["cases"][index] for o in operators]
            result = dict(key=rows[0]["key"])
            for key in (
                "eligible_windows",
                "fallback_windows",
                "source_energy",
                "source_sse",
                "same_eligible_h6_vectors",
                "matrix_vectors",
            ):
                result[key] = sum(r[key] for r in rows)
            result["source_relative_l2"] = (
                float(np.sqrt(result["source_sse"] / result["source_energy"]))
                if result["source_energy"]
                else 0
            )
            result["sparse_high"] = []
            for t, threshold in enumerate(THRESHOLDS):
                sparse = [r["sparse_high"][t] for r in rows]
                reduced = dict(threshold=threshold)
                for key in sparse[0]:
                    if key not in ("threshold", "maximum_correction_coefficient"):
                        reduced[key] = sum(r[key] for r in sparse)
                reduced["maximum_correction_coefficient"] = max(
                    r["maximum_correction_coefficient"] for r in sparse
                )
                result["sparse_high"].append(reduced)
            cases.append(result)
        report["captures"].append(dict(capture=capture, cases=cases))
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()

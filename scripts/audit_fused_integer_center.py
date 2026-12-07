"""Check that center fusion changes only its declared vector/scalar costs.

No numerical receiver is imported. Compare every frozen output/grid identity,
all old action counters, and complete trajectory metrics against pre-fusion
evidence. This audits the recorded executions, not a physical energy model.
"""

import argparse
import json
from pathlib import Path

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ADDITIONS = {
    "integer_center_scalar_updates",
    "fused_center_reference_payload_bytes",
}
PRODUCT_ADDITIONS = {
    "fused_integer_center_products",
    "fused_complement_rows",
    "existing_affine_center_vector_uses",
}
HOST_DIAGNOSTICS = {"host_sparse_gather_batches"}
REPLACED = {"complement_restore_vector_adds", "complement_sumw_vector_uses"}


def compare_work(before, after):
    assert after["integer_center_fusion_requested"]
    assert {k: v for k, v in before.items() if k not in ("sources", "products")} == {
        k: v
        for k, v in after.items()
        if k not in ("sources", "products", "integer_center_fusion_requested")
    }
    old, new = before["sources"], after["sources"]
    assert set(new) - set(old) <= SOURCE_ADDITIONS
    assert all(new[k] == v for k, v in old.items())
    source_updates = new.get("integer_center_scalar_updates", 0)
    source_bytes = new.get("fused_center_reference_payload_bytes", 0)
    old, new = before["products"], after["products"]
    # The historical frozen runs precede the already-merged gather batching
    # instrumentation. This host diagnostic is not a new fusion benefit or a
    # target action count. Full trajectory parents already contain the field.
    assert set(new) - set(old) <= PRODUCT_ADDITIONS | HOST_DIAGNOSTICS
    if "host_sparse_gather_batches" not in old:
        assert 0 <= new["host_sparse_gather_batches"] <= old["sparse_high_rows"]
    assert all(new[k] == v for k, v in old.items() if k not in REPLACED)
    fused = new.get("fused_complement_rows", 0)
    assert fused in (0, old["complement_high_rows"])
    for k in REPLACED:
        assert old[k] - new[k] == fused
    assert source_updates <= fused
    return dict(
        contexts=before["sources"]["contexts"],
        source_rows=before["sources"]["rows"],
        source_center_updates=source_updates,
        reference_center_bytes_total=source_bytes,
        saved_complement_adds=fused,
        saved_additional_sumw_vector_uses=fused,
        low_array_vectors=old["logical_low_array_vectors"],
        high_array_vectors=old["logical_high_array_vectors"],
        sparse_weight_row_reads=old["sparse_weight_row_reads"],
        ordinary_affine_center_vectors=old["rows"],
        fused_context_affine_center_vectors=new.get(
            "existing_affine_center_vector_uses", 0
        ),
        new_host_gather_batch_diagnostic=(
            new["host_sparse_gather_batches"]
            if "host_sparse_gather_batches" not in old
            else 0
        ),
    )


def aggregate(total, key, counts):
    row = total.setdefault(key, {})
    for k, v in counts.items():
        row[k] = row.get(k, 0) + v


def read(path):
    data = json.loads(path.read_text())
    assert data["status"] == "complete"
    return data


def frozen(before, after):
    assert before["network"] == after["network"]
    assert after["integer_center_fusion_requested"]
    assert (
        len(before["calls"])
        == len(after["calls"])
        == (56 if before["network"] == "sana" else 12)
    )
    total = {}
    values = 0
    for old, new in zip(before["calls"], after["calls"], strict=True):
        assert {k: v for k, v in old.items() if k != "outputs"} == {
            k: v for k, v in new.items() if k != "outputs"
        }
        assert len(old["outputs"]) == len(new["outputs"]) == 12
        for a, b in zip(old["outputs"], new["outputs"], strict=True):
            assert {k: v for k, v in a.items() if k != "receiver_work"} == {
                k: v for k, v in b.items() if k != "receiver_work"
            }
            aggregate(
                total,
                f"{a['mode']}/limit{a['limit']}",
                compare_work(a["receiver_work"], b["receiver_work"]),
            )
            values += int(a["fp32_identity"]["shape"][0]) * int(
                a["fp32_identity"]["shape"][1]
            )
    return dict(
        calls=len(before["calls"]),
        projection_outputs=12 * len(before["calls"]),
        fp32_words_checked=values,
        controls=total,
    )


def trajectory(before, after):
    assert after["integer_center_fusion_requested"]
    for key in (
        "settings",
        "native_sample_gates",
        "native_final_identity",
        "native_prediction_identities",
        "native_step_identities",
        "native_matches_historical_bytes",
        "native_repeat_matches_bytes",
    ):
        assert before[key] == after[key], key
    result = {}
    for new in after["variants"]:
        old = next(v for v in before["variants"] if v["mode"] == new["mode"])
        assert {k: v for k, v in old.items() if k != "calls"} == {
            k: v for k, v in new.items() if k != "calls"
        }
        assert len(old["calls"]) == len(new["calls"]) == 56
        totals = {}
        for a, b in zip(old["calls"], new["calls"], strict=True):
            assert {k: v for k, v in a.items() if k != "receiver_work"} == {
                k: v for k, v in b.items() if k != "receiver_work"
            }
            aggregate(
                totals,
                new["mode"],
                compare_work(a["receiver_work"], b["receiver_work"]),
            )
        result.update(totals)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--before", type=Path, nargs="+", required=True)
    p.add_argument("--after", type=Path, nargs="+", required=True)
    p.add_argument("--trajectory-before", type=Path, required=True)
    p.add_argument("--trajectory-after", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    assert len(a.before) == len(a.after) == 2
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "array_evidence_audit.py", "experiment_evidence.py")
    )
    report = dict(
        status="complete",
        **provenance,
        inputs=[],
        networks={},
        full_trajectory=None,
        limitations=[
            "Matched recorded identities/counters, not an independent synthesis, complete memory schedule or energy measurement.",
            "Center reference bytes are summed allocations across source contexts, not simultaneous residency.",
            "Ordinary affine-center correction remains; only additional complement restoration is removed. Floating-offset mean modes remain unfused.",
            "Historical frozen parents predate existing host-gather batch instrumentation; its new diagnostic is retained, not attributed to fusion or target hardware.",
        ],
    )
    for old, new in zip(a.before, a.after, strict=True):
        before, after = read(old), read(new)
        report["networks"][before["network"]] = frozen(before, after)
        report["inputs"].append(
            dict(before_sha256=digest(old), after_sha256=digest(new))
        )
    report["full_trajectory"] = trajectory(
        read(a.trajectory_before), read(a.trajectory_after)
    )
    report["trajectory_inputs"] = dict(
        before_sha256=digest(a.trajectory_before),
        after_sha256=digest(a.trajectory_after),
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    save_report(a.output, report)
    print(
        json.dumps(
            dict(
                networks={
                    k: (v["calls"], v["fp32_words_checked"])
                    for k, v in report["networks"].items()
                },
                full=report["full_trajectory"],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

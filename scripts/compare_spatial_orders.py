"""Join saved task quality, concrete source bytes and ordering work by input set.

No inference or policy selection. Packet bytes are inventories from every saved
mode, not a packed model replay, target traffic measurement or energy estimate.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from profile_spatial_source_packets import dense_stream_bytes, price_call


ROOT = Path(__file__).resolve().parents[1]
JOINT_WORK = (
    "source_price_evaluations",
    "source_mode_score_comparisons",
    "source_mode_score_adds",
    "source_mode_error_shifts",
    "source_mode_cost_shifts",
    "source_budget_reduce_adds",
    "source_boundary_admissions",
)


def open_arrays(row):
    path = (ROOT / row["arrays"]).resolve()
    path.relative_to(ROOT)
    assert digest(path) == row["arrays_sha256"]
    return np.load(path, allow_pickle=False)


def summarize(path, *, reference=False):
    path = path.resolve()
    path.relative_to(ROOT)
    report = json.loads(path.read_text())
    assert report["status"] == "complete" and report["native_after_matches_bytes"]
    assert report["settings"]["product_oracle"] == "cpu-int8"
    hashes = [row["sha256"] for row in report["dataset"]["manifest"]]
    identity = hashlib.sha256(json.dumps(hashes).encode()).hexdigest()
    rows = []
    for case in report["cases"]:
        name = case["case"]
        if reference and name not in ("native", "pot5", "pot6", "pot7", "pot8"):
            continue
        allocator = (
            report["settings"].get("energy_allocator", "admission")
            if "energy-t" in name
            else "none"
        )
        penalty = (
            report["settings"].get("row_penalty_bytes", 0)
            if allocator == "joint"
            else 0
        )
        packet_bytes = comparisons = key_tags = leading = adds = issues = admissions = 0
        with open_arrays(case) as data:
            labels, logits = data["labels"], data["logits"]
            prediction = logits.argmax(axis=1)
            assert len(labels) == len(hashes) and np.isfinite(logits).all()
            assert (
                int(np.count_nonzero(prediction == labels))
                == case["metrics"]["top1_correct"]
            )
            for call in case["calls"]:
                h, w, k, n = call["shape"]
                panels = (n + 127) // 128
                issues += call["retained_rows"] * ((k + 255) // 256) * panels
                comparisons += call.get("source_order_comparators", 0)
                key_tags += call.get("source_order_comparators", 0) * (
                    call.get("source_order_key_bits", 0)
                    + call.get("source_order_tag_bits", 0)
                )
                leading += call.get("source_order_leading_bit_values", 0)
                if "energy-t" in name:
                    widths = data[call["trace_prefix"] + "-widths"]
                    packet_bytes += price_call(
                        call, widths, report["settings"]["tile_size"]
                    )["packed_source_bytes"]
                    adds += (call["compiled_inverse_adds"] // n) * panels
                    admissions += widths.size - (
                        0 if name.startswith("identity") else len(widths)
                    )
                elif name.startswith("pot"):
                    packet_bytes += dense_stream_bytes(h * w, k, int(name[-1]))
        rows.append(
            dict(
                input_set=identity,
                samples=len(hashes),
                case=name,
                allocator=allocator,
                row_penalty_bytes=penalty,
                order=(
                    report["settings"].get("drop_order", "fixed")
                    if "energy-t" in name
                    else "-"
                ),
                correct=case["metrics"]["top1_correct"],
                native_agreement=case["metrics"]["top1_reference_agreement"],
                logit_relative_l2=case["metrics"]["logit_relative_l2"],
                whole_mac_skip=case["whole_model_mathematical_mac_skip_fraction"],
                logical_code_bytes=(
                    case["totals"]["logical_code_bytes"] if name != "native" else None
                ),
                packed_cached_source_bytes=packet_bytes if name != "native" else None,
                matrix_vector_issues=issues,
                inverse_vector_adds=adds,
                source_comparators=comparisons,
                source_key_tag_bit_inventory=key_tags,
                source_leading_bit_values=leading,
                source_admission_attempts=admissions,
                predictions=prediction.tolist(),
                labels=labels.tolist(),
                logits_identity=case["logits_identity"],
                **{
                    key: sum(call.get(key, 0) for call in case["calls"])
                    for key in JOINT_WORK
                },
            )
        )
    return report, identity, hashes, rows


def compare(paths, reference):
    rows, groups, parents = {}, {}, []
    weight_identity = geometry = preprocessing = None
    for path, is_reference in [*((p, False) for p in paths), (reference, True)]:
        report, identity, hashes, cases = summarize(path, reference=is_reference)
        if weight_identity is None:
            weight_identity, geometry, preprocessing = (
                report["weights"],
                report["geometry"],
                report["dataset"]["preprocessing"],
            )
        assert report["weights"] == weight_identity and report["geometry"] == geometry
        assert report["dataset"]["preprocessing"] == preprocessing
        groups.setdefault(identity, dict(samples=len(hashes), input_hashes=hashes))
        parents.append(
            dict(
                report=str(path.resolve().relative_to(ROOT)),
                sha256=digest(path),
                source=report["experiments"]["commit"],
                pot_reference=is_reference,
            )
        )
        for case in cases:
            key = (
                identity,
                case["case"],
                case["order"],
                case["allocator"],
                case["row_penalty_bytes"],
            )
            if key in rows:
                assert rows[key] == case, key
            else:
                rows[key] = case
    output = list(rows.values())
    for row in output:
        for bits in (6, 5):
            baseline = rows.get((row["input_set"], f"pot{bits}", "-", "none", 0))
            if baseline is None:
                assert bits != 6, "matched direct POT6 required for every input set"
                continue
            a, b, labels = (
                np.array(row["predictions"]),
                np.array(baseline["predictions"]),
                np.array(row["labels"]),
            )
            np.testing.assert_array_equal(labels, baseline["labels"])
            row.update(
                {
                    f"pot{bits}_agreement": int(np.count_nonzero(a == b)),
                    f"correct_gained_vs_pot{bits}": int(
                        np.count_nonzero((a == labels) & (b != labels))
                    ),
                    f"correct_lost_vs_pot{bits}": int(
                        np.count_nonzero((a != labels) & (b == labels))
                    ),
                }
            )
    overlaps = [
        dict(
            first=a,
            second=b,
            shared_inputs=len(
                set(groups[a]["input_hashes"]) & set(groups[b]["input_hashes"])
            ),
        )
        for i, a in enumerate(groups)
        for b in list(groups)[i + 1 :]
    ]
    return dict(
        parents=parents, input_sets=groups, input_overlaps=overlaps, rows=output
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--campaign",
        type=Path,
        nargs="+",
        required=True,
        help="Complete model report.json paths",
    )
    parser.add_argument("--pot-reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "profile_spatial_source_packets.py",
            "spatial_source_packet.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    comparison = compare(args.campaign, args.pot_reference)
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    columns = [
        key
        for key in comparison["rows"][0]
        if key not in ("predictions", "labels", "logits_identity")
    ]
    table = args.output / "table.csv"
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(comparison["rows"])
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            **comparison,
            table=str(table.relative_to(ROOT)),
            table_sha256=digest(table),
            limitations=[
                "Saved mode/geometry source inventories, not a packed full-network execution or target traffic/energy measurement",
                "Disjointness is checked for listed input sets; these images are not claimed unseen by all earlier research",
                "Task counts on these subsets do not prove population noninferiority, energy advantage or novelty",
            ],
        ),
    )
    print(
        len(comparison["rows"]),
        "matched quality/cost rows; overlaps",
        comparison["input_overlaps"],
        flush=True,
    )


if __name__ == "__main__":
    main()

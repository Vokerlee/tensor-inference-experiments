"""Independent current-header/counter audit for complete decoder experiments.

No selector, quantizer, decoder or product provider is imported. This verifies
decisions and counts, not numerical outputs from fingerprints alone. Exact
routing Hamming differences are distinguished from net shared-group counts.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance

ROOT = Path(__file__).resolve().parents[1]


def group_check(record, mode, axis, counterfactual=False):
    shape = record["source_identity"]["shape"]
    steps = np.asarray(record["baseline_steps"], np.float32).reshape(4, 4, shape[1])
    active = np.asarray(record["source_active"], bool).reshape(steps.shape)
    if axis == "column":
        steps, active = steps.swapaxes(0, 1), active.swapaxes(0, 1)
    common = np.where(active, steps, 0).max(1)
    common = np.where(common > 0, common, np.float32(1))
    least = np.where(active, steps, np.float32(np.inf)).min(1)
    early = active.sum(1)
    late = active[:, :3].any(1).astype(int) + active[:, 1:].any(1)
    natural = np.zeros((4, shape[1]), bool)
    if mode.startswith("range"):
        natural = (late < early) & (
            common.astype(np.float64) <= float(mode[5:]) * least.astype(np.float64)
        )
    elif mode == "axis-late":
        natural[:] = True
    elif mode.startswith("fixed"):
        natural[int(mode[-1])] = True
    saved = np.asarray(record.get("natural_admitted", record["admitted"]), bool)
    flags = np.asarray(record["admitted"], bool)
    if not np.array_equal(natural, saved) or (
        not counterfactual and not np.array_equal(natural, flags)
    ):
        raise ValueError("current range/support decision disagrees")
    if (
        int(flags.sum()) != record["shared_groups"]
        or flags.size != record["eligible_groups"]
    ):
        raise ValueError("shared group counter disagrees")
    changed = int(np.count_nonzero(flags != natural))
    if changed != record.get("counterfactual_mode_changes", 0):
        raise ValueError("counterfactual overwrite count disagrees")
    selected = (
        np.broadcast_to(common[:, None], steps.shape)
        if mode in ("axis-early", "axis-late")
        else np.where(flags[:, None], common[:, None], steps)
    )
    if axis == "column":
        selected = selected.swapaxes(0, 1)
    if array_identity(selected.reshape(16, shape[1])) != record["source_steps"]:
        raise ValueError("chosen source step identity disagrees")
    # This particular twelve-layer experiment has no zero source/weight rows;
    # do not silently extend its issued-vector proof to other support contracts.
    if not active.all():
        raise ValueError(
            "this counter audit requires the declared dense source support"
        )
    return dict(
        flags=flags,
        scale_vectors=int(np.where(flags, late, early).sum()),
        reusable=int((flags & (late == 2)).sum()),
        values=int(np.prod(shape)),
        overwrites=changed,
    )


def routing_difference(a, b):
    if a.keys() != b.keys():
        raise ValueError("routing coverage differs")
    on = off = 0
    layers = {}
    for key, x in a.items():
        y = b[key]
        added = int((~x & y).sum())
        removed = int((x & ~y).sum())
        on += added
        off += removed
        if added + removed:
            layers[key[0]] = layers.get(key[0], 0) + added + removed
    return dict(
        off_to_on=on,
        on_to_off=off,
        hamming=on + off,
        net_shared=on - off,
        by_layer=layers,
    )


def audit(path, reference):
    report = json.loads(path.read_text())
    if report["status"] != "complete":
        raise ValueError("complete decoder evidence required")
    headers = path.parent / report["headers"]
    if digest(headers) != report["headers_sha256"]:
        raise ValueError("header container changed")
    cases = {c["case"]: c for c in report["cases"]}
    totals = {}
    routes = {}
    with gzip.open(headers, "rt") as stream:
        for line in stream:
            record = json.loads(line)
            case = cases[record["case"]]
            call = next(c for c in case["calls"] if c["layer"] == record["layer"])
            channels = call["input_shape"][1]
            outputs = call["output_shape"][1]
            if outputs % 128:
                raise ValueError("complete N128 panels required")
            total = totals.setdefault(
                (record["case"], record["layer"]),
                dict(
                    issued=0,
                    calls=0,
                    source_muls=0,
                    retire_muls=0,
                    adds=0,
                    shared=0,
                    decisions=0,
                    values=0,
                    overwrites=0,
                ),
            )
            m = 4 * len(record["locations_yx"])
            g = len(record["groups"])
            if g != (channels + 255) // 256 or [
                x["channel_start"] for x in record["groups"]
            ] != list(range(0, channels, 256)):
                raise ValueError("K coverage differs")
            total["adds"] += (28 * g - 4) * m * outputs
            for item in record["groups"]:
                checked = group_check(
                    item,
                    case["mode"],
                    report["axis"],
                    case.get("counterfactual_routing", False),
                )
                key = (record["layer"], record["batch_start"], item["channel_start"])
                route = routes.setdefault(record["case"], {})
                if key in route:
                    raise ValueError("duplicate header group")
                route[key] = checked["flags"]
                total["issued"] += 16 * m * (outputs // 128)
                total["calls"] += 16 * (outputs // 128)
                total["source_muls"] += (
                    checked["scale_vectors"]
                    - (checked["reusable"] if case["precombine"] else 0)
                ) * outputs
                total["retire_muls"] += checked["scale_vectors"] * outputs
                total["shared"] += int(checked["flags"].sum())
                total["decisions"] += checked["flags"].size
                total["values"] += checked["values"]
                total["overwrites"] += checked["overwrites"]
    for (label, layer), total in totals.items():
        work = next(c for c in cases[label]["calls"] if c["layer"] == layer)["work"]
        for actual, expected in (
            ("issued_vectors", "issued"),
            ("software_integer_matmul_calls", "calls"),
            ("modeled_source_scale_multiplies", "source_muls"),
            ("modeled_weight_or_retirement_multiplies", "retire_muls"),
            ("modeled_eager_inverse_additions", "adds"),
            ("current_shared_groups", "shared"),
            ("current_decision_groups", "decisions"),
            ("current_range_values", "values"),
        ):
            if work[actual] != total[expected]:
                raise ValueError("layer action counter disagrees: " + actual)
        if work.get("counterfactual_mode_changes", 0) != total["overwrites"] or any(
            work[k]
            for k in (
                "zero_coordinate_rows",
                "zero_weight_coordinate_rows",
                "scale_exception_fallbacks",
            )
        ):
            raise ValueError("declared dense/finite action contract differs")
    comparisons = {}
    if "range2-sequential" in routes:
        for label in ("range2-combined", "range2-combined-fixed"):
            if label in routes:
                comparisons[label] = routing_difference(
                    routes["range2-sequential"], routes[label]
                )
    convs = reference["repeats"][0]["convolutions"]
    selected = sum(
        c["dense_macs"] for c in convs if c["layer"] in report["selected_layers"]
    )
    all_macs = sum(c["dense_macs"] for c in convs)
    return dict(
        status="complete",
        report_sha256=digest(path),
        verified_layers=len(totals),
        groups=sum(len(v) for v in routes.values()),
        routing=comparisons,
        scope=dict(
            selected_dense_3x3_macs=selected,
            all_dense_3x3_macs=all_macs,
            fraction=selected / all_macs,
            meaning="MAC coverage only among dense3x3 convolutions, not total decoder energy or full model compute",
        ),
        limitations=[
            "Independent header equations and action counts; numerical output tensors are not reconstructed from fingerprints.",
            "Net shared-group changes can hide opposing switches; Hamming distance is reported explicitly.",
            "Counterfactual routing is offline experimental isolation, not a deployable live policy; other source/quantization propagation remains active.",
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", nargs="+", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "experiment_evidence.py", "array_evidence_audit.py")
    )
    reference = json.loads(args.reference.read_text())
    results = {p.parent.name: audit(p, reference) for p in args.reports}
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(status="complete", **provenance, reports=results),
    )


if __name__ == "__main__":
    main()

"""Compare complete canonical headers and numerical identities, without a model.

Historical global-state evidence is read directly from its compressed capsule.
Only the selected layout and its named peak arrays may change. Current K/source
identities, layer trajectories, scalar work and all three fixed returns remain
required. Header fingerprints are offline proof instrumentation.
"""

import argparse
import hashlib
import json
from pathlib import Path

from array_evidence_audit import digest
from audit_coherent46_headers import audit
from experiment_evidence import save_report, source_provenance
from statistical_jsonl import lines

ROOT = Path(__file__).resolve().parents[1]
PEAK_CHANGES = {
    "peak_coordinate_accumulator_bytes",
    "peak_coordinate_owned_bytes",
    "peak_inverse_column_bytes",
    "peak_inverse_vertical_bytes",
    "peak_internal_result_workspace_bytes",
    "retained_plane_bytes",
}


def load(path):
    with lines(path) as stream:
        value = json.load(stream)
    if value["status"] != "complete":
        raise ValueError("complete statistical evidence required")
    return value


def header_fingerprints(path, label_key):
    report = load(path)
    attachment = path.parent / report["headers"]
    if digest(attachment) != report["headers_sha256"]:
        raise ValueError("header attachment changed")
    states, counts = {}, {}
    with lines(attachment) as stream:
        for line in stream:
            record = json.loads(line)
            label = record.pop(label_key)
            states.setdefault(label, hashlib.sha256()).update(
                (
                    json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
                ).encode()
            )
            counts[label] = counts.get(label, 0) + 1
    return {
        label: dict(records=counts[label], sha256=state.hexdigest())
        for label, state in states.items()
    }


def check_work(old, new):
    if {key: value for key, value in old.items() if key not in PEAK_CHANGES} != {
        key: value for key, value in new.items() if key not in PEAK_CHANGES
    }:
        raise ValueError("non-peak numerical/interface work changed")


def compare(
    frozen_path,
    current_path,
    baseline_path,
    *,
    candidate_prefix="coherent46-ordered-",
    frozen_prefix="ordered-",
):
    frozen, current, baseline = map(load, (frozen_path, current_path, baseline_path))
    for key in (
        "reference_sha256",
        "scope_sha256",
        "input_identity",
        "selected_layers",
        "native_repeats",
    ):
        if current[key] != baseline[key]:
            raise ValueError("matched current input/scope/reference required")
    if current["settings"] != {
        **baseline["settings"],
        "cases": current["settings"]["cases"],
    }:
        raise ValueError("matched execution settings required")
    current_audit = audit(current_path)
    frozen_hash = header_fingerprints(frozen_path, "method")
    current_hash = header_fingerprints(current_path, "case")
    baseline_hash = header_fingerprints(baseline_path, "case")
    result = []
    for fmt in ("fp32", "fp16", "bf16"):
        packed, ordered = "coherent46-packed-" + fmt, candidate_prefix + fmt
        before = next(case for case in baseline["cases"] if case["case"] == packed)
        after = next(case for case in current["cases"] if case["case"] == ordered)
        for key in ("output_identity", "vs_native", "tails"):
            if before[key] != after[key]:
                raise ValueError("complete decoder output/quality changed")
        if len(before["calls"]) != len(after["calls"]) or len(after["calls"]) != len(
            current["selected_layers"]
        ):
            raise ValueError("complete layer coverage required")
        for old, new in zip(before["calls"], after["calls"], strict=True):
            if {k: v for k, v in old.items() if k != "work"} != {
                k: v for k, v in new.items() if k != "work"
            }:
                raise ValueError("current layer trajectory changed")
            check_work(old["work"], new["work"])
        if baseline_hash[packed] != current_hash[ordered]:
            raise ValueError("complete current source/panel headers changed")
        if frozen_hash["packed-" + fmt] != frozen_hash[frozen_prefix + fmt]:
            raise ValueError("complete frozen source/panel headers changed")
        for operator in frozen["operators"]:
            old, new = (
                operator["cases"][prefix + fmt] for prefix in ("packed-", frozen_prefix)
            )
            for key in ("output_identity", "metrics", "per_region_sse"):
                if old[key] != new[key]:
                    raise ValueError("frozen output/quality changed")
            check_work(old["work"], new["work"])
        result.append(
            dict(
                format=fmt,
                current_layers=len(after["calls"]),
                frozen_operators=len(frozen["operators"]),
                current_headers=current_hash[ordered],
                frozen_headers=frozen_hash[frozen_prefix + fmt],
                output_identity=after["output_identity"],
                vs_native=after["vs_native"],
                current_words_layers_headers_and_work_exact=True,
                frozen_words_headers_and_work_exact=True,
            )
        )
    return dict(cases=result, independent_current_audit=current_audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frozen", "current", "baseline", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--rowwise-columns", action="store_true")
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "audit_coherent46_headers.py",
            "statistical_jsonl.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    result = compare(
        args.frozen,
        args.current,
        args.baseline,
        **(
            dict(candidate_prefix="coherent46-rowwise-", frozen_prefix="rowwise-")
            if args.rowwise_columns
            else {}
        ),
    )
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            **provenance,
            **result,
            inputs=[
                dict(path=str(path.resolve().relative_to(ROOT)), sha256=digest(path))
                for path in (args.frozen, args.current, args.baseline)
            ],
            limitations=[
                "Same old48 frozen operators and one current128px decoder crop; not independent media, task acceptance or population quality.",
                "Bit-identity and named-array inventories do not establish physical SRAM banks, throughput, energy or photonic integer exactness.",
            ],
        ),
    )


if __name__ == "__main__":
    main()

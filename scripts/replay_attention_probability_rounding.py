"""Replay preserved P/V controls at K64, K256 and whole-key scale boundaries.

No model execution. An independent sequential carry checks the prefix rounding;
existing products are replayed before changing grouping. This is a numerical
scope check, not a physical mapping or energy model.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest, scalar_metrics
from attention_probability_rounding import controls, encode
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]


def sequential_codes(p, scale):
    result = np.empty(p.shape, np.int32)
    for row in range(p.shape[0]):
        carry = 0.0
        for column in range(p.shape[1]):
            corrected = p[row, column] / scale[row, 0] + carry
            code = int(np.floor(corrected + 0.5))
            carry = corrected - code
            result[row, column] = code
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "attention_probability_rounding.py",
            "fp8_reference_audit.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    parent = json.loads(args.parent.read_text())
    if parent["status"] != "complete":
        raise ValueError("a complete P/V capture is required")
    rows, stored, verified_prefix_codes, replayed_products = [], {}, 0, 0
    for run in parent["runs"]:
        source = ROOT / run["arrays"]
        source.resolve().relative_to(ROOT)
        if digest(source) != run["arrays_sha256"]:
            raise ValueError("parent array digest changed")
        with np.load(source, allow_pickle=False) as arrays:
            for record in run["records"]:
                prefix = record["prefix"]
                p = arrays[prefix + "-p"].astype(np.float64)
                v = arrays[prefix + "-v"].astype(np.float64)
                for group in (64, 256, p.shape[1]):
                    outputs, masses = controls(p, v, group=group)
                    for start in range(0, p.shape[1], group):
                        pp = p[:, start : start + group]
                        code, scale = encode(pp, "prefix8")
                        independent = sequential_codes(pp, scale)
                        if not np.array_equal(code, independent):
                            raise ValueError("sequential prefix rounding differs")
                        verified_prefix_codes += code.size
                    for mode, output in outputs.items():
                        if group == 64:
                            np.testing.assert_array_equal(
                                output, arrays[prefix + "-" + mode]
                            )
                            replayed_products += 1
                        key = f"r{run['image_size']}-{prefix}-g{group}-{mode}"
                        stored[key] = output
                        rows.append(
                            dict(
                                image_size=run["image_size"],
                                prefix=prefix,
                                key_length=p.shape[1],
                                group=group,
                                mode=mode,
                                output_array=key,
                                against_native=scalar_metrics(
                                    output, outputs["native"]
                                ),
                                against_fixed_value8=scalar_metrics(
                                    output, outputs["value8"]
                                ),
                                source_mass=p.sum(axis=1).tolist(),
                                decoded_mass_error=masses.get(
                                    mode.removesuffix("-centered"), np.zeros(p.shape[0])
                                ).tolist(),
                            )
                        )
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "products.npz"
    np.savez_compressed(path, **stored)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            parent_report_sha256=digest(args.parent),
            parent_array_digests=[run["arrays_sha256"] for run in parent["runs"]],
            replayed_group64_products=replayed_products,
            sequentially_verified_prefix_codes=verified_prefix_codes,
            arrays=str(path.resolve().relative_to(ROOT)),
            arrays_sha256=digest(path),
            records=rows,
            limitations=[
                "Reuses one-image native trajectories and sampled queries; no new model cases",
                "K64 and K256 change both P and V scale grouping, so compare matched controls",
                "Whole-key grouping can require full-token statistics/storage before execution",
                "Different K64 scale products cannot share one K256 dot without alignment/rescaling",
                "Numerical products exclude scale/mean/carry/control memory and port costs",
                "FP8 replay uses the same previously checked table decoder; prefix has independent carry audit",
                "No final-network accuracy, physical speed, energy or novel-algorithm claim",
            ],
        ),
    )
    print(
        len(rows),
        "records;",
        replayed_products,
        "old products exact;",
        verified_prefix_codes,
        "prefix codes audited",
        flush=True,
    )


if __name__ == "__main__":
    main()

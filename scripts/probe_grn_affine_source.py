"""Compare current affine and strong symmetric source formats on native operands.

Only source error and its current-gain component are measured. No receiving
product, changed network, runtime error oracle or target energy is claimed.
Offsets and nonbinary scales are established baselines with explicit bytes.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from linear_pair_storage import linear_steps
from producer_affine_quant import encode, pack_codes, unpack_codes
from shared_zero_cohorts import quantize


ROOT = Path(__file__).resolve().parents[1]
CASES = (
    "pot-s4",
    "pot-s5",
    "pot-s6",
    "linear-s4",
    "linear-s5",
    "linear-s6",
    "pot-affine4-c128",
    "pot-affine4-c256",
    "linear-affine4-c128",
    "linear-affine4-c256",
)


def reconstruct(values, case):
    m, c = values.shape
    binary = case.startswith("pot-")
    if "affine" in case:
        cell = int(case.rsplit("c", 1)[1])
        encoded = encode(values, cell=cell, binary=binary)
        arrays = dict(
            payload=encoded.payload,
            scale_headers=encoded.headers,
            offsets=encoded.offsets,
        )
        return encoded.values(), encoded.codes(), arrays, encoded.payload_bytes
    bits = int(case[-1])
    padded = np.pad(values, ((0, 0), (0, (-c) % 256)))
    if binary:
        codes, headers = quantize(padded, bits)
        result = np.ldexp(
            codes.astype(np.float32).reshape(m, -1, 256), headers[..., None]
        ).reshape(m, -1)[:, :c]
    else:
        grouped = padded.reshape(m, -1, 256)
        headers = linear_steps(np.abs(grouped).max(-1), (1 << (bits - 1)) - 1)
        codes = np.rint(grouped / headers[..., None]).astype(np.int8).reshape(m, -1)
        assert np.max(np.abs(codes.astype(np.int16))) < 1 << (bits - 1)
        result = (
            codes.astype(np.float32).reshape(m, -1, 256) * headers[..., None]
        ).reshape(m, -1)[:, :c]
    codes = codes[:, :c].copy()
    payload = pack_codes(codes, bits)
    assert unpack_codes(payload, codes.shape, bits).tobytes() == codes.tobytes()
    arrays = dict(payload=payload, scale_headers=headers)
    return result, codes, arrays, sum(a.nbytes for a in arrays.values())


def errors(values, decoded, gain):
    original = values.astype(np.float64)
    delta = decoded.astype(np.float64) - original
    return dict(
        squared_error_by_row=np.square(delta).sum(-1),
        original_energy_by_row=np.square(original).sum(-1),
        gained_squared_error_by_row=np.square(delta * gain).sum(-1),
        gained_original_energy_by_row=np.square(original * gain).sum(-1),
        maximum_abs_error_by_row=np.max(np.abs(delta), axis=-1),
    )


def run(args):
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "producer_affine_quant.py",
            "linear_pair_storage.py",
            "shared_zero_cohorts.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    parent = json.loads(args.capture.read_text())
    assert (
        parent["status"] == "complete"
        and parent["native_hooked_unhooked_byte_identical"]
    )
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        scope=__doc__,
        **provenance,
        parent=dict(
            report=str(args.capture.resolve().relative_to(ROOT)),
            sha256=digest(args.capture),
        ),
        calls=[],
        limitations=[
            "Native local source values only; no changed-network or receiving-output claim",
            "Current gain weighting is a diagnostic fixed-statistic source component, not a downstream quality bound",
            "Affine inputs require runtime weight-group-sum corrections or explicit reconstruction",
            "Accurate reference range differences do not implement a cheap conservative hardware observer",
            "Packed bytes exclude alignment/banks, observer state and source-scale readiness buffers",
            "Narrow code widths are not a faster array, fewer issued vectors or measured energy saving",
        ],
    )
    save_report(args.output / "report.json", report)
    try:
        for index, row in enumerate(parent["calls"]):
            path = ROOT / row["arrays"]
            assert digest(path) == row["arrays_sha256"]
            with np.load(path, allow_pickle=False) as data:
                original = data["source"].copy()
                assert array_identity(original) == row["source_identity"]
                gain = (
                    (np.float32(1) + data["gamma"] * data["original_n"])
                    .reshape(-1)
                    .copy()
                )
            values = original.reshape(-1, original.shape[-1])
            cases = []
            for case in CASES:
                decoded, codes, arrays, size = reconstruct(values, case)
                arrays.update(errors(values, decoded, gain))
                target = args.output / f"call{index:02d}-{case}.npz"
                np.savez_compressed(target, **arrays)
                metrics = {
                    key: float(value.sum())
                    for key, value in arrays.items()
                    if key.endswith("_by_row") and key != "maximum_abs_error_by_row"
                }
                metrics["maximum_abs_error"] = float(
                    arrays["maximum_abs_error_by_row"].max()
                )
                cases.append(
                    dict(
                        case=case,
                        payload_bytes=size,
                        metrics=metrics,
                        code_identity=array_identity(codes),
                        decoded_identity=array_identity(decoded),
                        code_histogram=np.bincount(
                            codes.astype(np.int16).ravel() + 128, minlength=256
                        ).tolist(),
                        arrays=str(target.relative_to(ROOT)),
                        arrays_sha256=digest(target),
                    )
                )
            report["calls"].append(
                dict(
                    layer=row["layer"],
                    shape=row["shape"],
                    source_identity=row["source_identity"],
                    gain_identity=array_identity(gain),
                    cases=cases,
                )
            )
            save_report(args.output / "report.json", report)
            print(row["layer"], "ten source controls complete", flush=True)
        report.update(
            status="complete",
            process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        save_report(args.output / "report.json", report)
    except Exception as error:
        report.update(status="failed", failure=repr(error))
        save_report(args.output / "report.json", report)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

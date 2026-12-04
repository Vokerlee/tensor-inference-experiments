"""Independent integer-byte decode and late-quantizer audit of source storage.

Does not import the candidate codec, Torch, source probe or scale implementation.
Optional native capture binds decoded values to the original saved source rows.
"""

import argparse
from fractions import Fraction
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, digest
from campaign_source_audit import verify_source
from experiment_evidence import complete_report, save_report, source_provenance
from projection_observer_evidence import indexed_calls
from projection_probe_data import arrays

MAIN = Path(__file__).resolve().parents[1]


def require(value, message):
    if not value:
        raise ValueError(message)


def decode_reference(saved, shape):
    payload, headers = saved["payload"], saved["maxima"]
    offsets, tails = saved["tail_offsets"], saved["tails"]
    require(
        payload.dtype == np.uint8 and payload.shape == (*headers.shape, 44),
        "packed geometry differs",
    )
    require(
        headers.dtype == np.uint16
        and tuple(shape) == (headers.shape[0], headers.shape[1] * 32),
        "header geometry differs",
    )
    require(
        offsets.dtype == np.uint32
        and offsets.shape == (headers.size + 1,)
        and offsets[0] == 0
        and offsets[-1] == len(tails)
        and tails.dtype == np.uint16,
        "tail geometry differs",
    )
    source = np.zeros((headers.size, 32), dtype=np.uint16)
    compact = np.zeros_like(source)
    for cell, (packed, maximum) in enumerate(
        zip(payload.reshape(-1, 44), headers.ravel())
    ):
        base = max(int(maximum) - 1023, 0)
        position, end = int(offsets[cell]), int(offsets[cell + 1])
        require(position <= end <= len(tails), "tail interval differs")
        word = int.from_bytes(packed.tobytes(), "little")
        for lane in range(32):
            code = (word >> (11 * lane)) & 2047
            if code == 1024:
                require(position < end, "missing escape value")
                raw = int(tails[position])
                position += 1
                require(
                    raw != 0 and (raw & 32767) <= base,
                    "escape is outside discarded tail",
                )
                source[cell, lane] = raw
            else:
                rank = code & 1023
                magnitude = rank + base if rank else 0
                require(magnitude <= int(maximum), "dense magnitude exceeds header")
                raw = magnitude | ((code >> 10) << 15)
                source[cell, lane] = compact[cell, lane] = raw
        require(position == end, "unused tail values")
    require(
        np.array_equal((source & 32767).max(-1), headers.ravel()),
        "maximum not preserved",
    )
    require(np.all((source & 32767) < 0x7F80), "nonfinite source")
    original = (source.reshape(shape).astype(np.uint32) << 16).view(np.float32)
    restored = (compact.reshape(shape).astype(np.uint32) << 16).view(np.float32)
    return original, restored


@lru_cache(maxsize=None)
def step_for(maximum, fmt, width):
    if maximum == 0:
        return np.float32(1)
    ratio = Fraction(float(maximum)) / (2 ** (width - 1) - 1)
    if fmt == "linear":
        step = np.float32(float(ratio))
        if Fraction(float(step)) < ratio:
            step = np.nextafter(step, np.float32(np.inf))
    else:
        exponent = ratio.numerator.bit_length() - ratio.denominator.bit_length()
        while Fraction(2) ** exponent < ratio:
            exponent += 1
        if fmt == "pot":
            step = np.float32(2.0**exponent)
        elif fmt == "dyadic3":
            candidates = [
                Fraction(m, 8) * Fraction(2) ** e
                for e in (exponent - 1, exponent)
                for m in range(8, 16)
            ]
            step = np.float32(float(min(v for v in candidates if v >= ratio)))
        else:
            raise ValueError("unknown scale format")
    require(
        np.isfinite(step) and step >= np.finfo(np.float32).tiny,
        "unsupported scale domain",
    )
    return step


def run(args):
    evidence = complete_report(args.evidence)
    verify_source(evidence, MAIN)
    require(
        evidence["settings"]
        == {
            "source_cell": 32,
            "receiving_group": 256,
            "widths": list(range(2, 9)),
            "formats": ["pot", "dyadic3", "linear"],
        },
        "policy contract differs",
    )
    calls = indexed_calls(evidence)
    native = None
    if args.capture is not None:
        capture = complete_report(args.capture)
        require(
            evidence["capture_report_sha256"] == digest(args.capture / "report.json"),
            "native capture differs",
        )
        native = indexed_calls(capture)
        require(set(native) == set(calls), "native call coverage differs")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "scope": __doc__,
        **source_provenance(
            MAIN,
            (
                "audit_ltx_source_storage.py",
                "array_evidence_audit.py",
                "campaign_source_audit.py",
                "experiment_evidence.py",
                "projection_observer_evidence.py",
                "projection_probe_data.py",
            ),
        ),
        "evidence_report_sha256": digest(args.evidence / "report.json"),
        "native_capture_checked": native is not None,
        "calls_checked": 0,
        "bf16_values_checked": 0,
        "rne_codes_checked": 0,
        "observer_changed_values_checked": 0,
        "totals": {key: 0 for key in evidence["totals"]},
        "limitations": [
            "Original native trajectory and input sampling are inherited; no full model executed",
            "Direct BF16 byte restoration and integer quantizer codes checked; no hardware bandwidth or energy certificate",
            "Fractional observer changes are measured, not declared harmless",
        ],
    }
    target = args.output / "report.json"
    save_report(target, report)
    try:
        for entry in evidence["calls"]:
            saved = arrays(args.evidence, entry)
            original, restored = decode_reference(saved, tuple(entry["shape"]))
            require(
                array_identity(original) == entry["source_identity"],
                "restored source identity differs",
            )
            if native is not None:
                source = arrays(
                    args.capture, native[entry["checkpoint_key"], entry["step"]]
                )["source_rows"]
                require(
                    source.tobytes() == original.tobytes(),
                    "native byte identity differs",
                )
            require(
                entry["source_values"] == original.size
                and entry["bf16_bytes"] == 2 * original.size,
                "raw count differs",
            )
            quant_bytes = saved["payload"].nbytes + saved["maxima"].nbytes
            lossless_bytes = (
                quant_bytes + saved["tail_offsets"].nbytes + saved["tails"].nbytes
            )
            counts = np.diff(saved["tail_offsets"])
            require(
                entry["quantizer_only_bytes"] == quant_bytes
                and entry["lossless_bytes"] == lossless_bytes
                and entry["escaped_values"] == len(saved["tails"])
                and entry["cells"] == counts.size
                and entry["cells_lossless_exceeds_raw"]
                == int(np.count_nonzero(50 + 2 * counts > 64)),
                "storage accounting differs",
            )
            require(
                {(p["format"], p["width"]) for p in entry["policies"]}
                == {(f, b) for f in ("pot", "dyadic3", "linear") for b in range(2, 9)}
                and len(entry["policies"]) == 21,
                "policy coverage differs",
            )
            old = original.reshape(len(original), -1, 256)
            new = restored.reshape(old.shape)
            maxima = np.max(np.abs(old), axis=-1)
            changed_values = changed_groups = code_count = 0
            for policy in entry["policies"]:
                step = np.array(
                    [
                        step_for(float(v), policy["format"], policy["width"])
                        for v in maxima.ravel()
                    ],
                    dtype=np.float32,
                ).reshape(maxima.shape)
                require(
                    array_identity(step) == policy["scales_identity"],
                    "scale identity differs",
                )
                a = np.divide(old, step[..., None], dtype=np.float32)
                b = np.divide(new, step[..., None], dtype=np.float32)
                q = np.rint(a).astype(np.int8)
                other = np.rint(b).astype(np.int8)
                require(
                    q.tobytes() == other.tobytes()
                    and array_identity(q) == policy["codes_identity"],
                    "late quantizer changed",
                )
                e = np.rint((q.astype(np.float32) - a) * 128).astype(np.int8)
                f = np.rint((other.astype(np.float32) - b) * 128).astype(np.int8)
                nv = int(np.count_nonzero(e != f))
                ng = int(np.count_nonzero(np.any(e != f, axis=-1)))
                require(
                    nv == policy["fractional_observer_changed_values"]
                    and ng == policy["fractional_observer_changed_groups"]
                    and policy["codes_checked"] == q.size,
                    "fractional/counter data differs",
                )
                changed_values += nv
                changed_groups += ng
                code_count += q.size
            require(
                code_count == entry["rne_codes_checked"]
                and changed_values == entry["fractional_observer_changed_values"]
                and changed_groups == entry["fractional_observer_changed_groups"],
                "call aggregate differs",
            )
            for key in report["totals"]:
                report["totals"][key] += entry[key]
            report["calls_checked"] += 1
            report["bf16_values_checked"] += original.size
            report["rne_codes_checked"] += code_count
            report["observer_changed_values_checked"] += changed_values
            save_report(target, report)
        require(report["totals"] == evidence["totals"], "global aggregate differs")
        report["status"] = "complete"
        save_report(target, report)
        print(json.dumps(report, indent=2))
    except Exception as error:
        report.update(status="failed", error=repr(error))
        save_report(target, report)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("evidence", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--capture", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

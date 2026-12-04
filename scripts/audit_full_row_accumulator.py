"""Independent integer-dot, binary-grid and full-row prefix admission audit.

No producer quantizer or codec is imported. This checks mathematical admission
and retained outputs, not synthesized storage hardware or serialized bank bytes.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]


def nearest_even(value):
    low = np.floor(value)
    fraction = value - low
    return low + (
        (fraction > 0.5) | ((fraction == 0.5) & (low.astype(np.int64) % 2 != 0))
    )


def exponent(maximum):
    safe = np.where(maximum > 0, maximum / 127, 1)
    return np.where(maximum > 0, np.ceil(np.log2(safe)), 0).astype(np.int32)


def same(actual, expected):
    if (
        actual.dtype != expected.dtype
        or actual.shape != expected.shape
        or actual.tobytes() != expected.tobytes()
    ):
        raise ValueError("retained numeric bits differ")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "array_evidence_audit.py", "experiment_evidence.py")
    )
    capture = json.loads(args.capture.read_text())
    evidence = json.loads(args.evidence.read_text())
    if (
        capture["status"] != "complete"
        or evidence["status"] != "complete"
        or evidence["capture_report_sha256"] != digest(args.capture)
    ):
        raise ValueError("complete hash-matched capture/evidence required")
    descriptor = capture["calls"][0]
    native_path, state_path = ROOT / descriptor["arrays"], ROOT / evidence["arrays"]
    if (
        digest(native_path) != descriptor["arrays_sha256"]
        or digest(state_path) != evidence["arrays_sha256"]
    ):
        raise ValueError("input array digest changed")
    with np.load(native_path, allow_pickle=False) as data, np.load(
        state_path, allow_pickle=False
    ) as stored:
        source, weight = data["source"].astype(np.float64), data["weight_kn"].astype(
            np.float64
        )
        m, k = source.shape
        g = k // 256
        reference = np.zeros((m, 128), np.float32)
        f16, bf16 = reference.copy(), reference.copy()
        common = np.full(m, 32767, np.int32)
        expected_words = np.empty((m // 4, g), np.uint8)
        for group in range(g):
            section = slice(group * 256, (group + 1) * 256)
            x, w = source[:, section], weight[section]
            ea, ew = exponent(np.abs(x).max(axis=1)), exponent(np.abs(w).max())
            qa = nearest_even(np.ldexp(x, -ea[:, None])).astype(np.int64)
            qw = nearest_even(np.ldexp(w, -ew)).astype(np.int64)
            same(qa.astype(np.int8), stored["qa"][:, section].copy())
            same(qw.astype(np.int8), stored["qw"][section].copy())
            integer = qa @ qw
            same(integer.astype(np.int32), stored["integer_partials"][:, group].copy())
            ell = ea + ew
            same(ell.astype(np.int16), stored["exponents"][:, group, 0].copy())
            partial = np.ldexp(integer.astype(np.float32), ell[:, None])
            same(partial, stored["scaled_partials"][:, group].copy())
            reference += partial
            f16 += partial
            bf16 += partial
            if group + 1 < g:
                f16 = f16.astype(np.float16).astype(np.float32)
                bits = bf16.view(np.uint32)
                bf16 = (
                    (bits + 0x7FFF + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)
                ).view(np.float32)
            common = np.minimum(common, ell)
            quotient = np.ldexp(reference.astype(np.float64), -common[:, None])
            admissible = (
                (quotient == np.trunc(quotient))
                & (quotient >= -(1 << 23))
                & (quotient < (1 << 23))
                & (reference.view(np.uint32) != 0x80000000)
            )
            compact = admissible.reshape(-1, 4, 128).all(axis=(1, 2))
            expected_words[:, group] = np.where(compact, 3, 4)
            same(
                common.reshape(-1, 4).astype(np.int16),
                stored["selected_grids"][:, group].copy(),
            )
        same(expected_words, stored["written_words"])
        for mode, value in (
            ("reference", reference),
            ("codec", reference),
            ("fp16", f16),
            ("bf16", bf16),
        ):
            final = value + data["bias"]
            same(final, stored[mode])
            e = stored["reference"].astype(np.float64) - data["native_output"]
            d = final.astype(np.float64) - stored["reference"]
            for name, actual in (
                ("reference_error_squared", np.square(e).sum()),
                ("additional_error_squared", np.square(d).sum()),
                ("error_cross_product", (e * d).sum()),
            ):
                if not np.isclose(
                    actual, evidence["metrics"][mode][name], rtol=1e-12, atol=1e-14
                ):
                    raise ValueError("retained error decomposition differs")
        feedback = (
            2 * int(expected_words[:, :-1].sum()) * 512 + 2 * (g - 1) * (m // 4) * 16
        )
        if feedback != evidence["feedback"]["actual_feedback_bytes_control16"]:
            raise ValueError("feedback inventory differs")
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            capture_sha256=digest(args.capture),
            evidence_sha256=digest(args.evidence),
            checked_integer_partial_values=m * g * 128,
            checked_prefix_cohorts=(m // 4) * g,
            checked_final_values=m * 128,
            control16_feedback_bytes=feedback,
            limits=[
                "Mathematical admission, integer arithmetic and output replay, not bank-byte or hardware energy verification",
                "FP16/BF16 controls use standard NumPy IEEE conversions; no device-specific arithmetic claim",
            ]
        ),
    )
    print(
        m * g * 128,
        "integer partial values and",
        (m // 4) * g,
        "prefix cohorts audited",
        flush=True,
    )


if __name__ == "__main__":
    main()

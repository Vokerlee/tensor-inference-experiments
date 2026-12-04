"""Check every captured receiver row with exact and ordinary narrow state.

Integer/POT products define a declared quantized FP32 reference. This is a CPU
numerical oracle, not the native network trajectory or a target timing model.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest, round_bf16, scalar_metrics
from experiment_evidence import save_report, source_provenance
from probe_integer_partial_codec import equal_bits
from probe_quad_accumulator import replay
from projection_probe_data import fixed_weight, source_grid


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "projection_probe_data.py",
            "probe_quad_accumulator.py",
            "quad_accumulator_storage.py",
            "fp32_lattice_codec.py",
            "probe_integer_partial_codec.py",
            "integer_partial_codec.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    parent = json.loads(args.capture.read_text())
    if (
        parent["status"] != "complete"
        or not parent["native_repeat_matches_bytes"]
        or len(parent["calls"]) != 1
    ):
        raise ValueError("one complete byte-repeated native receiver capture required")
    record = parent["calls"][0]
    path = (ROOT / record["arrays"]).resolve()
    path.relative_to(ROOT)
    if digest(path) != record["arrays_sha256"]:
        raise ValueError("native receiver arrays changed")
    with np.load(path, allow_pickle=False) as data:
        source, weight = data["source"], data["weight_kn"]
        bias, native = data["bias"], data["native_output"]
    m, k = source.shape
    if m % 4 or k % 256 or weight.shape != (k, 128):
        raise ValueError(
            "complete four-row cohorts, K256 groups and a full valid N128 panel required"
        )
    g = k // 256
    prepared, ew = fixed_weight(weight)
    sa, _, expanded = source_grid(source)
    qa = np.rint(source / expanded).astype(np.int8)
    ea = np.frexp(sa)[1] - 1
    sw = np.repeat(np.ldexp(np.ones((g, 128)), ew[:, :1]), 256, axis=0)
    qw = np.rint(prepared / sw).astype(np.int8)
    partials = np.empty((m, g, 128), np.int32)
    scaled = np.empty((m, g, 128), np.float32)
    exponents = (ea + ew[:, 0]).astype(np.int16)[..., None]
    for group in range(g):
        section = slice(group * 256, (group + 1) * 256)
        dot = qa[:, section].astype(np.float64) @ qw[section].astype(np.float64)
        if np.max(np.abs(dot)) > 256 * 127**2 or not np.array_equal(
            dot, dot.astype(np.int32)
        ):
            raise ValueError(
                "integer partial oracle exceeded its declared exact domain"
            )
        partials[:, group] = dot.astype(np.int32)
        scaled[:, group] = np.ldexp(
            partials[:, group].astype(np.float32), exponents[:, group]
        )
    reference = np.zeros((m, 128), np.float32)
    f16, bf16 = reference.copy(), reference.copy()
    for group in range(g):
        reference += scaled[:, group]
        f16 += scaled[:, group]
        bf16 += scaled[:, group]
        if group + 1 < g:
            with np.errstate(over="raise", invalid="raise"):
                f16 = f16.astype(np.float16).astype(np.float32)
            bf16 = round_bf16(bf16)
    words = np.empty((m // 4, g), np.uint8)
    grids = np.empty((m // 4, g, 4), np.int16)
    codec = np.empty_like(reference)
    total = dict(baseline_feedback_bytes=0, actual_feedback_bytes_control16=0)
    for start in range(0, m, 4):
        counts, arrays, _ = replay(
            scaled[start : start + 4], exponents[start : start + 4]
        )
        words[start // 4] = arrays["written_words"][:, 0]
        grids[start // 4] = arrays["selected_exponent"][:, :, 0]
        codec[start : start + 4] = arrays["final_fp32"]
        total["baseline_feedback_bytes"] += counts["baseline_feedback_bytes"]
        total["actual_feedback_bytes_control16"] += counts[
            "feedback_bytes_by_control_access"
        ]["control16"]
    equal_bits(codec, reference)
    outcomes = {
        "reference": reference + bias,
        "codec": codec + bias,
        "fp16": f16 + bias,
        "bf16": bf16 + bias,
    }
    equal_bits(outcomes["codec"], outcomes["reference"])
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "arithmetic.npz"
    np.savez_compressed(
        path,
        qa=qa,
        qw=qw,
        exponents=exponents,
        integer_partials=partials,
        scaled_partials=scaled,
        written_words=words,
        selected_grids=grids,
        **outcomes
    )
    errors = {}
    for mode, value in outcomes.items():
        e = outcomes["reference"].astype(np.float64) - native
        d = value.astype(np.float64) - outcomes["reference"]
        errors[mode] = dict(
            against_reference=scalar_metrics(value, outcomes["reference"]),
            against_native=scalar_metrics(value, native),
            reference_error_squared=float(np.square(e).sum()),
            additional_error_squared=float(np.square(d).sum()),
            error_cross_product=float(np.sum(e * d)),
        )
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            capture_report_sha256=digest(args.capture),
            capture_array_sha256=record["arrays_sha256"],
            matrix_shape=[m, k, 128],
            groups=g,
            cohort_count=m // 4,
            original_integer_MACs=m * k * 128,
            nonterminal_int24_cohorts=int((words[:, :-1] == 3).sum()),
            nonterminal_raw_cohorts=int((words[:, :-1] == 4).sum()),
            feedback={**total, "fp16_or_bf16_data_bytes": 2 * m * 128 * 2 * (g - 1)},
            metrics=errors,
            arrays=str(path.relative_to(ROOT)),
            arrays_sha256=digest(path),
            limitations=[
                "All rows of one selected N128 panel from one configured-resolution image, not all network outputs",
                "Exact storage preserves declared W8A8/POT FP32 group order, not original native-network bytes",
                "FP16/BF16 controls quantize nonterminal state only; final output/bias remain matched FP32",
                "Every stored/reloaded prefix is checked through the existing four-row codec oracle",
                "Full-M row traversal is a numerical cohort census, not a simultaneous 2MiB SRAM allocation",
                "Control16 is logical coalesced metadata; physical cache/bank transactions and latency remain unpriced",
                "No quantized-network task quality, hardware timing, energy or novelty claim",
            ]
        ),
    )
    print(
        [m, k, 128],
        "all rows exact; raw/int24",
        int((words[:, :-1] == 4).sum()),
        int((words[:, :-1] == 3).sum()),
        flush=True,
    )


if __name__ == "__main__":
    main()

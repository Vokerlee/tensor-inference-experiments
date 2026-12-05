"""Independent integer recoding replay and a declared output-packing ceiling.

No producer transform, quantizer or guard is imported. The additional packing
screen freely groups weight-eligible columns per reduction stage and therefore
ignores scatter, bank layout and extra weight-programming costs. It is an
opportunity ceiling, not a deployed policy or target performance estimate.
"""

import argparse
import hashlib
import json
from pathlib import Path
import resource

import numpy as np
from safetensors import safe_open

from array_evidence_audit import array_identity, digest
from experiment_evidence import local_checkpoint, save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]
INPUT = np.array([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]], np.int64)
WEIGHT = np.array([[2, 0, 0], [1, 1, 1], [1, -1, 1], [0, 0, 2]], np.int64)
OUTPUT = np.array([[1, 1, 1, 0], [0, 1, -1, -1]], np.int64)


def encode(values, bits):
    values = values.astype(np.float64)
    maximum = np.max(np.abs(values), (1, 2, 3))
    step_exponent = np.zeros(len(values), np.int32)
    nonzero = maximum > 0
    step_exponent[nonzero] = np.ceil(
        np.log2(maximum[nonzero] / (2 ** (bits - 1) - 1))
    ).astype(np.int32)
    codes = np.rint(np.ldexp(values, -step_exponent[:, None, None, None])).astype(
        np.int8
    )
    return codes, step_exponent


def shifted(values, axis, mode):
    minimum, maximum = values.min(axis), values.max(axis)
    offset = np.zeros_like(minimum)
    overflow = (minimum < -127) | (maximum > 127)
    if mode == "dc":
        overflow[np.arange(16) != 5] = False
    if mode != "none":
        offset[overflow] = np.floor_divide((minimum + maximum)[overflow], 2)
    centered = values - np.expand_dims(offset, axis)
    return (
        centered,
        offset,
        np.all((centered >= -127) & (centered <= 127), axis=axis).all(0),
    )


def replay_group(source, weights, rows, saved, tag):
    tiles = (
        np.stack(
            [
                source[:, :, y : y + 4, x : x + 4]
                for y, x in ((0, 0), (0, 2), (2, 0), (2, 2))
            ],
            1,
        )
        .reshape(-1, source.shape[1], 4, 4)
        .astype(np.int64)
    )
    wt = weights.astype(np.int64)
    m, c = tiles.shape[:2]
    n = len(weights)
    left = (INPUT @ tiles @ INPUT.T).transpose(2, 3, 0, 1).reshape(16, m, c)
    right = (WEIGHT @ wt @ WEIGHT.T).transpose(2, 3, 1, 0).reshape(16, c, n)
    direct = np.zeros(m, np.int64)
    for y in range(2):
        for x in range(2):
            taps = (
                tiles[:, :, y : y + 3, x : x + 3].transpose(0, 2, 3, 1).reshape(m, -1)
            )
            taps = np.pad(taps, ((0, 0), (0, -taps.shape[-1] % 256)))
            direct += np.any(taps.reshape(m, -1, 256) != 0, -1).sum(-1)
    np.testing.assert_array_equal(saved[tag + "direct_vectors"], direct)
    for name, value in (
        ("source_transformed_min", left.min(-1)),
        ("source_transformed_max", left.max(-1)),
        ("weight_transformed_min", right.min(1)),
        ("weight_transformed_max", right.max(1)),
    ):
        np.testing.assert_array_equal(saved[tag + name], value)
    conclusions = []
    for row in rows:
        sm, wm = row["source_mode"], row["weight_mode"]
        ls, lo, le = shifted(left, 2, sm)
        rs, ro, re = shifted(right, 1, wm)
        panels = (n + 127) // 128
        we = np.array([re[p : p + 128].all() for p in range(0, n, 128)])
        core = np.any(ls != 0, -1).sum(0)
        legal = le[:, None] & we[None]
        selected = legal & (core[:, None] < direct[:, None])
        for label, value in (
            (sm + "-source_offsets", lo),
            (sm + "-source_eligible", le),
            (sm + "-" + wm + "-selected", selected),
            (sm + "-" + wm + "-weight_eligible", we),
            (sm + "-" + wm + "-core_vectors", core),
        ):
            np.testing.assert_array_equal(saved[tag + label], value)
        first_count = second_count = 0
        for panel in range(panels):
            use = selected[:, panel]
            cols = slice(128 * panel, min(n, 128 * (panel + 1)))
            first_count += int(
                (
                    (lo[:, use, None] != 0) & (right[:, :, cols].sum(1)[:, None] != 0)
                ).sum()
            )
            second_count += int(
                ((ls[:, use].sum(-1)[..., None] != 0) & (ro[:, None, cols] != 0)).sum()
            )
        baseline = int(direct.sum() * panels)
        saving = int(np.sum((direct - core)[:, None] * selected))
        expected = dict(
            source_eligible_tiles=int(le.sum()),
            weight_eligible_panels=int(we.sum()),
            representable_tile_panels=int(legal.sum()),
            selected_tile_panels=int(selected.sum()),
            direct_zero_aware_packed_vectors=baseline,
            selected_core_and_fallback_vectors=baseline - saving,
            saved_vectors=saving,
            source_offset_scalar_multiplications=first_count,
            weight_offset_scalar_multiplications=second_count,
            correction_scalar_additions=first_count + second_count,
            selected_nonzero_source_offset_payload_bytes=int(
                2 * np.count_nonzero(lo[:, selected.any(1)])
            ),
            transformed_core_weight_payload_bytes=16 * 256 * panels * 128,
            raw_quantized_weight_payload_bytes=9 * c * n,
            prepared_weight_sum_payload_bytes=16 * n * 4,
            prepared_weight_offset_payload_bytes=16 * n * 2 if wm == "planes" else 0,
            current_range_comparisons_for_two_endpoints=32 * (c - 1) * m,
            independent_four_tile_input_scalar_additions=32 * c * m,
            strong_overlap_shared_input_scalar_additions=112 * c * len(source),
            selected_source_sum_scalar_additions=(
                int(selected.any(1).sum() * 16 * (c - 1)) if wm == "planes" else 0
            ),
            source_centering_subtractions=(
                int(np.count_nonzero(lo) * c) if sm != "none" else 0
            ),
            fast_inverse_scalar_additions=int(selected.sum()) * 24 * 128,
        )
        for key, value in expected.items():
            if row[key] != value:
                raise ValueError(f"{key}: {row[key]} != {value}")
        # Check actual corrected outputs for one selected row/two columns.
        witnesses = 0
        for panel in np.flatnonzero(selected.any(0))[:1]:
            i = int(np.flatnonzero(selected[:, panel])[0])
            cols = np.arange(128 * panel, min(n, 128 * panel + 2))
            products = (
                np.einsum("pk,pkn->pn", ls[:, i], rs[:, :, cols])
                + lo[:, i, None] * right[:, :, cols].sum(1)
                + ls[:, i].sum(-1)[:, None] * ro[:, cols]
            )
            numerator = OUTPUT @ products.T.reshape(len(cols), 4, 4) @ OUTPUT.T
            direct_output = np.empty((len(cols), 2, 2), np.int64)
            for y in range(2):
                for x in range(2):
                    direct_output[:, y, x] = (
                        wt[cols] * tiles[i, :, y : y + 3, x : x + 3]
                    ).sum((1, 2, 3))
            np.testing.assert_array_equal(numerator, 4 * direct_output)
            witnesses = len(cols)
        good = int(re.sum())
        mixed_core = (good + 127) // 128
        mixed_direct = (n - good + 127) // 128
        mixed_work = core * mixed_core + direct * mixed_direct
        mixed_saving = np.maximum(np.where(le, direct * panels - mixed_work, 0), 0)
        conclusions.append(
            dict(
                source_mode=sm,
                weight_mode=wm,
                activation_bits=row["activation_bits"],
                weight_bits=row["weight_bits"],
                group=row["group"],
                passed=True,
                integer_output_witness_columns=witnesses,
                direct_vectors=baseline,
                original_panel_saved_vectors=saving,
                individually_eligible_weight_columns=good,
                total_weight_columns=n,
                free_per_group_repacked_fast_panels=mixed_core,
                free_per_group_repacked_direct_panels=mixed_direct,
                free_per_group_repacked_saved_vectors=int(mixed_saving.sum()),
                permutation_destination_index_bytes=2 * n,
                ceiling_scope="Per-group static weight-column regrouping with free scatter, extra bank setup and source guard cost; not a realizable whole-layer schedule",
            )
        )
    return conclusions


def run(args):
    digit_mode = bool(getattr(args, "digits", False))
    if digit_mode:
        from spatial_digit_audit import replay_digits
    provenance = source_provenance(
        ROOT,
        (Path(__file__).name, "array_evidence_audit.py", "experiment_evidence.py")
        + (("spatial_digit_audit.py",) if digit_mode else ()),
    )
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete"
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        scope=(
            "Independent low/high digit replay and exact integer witnesses"
            if digit_mode
            else __doc__
        ),
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        operators=[],
        limitations=[
            "Checks all recorded masks/byte/work counters and a bounded exact integer-output witness, not full modified-network quality",
            (
                "Digit counts do not price transforms, extra shifts/adds, weight-bank setup, memory ports or hardware energy"
                if digit_mode
                else "Repacked-column counts are additional hindsight opportunity ceilings with unpriced scatter/layout/weight setup, not measured hardware savings"
            ),
        ],
    )
    save_report(args.output / "report.json", report)
    for ci, parent in enumerate(source["captures"]):
        capture_path = ROOT / parent["report"]
        assert digest(capture_path) == parent["sha256"]
        capture = json.loads(capture_path.read_text())
        ck = parent["checkpoint"]
        folder = local_checkpoint(ck["repository"], ck["revision"])
        path = folder / "vae/diffusion_pytorch_model.safetensors"
        assert (
            digest(path)
            == ck["files_sha256"]["vae/diffusion_pytorch_model.safetensors"]
        )
        with safe_open(path, framework="pt", device="cpu") as archive:
            for item in [x for x in source["operators"] if x["capture"] == ci]:
                original = next(
                    x for x in capture["operators"] if x["layer"] == item["layer"]
                )
                data_path = capture_path.parent / original["arrays"]
                assert (
                    digest(data_path)
                    == item["source_arrays_sha256"]
                    == original["arrays_sha256"]
                )
                with np.load(data_path, allow_pickle=False) as data:
                    patches = data["patches"]
                weights = (
                    archive.get_tensor("decoder." + item["layer"] + ".weight")
                    .bfloat16()
                    .float()
                    .numpy()
                )
                assert (
                    hashlib.sha256(weights.tobytes()).hexdigest()
                    == item["weight_fp32_sha256"]
                )
                data_path = ROOT / item["arrays"]
                assert digest(data_path) == item["arrays_sha256"]
                audited = []
                with np.load(data_path, allow_pickle=False) as saved:
                    for group, start in enumerate(range(0, patches.shape[1], 256)):
                        for abits in [8] if digit_mode else source["source_bits"]:
                            sc, se = encode(patches[:, start : start + 256], abits)
                            if not digit_mode:
                                np.testing.assert_array_equal(
                                    saved[f"g{group}-a{abits}-exponents"], se
                                )
                            for wbits in [8] if digit_mode else source["weight_bits"]:
                                wc, we = encode(weights[:, start : start + 256], wbits)
                                rows = [
                                    r
                                    for r in item["rows"]
                                    if (
                                        r["group"],
                                        r.get("activation_bits", 8),
                                        r.get("weight_bits", 8),
                                    )
                                    == (group, abits, wbits)
                                ]
                                assert len(rows) == (12 if digit_mode else 6)
                                for row in rows:
                                    assert (
                                        array_identity(sc)
                                        == row["source_code_identity"]
                                        and array_identity(wc)
                                        == row["weight_code_identity"]
                                        and array_identity(we)
                                        == row["weight_exponent_identity"]
                                    )
                                    if digit_mode:
                                        assert (
                                            array_identity(se)
                                            == row["source_exponent_identity"]
                                        )
                                audited.extend(
                                    (replay_digits if digit_mode else replay_group)(
                                        sc,
                                        wc,
                                        rows,
                                        saved,
                                        (
                                            f"g{group}-"
                                            if digit_mode
                                            else f"g{group}-a{abits}-w{wbits}-"
                                        ),
                                    )
                                )
                report["operators"].append(
                    dict(
                        capture=ci,
                        layer=item["layer"],
                        cases=audited,
                        arrays=item["arrays"],
                        arrays_sha256=item["arrays_sha256"],
                    )
                )
                save_report(args.output / "report.json", report)
                print(
                    ci,
                    item["layer"],
                    "independent affine2D replay complete",
                    flush=True,
                )
    report.update(
        status="complete",
        cases=sum(len(x["cases"]) for x in report["operators"]),
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(args.output / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--digits",
        action="store_true",
        help="audit the exact two-digit producer contract",
    )
    args = parser.parse_args()
    try:
        run(args)
    except Exception as error:
        path = args.output / "report.json"
        if path.is_file():
            report = json.loads(path.read_text())
            report.update(status="failed", failure=repr(error))
            save_report(path, report)
        raise


if __name__ == "__main__":
    main()

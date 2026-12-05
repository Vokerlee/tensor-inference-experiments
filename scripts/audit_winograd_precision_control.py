"""Independent wide-dot and current-code replay of post-transform F2 controls.

No producer quantizer, transforms, digit executor or tile assembler is imported.
Only hash-bound input loading and evidence helpers are shared. Fixed FP32
matrix transforms intentionally replay the declared historical arithmetic graph.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators


ROOT = Path(__file__).resolve().parents[1]


def transform(patches, weights):
    b = torch.tensor(
        [[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]], dtype=torch.float32
    )
    g = torch.tensor(
        [[1, 0, 0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0, 0, 1]], dtype=torch.float32
    )
    pieces = torch.stack(
        [
            torch.from_numpy(patches[:, :, y : y + 4, x : x + 4])
            for y, x in [(0, 0), (0, 2), (2, 0), (2, 2)]
        ]
    ).flatten(0, 1)
    source = (b @ pieces @ b.T).permute(2, 3, 0, 1).flatten(0, 1).numpy()
    weight = (
        (g @ torch.from_numpy(weights) @ g.T).permute(2, 3, 1, 0).flatten(0, 1).numpy()
    )
    return source, weight


def encode_rows(values, bits):
    limit = (1 << (bits - 1)) - 1
    maximum = np.max(np.abs(values), axis=-1)
    ideal = maximum.astype(np.float64) / limit
    ideal[maximum == 0] = 1
    step = ideal.astype(np.float32)
    down = step.astype(np.float64) < ideal
    step[down] = np.nextafter(step[down], np.float32(np.inf))
    assert np.isfinite(step).all() and (step >= np.finfo(np.float32).tiny).all()
    assert np.all(step.astype(np.float64) * limit >= maximum)
    code = np.round(np.divide(values, step[..., None], dtype=np.float32)).astype(
        np.int32
    )
    assert np.abs(code).max(initial=0) <= limit
    return code, step


def split(value):
    high = np.zeros_like(value)
    overflow = (value < -127) | (value > 127)
    high[overflow] = np.floor_divide(value[overflow] + 64, 128)
    return value - 128 * high, high


def expected_work(lhs, rhs):
    left, right = split(lhs), split(rhs)
    pair = np.zeros((2, 2), np.int64)
    banks = 0
    panels = []
    for plane in range(16):
        active = [int(np.any(part[plane] != 0, axis=1).sum()) for part in left]
        for first in range(0, rhs.shape[2], 128):
            nonzero = [
                int(np.any(part[plane, :, first : first + 128] != 0)) for part in right
            ]
            count = np.outer(active, nonzero)
            banks += sum(nonzero) * 32768
            pair += count
            panels.append(
                dict(plane=plane, output_start=first, digit_pair_vectors=count.tolist())
            )
    return dict(
        issued_vectors=int(pair.sum()),
        digit_pair_vectors=pair.tolist(),
        dense_one_digit_vectors=16 * lhs.shape[1] * ((rhs.shape[2] + 127) // 128),
        prepared_digit_bank_bytes=banks,
        integer_group_values_checked=16 * lhs.shape[1] * rhs.shape[2],
        panels=panels,
    )


def replay(patches, weights, bias, case, saved):
    source, kernel = transform(patches, weights)
    accumulator = None
    checked = 0
    key = case["key"]
    groups = (source.shape[2] + 255) // 256
    assert len(case["groups"]) == groups
    assert saved[key + "_source_steps"].shape == (groups, 16, 4 * len(patches))
    assert saved[key + "_weight_steps"].shape == (groups, 16, len(weights))
    for group, first in enumerate(range(0, source.shape[2], 256)):
        lhs, source_step = encode_rows(
            source[:, :, first : first + 256], case["activation_bits"]
        )
        rhs_rows, weight_step = encode_rows(
            kernel[:, first : first + 256].transpose(0, 2, 1), case["weight_bits"]
        )
        rhs = rhs_rows.transpose(0, 2, 1)
        record = case["groups"][group]
        assert record["channel_start"] == first
        for name, value in [
            ("source_codes", lhs),
            ("weight_codes", rhs),
            ("source_steps", source_step),
            ("weight_steps", weight_step),
        ]:
            assert record[name] == array_identity(value), name
        for name, value in expected_work(lhs, rhs).items():
            assert record[name] == value, name
        assert saved[key + "_source_steps"].dtype == np.float32
        assert saved[key + "_weight_steps"].dtype == np.float32
        np.testing.assert_array_equal(saved[key + "_source_steps"][group], source_step)
        np.testing.assert_array_equal(saved[key + "_weight_steps"][group], weight_step)
        # Wide FP64 products are exact integers here, with no producer digit path.
        integer = lhs.astype(np.float64) @ rhs.astype(np.float64)
        assert np.equal(integer, np.rint(integer)).all()
        assert np.abs(integer).max(initial=0) < 2**31
        partial = integer.astype(np.int32).astype(np.float32) * source_step[:, :, None]
        partial = partial * weight_step[:, None, :]
        accumulator = partial if accumulator is None else accumulator + partial
        checked += integer.size
    a = torch.tensor([[1, 1, 1, 0], [0, 1, -1, -1]], dtype=torch.float32)
    grid = (
        torch.from_numpy(accumulator)
        .reshape(4, 4, 4 * len(patches), len(weights))
        .permute(2, 3, 0, 1)
    )
    pieces = (a @ grid @ a.T).numpy()
    result = np.empty((len(patches), len(weights), 4, 4), np.float32)
    for tile, (y, x) in enumerate([(0, 0), (0, 2), (2, 0), (2, 2)]):
        result[:, :, y : y + 2, x : x + 2] = pieces[
            tile * len(patches) : (tile + 1) * len(patches)
        ]
    if bias is not None:
        result += bias[None, :, None, None]
    assert saved[key + "_output"].dtype == np.float32
    np.testing.assert_array_equal(saved[key + "_output"], result)
    return result, checked


def verify_metric(output, reference, case, saved):
    difference = output.astype(np.float64) - reference
    error = np.square(difference).sum((1, 2, 3))
    energy = float(np.square(reference).sum((1, 2, 3)).sum())
    squared = float(error.sum())
    expected = dict(
        sum_squared_error=squared,
        reference_squared_energy=energy,
        relative_l2=float(np.sqrt(squared / energy)) if energy else None,
        rmse=float(np.sqrt(squared / output.size)),
        maximum_absolute_error=float(np.abs(difference).max(initial=0)),
        output_values=output.size,
    )
    assert case["metrics"] == expected
    np.testing.assert_array_equal(saved[case["key"] + "_region_squared_error"], error)


def verify_summaries(source):
    expected = {}
    for operator in source["operators"]:
        for case in operator["cases"]:
            key = (operator["capture"], case["activation_bits"], case["weight_bits"])
            entry = expected.setdefault(
                key,
                dict(
                    capture=key[0],
                    activation_bits=key[1],
                    weight_bits=key[2],
                    operators=0,
                    squared_errors=[],
                    energies=[],
                    issued_vectors=0,
                    dense_one_digit_vectors=0,
                    prepared_digit_bank_bytes=0,
                    wins_vs_regional_linear8=0,
                ),
            )
            entry["operators"] += 1
            entry["squared_errors"].append(case["metrics"]["sum_squared_error"])
            entry["energies"].append(case["metrics"]["reference_squared_energy"])
            for name in (
                "issued_vectors",
                "dense_one_digit_vectors",
                "prepared_digit_bank_bytes",
            ):
                entry[name] += sum(group[name] for group in case["groups"])
            entry["wins_vs_regional_linear8"] += int(
                case["metrics"]["sum_squared_error"]
                < operator["regional_linear8_metrics"]["sum_squared_error"]
            )
    assert len(source["inputs"]) == len(expected)
    for item in source["inputs"]:
        key = (item["capture"], item["activation_bits"], item["weight_bits"])
        target = expected.pop(key)
        # Python3.12 sum compensates float errors; a sequential += loop has
        # a different reduction graph. Replay the producer's declared pooling.
        target["sum_squared_error"] = sum(target.pop("squared_errors"))
        target["reference_squared_energy"] = sum(target.pop("energies"))
        energy = target["reference_squared_energy"]
        target["relative_l2"] = (
            float(np.sqrt(target["sum_squared_error"] / energy)) if energy else None
        )
        assert item == target
    assert not expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "frozen_spatial_inputs.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete"
    work_path = ROOT / source["source_report"]
    assert digest(work_path) == source["source_report_sha256"]
    regional_path = ROOT / source["regional_report"]
    assert digest(regional_path) == source["regional_report_sha256"]
    regional = json.loads(regional_path.read_text())
    assert regional["status"] == "complete"
    assert regional["source_report_sha256"] == digest(work_path)
    assert regional["quantization_contract"]["source_encoding"] == "linear"
    assert regional["quantization_contract"]["weight_encoding"] == "linear"
    verify_summaries(source)
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        scope=__doc__,
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        operators=[],
        integer_group_values_checked=0,
        output_values_checked=0,
        metrics_checked=0,
    )
    save_report(args.output / "report.json", report)
    for identity, data, weight, bias in operators(ROOT, work_path):
        original = next(
            o
            for o in source["operators"]
            if o["capture"] == identity["capture"] and o["layer"] == identity["layer"]
        )
        for name, value in identity.items():
            assert original[name] == value
        parent = next(
            o
            for o in regional["operators"]
            if o["capture"] == identity["capture"] and o["layer"] == identity["layer"]
        )
        for name in ("source_arrays_sha256", "weight_fp32_sha256", "bias_fp32_sha256"):
            assert original[name] == parent[name]
        assert original["regional_linear8_metrics"] == next(
            m for m in parent["metrics"] if m["case"] == "group_retired_fp32"
        )
        assert original["regional_issued_vectors"] == sum(
            g["issued_vectors"]
            for g in parent["execution"]
            if g["source_mode"] == "none"
        )
        assert sorted(
            (c["activation_bits"], c["weight_bits"]) for c in original["cases"]
        ) == sorted(map(tuple, source["precision_pairs"]))
        array_path = ROOT / original["arrays"]
        assert digest(array_path) == original["arrays_sha256"]
        with np.load(array_path, allow_pickle=False) as saved:
            np.testing.assert_array_equal(
                saved["reference_region_squared_energy"],
                np.square(data["reference_fp64"]).sum((1, 2, 3)),
            )
            for case in original["cases"]:
                assert (
                    case["key"] == f"a{case['activation_bits']}w{case['weight_bits']}"
                )
                output, count = replay(data["patches"], weight, bias, case, saved)
                verify_metric(output, data["reference_fp64"], case, saved)
                if case["activation_bits"] == case["weight_bits"] == 8:
                    difference = output.astype(np.float64) - data[
                        "f2-linear-output"
                    ].astype(np.float64)
                    assert original["historical_gpu_linear8_difference"] == dict(
                        different_values=int(np.count_nonzero(difference)),
                        maximum_absolute_difference=float(
                            np.abs(difference).max(initial=0)
                        ),
                        sum_squared_difference=float(np.square(difference).sum()),
                        current_cpu_control_byte_identical=True,
                    )
                report["integer_group_values_checked"] += count
                report["output_values_checked"] += output.size
                report["metrics_checked"] += 1
        report["operators"].append(
            dict(
                capture=identity["capture"],
                layer=identity["layer"],
                cases_checked=len(original["cases"]),
            )
        )
        save_report(args.output / "report.json", report)
        print(f"audited {len(report['operators'])}: {identity['layer']}", flush=True)
    assert len(report["operators"]) == len(source["operators"])
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()

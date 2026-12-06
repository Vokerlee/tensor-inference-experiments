"""Independent NumPy arithmetic replay of the frozen raw-frontend campaign.

No frontend, encoder, digit-product, transform or collector implementation is
imported. Integer dots use FP64 (exact in the checked INT8/K256 domain). The
hash-bound input reader, identities and final statistics helper are shared;
this is an arithmetic audit, not an independent neural-network capture.
"""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest, round_bf16
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from stripe_replay_statistics import measure


ROOT = Path(__file__).resolve().parents[1]
B = np.array([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]], np.float32)
G = np.array([[1, 0, 0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0, 0, 1]], np.float32)
A = np.array([[1, 1, 1, 0], [0, 1, -1, -1]], np.float32)


def axis(values):
    a, b, c, d = np.moveaxis(values, -1, 0)
    return np.stack((a - c, b + c, c - b, b - d), axis=-1)


def frontend(patches, mode):
    windows = np.concatenate(
        [patches[:, :, y : y + 4, x : x + 4] for y in (0, 2) for x in (0, 2)]
    )
    if mode == "legacy":
        # Dense zero terms affect the sign of exact zero. A sparse add graph
        # is numerically equal here but is not a word-identical oracle.
        last = B @ windows @ B.T
        return np.ascontiguousarray(
            last.transpose(2, 3, 0, 1).reshape(16, len(windows), patches.shape[1])
        )
    horizontal = mode in ("fp32-horizontal", "fp32-direct", "bf16-horizontal")
    first = axis(windows if horizontal else windows.swapaxes(-1, -2))
    if mode.startswith("bf16"):
        first = round_bf16(first)
    last = axis(first.swapaxes(-1, -2))
    if horizontal:
        last = last.swapaxes(-1, -2)
    if mode == "bf16-both":
        last = round_bf16(last)
    return np.ascontiguousarray(
        last.transpose(2, 3, 0, 1).reshape(16, len(windows), patches.shape[1])
    )


def encode8(values, reciprocal=False):
    maximum = np.max(np.abs(values).astype(np.float64), axis=-1)
    exact = np.where(maximum == 0, 1.0, maximum / 127)
    step = exact.astype(np.float32)
    step = np.where(
        step.astype(np.float64) < exact, np.nextafter(step, np.float32(np.inf)), step
    )
    scaled = (
        values * (np.float32(1) / step)[..., None]
        if reciprocal
        else values / step[..., None]
    )
    codes = np.rint(scaled).astype(np.int32)
    assert np.abs(codes).max() <= 127
    return codes, step


def assemble(pieces):
    windows, outputs = pieces.shape[:2]
    return (
        pieces.reshape(2, 2, windows // 4, outputs, 2, 2)
        .transpose(2, 3, 0, 4, 1, 5)
        .reshape(windows // 4, outputs, 4, 4)
    )


def late_inverse(products):
    matrices = products.reshape(4, 4, *products.shape[1:]).transpose(2, 3, 0, 1)
    return assemble(A @ matrices @ A.T)


def receiver(source, weights, groups, bias, reciprocal=False):
    accumulated = None
    spatial = np.empty((source.shape[1], weights.shape[2], 2, 2), np.float32)
    checked = 0
    for k, start in enumerate(range(0, source.shape[2], 256)):
        group = groups[k]
        assert group["channel_start"] == start
        values = source[:, :, start : start + 256]
        lhs, ls = encode8(values, reciprocal)
        rhs_t, rs = encode8(weights[:, start : start + 256].transpose(0, 2, 1))
        rhs = rhs_t.transpose(0, 2, 1)
        integer = (lhs.astype(np.float64) @ rhs.astype(np.float64)).astype(np.int32)
        for name, value in (
            ("source_codes", lhs),
            ("weight_codes", rhs),
            ("source_steps", ls),
            ("weight_steps", rs),
            ("integer_product_identity", integer),
        ):
            assert array_identity(value) == group[name], name
        checked += integer.size
        issued = banks = 0
        panels = []
        for p in range(16):
            active = int(np.count_nonzero(np.any(lhs[p] != 0, axis=-1)))
            for n in range(0, rhs.shape[2], 128):
                present = bool(np.any(rhs[p, :, n : n + 128]))
                count = active if present else 0
                issued += count
                banks += 32768 if present else 0
                panels.append(
                    dict(
                        plane=p, output_start=n, digit_pair_vectors=[[count, 0], [0, 0]]
                    )
                )
        assert panels == group["panels"]
        assert issued == group["issued_vectors"]
        assert banks == group["prepared_digit_bank_bytes"]
        if reciprocal:
            div, _ = encode8(values)
            changed = np.argwhere(lhs != div)
            exact_div = exact_rc = 0
            for p, m, c in changed:
                correct = round(
                    Fraction(float(values[p, m, c])) / Fraction(float(ls[p, m]))
                )
                exact_div += int(div[p, m, c] == correct)
                exact_rc += int(lhs[p, m, c] == correct)
            assert len(changed) == group["source_codes_different_from_division"]
            assert exact_div == group["changed_codes_division_matches_exact_ratio"]
            assert exact_rc == group["changed_codes_reciprocal_matches_exact_ratio"]
        partial = (integer.astype(np.float32) * ls[:, :, None]) * rs[:, None, :]
        accumulated = partial if accumulated is None else accumulated + partial
        planes = partial.reshape(4, 4, *partial.shape[1:])
        for j in range(4):
            v0 = (planes[0, j] + planes[1, j]) + planes[2, j]
            v1 = (planes[1, j] - planes[2, j]) - planes[3, j]
            for y, value in enumerate((v0, v1)):
                if j < 3:
                    if k == j == 0:
                        spatial[:, :, y, 0] = value
                    else:
                        spatial[:, :, y, 0] += value
                if j > 0:
                    if k == 0 and j == 1:
                        spatial[:, :, y, 1] = value
                    elif j == 1:
                        spatial[:, :, y, 1] += value
                    else:
                        spatial[:, :, y, 1] -= value
    assert len(groups) == (source.shape[2] + 255) // 256
    outputs = dict(late=late_inverse(accumulated), scatter=assemble(spatial))
    if bias is not None:
        for value in outputs.values():
            value += bias[None, :, None, None]
    return outputs, checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "array_evidence_audit.py",
            "experiment_evidence.py",
            "frozen_spatial_inputs.py",
            "stripe_replay_statistics.py",
            "probe_spatial_digit_quality.py",
        ),
    )
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete"
    work = ROOT / source["work_report"]
    assert digest(work) == source["work_report_sha256"]
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        operators=[],
        limitations=[
            "Shared hash-bound reader and final statistics helper; independent transforms, quantization, integer dots and inverse arithmetic.",
            "Local frozen operator outputs only; no complete-network or target-energy validation.",
        ],
    )
    for identity, data, weight, bias in operators(ROOT, work):
        old = source["operators"][len(report["operators"])]
        assert all(old[k] == v for k, v in identity.items())
        transformed_weight = (
            (G @ weight @ G.T)
            .transpose(2, 3, 1, 0)
            .reshape(16, weight.shape[1], weight.shape[0])
        )
        outputs, arrays, checked = {}, {}, 0
        for front in old["frontends"]:
            key = front["key"]
            mode = key.removesuffix("-reciprocal")
            value = frontend(data["patches"], mode)
            assert array_identity(value) == front["source_transform_identity"], key
            result, count = receiver(
                value,
                transformed_weight,
                front["groups"],
                bias,
                key.endswith("-reciprocal"),
            )
            checked += count
            outputs.update({key + "/" + name: v for name, v in result.items()})
            legacy = frontend(data["patches"], "legacy")
            delta = value.astype(np.float64) - legacy.astype(np.float64)
            arrays[key + "_transform_region_sse"] = (
                (delta**2)
                .reshape(16, 4, len(data["patches"]), weight.shape[1])
                .sum((0, 1, 3))
            )
        cases, metric_arrays = measure(
            outputs, data["reference_fp64"], baseline_key="legacy/late"
        )
        assert cases == old["cases"]
        arrays.update(metric_arrays)
        path = ROOT / old["arrays"]
        assert digest(path) == old["arrays_sha256"]
        with np.load(path, allow_pickle=False) as archive:
            assert set(archive.files) == set(arrays)
            for key, value in arrays.items():
                np.testing.assert_array_equal(value, archive[key], err_msg=key)
        report["operators"].append(
            dict(
                capture=identity["capture"],
                layer=identity["layer"],
                frontends=len(old["frontends"]),
                output_values_checked=sum(v.size for v in outputs.values()),
                integer_group_values_checked=checked,
            )
        )
        save_report(output / "report.json", report)
        print(
            f"operator {len(report['operators'])}: all transforms/products/output words and statistics PASS",
            flush=True,
        )
    assert len(report["operators"]) == len(source["operators"]) == 48
    report.update(
        status="complete",
        integer_group_values_checked=sum(
            o["integer_group_values_checked"] for o in report["operators"]
        ),
        output_values_checked=sum(
            o["output_values_checked"] for o in report["operators"]
        ),
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()

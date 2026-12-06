"""Independent replay of source headers, seven headrooms and saved decisions.

Does not import the tested encoder, header, controller, transform or diagnostic
modules. Only generic provenance, JSON and checksum helpers are shared.
"""

import argparse
import json
from math import isqrt
from pathlib import Path
import resource
import time

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]


def header_oracle(patches):
    n, c, h, w = patches.shape
    padded = np.pad(patches, ((0, 0), (0, (-c) % 256), (0, 0), (0, 0)))
    values = (
        padded.reshape(n, -1, 128, h, w).transpose(0, 1, 3, 4, 2).astype(np.float64)
    )
    maximum = np.max(np.abs(values), axis=-1)
    _, exponent = np.frexp(maximum)
    exponent -= 7
    exponent += maximum > np.ldexp(np.full(maximum.shape, 127.0), exponent)
    exponent = np.where(maximum > 0, exponent, 0).astype(np.int32)
    fine = np.ldexp(values, -exponent[..., None])
    codes = np.rint(fine).astype(np.int32)
    energy = np.sum(codes.astype(np.int64) ** 2, axis=-1)
    residual = np.ceil(np.abs(fine - codes) * 256).astype(np.int64)
    squared = np.sum(residual**2, axis=-1)
    logarithm = np.array(
        [int(x).bit_length() - 1 if x else 31 for x in energy.ravel()], np.int32
    ).reshape(energy.shape)
    bucket = np.where(
        squared == 0,
        0,
        np.where(squared <= 128 * 8192, 1, np.where(squared <= 128 * 12288, 2, 3)),
    )
    packets = ((exponent & 511) | (logarithm << 9) | (bucket << 14)).astype(np.uint16)
    # Construct every window by explicit origin indices, preserving region order.
    gathered = [[] for _ in range(6)]
    for region in range(n):
        for y, x in ((0, 0), (0, 2), (2, 0), (2, 2)):
            for output, array in zip(
                gathered, (values, codes, exponent, packets, energy, squared)
            ):
                cell = array[region, :, y : y + 4, x : x + 4]
                output.append(
                    cell.reshape(-1, 32, 128)
                    if array.ndim == 5
                    else cell.reshape(-1, 32)
                )
    return tuple(np.stack(a) for a in gathered)


def transform_axis(image):
    return np.stack(
        (
            image[..., 0, :] - image[..., 2, :],
            image[..., 1, :] + image[..., 2, :],
            -image[..., 1, :] + image[..., 2, :],
            image[..., 1, :] - image[..., 3, :],
        ),
        axis=-2,
    )


def transform_and_count(aligned):
    m, g = aligned.shape[:2]
    image = aligned.reshape(m, g, 2, 4, 4, 128).transpose(0, 1, 2, 5, 3, 4)
    out = transform_axis(transform_axis(image).swapaxes(-1, -2)).swapaxes(-1, -2)
    out = out.transpose(4, 5, 0, 1, 2, 3).reshape(16, m, g, 256).copy()
    # Remove common powers by repeated exact divisibility, not the tested OR/CTZ.
    nonzero = np.any(out != 0, axis=-1)
    for _ in range(15):
        even = nonzero & np.all((out % 2) == 0, axis=-1)
        out = np.where(even[..., None], out // 2, out)
    high = (out + 128) // 256
    low = out - 256 * high
    count = np.count_nonzero(high, axis=-1)
    vectors = np.sum(np.any(low != 0, axis=-1).astype(np.int32) + (count > 0), axis=0)
    return vectors, count, np.max(np.abs(high), axis=-1)


def round_scaled(value, power, upward):
    shift = power + 32
    if shift >= 0:
        return value * (1 << shift)
    quotient, remainder = divmod(value, 1 << -shift)
    return quotient + bool(upward and remainder)


def bound_oracle(packets, energy, residual, h, mode):
    exponent = packets.astype(np.int32) & 511
    exponent = np.where(exponent < 256, exponent, exponent - 512)
    log = (packets >> 9) & 31
    bucket = packets >> 14
    live = log != 31
    anchor = (
        int(exponent[live | (bucket > 0)].max()) if np.any(live | (bucket > 0)) else 0
    )
    common = (
        max(int(exponent[live].min()), int(exponent[live].max()) - h)
        if live.any()
        else 0
    )
    lower = birth = alignment = 0
    for j in range(len(packets)):
        power = 2 * (int(exponent[j]) - anchor)
        if mode == 0:
            lo = 1 << int(log[j]) if live[j] else 0
            hi = lo * 2 - 1 if live[j] else 0
            error, fractional = (0, 256, 384, 512)[bucket[j]], -4
        elif mode == 1:
            lo = hi = int(energy[j])
            error, fractional = int(residual[j]), -16
        else:
            lo, hi = (4096, 128 * 127**2) if live[j] else (0, 0)
            error, fractional = 512 if live[j] or bucket[j] else 0, -4
        lower += round_scaled(lo, power, False)
        birth += round_scaled(error, power + fractional, True)
        if live[j] and exponent[j] < common:
            alignment += min(
                round_scaled(32, 2 * (common - anchor), True),
                round_scaled(hi, power, True),
            )
    return lower, birth, alignment


def accepts(bound, denominator):
    lower, birth, alignment = (int(x) for x in bound)

    def upper_root(x):
        root = isqrt(x)
        return root if root * root == x else root + 1

    return denominator * upper_root(alignment) + (denominator + 1) * upper_root(
        birth
    ) <= isqrt(lower)


def check_summary(record, choices, saved, norm):
    mask = choices >= 0
    row, group = np.indices(norm.shape)
    index = (choices.clip(0), row, group)
    # Preserve the report's declared reduction shape: compacting the mask
    # changes pairwise FP64 summation by a few ULP even when all terms agree.
    error = float(np.where(mask, saved["source_sse"][index], 0).sum())
    energy = float(norm[mask].sum())
    expected = dict(
        eligible_windows=int(mask.sum()),
        total_windows=int(mask.size),
        fallback_windows=int((~mask).sum()),
        eligible_source_sse=error,
        eligible_source_energy=energy,
        eligible_source_relative_l2=float(np.sqrt(error / energy)) if energy else 0,
        eligible_digit_vectors=int(saved["digit_vectors"][index][mask].sum()),
        same_eligible_h6_vectors=int(saved["digit_vectors"][6][mask].sum()),
        headroom_histogram={
            str(h): int(np.count_nonzero(choices == h)) for h in range(-1, 7)
        },
    )
    for key, value in expected.items():
        assert record[key] == value, key


def audit_operator(root, record):
    path = root / record["source_arrays"]
    assert digest(path) == record["source_arrays_sha256"]
    with np.load(path, allow_pickle=False) as archive:
        patches = archive["patches"]
    assert not np.any(patches.view(np.uint32) & 65535)
    original, codes, exponent, packets, energy, residual = header_oracle(patches)
    path = root / record["arrays"]
    assert digest(path) == record["arrays_sha256"]
    with np.load(path, allow_pickle=False) as archive:
        saved = {k: archive[k] for k in archive.files}
    for key, actual in (
        ("packets", packets),
        ("code_energy", energy),
        ("residual_upper", residual),
    ):
        np.testing.assert_array_equal(saved[key], actual)
    norm = np.sum(original**2, axis=(-1, -2))
    np.testing.assert_array_equal(saved["source_energy"], norm)
    fine = np.ldexp(codes.astype(np.float64), exponent[..., None])
    np.testing.assert_array_equal(
        saved["birth_sse"], np.sum((fine - original) ** 2, axis=(-1, -2))
    )
    active = np.any(codes != 0, axis=-1)
    smallest = np.where(active, exponent, 10000).min(-1)
    largest = np.where(active, exponent, -10000).max(-1)
    for h in range(7):
        common = np.where(active.any(-1), np.maximum(smallest, largest - h), 0)
        aligned = np.rint(
            np.ldexp(
                codes.astype(np.float64), exponent[..., None] - common[..., None, None]
            )
        ).astype(np.int32)
        error = np.sum(
            (np.ldexp(aligned.astype(np.float64), common[..., None, None]) - original)
            ** 2,
            axis=(-1, -2),
        )
        np.testing.assert_array_equal(saved["source_sse"][h], error)
        vectors, count, maximum = transform_and_count(aligned)
        for key, actual in (
            ("digit_vectors", vectors),
            ("high_nonzeros", count),
            ("high_maxima", maximum),
        ):
            np.testing.assert_array_equal(saved[key][h], actual)
        f = record["fixed_headroom"][h]
        assert f["source_sse"] == float(error.sum()) and f["digit_vectors"] == int(
            vectors.sum()
        )
        assert (
            f["high_nonzero_histogram"]
            == np.bincount(count.ravel(), minlength=257).tolist()
        )
        for row, group in np.ndindex(norm.shape):
            for mode in range(3):
                expected = bound_oracle(
                    packets[row, group],
                    energy[row, group],
                    residual[row, group],
                    h,
                    mode,
                )
                np.testing.assert_array_equal(
                    saved["bounds_q32"][mode, h, row, group], expected
                )
    maximum = np.max(np.abs(original), axis=(-1, -2))
    _, e = np.frexp(maximum)
    e -= 7
    e += maximum > np.ldexp(np.full(maximum.shape, 127.0), e)
    e = np.where(maximum > 0, e, 0)
    single = np.rint(np.ldexp(original, -e[..., None, None])).astype(np.int32)
    error = np.sum(
        (np.ldexp(single.astype(np.float64), e[..., None, None]) - original) ** 2,
        axis=(-1, -2),
    )
    np.testing.assert_array_equal(saved["single_sse"], error)
    np.testing.assert_array_equal(
        saved["single_vectors"], transform_and_count(single)[0]
    )
    assert record["single_window_q8"]["source_sse"] == float(error.sum())
    assert record["single_window_q8"]["digit_vectors"] == int(
        saved["single_vectors"].sum()
    )
    for m in range(3):
        for t, denominator in enumerate((200, 100, 50, 25)):
            for row, group in np.ndindex(norm.shape):
                possible = [
                    h
                    for h in range(7)
                    if accepts(saved["bounds_q32"][m, h, row, group], denominator)
                ]
                selected = possible[0] if possible else -1
                assert selected == saved["choices"][m, t, row, group]
                if selected >= 0:
                    assert saved["source_sse"][selected, row, group] <= norm[
                        row, group
                    ] / denominator**2 * (1 + 1e-12)
            check_summary(
                record["selections"][4 * m + t], saved["choices"][m, t], saved, norm
            )
    for t, denominator in enumerate((200, 100, 50, 25)):
        choices = np.full(norm.shape, -1, np.int8)
        for h in range(7):
            choices[
                (choices < 0) & (saved["source_sse"][h] <= norm / denominator**2)
            ] = h
        check_summary(record["observed_error_ceiling"][t], choices, saved, norm)
    return dict(
        capture=record["capture"],
        layer=record["layer"],
        windows=int(norm.size),
        source_values=patches.size,
        transformed_values=7 * 16 * norm.size * 256,
        decisions_checked=12 * norm.size,
        passed=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "array_evidence_audit.py", "experiment_evidence.py")
    )
    parent = json.loads(args.source.read_text())
    assert parent["status"] == "complete" and len(parent["operators"]) == 48
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        operators=[]
    )
    for old in parent["operators"]:
        result = audit_operator(ROOT, old)
        report["operators"].append(result)
        save_report(output / "report.json", report)
        print(json.dumps(result), flush=True)
    report.update(
        status="complete",
        elapsed_seconds=time.monotonic() - start,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()

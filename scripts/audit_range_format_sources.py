"""Independently reconstruct range-rule source codes, errors and valid counters.

This reference uses direct binary64 normalization and all midpoint comparisons,
not the producer's quarter carrier, factor selector or integer FP4 classifier.
It does not replay a changed full network or measure hardware energy.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from array_evidence_audit import array_identity, digest
from audit_lowbit_extension_vision import historical_sources
from experiment_evidence import save_report, source_provenance
from probe_lowbit_extension_vision import disk_guard
from probe_microscale_sources import SOURCES as OLD_SOURCES, source_groups


ROOT = Path(__file__).resolve().parents[1]
POLICY = "range-fp4-pot5"
SOURCES = tuple(dict.fromkeys((Path(__file__).name, *OLD_SOURCES)))


def reference(source):
    """Direct float normalization, scalar codebook oracle and valid-only layout."""
    x = source.reshape(-1, source.shape[-1]).astype(np.float64)
    maximum = np.max(np.abs(x), axis=-1)
    ratio = np.where(maximum > 0, maximum / 120, 1)
    exponent = np.ceil(np.log2(ratio)).astype(np.int16)
    u = np.ldexp(x, -exponent[:, None])
    codes = np.zeros((len(x), 256), np.int8)
    selected = np.zeros(len(x), bool)
    fine_values, fine_groups, wide_groups, layout = 0, 0, 0, 0
    for start in range(0, x.shape[-1], 32):
        values = u[:, start : start + 32]
        peak = np.max(np.abs(values), axis=-1)
        factor = np.where(peak <= 12, 1, np.where(peak <= 24, 2, 0))
        use = factor != 0
        selected |= use
        fine_values += int(use.sum()) * values.shape[-1]
        fine_groups += int(use.sum())
        q = 8 * np.rint(values / 8)
        for mu in (1, 2):
            rows = factor == mu
            cuts = mu * np.array([0.5, 1.5, 2.5, 3.5, 5, 7, 10])
            magnitude = np.abs(values[rows])[..., None]
            crossed = (magnitude > cuts) | (
                (magnitude == cuts) & (np.arange(7) % 2 == 1)
            )
            index = crossed.sum(axis=-1)
            levels = mu * np.array([0, 1, 2, 3, 4, 6, 8, 12])
            q[rows] = levels[index] * np.where(values[rows] < 0, -1, 1)
        codes[:, start : start + values.shape[-1]] = q.astype(np.int8)
        wide = (~use) & np.any((q / 8 < -8) | (q / 8 > 7), axis=-1)
        wide_groups += int(wide.sum())
        layout += int(((np.where(wide, 5, 4) * values.shape[-1] + 7) // 8).sum())
    microgroups = len(x) * ((x.shape[-1] + 31) // 32)
    modes = len(x) * ((2 * ((x.shape[-1] + 31) // 32) + 7) // 8)
    counts = dict(
        source_values=x.size,
        active_groups=int((maximum > 0).sum()),
        fine_groups=int((selected & (maximum > 0)).sum()),
        fine_encoder_values=fine_values,
        coarse_encoder_values=x.size - fine_values,
        selected_fp4_microgroups=fine_groups,
        selected_pot5_microgroups=microgroups - fine_groups,
        selected_pot5_wide_microgroups=wide_groups,
        microgroup_range_comparisons=2 * microgroups,
        source_threshold_comparisons=3 * fine_values,
        integer_pot5_roundings=x.size - fine_values,
        microgroup_mode_bytes=modes,
        proposed_source_layout_bytes=layout + modes + 2 * len(x),
    )
    reconstructed = np.ldexp(
        codes[:, : x.shape[-1]].astype(np.float64), exponent[:, None]
    )
    errors = np.square(reconstructed - x).sum(axis=-1).reshape(source.shape[:-1])
    return codes[:, None, :], exponent[:, None], errors, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    disk_guard()
    campaign = json.loads((args.campaign / "report.json").read_text())
    parent_path = ROOT / campaign["parent_report"]
    assert digest(parent_path) == campaign["parent_report_sha256"]
    parent = json.loads(parent_path.read_text())
    assert campaign["status"] == parent["status"] == "complete"
    historical_sources(ROOT, campaign)
    historical_sources(ROOT, parent)
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    result = dict(
        status="running",
        **source_provenance(ROOT, SOURCES),
        campaign_report_sha256=digest(args.campaign / "report.json"),
        parent_report_sha256=digest(parent_path),
        entries=[],
        mismatches=[],
        limitations=[
            "Independent source codes, valid-only counters and saved error arrays; no hidden-model replay, physical packing or hardware energy."
        ],
    )
    started = time.monotonic()
    assert len(parent["entries"]) == len(campaign["entries"]) == 336
    for index, (old, entry) in enumerate(
        zip(parent["entries"], campaign["entries"], strict=True)
    ):
        for key, value in old.items():
            if key not in ("groups", "arrays", "arrays_sha256"):
                assert entry[key] == value
        assert digest(ROOT / entry["arrays"]) == entry["arrays_sha256"]
        assert digest(ROOT / old["arrays"]) == old["arrays_sha256"]
        values_checked = 0
        with np.load(ROOT / entry["arrays"], allow_pickle=False) as stored, np.load(
            ROOT / old["arrays"], allow_pickle=False
        ) as controls:
            for g, (source, record) in enumerate(
                zip(source_groups(ROOT, old), entry["groups"], strict=True)
            ):
                assert array_identity(source) == record["source_identity"]
                codes, exponent, error, counts = reference(source)
                actual = record["cases"][POLICY]
                assert array_identity(codes) == actual["identities"]["codes"]
                assert array_identity(exponent) == actual["identities"]["exponents"]
                np.testing.assert_array_equal(
                    error, stored[f"g{g}_{POLICY}_error_squared"]
                )
                assert np.all(error <= controls[f"g{g}_uniform5_error_squared"])
                assert float(error.sum()) == actual["sum_squared_error"]
                for key, expected in counts.items():
                    if actual["counts"][key] != expected:
                        result["mismatches"].append(
                            dict(
                                entry=index,
                                group=g,
                                field=key,
                                expected=expected,
                                recorded=actual["counts"][key],
                            )
                        )
                values_checked += source.size
        result["entries"].append(
            dict(
                entry=index,
                source_values=values_checked,
                codes_exponents_errors_and_source_bound_pass=True,
            )
        )
    result.update(
        status="complete" if not result["mismatches"] else "failed",
        elapsed_seconds=time.monotonic() - started,
    )
    save_report(output / "report.json", result)
    print(
        json.dumps({key: value for key, value in result.items() if key != "entries"}),
        flush=True,
    )
    if result["mismatches"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

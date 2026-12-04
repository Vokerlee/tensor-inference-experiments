"""Check saved cohort reservations without importing the planner or encoder.

Verifies captured crop identities, recorded-cost admission, concrete format
sizes, contiguous/maximal partitions and separate weight-memory edges. Source
error metrics and hidden floating/code values are not recomputed by this audit.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from spatial_order_audit import verify as verify_order


ROOT = Path(__file__).resolve().parents[1]


def rounded(value):
    return ((value + 63) // 64) * 64


def check_plan(observation, row, channels, lengths):
    """Independent arithmetic inventory; no producer footprint/plan imports."""
    contract = row["contract"]
    count = observation["crop_size"] ** 2 // 16
    scratch = observation["scratch"]
    assert contract["encoder_workspace_bytes"] == scratch["encoder"]
    assert contract["receiver_workspace_bytes"] == scratch["receiver"]
    state_bytes = contract["state_word_bytes"]
    assert state_bytes in (2, 4)
    groups = channels // 256
    full_rhs = contract["rhs_residency"] == "all-groups"
    assert contract["rhs_residency"] in ("one-group", "all-groups")
    rhs_groups = groups if full_rhs else 1
    rhs = rhs_groups * 32768 + rounded(2 * rhs_groups)
    direct = observation["case"].startswith("direct-pot")

    def usage(first, stop):
        packets, rows = stop - first, (stop - first) * 16
        if direct:
            bits = int(observation["case"].split("pot")[1])
            payload = groups * rounded(rows * (2 + 32 * bits))
            cache = 0
        else:
            payload = sum(lengths[first:stop]) + rounded(4 * (packets + 1))
            cache = rounded(packets * 4)
        return (
            payload,
            cache,
            payload + cache + rhs + scratch["encoder"],
            rows * 128 * state_bytes + scratch["receiver"],
        )

    assert row["feasible"], "these campaign budgets must fit at least one packet"
    start, loaded = 0, 0
    for cohort in row["cohorts"]:
        assert cohort["first_packet"] == start
        stop = cohort["stop_packet"]
        assert start < stop <= count
        payload, cache, argument, result = usage(start, stop)
        assert cohort == dict(
            first_packet=start,
            stop_packet=stop,
            dense_rows=(stop - start) * 16,
            source_bytes=payload,
            mode_cache_bytes=cache,
            rhs_reserved_bytes=rhs,
            encoder_workspace_bytes=scratch["encoder"],
            argument_peak_bytes=argument,
            dense_partial_state_bytes=(stop - start) * 16 * 128 * state_bytes,
            receiver_workspace_bytes=scratch["receiver"],
            result_peak_bytes=result,
        )
        assert (
            argument <= contract["argument_bytes"]
            and result <= contract["result_bytes"]
        )
        if stop < count:
            _, _, next_argument, next_result = usage(start, stop + 1)
            assert (
                next_argument > contract["argument_bytes"]
                or next_result > contract["result_bytes"]
            )
        loaded += payload
        start = stop
    assert start == count
    cohorts = len(row["cohorts"])
    programs = 1 if groups == 1 else cohorts * groups
    fetches = groups if full_rhs else programs
    expected = dict(
        cohort_count=cohorts,
        rhs_array_programming_events=programs,
        rhs_array_programming_code_bytes=programs * 32768,
        rhs_backing_fetch_events=fetches,
        rhs_backing_code_bytes=fetches * 32768,
        source_loaded_bytes=loaded,
        final_fp32_output_bytes=count * 16 * 128 * 4,
        dense_partial_state_rows=count * 16,
        raw_feedback_bytes=2 * (groups - 1) * count * 16 * 128 * state_bytes,
    )
    assert all(row[key] == value for key, value in expected.items())
    return cohorts


def check_modes(observation, data, channels):
    size, case = observation["crop_size"], observation["case"]
    widths = data[f"h{size}.{case}.widths"]
    prefix = f"h{size}.{case}"
    assert widths.shape == (size**2 // 16, 16)
    assert np.isin(widths, (0, 4, 6, 8)).all()
    assert observation["matrix_rows"] == int(np.count_nonzero(widths))
    groups, lengths = channels // 256, []
    for modes in widths:
        active = int(np.count_nonzero(modes))
        # Header64; each K256 strip aligns independently. No PacketLayout import.
        lengths.append(64 + groups * rounded(2 * active + 32 * int(modes.sum())))
    assert lengths == observation["packet_lengths"]
    expected_counts = {str(b): int(np.count_nonzero(widths == b)) for b in (0, 4, 6, 8)}
    assert expected_counts == observation["mode_counts"]
    order = case.split("-", 2)[2]
    keys = 16 * (9 if order == "ascending" else 2) if order != "fixed" else 0
    fine, stats = 16 * channels + 32 * groups, 3 * 16 * groups * 8 + 16 * 8 * 2 + 12
    assert observation["scratch"] == dict(
        encoder=rounded(32768 + fine + stats + keys),
        receiver=57344,
        fine_code_staging=fine,
        statistic_state=stats,
        order_key_bank=keys,
    )
    mapping = {
        "widths": "widths",
        "omission_upper_error": "omission_upper",
        "drop_indices": "drop_indices",
        "lower_coefficient_norm": "lower_norm",
        "upper_coefficient_error": "upper_error",
    }
    arrays = {f"x-{key}": data[f"{prefix}.{value}"] for key, value in mapping.items()}
    inventory = observation["ordering"]
    call = dict(
        trace_prefix="x",
        source_order_comparators=inventory["comparator_evaluations"],
        source_order_key_bits=inventory["comparator_key_bits"],
        source_order_tag_bits=inventory["comparator_tag_bits"],
        source_order_network_depth=inventory["network_depth"],
        source_order_leading_bit_values=inventory["leading_bit_values"],
        source_drop_admissions=len(widths) * 15,
    )
    checked = verify_order(
        call, arrays, f"energy-t{observation['tolerance_bits']}", 4, order
    )
    assert observation["source_square_values"] == 3 * size**2 * channels
    assert observation["source_transform_scalar_adds"] == 40 * len(widths) * channels
    return lengths, checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "spatial_order_audit.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    evidence = args.evidence.resolve()
    evidence.relative_to(ROOT)
    parent = json.loads(evidence.read_text())
    assert parent["status"] == "complete"
    arrays = (ROOT / parent["arrays"]).resolve()
    arrays.relative_to(ROOT)
    assert digest(arrays) == parent["arrays_sha256"]
    native = (ROOT / parent["native_arrays"]).resolve()
    native.relative_to(ROOT)
    assert digest(native) == parent["native_arrays_sha256"]
    channels = parent["settings"]["channels"]
    with np.load(native, allow_pickle=False) as data:
        source = data["source"]
    capture = ROOT / parent["capture_report"]
    assert digest(capture) == parent["capture_report_sha256"]
    shape = json.loads(capture.read_text())["calls"][0]["source_shape"]
    source = source.reshape(shape[1:])
    identities = {
        size: array_identity(source[:size, :size].copy())
        for size in parent["settings"]["crop_sizes"]
    }
    checked_plans = checked_cohorts = checked_tiles = 0
    with np.load(arrays, allow_pickle=False) as data:
        for observation in parent["observations"]:
            assert (
                observation["source_identity"] == identities[observation["crop_size"]]
            )
            if observation["case"].startswith("direct-pot"):
                lengths = []
                assert observation["matrix_rows"] == observation["crop_size"] ** 2
                assert observation["scratch"] == dict(
                    encoder=32768,
                    receiver=16384,
                    fine_code_staging=0,
                    statistic_state=0,
                    order_key_bank=0,
                )
            else:
                lengths, count = check_modes(observation, data, channels)
                checked_tiles += count
            contracts = set()
            for row in observation["capacity_cases"]:
                contract = row["contract"]
                contracts.add(
                    (
                        contract["argument_bytes"],
                        contract["result_bytes"],
                        contract["state_word_bytes"],
                        contract["rhs_residency"],
                    )
                )
                checked_cohorts += check_plan(observation, row, channels, lengths)
                checked_plans += 1
            expected = {
                (a, r, s, w)
                for a in parent["settings"]["capacities_bytes"]
                for r in parent["settings"]["capacities_bytes"]
                for s in (2, 4)
                for w in ("one-group", "all-groups")
            }
            assert (
                len(observation["capacity_cases"]) == len(contracts)
                and contracts == expected
            )
    direct_bits = tuple(parent["settings"].get("direct_bits", (8, 6, 4)))
    assert direct_bits in ((8, 6, 4), (8, 7, 6, 5, 4))
    expected_cases = {
        (size, case)
        for size in parent["settings"]["crop_sizes"]
        for case in (
            *(f"direct-pot{bits}" for bits in direct_bits),
            *(
                f"haar-t{t}-{o}"
                for t in (4, 6)
                for o in ("fixed", "ascending", "leading-bit")
            ),
        )
    }
    assert {
        (o["crop_size"], o["case"]) for o in parent["observations"]
    } == expected_cases
    assert len(parent["observations"]) == len(expected_cases)
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            evidence=str(evidence.relative_to(ROOT)),
            evidence_sha256=digest(evidence),
            checked_plans=checked_plans,
            checked_cohorts=checked_cohorts,
            checked_admission_tiles=checked_tiles,
            observation_count=len(parent["observations"]),
            limitations=[
                "Saved costs replayed; original floating/code statistics and source-error metrics not independently rederived",
                "No physical bank/port/energy or full-network quality proof",
            ],
        ),
    )


if __name__ == "__main__":
    main()

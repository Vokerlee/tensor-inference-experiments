"""Audit where Wan's gather mechanism can transfer to the full LTX decoder."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from math import prod
from pathlib import Path

from conv_bank_deadlines import bank_of
from ltx_banked_lowering_schedule import BANKS, DEPTH, PATCH, WORD_BYTES, WORD_VALUES, source


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/statistics"
CAPTURES = REPORTS / "2026-12-02-ltx-native-convolution-captures"
ENCODED = REPORTS / "2026-12-02-ltx-full-encoded-decoder"
REQUEST = (REPORTS / "2026-12-02-ltx-complete-request-work"
           / "ltx-full-request-shapes-20261202/report.json.gz")
RHS_PORT = 4096
VECTOR_LANES = 128
WIDTH = BANKS * WORD_BYTES


def div_up(amount, width):
    return (amount + width - 1) // width


def read_report(path, traffic):
    data = path.read_bytes()
    traffic[str(path.relative_to(REPORTS))] = sha256(data).hexdigest()
    return json.loads(gzip.decompress(data))


def concurrent_read_budget(arrivals, forced):
    if not forced:
        return dict(lower=0, feasible=0)

    # Bank b's row i is ready at i+1 and must be captured before tick i+DEPTH.
    # This greedy candidate only has one reader per bank and grants at most
    # the specified number of banks an independent read in a write tick.
    def admitted(read_groups):
        front = [0] * BANKS
        for tick in range(1, arrivals):
            if any(row < forced and row + DEPTH <= tick for row in front):
                return False
            available = sorted((row, bank) for bank, row in enumerate(front)
                               if row < forced and row < tick)
            for _, bank in available[:read_groups]:
                front[bank] += 1
        return all(row == forced for row in front)

    lower = div_up(forced * BANKS, arrivals - 1)
    feasible = next(width for width in range(lower, BANKS + 1) if admitted(width))
    return dict(lower=lower, feasible=feasible)


def burst(channels, frames, layout):
    """Reuse the archived bank mapping on the actual one- or two-frame source."""
    assert channels % (BANKS * WORD_VALUES) == 0
    assert (frames, *PATCH[1:]) in ((3, 6, 6), (4, 6, 6))
    chunks = channels // WORD_VALUES
    shape = frames * prod(PATCH[1:])
    words_per_bank = shape * chunks // BANKS
    birth, overwritten, writes = source(chunks, layout, write_gap=1)
    occupied = set(range(words_per_bank))
    assert all(set(w for w in bank if w < words_per_bank) == occupied for bank in writes)
    words = sorted((t, word, bank_of(word, BANKS, layout))
                   for word, t in birth.items() if word[0] < frames * PATCH[1])
    per_tick = Counter(t for t, _, _ in words)
    assert len(per_tick) == words_per_bank and set(per_tick.values()) == {BANKS}
    early = [(ready, overwritten[word], bank) for ready, word, bank in words
             if overwritten[word] is not None and overwritten[word] < words_per_bank]
    assert len(early) == BANKS * max(0, words_per_bank - DEPTH)
    # Both single-port schedules transfer one complete striped group in a tick.
    # Just before a write would reuse a filled row, a paused writer grants its
    # read at the preceding gap. Read data may go to preparation or a holding
    # store. With an independent read port each row leaves one tick after write.
    served = [0] * BANKS
    for release, deadline, bank in early:
        assert release == served[bank] + 1 and deadline == served[bank] + DEPTH
        served[bank] += 1
    assert len(set(served)) == 1
    return dict(words_per_bank=words_per_bank, full_burst_bytes=words_per_bank * WIDTH,
                earliest_overwrite_tick=DEPTH if early else None,
                coincident_read_groups=concurrent_read_budget(words_per_bank, served[0]),
                mandatory_copy_bytes=len(early) * WORD_BYTES,
                extra_depth_bytes=len(early) * WORD_BYTES, minimum_write_gaps=served[0],
                single_port_ticks=2 * words_per_bank, independent_ticks=words_per_bank + 1,
                full_bank_write_ticks=words_per_bank)


def patch_modes(call, rhs_width, geometries):
    channels = call["input_shape"][1]
    shapes = [(4, call["paired_regions"]), (3, call["single_frame_regions"])]
    modes = []
    for frames, count in shapes:
        if not count:
            continue
        key = channels, frames
        if key not in geometries:
            aligned = burst(*key, "aligned")
            assert aligned == burst(*key, "rotated")
            geometries[key] = aligned
        bank = geometries[key]
        modes.append(dict(frames=frames, patches=count, **bank))
    max_patch = max(mode["full_burst_bytes"] for mode in modes)
    assert max_patch * call["maximum_patch_batch"] == call["maximum_patch_bytes"]
    rhs = call["prepared_weight_code_bytes"] + call["prepared_weight_scale_bytes"]
    floor = call["integer_partial_vectors"]
    assert floor == call["primary_integer_partial_vectors"] + call["tail_integer_partial_vectors"]
    return dict(
        layer=call["layer"], lowering=call["scheme"], channels=channels,
        native_macs=call["native_dense_macs"], dense_issue_ticks=floor,
        cold_rhs_bytes=rhs, cold_rhs_ticks=div_up(rhs, rhs_width),
        output_scalars=call["mathematical_output_scalars"], modes=modes,
        fixed_order_delivery_credit=sum(mode["patches"] * (mode["single_port_ticks"] - mode["independent_ticks"])
                                        for mode in modes),
    )


def aggregate(calls, vector_ticks):
    issue = sum(row["dense_issue_ticks"] for row in calls)
    rhs = sum(row["cold_rhs_ticks"] for row in calls)
    delta = sum(row["fixed_order_delivery_credit"] for row in calls)
    overflow_calls = [row for row in calls if any(mode["minimum_write_gaps"] for mode in row["modes"])]
    return dict(issues=issue, cold_rhs_ticks=rhs, vector_ticks=vector_ticks, fixed_order_delivery_credit=delta,
                cold_floor=max(issue, rhs, vector_ticks), resident_floor=max(issue, vector_ticks),
                calls_needing_pause=len(overflow_calls),
                issues_in_calls_needing_pause=sum(row["dense_issue_ticks"] for row in overflow_calls),
                macs_in_calls_needing_pause=sum(row["native_macs"] for row in overflow_calls))


def cases(native, full, rhs_width, geometries):
    for case in full["cases"]:
        if case["case"] == "original":
            continue
        assert len(case["calls"]) == len(native["calls"]) == 45
        assert all(a["layer"] == b["layer"] and a["input_shape"] == b["input_shape"]
                   and a["output_shape"] == b["output_shape"] and a["native_dense_macs"] == b["macs"]
                   for a, b in zip(case["calls"], native["calls"], strict=True))
        calls = [patch_modes(call, rhs_width, geometries) for call in case["calls"]]
        pairs = []
        for i, row in enumerate(calls):
            suffix = ".conv1.conv"
            if ".resnets." not in row["layer"] or not row["layer"].endswith(suffix):
                continue
            successor = calls[i + 1]
            assert successor["layer"] == row["layer"].removesuffix(suffix) + ".conv2.conv"
            assert row["output_scalars"] == successor["output_scalars"]
            # At least one vector lane-use per element for each of the
            # inter-convolution RMS, SiLU and the residual vector addition.
            vector = 3 * div_up(row["output_scalars"], VECTOR_LANES)
            pair = aggregate([row, successor], vector)
            pairs.append(dict(first=row["layer"], second=successor["layer"], **pair))
        assert len(pairs) == 20
        decoder = aggregate(calls, sum(pair["vector_ticks"] for pair in pairs))
        yield dict(case=case["case"], psnr=case["raw_vs_original"]["psnr_unit_range"],
                   calls=calls, pairs=pairs, decoder=decoder)


def run():
    traffic = {}
    request = read_report(REQUEST, traffic)
    evidence = []
    geometries = {}
    for resolution in (128, 256):
        native_path = CAPTURES / f"ltx-bitchecked-native{resolution}-20261202/report.json.gz"
        native = read_report(native_path, traffic)
        full = read_report(ENCODED / f"ltx-encoded-full{resolution}-20261202/report.json.gz", traffic)
        # Native geometry is identical across the full-decoder run and the
        # byte-checked parent even when their report file identities differ.
        assert sum(row["macs"] for row in native["calls"]) == native["native_dense_macs"]
        scope, = (r for r in request["scopes"]
                  if r["height"] == r["width"] == resolution and r["denoiser_guidance_batch"] == 2)
        step_cases = [row for row in scope["step_cases"] if row["steps"] in (1, 50)]
        configurations = list(cases(native, full, RHS_PORT, geometries))
        for config in configurations:
            print(resolution, config["case"], config["decoder"], flush=True)
        evidence.append(dict(resolution=resolution, native_dense_macs=native["native_dense_macs"],
                             pipelines=step_cases, configurations=configurations))
    return dict(archive_sha256=traffic, banks=BANKS, bank_depth=DEPTH, group_word_bytes=WORD_BYTES,
                rhs_rate=RHS_PORT, vector_lanes=VECTOR_LANES, evidence=evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + "\n")


if __name__ == "__main__":
    main()

"""One exact integer prefix before a proposed fixed-width return boundary.

Extends the existing I001 guarded-update component, not a new accumulator
identity. A matched FP32 near-core accumulator is an essential strong control.
No matrix multiplication, model, checkpoint or new tensor archive is used.
"""

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest, round_bf16
from experiment_evidence import save_report, source_provenance
from probe_integer_partial_codec import load_arrays, read_parent
from deferred_prefix_controls_private_20261208 import compact_fp32


def shifted_int32(values, shifts):
    # Same bounded alignment as the historical guarded-state pilot, evaluated
    # with INT64 only to check a proposed INT32 implementation's overflow.
    bounded = np.clip(shifts, 0, 31)[..., None]
    shifted = values.astype(np.int64) << bounded
    valid = ((shifts <= 31)[..., None] | (values == 0))
    valid &= (shifted >= -(1 << 31)) & (shifted < (1 << 31))
    return shifted, valid


def run(partials, exponents, reference, shift_limit, cohort):
    rows, groups, columns = partials.shape
    panels = columns // 128
    assert rows % cohort == 0 and exponents.shape == (rows, groups, panels)
    contexts = rows * panels
    q = np.zeros((rows, panels, 128), np.int32)
    exponent = np.full((rows, panels), 32767, np.int32)
    live = np.ones((rows, panels), bool)
    consumed = np.zeros_like(q, dtype=np.float32)
    ordinary = np.zeros_like(consumed)
    prefixes = np.zeros((rows, panels), np.int16)
    count = Counter(contexts=contexts, raw_vectors=contexts * groups,
                    fp32_near_core_returns=contexts)
    events = []
    for group in range(groups):
        incoming = partials[:, group].reshape(rows, panels, 128)
        incoming_exp = exponents[:, group]
        scaled = np.ldexp(incoming.astype(np.float32), incoming_exp[..., None])
        assert np.isfinite(scaled).all()
        ordinary += scaled
        minimum = np.minimum(exponent, incoming_exp)
        old_shifts = np.where(group == 0, 0, exponent - minimum)
        new_shifts = incoming_exp - minimum
        left, ok_left = shifted_int32(q, old_shifts)
        right, ok_right = shifted_int32(incoming, new_shifts)
        summed = left + right
        safe = (ok_left & ok_right & (summed >= -(1 << 23)) & (summed < (1 << 23))).all(axis=-1)
        # A configurable finite shifter, rather than an uncharged arbitrary shift.
        safe &= (old_shifts <= shift_limit) & (new_shifts <= shift_limit)
        safe &= (incoming_exp >= -126) & (incoming_exp <= 104)
        if cohort > 1:
            safe = np.repeat(safe.reshape(rows // cohort, cohort, panels).all(axis=1), cohort, axis=0)
        accept = live & safe
        first_failure = live & ~safe
        # Flush a single already-exact prefix, then DIRECT forever. Restarting
        # independent blocks would change the reference FP32 association.
        flush = first_failure & (prefixes > 0)
        if flush.any():
            previous = np.ldexp(q.astype(np.float32), exponent[..., None])
            consumed[flush] += previous[flush]
        direct = ~live | first_failure
        consumed[direct] += scaled[direct]
        count["prefix_flush_returns"] += int(flush.sum())
        count["direct_returns"] += int(direct.sum())
        count["first_failures"] += int(first_failure.sum())
        count["candidate_align_value_checks"] += int(live.sum()) * 128 * 2
        count["candidate_integer_lane_adds"] += int(live.sum()) * 128
        count["candidate_zero_distance_shifts"] += int(((old_shifts == 0) & live).sum() + ((new_shifts == 0) & live).sum()) * 128
        q[accept] = summed[accept].astype(np.int32)
        exponent[accept] = minimum[accept]
        prefixes[accept] += 1
        live[first_failure] = False
        # Offline numerical diagnostic only, never a deployed decision oracle.
        reconstructed = consumed.copy()
        if live.any():
            reconstructed[live] += np.ldexp(q[live].astype(np.float32), exponent[live, None])
        assert reconstructed.tobytes() == ordinary.tobytes()
        events.append(dict(group=group, accepted=int(accept.sum()), first_failures=int(first_failure.sum()),
                           flush_returns=int(flush.sum()), direct_returns=int(direct.sum()), live=int(live.sum())))
    if live.any():
        consumed[live] += np.ldexp(q[live].astype(np.float32), exponent[live, None])
    count["final_prefix_returns"] = int(live.sum())
    count["candidate_returns"] = count["prefix_flush_returns"] + count["direct_returns"] + count["final_prefix_returns"]
    count["returns_avoided"] = count["raw_vectors"] - count["candidate_returns"]
    assert consumed.reshape(rows, columns).tobytes() == reference.tobytes()
    assert count["candidate_returns"] <= count["raw_vectors"]
    return dict(counts=dict(count), prefix_length_histogram=np.bincount(prefixes.reshape(-1), minlength=groups + 1).tolist(), prefix_lengths=prefixes.tolist(),
                final_fp32_sha256=hashlib.sha256(consumed.tobytes()).hexdigest(),
                every_prefix_byte_exact=True, events=events)


def main():
    root = Path.cwd()
    source = root / "reports/statistics/2026-12-04-integer-partial-codec/ltx-integer-partial-arithmetic-20261203"
    parent, parent_sha = read_parent(source)
    assert parent["status"] == "complete"
    output = root / "results/ltx-deferred-prefix-controls-private-20261208"
    output.mkdir(exist_ok=False)
    report = dict(status="running", **source_provenance(root, ["probe_integer_partial_codec.py", "array_evidence_audit.py", "fp32_lattice_codec.py"]),
                  prototype_sha256=digest(Path(__file__)), helper_sha256=digest(Path(__file__).with_name("deferred_prefix_controls_private_20261208.py")), parent_report_sha256=parent_sha, calls=[],
                  scope=[
                      "Old twelve-call/four-row LTX INT8/POT integer partials; RNE and one SR control, not new media or the later contiguous128-token capture. No weights/new products/models/output arrays.",
                      "Existing I001 guarded INT24 state plus proposed pre-return placement. One exact prefix from zero; after first failure, prefix flush then original ascending-K DIRECT forever. No reassociated later chunks.",
                      "INT64 is an offline INT32-overflow oracle; signed24 stored integers, a common row/N128 exponent and bounded shifts. Arbitrary native FP8/BF16/non-POT values are outside this prototype domain.",
                      "Matched FP32 near-core accumulation always emits one final vector; this is a strong known baseline, not a new proposed method. Candidate return savings versus raw mode do not imply savings versus this control.",
                      "Fixed128-FP32 width retained, fewer packets requires a new accumulator/ISA mode upstream of the return boundary. No energy, physical cycles, synthesized control or task-quality claim; all incoming products remain required.",
                  ])
    save_report(output / "report.json", report)
    weights = {item["key"]: item for item in parent["weights"]}
    totals = {}
    for index, call in enumerate(parent["calls"]):
        with load_arrays(source, weights[call["checkpoint_key"]]) as metadata:
            weight_exponent, bias = metadata["weight_exponents"], metadata["bias"]
        with load_arrays(source, call) as arrays:
            fraction, exponent = np.frexp(arrays["source_scales"])
            assert (fraction == .5).all()
            exponents = (exponent - 1)[:, :, None] + weight_exponent[None]
            for mode in ("rne", "sr16"):
                partials = arrays[mode + "_integer_partials"]
                assert partials.shape[0] == 4 and np.abs(partials.astype(np.int64)).max() <= 256 * 127**2
                for cohort in (1, 4):
                    for shift_limit in (0, 1, 2, 4, 8, 31):
                        result = run(partials, exponents, arrays[mode + "_partial_fp32"], shift_limit, cohort)
                        assert round_bf16(arrays[mode + "_partial_fp32"] + bias).tobytes() == arrays[mode + "_partial_bf16"].tobytes()
                        result.update(call=index, rounding=mode, cohort=cohort, shift_limit=shift_limit,
                                      source_arrays=call["arrays"], source_arrays_sha256=call["arrays_sha256"],
                                      checkpoint_key=call["checkpoint_key"], shape=list(partials.shape))
                        report["calls"].append(result)
                        totals.setdefault(f"cohort{cohort}/shift{shift_limit}", Counter()).update(result["counts"])
                    result = compact_fp32(partials, exponents, arrays[mode + "_partial_fp32"], cohort)
                    result.update(call=index, rounding=mode, cohort=cohort, shift_limit=None,
                                  source_arrays=call["arrays"], source_arrays_sha256=call["arrays_sha256"],
                                  checkpoint_key=call["checkpoint_key"], shape=list(partials.shape), control="fp32-compute-compact-state")
                    report["calls"].append(result)
                    totals.setdefault(f"cohort{cohort}/fp32-compact", Counter()).update(result["counts"])
        save_report(output / "report.json", report)
        print("DEFERRED_PREFIX", index, flush=True)
    report.update(status="complete", totals={key: dict(value) for key, value in totals.items()})
    save_report(output / "report.json", report)
    print("TOTAL", report["totals"], flush=True)


if __name__ == "__main__":
    main()

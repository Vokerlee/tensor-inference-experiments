"""Replay exact accumulator state with bounded fast/secondary exception slots.

Data capacity is redistributed across tiers, not reduced globally. All-raw
fallback fits by construction. Tiers have no assumed physical energy or
latency; allocator, metadata and staging costs remain explicit obligations.
Only previously sampled four-row operator data are used, not new inference.
"""

import argparse
import hashlib
from pathlib import Path
import struct

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from pooled_accumulator_audit import audit
from pooled_accumulator_storage import PooledQuadStore
from probe_integer_partial_codec import equal_bits, load_arrays, read_parent


ROOT = Path(__file__).resolve().parents[1]


def replay(scaled, reference, arrays, *, fast_slots):
    groups, blocks = arrays["written_words"].shape
    if scaled.shape != (4, groups, blocks * 128):
        raise ValueError("four rows and matching retained N128 reference required")
    store = PooledQuadStore(blocks, fast_slots=fast_slots)
    inventory = store.inventory()
    reads = np.zeros((groups, blocks, 2), dtype=np.uint8)
    writes = np.zeros_like(reads)
    locations = np.empty((groups, blocks), dtype=np.int32)
    widths = np.empty((groups, blocks), dtype=np.uint8)
    history, prefixes = [], []
    current = np.empty((4, blocks * 128), dtype=np.float32)
    for group in range(groups):
        for block in range(blocks):
            section = slice(block * 128, (block + 1) * 128)
            if group:
                previous, _, _ = store.load(block)
                reads[group, block] = list(store.last_access.values())
            else:
                previous = np.zeros((4, 128), dtype=np.float32)
            updated = previous + scaled[:, group, section]
            widths[group, block] = store.store(
                block, updated, arrays["selected_exponent"][group, :, block]
            )
            writes[group, block] = list(store.last_access.values())
            # Diagnostic decoder verification is not another modeled HW load.
            equal_bits(store.load(block)[0], updated)
            current[:, section] = updated
            slot = struct.unpack_from("<I", store.control[block].tobytes(), 9)[0]
            locations[group, block] = -1 if slot == (1 << 32) - 1 else slot
        prefixes.append(hashlib.sha256(current.tobytes()).hexdigest())
        if prefixes[-1] != reference["prefix_sha256"][group]:
            raise ValueError("pooled recurrence changed the original FP32 prefix")
        info = store.inventory()
        history.append(
            [
                info[key]
                for key in (
                    "allocations",
                    "frees",
                    "live_fast_exceptions",
                    "live_secondary_exceptions",
                )
            ]
        )
    if not np.array_equal(widths, arrays["written_words"]):
        raise ValueError(
            "pooled exact admission differs from audited fixed-slab reference"
        )
    equal_bits(current, arrays["final_fp32"])
    evidence = dict(
        reads=reads,
        writes=writes,
        locations=locations,
        pool_history=np.array(history, dtype=np.int32),
        base_words=store.base,
        fast_pool=store.fast,
        secondary_pool=store.secondary,
        control=store.control,
        free_fast=np.array(sorted(store.free_fast), dtype=np.int32),
        free_secondary=np.array(sorted(store.free_secondary), dtype=np.int32),
        final_fp32=current,
    )
    independent = audit(
        widths,
        arrays["selected_exponent"],
        arrays["final_bank_words"],
        arrays["final_control"],
        evidence,
        fast_slots,
    )
    metadata_bytes = 2 * (groups - 1) * blocks * 16
    return (
        dict(
            fast_slots=fast_slots,
            secondary_slots=blocks - fast_slots,
            initial_inventory=inventory,
            final_inventory=store.inventory(),
            **independent,
            prefix_sha256=prefixes,
            baseline_fp32_feedback_bytes=reference["baseline_feedback_bytes"],
            feedback_control16_bytes=metadata_bytes,
            feedback_data_bytes=(
                independent["feedback_fast_words"]
                + independent["feedback_secondary_words"]
            )
            * 512,
            feedback_fast_bytes=independent["feedback_fast_words"] * 512,
            feedback_secondary_bytes=independent["feedback_secondary_words"] * 512,
            neighbor_relocation_bytes=0,
            no_raw_loss_or_pool_exhaustion=True,
        ),
        evidence,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "pooled_accumulator_storage.py",
            "pooled_accumulator_audit.py",
            "quad_accumulator_storage.py",
            "fp32_lattice_codec.py",
            "probe_integer_partial_codec.py",
            "integer_partial_codec.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    parent, parent_sha = read_parent(args.parent)
    reference, reference_sha = read_parent(args.reference)
    if parent["status"] != "complete" or reference["status"] != "complete":
        raise ValueError("complete immutable parent and reference required")
    if reference["parent_report_sha256"] != parent_sha:
        raise ValueError("reference and parent identity differ")
    cases = {
        (row["call"], row["rounding"], row["control"]): row
        for row in reference["calls"]
    }
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    for index, call in enumerate(parent["calls"]):
        with load_arrays(args.parent, call) as source:
            for rounding in ("rne", "sr16"):
                for control in ("original", "nonbinary-rescale-stress"):
                    case = cases[index, rounding, control]
                    scaled = source[rounding + "_scaled_partials"]
                    if control != "original":
                        scaled = scaled * np.float32(1.1)
                    with load_arrays(args.reference, case) as expected:
                        for fast_slots in (0, 2, 4):
                            counts, arrays = replay(
                                scaled, case, expected, fast_slots=fast_slots
                            )
                            name = f"call{index:03d}-{rounding}-{control}-fast{fast_slots}.npz"
                            np.savez_compressed(args.output / name, **arrays)
                            records.append(
                                dict(
                                    call=index,
                                    rounding=rounding,
                                    control=control,
                                    reference_arrays_sha256=case["arrays_sha256"],
                                    arrays=name,
                                    arrays_sha256=digest(args.output / name),
                                    **counts,
                                )
                            )
        print("Checked all tiers for call", index, flush=True)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            parent_report_sha256=parent_sha,
            reference_report_sha256=reference_sha,
            calls=records,
            limitations=[
                "Four selected rows, not a full-network output trace or accuracy evaluation",
                "Fast and secondary data slots together equal raw FP32 data capacity",
                "Secondary reservations and accesses are charged; no global capacity reduction",
                "Free-index stack capacity is explicit; heap latency/logic and control cache are not hardware",
                "16-byte control transfer is an alternative inventory, not measured port cost",
                "Actual incoming/old-state/adder buffers and physical memory energy remain unmeasured",
            ],
        ),
    )


if __name__ == "__main__":
    main()

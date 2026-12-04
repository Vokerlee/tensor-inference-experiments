"""Replay exact recurrent FP32 slab storage on retained operator partials.

No model execution, GPU timing or target energy measurement. Four selected
rows form each hypothetical slab; actual full-layer producer order is not
known. Original FP32 addition order is preserved, rather than replaced by
an integer accumulator. A nonbinary scale stress is a synthetic negative
control, not an alternative quantizer's network-quality evaluation.
"""

import argparse
from pathlib import Path

import numpy as np

from array_evidence_audit import digest, round_bf16
from experiment_evidence import save_report, source_provenance
from probe_integer_partial_codec import equal_bits, load_arrays, read_parent
from quad_accumulator_storage import QuadStore


ROOT = Path(__file__).resolve().parents[1]


def replay(scaled, exponents):
    """Use actual stored state at every update and count feedback separately."""
    if scaled.dtype != np.float32 or scaled.ndim != 3:
        raise ValueError("FP32 M/G/N partials required")
    rows, groups, columns = scaled.shape
    if rows != 4 or columns % 128 or exponents.shape != (4, groups, columns // 128):
        raise ValueError("four rows, N128 panels and matching exponents required")
    panels = columns // 128
    store = QuadStore(panels)
    common = np.full((4, panels), 32767, dtype=np.int32)
    reference = np.zeros((4, columns), dtype=np.float32)
    read_words = np.zeros((groups, panels), dtype=np.uint8)
    written_words = np.zeros_like(read_words)
    loaded_control = np.zeros_like(read_words)
    selected_exponent = np.empty((groups, 4, panels), dtype=np.int16)
    prefix_hashes = []
    import hashlib

    for group in range(groups):
        reference += scaled[:, group]
        for panel in range(panels):
            section = slice(panel * 128, (panel + 1) * 128)
            if group:
                previous, previous_ell, words = store.load(panel)
                read_words[group, panel] = words
                loaded_control[group, panel] = 1
                np.testing.assert_array_equal(previous_ell, common[:, panel])
            else:
                previous = np.zeros((4, 128), dtype=np.float32)
            updated = previous + scaled[:, group, section]
            equal_bits(updated, reference[:, section])
            common[:, panel] = np.minimum(common[:, panel], exponents[:, group, panel])
            written_words[group, panel] = store.store(panel, updated, common[:, panel])
            restored, ell, _ = store.load(panel)
            equal_bits(restored, updated)
            np.testing.assert_array_equal(ell, common[:, panel])
        selected_exponent[group] = common
        prefix_hashes.append(hashlib.sha256(reference.tobytes()).hexdigest())
    actual = np.concatenate([store.load(panel)[0] for panel in range(panels)], axis=1)
    equal_bits(actual, reference)
    # Only k<G state is truly fed back. The terminal slab is not required by
    # a fused final consumer and is excluded from the feedback store count.
    feedback_data_words = int(read_words.sum() + written_words[:-1].sum())
    feedback_control_records = int(loaded_control.sum() + (groups - 1) * panels)
    baseline_feedback_words = 8 * (groups - 1) * panels
    charges = {}
    for label, per_record in (
        ("control16", 16),
        ("control64", 64),
        ("control512", 512),
    ):
        charges[label] = (
            feedback_data_words * 512 + feedback_control_records * per_record
        )
    counts = dict(
        intermediate_quads=(groups - 1) * panels,
        intermediate_raw_quads=int((written_words[:-1] == 4).sum()),
        intermediate_compressed_quads=int((written_words[:-1] == 3).sum()),
        baseline_feedback_data_words=baseline_feedback_words,
        actual_feedback_data_words=feedback_data_words,
        feedback_control_records=feedback_control_records,
        baseline_feedback_bytes=baseline_feedback_words * 512,
        feedback_bytes_by_control_access=charges,
        reserved_fp32_data_bytes=panels * 2048,
        reserved_control_bytes=panels * 16,
        proposed_full_quad_staging_bytes=2048,
        relocation_bytes=0,
        near_core_retention_final_output_bytes=4 * columns * 4,
        near_core_retention_feedback_sram_bytes=0,
        fp32_vector_additions=4 * groups * panels,
    )
    arrays = dict(
        read_words=read_words,
        written_words=written_words,
        loaded_control=loaded_control,
        selected_exponent=selected_exponent,
        final_fp32=actual,
        final_bank_words=store.words,
        final_control=store.control,
    )
    return counts, arrays, prefix_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "fp32_lattice_codec.py",
            "quad_accumulator_storage.py",
            "probe_integer_partial_codec.py",
            "integer_partial_codec.py",
            "experiment_evidence.py",
            "array_evidence_audit.py",
        ),
    )
    parent, parent_sha = read_parent(args.parent)
    if parent["status"] != "complete":
        raise ValueError("complete parent evidence required")
    args.output.mkdir(parents=True, exist_ok=False)
    weights = {record["key"]: record for record in parent["weights"]}
    records = []
    for index, call in enumerate(parent["calls"]):
        with load_arrays(args.parent, weights[call["checkpoint_key"]]) as data:
            weight_exponent, bias = data["weight_exponents"], data["bias"]
        with load_arrays(args.parent, call) as data:
            fraction, exponent = np.frexp(data["source_scales"])
            if not (fraction == 0.5).all():
                raise ValueError("parent positive binary source scales required")
            exponents = (exponent - 1)[:, :, None] + weight_exponent[None]
            for rounding in ("rne", "sr16"):
                for control in ("original", "nonbinary-rescale-stress"):
                    scaled = data[rounding + "_scaled_partials"]
                    if control != "original":
                        scaled = scaled * np.float32(1.1)
                    counts, arrays, prefixes = replay(scaled, exponents)
                    if control == "original":
                        equal_bits(
                            arrays["final_fp32"], data[rounding + "_partial_fp32"]
                        )
                        equal_bits(
                            round_bf16(arrays["final_fp32"] + bias),
                            data[rounding + "_partial_bf16"],
                        )
                    name = f"call{index:03d}-{rounding}-{control}.npz"
                    np.savez_compressed(args.output / name, **arrays)
                    records.append(
                        dict(
                            call=index,
                            rounding=rounding,
                            control=control,
                            shape=list(scaled.shape),
                            arrays=name,
                            arrays_sha256=digest(args.output / name),
                            parent_arrays_sha256=call["arrays_sha256"],
                            prefix_sha256=prefixes,
                            every_recurrent_fp32_prefix_byte_exact=True,
                            **counts,
                        )
                    )
                    print(
                        index,
                        rounding,
                        control,
                        counts["intermediate_raw_quads"],
                        flush=True,
                    )
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            parent_report_sha256=parent_sha,
            calls=records,
            limitations=[
                "Selected four-row operator samples, not full-model quality or actual producer traces",
                "Same reserved FP32 data capacity plus 16 bytes of control per slab",
                "16/64/512-byte control accesses are alternatives, not measured port costs",
                "Final output store excluded equally; all nonterminal feedback reads/writes included",
                "No near-core retention advantage assumed; no SRAM feedback may be necessary there",
                "No decoder/adder pipeline, arbitration, target timing, energy or novelty claim",
            ],
        ),
    )


if __name__ == "__main__":
    main()

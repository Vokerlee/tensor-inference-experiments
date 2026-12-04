"""Replay conditional bank layouts, output order and finite store queues.

Uses selected integer-partial rows, not a complete hardware output trace.
Orders are proposed legal tensor traversals; their weight/input costs are
not simulated. Store-service ticks are assumptions, not target-chip cycles.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, digest
from experiment_evidence import source_provenance, save_report
from integer_partial_codec import widths
from partial_bank_stream import HEADER, pack_segments, unpack_segments
from partial_bank_traffic import serve, transactions
from probe_integer_partial_codec import equal_bits, load_arrays, read_parent

ROOT = Path(__file__).resolve().parents[1]


def ordered(values, order):
    """[M,G,Npanel,...] -> one vector traversal; no omitted K groups."""
    axes = {"mgn": (0, 1, 2), "gnm": (1, 2, 0), "ngm": (2, 1, 0)}[order]
    return values.transpose(*axes, *range(3, values.ndim)).reshape(
        (-1, *values.shape[3:])
    )


def restore(values, shape, order):
    axes = {"mgn": (0, 1, 2), "gnm": (1, 2, 0), "ngm": (2, 1, 0)}[order]
    arranged = tuple(shape[axis] for axis in axes)
    inverse = tuple(axes.index(axis) for axis in range(3))
    return values.reshape((*arranged, *shape[3:])).transpose(
        *inverse, *range(3, len(shape))
    )


def retain(statistics, values):
    identity = array_identity(values)
    key = hashlib.sha256(
        (str(identity["dtype"]) + str(identity["shape"]) + identity["sha256"]).encode()
    ).hexdigest()
    if key not in statistics:
        statistics[key] = values
    return key


def accumulation_bounds(shape):
    rows, groups, panels, lanes = shape
    final = rows * panels
    return {
        "final_fp32_vectors": final,
        "whole_sampled_output_state_bytes": final * lanes * 4,
        "one_panel_all_sampled_rows_state_bytes": rows * lanes * 4,
        "near_core_retention_final_write_transactions": final,
        "sram_accumulation_read_modify_write_transactions": (2 * groups - 1) * final,
        "external_vector_additions": (groups - 1) * final,
        "scope": "Alternative accumulation boundaries; arithmetic, state ports, reuse latency and order changes are not free. Spill layouts below exclude later accumulation traffic.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "partial_bank_stream.py",
            "partial_bank_traffic.py",
            "integer_partial_codec.py",
            "probe_integer_partial_codec.py",
            "experiment_evidence.py",
            "array_evidence_audit.py",
        ),
    )
    parent, parent_sha = read_parent(args.parent)
    if parent["status"] != "complete":
        raise ValueError("complete parent arithmetic evidence required")
    weights = {record["key"]: record for record in parent["weights"]}
    records, statistics = [], {}
    for index, call in enumerate(parent["calls"]):
        with load_arrays(args.parent, weights[call["checkpoint_key"]]) as stored:
            weight_exponent = stored["weight_exponents"]
        with load_arrays(args.parent, call) as arrays:
            fraction, exponent = np.frexp(arrays["source_scales"])
            if not (fraction == 0.5).all():
                raise ValueError("positive POT source scales required")
            exponent = (exponent - 1)[:, :, None] + weight_exponent[None]
            if exponent.min() < -32768 or exponent.max() > 32767:
                raise ValueError("combined exponent outside INT16")
            exponent = exponent.astype(np.int16)
            for rounding in ("rne", "sr16"):
                q = arrays[rounding + "_integer_partials"]
                m, g, n = q.shape
                if n % 128:
                    raise ValueError("complete128-column panels required")
                cube = q.reshape(m, g, n // 128, 128)
                reference = arrays[rounding + "_scaled_partials"]
                case = {
                    "call": index,
                    "rounding": rounding,
                    "source_sha256": call["arrays_sha256"],
                    "partial_identity": array_identity(q),
                    "accumulation_bounds": accumulation_bounds(cube.shape),
                    "layouts": [],
                }
                configurations = [
                    ("continuous-mgn", "mgn", [m * g * (n // 128)]),
                    ("continuous-gnm", "gnm", [m * g * (n // 128)]),
                    ("gnm-streams", "gnm", [m] * (g * (n // 128))),
                    ("ngm-streams", "ngm", [m] * (g * (n // 128))),
                    ("per-vector", "mgn", [1] * (m * g * (n // 128))),
                ]
                for name, order, lengths in configurations:
                    vectors = ordered(cube, order)
                    scales = ordered(exponent, order)
                    classes = widths(vectors)
                    layout = {
                        "name": name,
                        "order": order,
                        "lengths_array": retain(
                            statistics, np.array(lengths, dtype=np.uint32)
                        ),
                        "widths_array": retain(statistics, classes),
                        "modes": [],
                    }
                    for mode in ("adaptive", "fixed24", "fp32"):
                        traffic = transactions(classes, lengths, mode=mode)
                        events = traffic.pop("per_vector_transactions")
                        current = {
                            **traffic,
                            "events_array": retain(statistics, events),
                            "service": [],
                        }
                        if mode != "fp32":
                            encoded = pack_segments(vectors, scales, lengths, mode=mode)
                            actual, actual_exponent = unpack_segments(encoded)
                            if not np.array_equal(
                                actual, vectors
                            ) or not np.array_equal(actual_exponent, scales):
                                raise ValueError(
                                    "segmented bank layout changed integers/exponents"
                                )
                            original = restore(actual, cube.shape, order).reshape(
                                q.shape
                            )
                            original_exponent = restore(
                                actual_exponent, exponent.shape, order
                            )
                            scaled = np.ldexp(
                                original.astype(np.float32).reshape(cube.shape),
                                original_exponent[..., None],
                            ).reshape(q.shape)
                            equal_bits(scaled, reference)
                            accumulated = np.zeros_like(
                                arrays[rounding + "_partial_fp32"]
                            )
                            for group in range(g):
                                accumulated += scaled[:, group]
                            equal_bits(accumulated, arrays[rounding + "_partial_fp32"])
                            if len(encoded.words) != traffic["data_transactions"]:
                                raise ValueError(
                                    "stored bank words disagree with transaction ledger"
                                )
                            if (
                                len(encoded.metadata)
                                + traffic["offset_directory_bytes"]
                                != traffic["metadata_bytes"]
                            ):
                                raise ValueError(
                                    "shared metadata/directory disagree with ledger"
                                )
                            current.update(
                                integer_and_exponent_byte_exact=True,
                                fp32_rescale_and_k_sum_byte_exact=True,
                                bank_words_sha256=hashlib.sha256(
                                    encoded.words.tobytes()
                                ).hexdigest(),
                                metadata_sha256=hashlib.sha256(
                                    encoded.metadata
                                ).hexdigest(),
                                offsets_sha256=hashlib.sha256(
                                    encoded.offsets.tobytes()
                                ).hexdigest(),
                            )
                        for service_period in (1, 2, 4):
                            for capacity in (2, 4):
                                latency = 2 if mode == "adaptive" else 0
                                result = serve(
                                    events,
                                    service_period=service_period,
                                    queue_capacity=capacity,
                                    observer_latency=latency,
                                )
                                admissions = result.pop("admission_ticks")
                                deltas = np.diff(admissions, prepend=0)
                                if deltas.max() > 65535:
                                    raise ValueError(
                                        "saved admission deltas exceed UINT16"
                                    )
                                current["service"].append(
                                    {
                                        "service_period": service_period,
                                        "ingress_period": 1,
                                        "queue_capacity": capacity,
                                        "observer_latency": latency,
                                        "admission_delta_array": retain(
                                            statistics, deltas.astype(np.uint16)
                                        ),
                                        "raw_observer_delay_bytes": latency * 512,
                                        "queue_payload_capacity_bytes": capacity * 512,
                                        "metadata_staging_bytes": (
                                            512 if mode != "fp32" else 0
                                        ),
                                        "packer_reservoir_bytes": (
                                            128 * 8 if mode != "fp32" else 0
                                        ),
                                        **result,
                                    }
                                )
                        layout["modes"].append(current)
                    case["layouts"].append(layout)
                records.append(case)
        print("Checked call", index, flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    target = args.output / "traces.npz"
    np.savez_compressed(target, **statistics)
    report = {
        "status": "complete",
        "scope": __doc__,
        **provenance,
        "parent_report_sha256": parent_sha,
        "arrays": target.name,
        "arrays_sha256": digest(target),
        "calls": records,
        "assumptions": {
            "banks": 128,
            "bank_word_bits": 32,
            "writer": "one shared data/metadata writer; abstract service periods1/2/4",
            "decoder_reads": "not timed; write transaction inventory only",
            "fixed24_directory": "derived from known stream lengths, no stored directory",
            "adaptive_directory": "UINT32 start/end word offsets when multiple streams",
            "sample_order": "selected native rows permuted into candidate layouts; not an observed hardware stream",
            "not_priced": "weight/input reorder, reader bandwidth, adder/scaler cost, bank technology, actual output-port change, full-network runtime or energy",
        },
    }
    save_report(args.output / "report.json", report)
    print(
        "Stored",
        len(records),
        "cases and",
        len(statistics),
        "deduplicated trace arrays",
        flush=True,
    )


if __name__ == "__main__":
    main()

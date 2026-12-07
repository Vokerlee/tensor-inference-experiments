"""Read-only partial-state storage ablations on shared FP32 products.

Selected format is fixed per comparator; these are established storage controls,
not an adaptive policy or a reproduction of HBQ/APSQ. Prefix error factors are
offline diagnostics, not hardware controller work. No extra GEMM is evaluated.
"""

import numpy as np

from array_evidence_audit import array_identity, round_bf16
from partial_state_storage import MODES, decode, encode
from projection_error_factors import components


class Probe:
    def __init__(self, shape):
        self.outputs = {mode: np.empty(shape, np.float32) for mode in MODES}
        self.states = {}
        self.failure = {}
        self.statistics = {
            mode: dict(
                stored_vectors=0,
                feedback_payload_write_bytes=0,
                feedback_payload_read_bytes=0,
                feedback_metadata_write_bytes=0,
                feedback_metadata_read_bytes=0,
                converted_values=0,
                decoded_values=0,
                range_observed_values=0,
                scale_header_rows=0,
                prefix_records=[],
                fp32_prefixes_verified=0,
            )
            for mode in MODES
        }

    def consume(self, first, group, groups, weighted, reference):
        for mode in MODES:
            if mode in self.failure:
                continue
            state = (
                weighted.copy()
                if group == 0
                else np.add(self.states[mode], weighted, dtype=np.float32)
            )
            if mode == "fp32":
                np.testing.assert_array_equal(
                    state.view(np.uint32), reference.view(np.uint32)
                )
                self.statistics[mode]["fp32_prefixes_verified"] += 1
            if group != groups - 1:
                try:
                    stored = encode(state, mode=mode)
                    reconstructed = decode(stored)
                except OverflowError as error:
                    self.failure[mode] = dict(
                        first=first,
                        group=group,
                        reason=str(error),
                        state_identity=array_identity(state),
                        maximum_absolute_value=float(np.abs(state).max()),
                    )
                    continue
                stats = self.statistics[mode]
                stats["stored_vectors"] += len(state)
                stats["feedback_payload_write_bytes"] += stored.payload.nbytes
                stats["feedback_payload_read_bytes"] += stored.payload.nbytes
                stats["feedback_metadata_write_bytes"] += stored.metadata_bytes
                stats["feedback_metadata_read_bytes"] += stored.metadata_bytes
                stats["converted_values"] += state.size if mode != "fp32" else 0
                stats["decoded_values"] += state.size if mode != "fp32" else 0
                stats["range_observed_values"] += (
                    state.size if mode == "scaled-fp16" else 0
                )
                stats["scale_header_rows"] += len(state) if mode == "scaled-fp16" else 0
                if mode != "fp32":
                    transfer = state.astype(np.float64) - reference.astype(np.float64)
                    local = reconstructed.astype(np.float64) - state.astype(np.float64)
                    factors = components(transfer, local)
                    stats["prefix_records"].append(
                        [
                            first,
                            group,
                            factors["remainder_sse"],
                            factors["weight_sse"],
                            factors["twice_inner_product"],
                            factors["total_sse"],
                        ]
                    )
                state = reconstructed
            self.states[mode] = state

    def finish_panel(self, first, bias):
        for mode in MODES:
            if mode not in self.failure:
                self.outputs[mode][:, first : first + 128] = (
                    self.states[mode] + bias[None]
                )

    def finish(self, baseline, reference, native, gate, metric):
        np.testing.assert_array_equal(
            self.outputs["fp32"].view(np.uint32), baseline.view(np.uint32)
        )
        cases = []
        for mode in MODES:
            if mode in self.failure:
                cases.append(
                    dict(
                        mode=mode,
                        status="unsupported-finite-range",
                        failure=self.failure[mode],
                        statistics=self.statistics[mode],
                    )
                )
                continue
            value = self.outputs[mode]
            cases.append(
                dict(
                    mode=mode,
                    status="complete",
                    output_identity=array_identity(value),
                    vs_fp32=metric(value, baseline, gate),
                    vs_native_weight_reference=metric(value, reference, gate),
                    bf16_store_vs_native=metric(round_bf16(value), native),
                    statistics=self.statistics[mode],
                )
            )
        return cases

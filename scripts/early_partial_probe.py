"""Read-only early state-header candidate on the unchanged projection products.

before_product() must run before the receiving multiply. All new-output maxima,
error factors and actual-max comparisons below are OFFLINE diagnostics only.
"""

import numpy as np

from array_evidence_audit import array_identity, round_bf16
from early_partial_header import encode, predict, prepare_weight_bound
from partial_state_storage import decode, encode as control_encode
from partial_exponent_envelope import (
    decode as decode_envelope,
    encode as encode_envelope,
)
from projection_error_factors import components


class Probe:
    def __init__(self, shape, *, bound_source="decoded"):
        if bound_source not in ("decoded", "metadata"):
            raise ValueError("decoded or metadata old-state bound required")
        self.bound_source = bound_source
        self.old_envelope = None
        self.output = np.empty(shape, np.float32)
        self.state = None
        self.pending = None
        self.failure = None
        self.statistics = dict(
            stored_vectors=0,
            feedback_payload_write_bytes=0,
            feedback_payload_read_bytes=0,
            feedback_metadata_write_bytes=0,
            feedback_metadata_read_bytes=0,
            old_state_range_observed_values=0,
            new_state_range_observed_values=0,
            integer_bound_products=0,
            source_bound_products=0,
            weight_bound_products=0,
            bound_additions=0,
            exponent_queries=0,
            weight_metadata_context_visits=0,
            weight_metadata_visit_bytes=0,
            converted_values=0,
            decoded_values=0,
            underflowed_nonzero_values=0,
            normalized_subnormal_values=0,
            differs_from_actual_max_scaled_words=0,
            header_records=[],
            prefix_records=[],
        )
        if bound_source == "metadata":
            self.statistics.update(
                encoded_exponent_observed_values=0,
                encoded_magnitude_or_values=0,
                old_envelope_rows=0,
                envelope_records=[],
            )

    def before_product(self, first, group, groups, source, weight, weight_steps):
        if self.failure is not None:
            return
        if self.pending is not None:
            raise ValueError("previous product not consumed")
        header = None
        if group != groups - 1:
            # This reduction is OFFLINE weight preparation, never a current-
            # input matrix operation. Only the two prepared scalars are live.
            metadata = prepare_weight_bound(weight[0], weight_steps)
            try:
                header = predict(
                    source_steps=source.steps[0],
                    centers=source.centers[0],
                    refined=source.refined[0],
                    weight=metadata,
                    previous=(
                        self.state
                        if group != 0 and self.bound_source == "decoded"
                        else None
                    ),
                    previous_bound=(
                        decode_envelope(self.old_envelope)
                        if group != 0 and self.bound_source == "metadata"
                        else None
                    ),
                )
            except OverflowError as error:
                self.failure = dict(
                    first=first, group=group, stage="prediction", reason=str(error)
                )
                return
            rows = len(header.bound)
            stats = self.statistics
            for key in (
                "integer_bound_products",
                "source_bound_products",
                "weight_bound_products",
                "bound_additions",
                "exponent_queries",
            ):
                stats[key] += rows
            if self.bound_source == "metadata":
                stats["old_envelope_rows"] += rows if group else 0
            else:
                stats["old_state_range_observed_values"] += rows * 128 if group else 0
            stats["weight_metadata_context_visits"] += 1
            stats["weight_metadata_visit_bytes"] += metadata.aligned_metadata_bytes
        self.pending = (first, group, groups, header)

    def consume(self, first, group, groups, weighted, reference):
        if self.failure is not None:
            return
        if self.pending is None or self.pending[:3] != (first, group, groups):
            raise ValueError("a matching pre-product header is required")
        header = self.pending[3]
        self.pending = None
        value = weighted.copy() if group == 0 else self.state + weighted
        if header is not None:
            try:
                encoded = encode(value, header)
                reconstructed = decode(encoded)
            except OverflowError as error:
                self.failure = dict(
                    first=first, group=group, stage="storage", reason=str(error)
                )
                return
            stats = self.statistics
            stats["stored_vectors"] += len(value)
            stats["feedback_payload_write_bytes"] += encoded.payload.nbytes
            stats["feedback_payload_read_bytes"] += encoded.payload.nbytes
            stats["feedback_metadata_write_bytes"] += encoded.metadata_bytes
            stats["feedback_metadata_read_bytes"] += encoded.metadata_bytes
            if self.bound_source == "metadata":
                # This late reduction cannot choose the CURRENT encoding.
                # Only a later before_product() can consume its envelope.
                self.old_envelope = encode_envelope(encoded)
                stats["encoded_exponent_observed_values"] += encoded.payload.size
                stats["encoded_magnitude_or_values"] += encoded.payload.size
                stats["feedback_metadata_write_bytes"] += self.old_envelope.nbytes
                stats["feedback_metadata_read_bytes"] += self.old_envelope.nbytes
                stats["envelope_records"].append(
                    [first, group, self.old_envelope.tolist()]
                )
            stats["converted_values"] += value.size
            stats["decoded_values"] += value.size
            stats["underflowed_nonzero_values"] += int(
                np.count_nonzero((value != 0) & (reconstructed == 0))
            )
            absolute_payload = np.abs(encoded.payload)
            stats["normalized_subnormal_values"] += int(
                np.count_nonzero(
                    (absolute_payload != 0)
                    & (absolute_payload < np.finfo(np.float16).tiny)
                )
            )
            actual_max_control = decode(control_encode(value, mode="scaled-fp16"))
            stats["differs_from_actual_max_scaled_words"] += int(
                np.count_nonzero(
                    reconstructed.view(np.uint32) != actual_max_control.view(np.uint32)
                )
            )
            stats["header_records"].append(
                [
                    first,
                    group,
                    header.bound.tolist(),
                    np.abs(value).max(-1).tolist(),
                    header.exponents.tolist(),
                ]
            )
            factors = components(
                value.astype(np.float64) - reference,
                reconstructed.astype(np.float64) - value,
            )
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
            value = reconstructed
        self.state = value

    def finish_panel(self, first, bias):
        if self.failure is None:
            self.output[:, first : first + 128] = self.state + bias[None]

    def finish(self, baseline, reference, native, gate, metric):
        result = dict(
            mode=(
                "metadata-early-scaled-fp16"
                if self.bound_source == "metadata"
                else "early-scaled-fp16"
            ),
            statistics=self.statistics,
        )
        if self.failure is not None:
            return dict(
                **result, status="unsupported-finite-range", failure=self.failure
            )
        return dict(
            **result,
            status="complete",
            output_identity=array_identity(self.output),
            vs_fp32=metric(self.output, baseline, gate),
            vs_native_weight_reference=metric(self.output, reference, gate),
            bf16_store_vs_native=metric(round_bf16(self.output), native),
        )

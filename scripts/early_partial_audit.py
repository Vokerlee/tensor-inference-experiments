"""Independent early-header recurrence audit, without either producer module."""

import numpy as np

from array_evidence_audit import array_identity
from audit_bounded_ltx_refinement import check_metrics, stored
from partial_storage_audit import reconstructed


class Audit:
    def __init__(self, expected, shape):
        assert expected["mode"] in ("early-scaled-fp16", "metadata-early-scaled-fp16")
        self.metadata = expected["mode"] == "metadata-early-scaled-fp16"
        self.bound_exponent = None
        self.expected = expected
        self.output = np.empty(shape, np.float32)
        self.state = None
        self.header = None
        self.failure = None
        self.prefix_count = 0
        self.statistics = dict.fromkeys(
            (
                "stored_vectors",
                "feedback_payload_write_bytes",
                "feedback_payload_read_bytes",
                "feedback_metadata_write_bytes",
                "feedback_metadata_read_bytes",
                "old_state_range_observed_values",
                "new_state_range_observed_values",
                "integer_bound_products",
                "source_bound_products",
                "weight_bound_products",
                "bound_additions",
                "exponent_queries",
                "weight_metadata_context_visits",
                "weight_metadata_visit_bytes",
                "converted_values",
                "decoded_values",
                "underflowed_nonzero_values",
                "normalized_subnormal_values",
                "differs_from_actual_max_scaled_words",
            ),
            0,
        )
        if self.metadata:
            self.statistics.update(
                encoded_exponent_observed_values=0,
                encoded_magnitude_or_values=0,
                old_envelope_rows=0,
            )

    def before_product(self, first, group, groups, source, weight, scales):
        if self.failure is not None:
            return
        self.header = None
        if group == groups - 1:
            return
        center = source["centers"][:, group].astype(np.int32)
        coarse_extent = np.maximum(np.abs(center - 128), np.abs(center + 127))
        extent = np.where(source["formats"][:, group] != 0, 510, coarse_extent)
        maximum_l1 = int(np.sum(np.abs(weight.astype(np.int64)), axis=0).max())
        integer = extent * maximum_l1
        maximum_weight_step = np.float32(max(float(x) for x in scales))
        if group == 0:
            previous = np.zeros(len(extent), np.float32)
        elif self.metadata:
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                previous = np.exp2(self.bound_exponent.astype(np.float64)).astype(
                    np.float32
                )
            previous[self.bound_exponent == -32768] = 0
        else:
            previous = np.max(np.abs(self.state), axis=1)
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            increment = (
                integer.astype(np.float32) * source["steps"][:, group]
            ) * maximum_weight_step
            bound = previous + increment
        if not np.isfinite(bound).all():
            self.failure = (first, group, "prediction")
            return
        safe = np.where(bound > 0, bound.astype(np.float64), 1)
        exponent = np.where(bound > 0, np.floor(np.log2(safe)) - 14, 0).astype(np.int16)
        self.header = (bound, exponent)
        rows = len(extent)
        for key in (
            "integer_bound_products",
            "source_bound_products",
            "weight_bound_products",
            "bound_additions",
            "exponent_queries",
        ):
            self.statistics[key] += rows
        if self.metadata:
            self.statistics["old_envelope_rows"] += rows if group else 0
        else:
            self.statistics["old_state_range_observed_values"] += (
                rows * 128 if group else 0
            )
        self.statistics["weight_metadata_context_visits"] += 1
        self.statistics["weight_metadata_visit_bytes"] += 8

    def consume(self, first, group, groups, weighted, reference):
        if self.failure is not None:
            return
        value = weighted.copy() if group == 0 else self.state + weighted
        if group != groups - 1:
            bound, exponent = self.header
            maximum = np.max(np.abs(value), axis=-1)
            assert np.all(maximum <= bound)
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                half = np.ldexp(value, -exponent[:, None]).astype(np.float16)
                decoded = np.ldexp(half.astype(np.float32), exponent[:, None])
            if not np.isfinite(decoded).all():
                self.failure = (first, group, "storage")
                return
            record = [first, group, bound.tolist(), maximum.tolist(), exponent.tolist()]
            assert (
                record
                == self.expected["statistics"]["header_records"][self.prefix_count]
            )
            transfer = value.astype(np.float64) - reference
            local = decoded.astype(np.float64) - value
            total = decoded.astype(np.float64) - reference
            factors = [
                first,
                group,
                float(np.sum(transfer * transfer)),
                float(np.sum(local * local)),
                float(2 * np.sum(transfer * local)),
                float(np.sum(total * total)),
            ]
            expected = self.expected["statistics"]["prefix_records"][self.prefix_count]
            assert factors[:2] == expected[:2]
            np.testing.assert_allclose(
                factors[2:], expected[2:], rtol=1e-10, atol=1e-11
            )
            stat = self.statistics
            stat["stored_vectors"] += len(value)
            for k in ("feedback_payload_write_bytes", "feedback_payload_read_bytes"):
                stat[k] += value.size * 2
            for k in ("feedback_metadata_write_bytes", "feedback_metadata_read_bytes"):
                stat[k] += len(value) * 2
            if self.metadata:
                # Independent numerical derivation, not bit-field reduction.
                largest_half = np.max(np.abs(half.astype(np.float32)), axis=1)
                _, power = np.frexp(largest_half)
                self.bound_exponent = np.where(
                    largest_half > 0,
                    exponent.astype(np.int32) + np.maximum(power, -14),
                    -32768,
                ).astype(np.int16)
                assert [first, group, self.bound_exponent.tolist()] == self.expected[
                    "statistics"
                ]["envelope_records"][self.prefix_count]
                stat["encoded_exponent_observed_values"] += value.size
                stat["encoded_magnitude_or_values"] += value.size
                stat["feedback_metadata_write_bytes"] += len(value) * 2
                stat["feedback_metadata_read_bytes"] += len(value) * 2
            stat["converted_values"] += value.size
            stat["decoded_values"] += value.size
            stat["underflowed_nonzero_values"] += int(
                np.count_nonzero((value != 0) & (decoded == 0))
            )
            bits = half.view(np.uint16) & 0x7FFF
            stat["normalized_subnormal_values"] += int(
                np.count_nonzero((bits > 0) & (bits < 0x400))
            )
            actual = reconstructed(value, "scaled-fp16")
            stat["differs_from_actual_max_scaled_words"] += int(
                np.count_nonzero(decoded.view(np.uint32) != actual.view(np.uint32))
            )
            self.prefix_count += 1
            value = decoded
        self.state = value

    def finish_panel(self, first, bias):
        if self.failure is None:
            self.output[:, first : first + 128] = self.state + bias[None]

    def finish(self, baseline, reference, native, gate):
        expected = self.expected
        if self.metadata:
            assert self.prefix_count == len(expected["statistics"]["envelope_records"])
        for key, value in self.statistics.items():
            assert value == expected["statistics"][key], key
        assert (
            self.prefix_count
            == len(expected["statistics"]["header_records"])
            == len(expected["statistics"]["prefix_records"])
        )
        if self.failure is not None:
            failure = expected["failure"]
            assert expected["status"] == "unsupported-finite-range"
            assert self.failure == (
                failure["first"],
                failure["group"],
                failure["stage"],
            )
            return dict(
                output_words_checked=0,
                prefix_records_checked=self.prefix_count,
                unsupported=True,
            )
        assert expected["status"] == "complete"
        assert array_identity(self.output) == expected["output_identity"]
        check_metrics(self.output, baseline, expected["vs_fp32"], gate)
        check_metrics(
            self.output, reference, expected["vs_native_weight_reference"], gate
        )
        check_metrics(stored(self.output), native, expected["bf16_store_vs_native"])
        return dict(
            output_words_checked=self.output.size,
            prefix_records_checked=self.prefix_count,
            unsupported=False,
        )

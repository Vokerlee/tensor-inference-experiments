"""Independent partial-state recurrence/metric checks, without producer codecs."""

import numpy as np

from array_evidence_audit import array_identity
from audit_bounded_ltx_refinement import check_metrics, stored

MODES = ("fp32", "fp16", "bf16", "scaled-fp16")


def reconstructed(state, mode):
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        if mode == "fp32":
            return state.copy()
        if mode == "bf16":
            return stored(state)
        if mode == "fp16":
            return state.astype(np.float16).astype(np.float32)
        maximum = np.max(np.abs(state), axis=-1).astype(np.float64)
        safe = np.where(maximum > 0, maximum, 1)
        # Independent endpoint exponent derivation; no producer frexp/helper.
        exponent = np.where(maximum > 0, np.floor(np.log2(safe)) - 14, 0).astype(
            np.int16
        )
        half = np.ldexp(state, -exponent[:, None]).astype(np.float16)
        return np.ldexp(half.astype(np.float32), exponent[:, None])


class Audit:
    def __init__(self, expected, shape):
        self.expected = {c["mode"]: c for c in expected}
        assert set(self.expected) == set(MODES)
        self.outputs = {m: np.empty(shape, np.float32) for m in MODES}
        self.states, self.failed = {}, set()
        self.prefix_count = dict.fromkeys(MODES, 0)
        self.stats = {
            m: dict(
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
            for m in MODES
        }

    def consume(self, first, group, groups, weighted, reference):
        for mode in MODES:
            if mode in self.failed:
                continue
            previous = weighted.copy() if group == 0 else self.states[mode] + weighted
            stat = self.stats[mode]
            if mode == "fp32":
                np.testing.assert_array_equal(
                    previous.view(np.uint32), reference.view(np.uint32)
                )
                stat["fp32_prefixes_verified"] += 1
            if group != groups - 1:
                decoded = reconstructed(previous, mode)
                if not np.isfinite(decoded).all():
                    expected = self.expected[mode]
                    assert expected["status"] == "unsupported-finite-range"
                    assert (
                        expected["failure"]["first"],
                        expected["failure"]["group"],
                    ) == (first, group)
                    assert expected["failure"]["state_identity"] == array_identity(
                        previous
                    )
                    self.failed.add(mode)
                    continue
                payload = previous.size * (4 if mode == "fp32" else 2)
                metadata = len(previous) * 2 if mode == "scaled-fp16" else 0
                stat["stored_vectors"] += len(previous)
                stat["feedback_payload_write_bytes"] += payload
                stat["feedback_payload_read_bytes"] += payload
                stat["feedback_metadata_write_bytes"] += metadata
                stat["feedback_metadata_read_bytes"] += metadata
                stat["converted_values"] += previous.size if mode != "fp32" else 0
                stat["decoded_values"] += previous.size if mode != "fp32" else 0
                stat["range_observed_values"] += (
                    previous.size if mode == "scaled-fp16" else 0
                )
                stat["scale_header_rows"] += (
                    len(previous) if mode == "scaled-fp16" else 0
                )
                if mode != "fp32":
                    transfer = previous.astype(np.float64) - reference.astype(
                        np.float64
                    )
                    local = decoded.astype(np.float64) - previous.astype(np.float64)
                    total = decoded.astype(np.float64) - reference.astype(np.float64)
                    row = [
                        first,
                        group,
                        float(np.einsum("ij,ij->", transfer, transfer)),
                        float(np.einsum("ij,ij->", local, local)),
                        float(2 * np.einsum("ij,ij->", transfer, local)),
                        float(np.einsum("ij,ij->", total, total)),
                    ]
                    expected = self.expected[mode]["statistics"]["prefix_records"][
                        self.prefix_count[mode]
                    ]
                    assert row[:2] == expected[:2]
                    np.testing.assert_allclose(
                        row[2:], expected[2:], rtol=1e-10, atol=1e-11
                    )
                    self.prefix_count[mode] += 1
                    stat["prefix_records"].append(row)
                previous = decoded
            self.states[mode] = previous

    def finish_panel(self, first, bias):
        for mode in MODES:
            if mode not in self.failed:
                self.outputs[mode][:, first : first + 128] = (
                    self.states[mode] + bias[None]
                )

    def finish(self, baseline, reference, native, gate):
        words = 0
        for mode in MODES:
            expected, actual = self.expected[mode], self.stats[mode]
            assert set(actual) == set(expected["statistics"])
            for key, value in actual.items():
                if key != "prefix_records":
                    assert value == expected["statistics"][key], (mode, key)
            assert len(actual["prefix_records"]) == len(
                expected["statistics"]["prefix_records"]
            )
            if mode in self.failed:
                continue
            assert expected["status"] == "complete"
            value = self.outputs[mode]
            assert array_identity(value) == expected["output_identity"]
            check_metrics(value, baseline, expected["vs_fp32"], gate)
            check_metrics(
                value, reference, expected["vs_native_weight_reference"], gate
            )
            check_metrics(stored(value), native, expected["bf16_store_vs_native"])
            words += value.size
        return dict(
            output_words_checked=words,
            prefix_records_checked=sum(self.prefix_count.values()),
            fp32_prefixes_checked=self.stats["fp32"]["fp32_prefixes_verified"],
            unsupported_modes=sorted(self.failed),
        )

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import range_format_source as module
from integer_microscale_source import LEVELS
from lowbit_extension import encode as uniform_encode
from quarter_lattice_source import encode as carrier_encode, fp4_codes


@pytest.mark.parametrize("factor", [1, 2])
def test_contained_codebooks_dominate_pot5_on_finite_bf16_values(factor):
    values = (np.arange(65536, dtype=np.uint32) << 16).view(np.float32)
    values = values[np.isfinite(values)]
    values = values[np.abs(values.astype(np.float64)) <= 12 * factor, None]
    carrier = carrier_encode(values, np.zeros(len(values), np.int16))
    codes = fp4_codes(carrier, np.full(len(values), factor, np.int8))
    reference = values.astype(np.float64)
    coarse = 8 * np.rint(reference / 8)
    assert np.all(np.square(codes - reference) <= np.square(coarse - reference))
    levels = factor * np.concatenate((LEVELS, -LEVELS))
    ideal_sse = np.square(reference - levels[None, :]).min(axis=-1)
    np.testing.assert_array_equal(np.square(codes - reference).ravel(), ideal_sse)


def test_range_boundaries_include_exact_endpoint_and_reject_next_fp32_above():
    x = np.zeros((6, 256), np.float32)
    x[:, 0] = 3
    x[:, 31] = [
        np.nextafter(np.float32(12), np.float32(-np.inf)),
        12,
        np.nextafter(np.float32(12), np.float32(np.inf)),
        np.nextafter(np.float32(24), np.float32(-np.inf)),
        24,
        np.nextafter(np.float32(24), np.float32(np.inf)),
    ]
    x[:, -1] = 120
    encoded = module.encode(x, outputs=128, policy=module.POLICY)
    np.testing.assert_array_equal(encoded.exponents, 0)
    np.testing.assert_array_equal(encoded.codes[:, 0, 0], [3, 3, 4, 4, 4, 0])


@pytest.mark.parametrize("width", [1, 37, 256, 390])
def test_complete_source_sse_counters_and_valid_tails(width):
    rng = np.random.default_rng(width)
    x = rng.normal(size=(31, width)).astype(np.float32)
    x[0] = 0
    x[1, -1] = 120
    actual = module.encode(x, outputs=384, policy=module.POLICY)
    baseline = uniform_encode(x, outputs=384, policy="uniform5")
    cells = np.pad(x, ((0, 0), (0, (-width) % 256))).reshape(31, -1, 256)
    decoded = np.ldexp(actual.codes.astype(np.float64), actual.exponents[..., None])
    coarse = np.ldexp(baseline.codes.astype(np.float64), baseline.exponents[..., None])
    assert np.all(
        np.square(decoded - cells).sum(-1) <= np.square(coarse - cells).sum(-1)
    )
    assert not actual.codes.reshape(31, -1)[:, width:].any()
    counts = actual.counts
    assert counts["fine_encoder_values"] + counts["coarse_encoder_values"] == x.size
    assert counts["source_threshold_comparisons"] == 3 * counts["fine_encoder_values"]
    assert counts["integer_pot5_roundings"] == counts["coarse_encoder_values"]
    assert counts["selected_fp4_microgroups"] + counts[
        "selected_pot5_microgroups"
    ] == 31 * ((width + 31) // 32)
    assert counts["microgroup_range_comparisons"] == 62 * ((width + 31) // 32)
    assert counts["fine_groups"] <= counts["selected_fp4_microgroups"]
    assert actual.fine.shape == actual.exponents.shape
    assert int(actual.fine.sum()) == counts["fine_groups"]
    if width == 1:
        assert not actual.fine.any() and counts["fine_groups"] == 0


def test_only_selected_query_runs_without_an_error_score(monkeypatch):
    import lattice_format_selection
    import quarter_lattice_source

    def forbidden(*args, **kwargs):
        raise AssertionError("no dense candidate queries or error score is allowed")

    monkeypatch.setattr(quarter_lattice_source, "queries", forbidden)
    monkeypatch.setattr(lattice_format_selection, "decision", forbidden)
    fp4, shift = module.fp4_codes, module.round_shift
    calls = []

    def track_fp4(values, factors):
        calls.append(values.size)
        return fp4(values, factors)

    def track_pot5(values, bits):
        calls.append(values.size)
        assert bits == 5
        return shift(values, bits)

    monkeypatch.setattr(module, "fp4_codes", track_fp4)
    monkeypatch.setattr(module, "round_shift", track_pot5)
    x = np.zeros((2, 390), np.float32)
    x[:, -1] = 120
    encoded = module.encode(x, outputs=128, policy=module.POLICY)
    assert len(calls) == 2 and sum(calls) == encoded.codes.size
    assert (
        encoded.counts["reference_padded_fp4_threshold_comparisons"] // 3
        + encoded.counts["reference_padded_pot5_roundings"]
        == encoded.codes.size
    )


def test_clipped_small_codebook_would_break_the_guarantee():
    # Containment is essential: a forced factor1 clips16 to12, while POT5 is exact.
    x = np.array([[16]], np.float32)
    codes = fp4_codes(carrier_encode(x, np.zeros(1, np.int16)), np.ones(1, np.int8))
    assert codes.item() == 12 and np.rint(x.item() / 8) * 8 == 16


def test_source_observer_preserves_old_controls_and_adds_range_rule():
    from microscale_source_observer import observe

    x = np.arange(2 * 3 * 37, dtype=np.float32).reshape(2, 3, 37) / 19
    cases = ("uniform5", "linear5", "integer-fp4-m10")
    old, old_arrays = observe(x, policies=cases)
    new, arrays = observe(x, policies=(*cases, module.POLICY), encoder=module.encode)
    for name in cases:
        assert old["cases"][name] == new["cases"][name]
        np.testing.assert_array_equal(
            old_arrays[name + "_error_squared"], arrays[name + "_error_squared"]
        )
    assert np.all(
        arrays[module.POLICY + "_error_squared"] <= arrays["uniform5_error_squared"]
    )


@pytest.mark.parametrize("width", [1, 37, 256])
@pytest.mark.parametrize("exponent", [-10, 0, 10])
def test_independent_float_source_oracle_matches_codes_errors_and_valid_counts(
    width, exponent
):
    from audit_range_format_sources import reference

    rng = np.random.default_rng(width)
    x = np.ldexp(rng.normal(size=(2, 3, width)).astype(np.float32), exponent)
    x[0, 0] = 0
    x[1, 0, -1] = 120 * 2.0**exponent
    codes, exponents, errors, counts = reference(x)
    actual = module.encode(x.reshape(-1, width), outputs=1, policy=module.POLICY)
    np.testing.assert_array_equal(codes, actual.codes)
    np.testing.assert_array_equal(exponents, actual.exponents)
    for key, value in counts.items():
        assert actual.counts[key] == value, key
    decoded = np.ldexp(codes.astype(np.float64), exponents[..., None]).reshape(6, -1)[
        :, :width
    ]
    np.testing.assert_array_equal(
        errors.ravel(), np.square(decoded - x.reshape(6, width)).sum(-1)
    )

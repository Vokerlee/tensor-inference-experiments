"""Independent observer checks must reject corrupted numerical evidence."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from paired_observer_audit import (
    audit_factors,
    audit_prediction,
    audit_source_inputs,
    bounded,
    decode_factors,
    encode_factors,
    encode_source,
)
from paired_error_model import prepare, predict
from paired_error_metadata import encode_geometry, decode_geometry
from bilinear_observer_inputs import prepare_inputs
from symbolic_fourier_46 import sfc4_46


def evidence(rank, format):
    generator = torch.Generator().manual_seed(62734)
    weight = torch.randn(2, 17, 7, generator=generator, dtype=torch.float64)
    difference = torch.randn(2, 17, 7, generator=generator, dtype=torch.float64) / 100
    source = torch.randn(2, 3, 17, generator=generator)
    codes, scales = encode_source(source.numpy())
    dtype = torch.float64 if format == "fp64" else torch.float32
    geometry = prepare(weight, difference, rank, dtype=torch.float64)
    if format in ("pot", "dyadic3"):
        fields = torch.cat(
            (geometry.delta_factor, geometry.source_factor, geometry.residual_factor),
            -1,
        )
        packed = encode_geometry(geometry, format)
        nc, nh = encode_factors(fields.numpy(), format)
        assert nc.tobytes() == packed.codes.numpy().tobytes()
        assert nh.tobytes() == packed.exponents.numpy().tobytes()
        geometry = decode_geometry(packed)
        np.testing.assert_array_equal(
            decode_factors(nc, nh, format),
            torch.cat(
                (
                    geometry.delta_factor,
                    geometry.source_factor,
                    geometry.residual_factor,
                ),
                -1,
            ).numpy(),
        )
    else:
        geometry = geometry.to(dtype=dtype)
    x = source.to(dtype)
    reconstructed = (
        torch.from_numpy(codes).to(dtype)
        * torch.from_numpy(scales).to(dtype)[..., None]
    ).flatten(-2)[..., :17]
    result = predict(x, reconstructed - x, geometry)
    energy = result.energy.numpy()
    arrays = {
        "factor_delta": geometry.delta_factor.numpy(),
        "factor_source": geometry.source_factor.numpy(),
        "residual_factor": geometry.residual_factor.numpy(),
        "projection_states": result.projected.numpy(),
        "residual_energy": result.residual_energy.numpy(),
        "plane_energy": energy,
        "region_estimate": energy.sum(0),
    }
    return source.numpy(), codes, scales, arrays, result.work


@pytest.mark.parametrize("rank", [0, 1, 2])
@pytest.mark.parametrize("format", ["fp64", "fp32", "pot", "dyadic3"])
def test_independent_states_codecs_and_work_match_reference(rank, format):
    source, codes, scales, arrays, expected_work = evidence(rank, format)
    work, ratios = audit_prediction(
        source, codes, scales, arrays, rank, format, np.ones(2), 3, 1
    )
    assert all(expected_work[key] == value for key, value in work.items())
    assert max(ratios.values()) <= 1


@pytest.mark.parametrize(
    "field",
    [
        "factor_delta",
        "factor_source",
        "residual_factor",
        "projection_states",
        "residual_energy",
        "plane_energy",
        "region_estimate",
    ],
)
def test_corrupt_factors_states_or_energies_are_rejected(field):
    source, codes, scales, arrays, _ = evidence(1, "fp32")
    arrays[field] = arrays[field].copy()
    arrays[field].flat[0] += 10
    with pytest.raises(ValueError):
        audit_prediction(source, codes, scales, arrays, 1, "fp32", np.ones(2), 3, 1)


@pytest.mark.parametrize("field", ["codes", "scales"])
def test_changed_source_encoding_invalidates_stored_states(field):
    source, codes, scales, arrays, _ = evidence(1, "fp64")
    if field == "codes":
        codes.flat[0] = 0 if codes.flat[0] else 127
    else:
        scales.flat[0] *= 2
    with pytest.raises(ValueError):
        audit_prediction(source, codes, scales, arrays, 1, "fp64", np.ones(2), 3, 1)


def test_source_scale_rounds_up_at_the_known_observer_boundary():
    source = np.zeros((1, 1, 1), dtype=np.float32)
    source[0, 0, 0] = np.nextafter(np.float32(2032), np.float32(np.inf))
    codes, scales = encode_source(source)
    assert scales[0, 0, 0] > 16
    assert float(scales[0, 0, 0]) * 127 >= float(source[0, 0, 0])
    assert codes[0, 0, 0, 0] == 127
    assert not codes[0, 0, 0, 1:].any()


def test_cancellation_bound_scales_with_terms_instead_of_small_result():
    expected = np.array([0.0])
    magnitude = np.array([2.0])
    bounded(np.array([1e-7]), expected, magnitude, 8, np.float32, "cancellation")
    with pytest.raises(ValueError):
        bounded(np.array([0.01]), expected, magnitude, 8, np.float32, "cancellation")


@pytest.mark.parametrize(
    "format,code",
    [("pot", -128), ("dyadic3", 1024), ("dyadic3", 2048), ("dyadic3", -1)],
)
def test_invalid_or_noncanonical_packed_words_are_rejected(format, code):
    dtype = np.int8 if format == "pot" else np.int16
    with pytest.raises(ValueError):
        decode_factors(
            np.array([[[code]]], dtype=dtype), np.zeros((1, 1), np.int16), format
        )


@pytest.mark.parametrize("family", ["f2", "sfc46"])
def test_independent_input_transform_encoding_and_grouping(family):
    generator = torch.Generator().manual_seed(6132)
    patches = torch.randn(3, 17, 6, 6, generator=generator)
    weight = torch.randn(7, 17, 3, 3, generator=generator)
    state = prepare_inputs(patches, weight, family)
    arrays = {
        "source_fp32": state.source.numpy(),
        "codes": state.codes.numpy(),
        "scales": state.scales.numpy(),
        "inverse_energy": state.inverse_energy.numpy(),
    }
    nr, subtiles, ratio = audit_source_inputs(
        arrays, patches.numpy(), family, sfc4_46().metadata()
    )
    assert nr == 3 and subtiles == (4 if family == "f2" else 1) and ratio <= 1
    arrays["codes"] = arrays["codes"].copy()
    arrays["codes"].flat[0] = 0 if arrays["codes"].flat[0] else 127
    with pytest.raises(ValueError, match="source INT8 codes"):
        audit_source_inputs(arrays, patches.numpy(), family, sfc4_46().metadata())


@pytest.mark.parametrize("format", ["fp64", "fp32", "pot", "dyadic3"])
def test_runtime_descriptor_is_bound_to_fp64_preparation(format):
    _, _, _, original, _ = evidence(1, "fp64")
    generator = torch.Generator().manual_seed(62734)
    weight = torch.randn(2, 17, 7, generator=generator, dtype=torch.float64)
    difference = torch.randn(2, 17, 7, generator=generator, dtype=torch.float64) / 100
    original["output_basis"] = prepare(
        weight, difference, 1, dtype=torch.float64
    ).basis.numpy()
    _, _, _, arrays, _ = evidence(1, format)
    if format in ("pot", "dyadic3"):
        fields = np.concatenate(
            [
                original[key]
                for key in ("factor_delta", "factor_source", "residual_factor")
            ],
            axis=-1,
        )
        arrays["packed_codes"], arrays["packed_exponents"] = encode_factors(
            fields, format
        )
    runtime, stored, temporary = audit_factors(arrays, original, 1, format, 7)
    assert runtime == 2 * 17 * 5 * (8 if format == "fp64" else 4)
    assert stored > 0 and temporary == (runtime if format in ("pot", "dyadic3") else 0)
    target = "packed_exponents" if format in ("pot", "dyadic3") else "factor_source"
    arrays[target] = arrays[target].copy()
    arrays[target].flat[0] += 1
    with pytest.raises(ValueError):
        audit_factors(arrays, original, 1, format, 7)

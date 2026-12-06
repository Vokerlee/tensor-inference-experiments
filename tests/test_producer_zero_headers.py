from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from producer_coordinate_stream import prepare_headers as code_headers
from producer_grid import quantize as old_quantize
from producer_online_receiver import replay
from producer_zero_headers import MetadataHeaders, ZERO, prepare_headers, quantize


def test_untagged_exponents_do_not_determine_the_correct_common_grid():
    exponents = np.full((1, 1, 4, 4), -8, np.int32)
    exponents[0, 0, 0, 0] = 0
    first = np.full((1, 128, 4, 4), 64, np.int8)
    first[:, :, 0, 0] = 0
    second = first.copy()
    second[:, :, 0, 0] = 64
    assert code_headers(first, exponents, channels=128).common_exponents.tolist() == [
        -8
    ]
    assert code_headers(second, exponents, channels=128).common_exponents.tolist() == [
        -6
    ]
    tags = exponents.astype(np.int16)
    tags[0, 0, 0, 0] = ZERO
    assert prepare_headers(tags, channels=128).common_exponents.tolist() == [-8]


@pytest.mark.parametrize("channels", [1, 32, 128, 257])
def test_live_quantizer_emits_identical_codes_and_semantic_exponents(channels):
    generator = torch.Generator().manual_seed(channels)
    source = torch.randn((2, channels, 6, 6), generator=generator)
    source[0, :, :2] = 0
    source[1, :, 3, 4] = -0.0
    old = old_quantize(source, group=128, spatial=1, bits=8)
    tagged = quantize(source)
    assert torch.equal(tagged.grid.codes, old.codes)
    assert torch.equal(tagged.grid.exponents, old.exponents)
    grouped = tagged.grid.codes.reshape(2, -1, 128, 6, 6)
    assert torch.equal(tagged.headers == ZERO, ~grouped.ne(0).any(2))
    semantic = torch.where(tagged.headers == ZERO, 0, tagged.headers).to(torch.int32)
    assert torch.equal(semantic, old.exponents)
    assert tagged.headers.element_size() == 2


def test_metadata_provider_preserves_all_products_outputs_and_issues(monkeypatch):
    rng = np.random.default_rng(42)
    values = rng.normal(size=(1, 257, 6, 6)).astype(np.float32)
    values[:, :, 0, :] = 0
    weights = rng.normal(size=(129, 257, 3, 3)).astype(np.float32)
    tagged = quantize(torch.from_numpy(values))
    expected = replay(tagged.grid, weights)
    provider = MetadataHeaders(tagged.headers.numpy(), 257)
    assert set(vars(provider)) == {"tags", "channels"}

    def forbidden(*args, **kwargs):
        raise AssertionError("metadata-only header construction read source codes")

    monkeypatch.setattr("producer_online_receiver.prepare_headers", forbidden)
    actual = replay(tagged.grid, weights, header_provider=provider)
    np.testing.assert_array_equal(
        actual.output.view(np.uint32), expected.output.view(np.uint32)
    )
    assert actual.partials == expected.partials
    for key in actual.work:
        assert actual.work[key] == (
            0 if key == "source_header_values_examined" else expected.work[key]
        )


def test_zero_windows_and_invalid_headers_are_explicit():
    assert prepare_headers(
        np.full((2, 1, 4, 4), ZERO, np.int16), channels=32
    ).common_exponents.tolist() == [0, 0]
    with pytest.raises(ValueError):
        prepare_headers(np.full((1, 1, 4, 4), -32767, np.int16), channels=32)
    with pytest.raises(ValueError):
        prepare_headers(np.zeros((1, 1, 4, 4), np.int32), channels=32)

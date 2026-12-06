import gc
from pathlib import Path
import sys
import weakref

import pytest
import torch
import torch.nn.functional as functional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from producer_owned_activation import own
from producer_zero_headers import quantize


@pytest.mark.parametrize("channels", (1, 32, 128, 257, 512))
def test_owned_gathers_match_consumer_quantization_including_halos_and_tails(channels):
    generator = torch.Generator().manual_seed(971)
    values = torch.randn((1, channels, 8, 12), generator=generator).bfloat16()
    source = own(values)
    padded = functional.pad(values, (1, 1, 1, 1))
    locations = [(y, x) for y in range(0, 8, 4) for x in range(0, 12, 4)]
    for subset in (locations, locations[1:4], locations[-1:]):
        expected = quantize(
            torch.stack([padded[0, :, y : y + 6, x : x + 6] for y, x in subset]).float()
        )
        actual = source.gather(subset)
        assert torch.equal(actual.grid.codes, expected.grid.codes)
        assert torch.equal(actual.grid.exponents, expected.grid.exponents)
        assert torch.equal(actual.headers, expected.headers)
    payload = source.storage()
    assert (
        payload["retained_tensor_bytes"]
        == source.codes.numel() + 2 * source.tags.numel()
    )
    assert (
        payload["stored_full_input_bf16_values"]
        == payload["stored_global_i32_exponent_values"]
        == 0
    )


def test_owned_object_does_not_keep_original_bf16_or_semantic_exponent_tensor_alive():
    values = torch.ones(1, 128, 4, 4, dtype=torch.bfloat16)
    reference = weakref.ref(values)
    source = own(values)
    del values
    gc.collect()
    assert reference() is None
    assert source.codes.dtype == torch.int8 and source.tags.dtype == torch.int16
    assert not hasattr(source, "exponents") and not hasattr(source, "reconstructed")


def test_invalid_owned_locations_and_input_type_reject():
    source = own(torch.zeros(1, 128, 4, 4, dtype=torch.bfloat16))
    for locations in ([], [(1, 0)], [(4, 0)]):
        with pytest.raises(ValueError):
            source.gather(locations)
    with pytest.raises(ValueError):
        own(torch.zeros(1, 128, 4, 4, dtype=torch.float32))

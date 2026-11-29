"""Executed 3D operators, repeated calls and independent dense-work accounting."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from profile_generative_decoders import inventory


def test_profile_counts_repeated_3d_calls_and_restores_hooks():
    with torch.device("meta"):
        layer = torch.nn.Conv3d(4, 4, 3, padding=1, bias=False)
        source = torch.empty(1, 4, 3, 5, 7)
    report = inventory(layer, lambda: layer(layer(source)))
    expected = 2 * (1 * 4 * 3 * 5 * 7) * 4 * 27
    assert report["convolution_macs"] == expected
    assert report["full_3d_winograd_shape_candidate_macs"] == expected
    assert len(report["convolution_calls"]) == 2
    assert report["independent_dispatch_flops"] == 2 * expected
    assert len(layer._forward_hooks) == 0


def test_depthwise_and_strided_operators_are_not_dense_winograd_candidates():
    with torch.device("meta"):
        model = torch.nn.Sequential(torch.nn.Conv3d(4, 4, 3, padding=1, groups=4),
                                    torch.nn.Conv3d(4, 8, 3, padding=1, stride=2))
        source = torch.empty(1, 4, 5, 7, 9)
    report = inventory(model, lambda: model(source))
    assert report["convolution_macs"] > 0
    assert report["spatial_winograd_shape_candidate_macs"] == 0
    assert report["full_3d_winograd_shape_candidate_macs"] == 0


def test_decode_inventory_includes_projection_outside_decoder_module():
    class TinyVAE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.post_quant_conv = torch.nn.Conv3d(4, 4, 1)
            self.decoder = torch.nn.Conv3d(4, 3, 3, padding=1)

        def decode(self, source):
            return self.decoder(self.post_quant_conv(source))

    with torch.device("meta"):
        model = TinyVAE()
        source = torch.empty(1, 4, 3, 5, 7)
    report = inventory(model, lambda: model.decode(source))
    assert [row["name"] for row in report["convolution_calls"]] == ["post_quant_conv", "decoder"]
    assert report["convolution_macs"] == (4 * 4 + 3 * 4 * 27) * 3 * 5 * 7

"""Decoder memory aids must be explicit and identical in paired evidence."""

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ltx_vae_execution import configure, require_matching, settings


class Decoder(SimpleNamespace):
    spatial_compression_ratio = 32
    temporal_compression_ratio = 8

    def enable_tiling(self, **parameters):
        self.use_tiling = True
        self.__dict__.update(parameters)

    def disable_tiling(self):
        self.use_tiling = False


def test_paired_decoder_rejects_mixed_tiles_and_legacy_untiled_references():
    require_matching(settings(False), {"settings": {}})
    require_matching(settings(True), {"settings": {"vae_execution": settings(True)}})
    with pytest.raises(ValueError, match="identical VAE"):
        require_matching(settings(True), {"settings": {}})
    changed = settings(True)
    changed["tile_sample_stride_width"] = 192
    with pytest.raises(ValueError, match="identical VAE"):
        require_matching(settings(True), {"settings": {"vae_execution": changed}})


def test_spatial_and_temporal_modes_are_enabled_and_untiled_restores_both():
    decoder = Decoder()
    configure(decoder, settings(True))
    assert decoder.use_tiling and decoder.use_framewise_decoding
    assert decoder.tile_sample_stride_num_frames == 8
    configure(decoder, settings(False))
    assert not decoder.use_tiling and not decoder.use_framewise_decoding


def test_incompatible_latent_geometry_and_unrecognized_configuration_fail():
    decoder = Decoder(spatial_compression_ratio=48)
    with pytest.raises(ValueError, match="align"):
        configure(decoder, settings(True))
    with pytest.raises(ValueError, match="unsupported"):
        configure(Decoder(), {"mode": "tiled"})

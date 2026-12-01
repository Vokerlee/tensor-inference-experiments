"""Complete-stage inventory includes patch projection and step multiplication."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from profile_diffusion_scope import denoiser_inventory, scenarios


def test_patch_convolution_is_included_in_independently_checked_denominator():
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 2, stride=2), torch.nn.Flatten(2),
                                torch.nn.Linear(4, 7)).eval()
    with torch.device("meta"):
        model = model.to("meta")
        values = torch.empty(1, 3, 4, 4)
        result = denoiser_inventory(model, lambda: model(values))
    assert result["convolution_macs"] == 4 * 2 * 2 * 3 * 2 * 2
    assert result["explicit_matrix_macs"] == 4 * 4 * 7
    assert result["independent_dispatch_flops"] == 2 * (192 + 112)


def test_cache_construction_is_charged_once_for_each_guidance_branch():
    rows = scenarios(100, 50, 20, [1, 4], [1, 2])
    assert rows[0]["ideal_text_kv_reuse_saved_macs"] == 0
    assert rows[-1]["denoiser_plus_decoder_macs"] == 850
    assert rows[-1]["ideal_text_kv_reuse_saved_macs"] == 120
    assert rows[-1]["decoder_mac_fraction_after_ideal_text_kv_reuse"] == 50 / 730
    with pytest.raises(ValueError):
        scenarios(100, 50, 120, [4], [1])

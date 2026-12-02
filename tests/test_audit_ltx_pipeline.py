"""Corrupted arithmetic, interface and pipeline-default evidence must fail."""

from copy import deepcopy
from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as functional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_ltx_pipeline import check_component, pipeline_defaults
from profile_ltx_pipeline import component


class Attention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = torch.nn.Linear(5, 8)

    def forward(self, values):
        q = self.projection(values).reshape(2, 3, 2, 4).transpose(1, 2)
        return functional.scaled_dot_product_attention(q, q, q)


def test_independent_shapes_and_attention_detect_count_and_interface_corruption():
    with torch.device("meta"):
        model = Attention().eval()
        values = torch.empty(2, 3, 5)
        record = component(model, lambda: model(values))
    assert check_component(record, sdpa_attention=288) == 528
    broken = deepcopy(record)
    broken["linear_projections"][0]["interface"]["bf16"]["vector_count"] = 1
    with pytest.raises(ValueError, match="interface"):
        check_component(broken, sdpa_attention=288)
    broken = deepcopy(record)
    broken["geometry"]["attention_macs"] += 1
    with pytest.raises(ValueError, match="component"):
        check_component(broken, sdpa_attention=288)


def test_convolution_geometry_requires_real_input_padding_and_groups():
    with torch.device("meta"):
        model = torch.nn.Conv3d(2, 2, 3, padding=1, groups=2).eval()
        values = torch.empty(1, 2, 3, 5, 7)
        record = component(model, lambda: model(values))
    assert check_component(record) == 5670
    for key in ("macs", "groups"):
        broken = deepcopy(record)
        broken["geometry"]["convolution_calls"][0][key] += 1
        with pytest.raises(ValueError):
            check_component(broken)
    broken = deepcopy(record)
    broken["geometry"]["convolution_calls"][0]["module_padding"] = [0, 0, 0]
    with pytest.raises(ValueError, match="arithmetic"):
        check_component(broken)


def test_defaults_come_from_archived_python_source_without_import(tmp_path):
    path = tmp_path / "pipeline.py"
    path.write_text(
        'raise RuntimeError("never import")\nclass LTXPipeline:\n    def __call__(self, height=512, num_inference_steps=50, guidance_scale=3):\n        pass\n'
    )
    assert pipeline_defaults(
        path, ("height", "num_inference_steps", "guidance_scale")
    ) == dict(height=512, num_inference_steps=50, guidance_scale=3)

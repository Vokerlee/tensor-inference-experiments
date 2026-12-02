"""Full decoder evidence contracts without loading or downloading a model."""

import ast
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ltx_encoded_decoder import SOURCES, images, inventory


def test_video_image_conversion_keeps_frame_order_and_bf16_arithmetic():
    rng = np.random.default_rng(74691)
    raw = torch.from_numpy(
        rng.normal(size=(2, 3, 5, 4, 7)).astype(np.float32)
    ).bfloat16()
    expected = (
        (raw * 0.5 + 0.5)
        .clamp(0, 1)
        .float()
        .permute(0, 2, 3, 4, 1)
        .reshape(10, 4, 7, 3)
        .numpy()
    )
    actual = images(raw.float().numpy())
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


def test_inventory_requires_ordered_shapes_and_all_eligible_calls():
    expected = [
        dict(
            layer="one",
            input_shape=[1, 3, 5, 7, 7],
            output_shape=[1, 5, 3, 5, 5],
            eligible=True,
        )
    ]
    calls = [{k: v for k, v in expected[0].items() if k != "eligible"}]
    inventory(calls, expected)
    with pytest.raises(ValueError):
        inventory([], expected)
    calls[0]["output_shape"] = [1, 5, 2, 5, 5]
    with pytest.raises(ValueError):
        inventory(calls, expected)


def test_numerical_source_fingerprints_cover_local_module_imports():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    declared = set(SOURCES)
    for name in declared:
        for node in ast.parse((scripts / name).read_text()).body:
            modules = (
                [node.module]
                if isinstance(node, ast.ImportFrom) and node.module
                else (
                    [item.name for item in node.names]
                    if isinstance(node, ast.Import)
                    else []
                )
            )
            for module in modules:
                relative = module.split(".")[0] + ".py"
                if (scripts / relative).is_file():
                    assert relative in declared, (name, relative)

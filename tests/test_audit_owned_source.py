from copy import deepcopy
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_owned_source import check_layer, equivalent, graph_consistency
from source_consumer_graph import selected_plan


def test_owned_payload_and_placement_tampering_reject():
    settings = dict(route_policy="eligible", source_placement="writer")
    plan = dict(layers={"conv": dict(writer_eligible=True)})
    layer = dict(
        layer="conv",
        input_shape=[1, 128, 4, 4],
        source_mode="producer-pre8",
        source_storage=dict(
            code_bytes=2048,
            tag_bytes=32,
            retained_tensor_bytes=2080,
            original_bf16_payload_bytes=4096,
            stored_full_input_bf16_values=0,
            stored_global_i32_exponent_values=0,
        ),
        source_batches=[
            dict(
                source_placement="writer",
                locations_yx=[[0, 0]],
                tagged_codes=dict(shape=[1, 128, 6, 6]),
                tagged_headers=dict(shape=[1, 1, 6, 6]),
                raw_patch_identity=None,
            )
        ],
    )
    assert check_layer(layer, "producer-pre8", settings, plan)
    changed = deepcopy(layer)
    changed["source_storage"]["stored_full_input_bf16_values"] = 1
    with pytest.raises(AssertionError):
        check_layer(changed, "producer-pre8", settings, plan)
    changed = deepcopy(layer)
    changed["source_batches"][0]["source_placement"] = "consumer"
    with pytest.raises(AssertionError):
        check_layer(changed, "producer-pre8", settings, plan)


def test_saved_consumer_graph_audit_detects_changed_skip_users():
    from diffusers.models.autoencoders.autoencoder_dc import ResBlock

    with torch.device("meta"):
        model = torch.nn.Module()
        model.block = ResBlock(512, 512, norm_type="rms_norm", act_fn="silu")
    plan = selected_plan(model, ["block.conv1", "block.conv2"])
    graph_consistency(plan)
    changed = deepcopy(plan)
    changed["blocks"]["block"]["convolutions"][0]["other_consumers"] = []
    with pytest.raises(AssertionError):
        graph_consistency(changed)


def test_declared_output_equivalence_is_checked():
    case = dict(
        mode="original",
        output_identity=dict(sha256="abc"),
        quality=dict(error=0),
        issued_vectors=0,
        two_product_rows=0,
        layers=[],
    )
    report = dict(selected_layers=["conv"], crop=dict(index=0), cases=[case])
    assert equivalent(report, deepcopy(report)) == 0
    changed = deepcopy(report)
    changed["cases"][0]["output_identity"]["sha256"] = "def"
    with pytest.raises(AssertionError):
        equivalent(report, changed)

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from source_consumer_graph import analyze, selected_plan


def test_pinned_residual_block_meta_graph_separates_skip_and_pointwise_consumers():
    from diffusers.models.autoencoders.autoencoder_dc import ResBlock

    with torch.device("meta"):
        block = ResBlock(512, 512, norm_type="rms_norm", act_fn="silu")
    assert all(p.is_meta for p in block.parameters())
    result = analyze(block)
    rows = {r["target"]: r for r in result["convolutions"]}
    assert not rows["conv1"]["writer_eligible"]
    assert rows["conv1"]["other_consumers"] == ["add"]
    assert (
        rows["conv2"]["writer_eligible"]
        and rows["conv2"]["writer_target"] == "nonlinearity"
    )
    assert len(result["library_source_sha256"]) == 64


class Branched(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.activation = torch.nn.ReLU()
        self.left = torch.nn.Conv2d(32, 32, 3, padding=1)
        self.right = torch.nn.Conv2d(32, 32, 3, padding=1)

    def forward(self, x):
        y = self.activation(x)
        return self.left(y) + self.right(y)


def test_shared_writer_requires_every_matrix_consumer_selected():
    with torch.device("meta"):
        model = torch.nn.Module()
        model.branch = Branched()
    plan = selected_plan(model, ["branch.left", "branch.right"])
    assert all(
        r["writer_target"] == "branch.activation" for r in plan["layers"].values()
    )
    partial = selected_plan(model, ["branch.left"])
    assert not partial["layers"]["branch.left"]["writer_eligible"]


def test_inplace_pointwise_writer_is_not_treated_as_an_owned_value():
    with torch.device("meta"):
        block = Branched()
    block.activation.inplace = True
    assert not any(r["writer_eligible"] for r in analyze(block)["convolutions"])


def test_runtime_module_writer_rejects_repeated_call_sites():
    class Reused(Branched):
        def forward(self, x):
            return self.left(self.activation(x)) + self.right(self.activation(x))

    with torch.device("meta"):
        model = torch.nn.Module()
        model.branch = Reused()
    plan = selected_plan(model, ["branch.left", "branch.right"])
    assert not any(row["writer_eligible"] for row in plan["layers"].values())

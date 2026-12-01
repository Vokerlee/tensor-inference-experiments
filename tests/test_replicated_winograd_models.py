"""Compare dense and elided arithmetic inside an actual shared-reader block."""

from pathlib import Path
import sys

import torch
from diffusers.models.autoencoders.autoencoder_dc import DCUpBlock2d

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from replicated_winograd_models import changed_convolutions, prepare_blocks
from shared_source_quantization import changed_inputs


def test_real_upsample_block_has_identical_dense_and_elided_integer_outputs():
    torch.manual_seed(1307)
    block = DCUpBlock2d(32, 16, interpolate=True, shortcut=True).eval()
    blocks = {"block": block}
    prepared = prepare_blocks(blocks)
    source = torch.randn(1, 32, 3, 5)
    outputs = []
    original_forward = block.conv.forward
    for mode in ("off", "on"):
        source_calls, convolution_calls = [], []
        with changed_convolutions(blocks, prepared, convolution_calls, mode=mode):
            with changed_inputs(blocks, source_calls, bits=8):
                outputs.append(block(source))
        assert len(source_calls) == len(convolution_calls) == 1
        assert block.conv.forward == original_forward
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
    assert not block._forward_pre_hooks

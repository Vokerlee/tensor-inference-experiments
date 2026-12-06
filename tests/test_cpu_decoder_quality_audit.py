from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_cpu_sana_quantization import bf16, image


def test_independent_bf16_rounding_and_denormalization_match_torch():
    rng = np.random.default_rng(92)
    a = rng.uniform(-4, 4, 8192).astype(np.float32)
    ties = (
        np.array(
            [0x3F808000, 0x3F818000, 0xBF808000, 0xBF818000, 0x00008000, 0x80008000],
            np.uint32,
        )
    ).view(np.float32)
    a = np.concatenate((a, ties))
    expected = torch.from_numpy(a).bfloat16()
    np.testing.assert_array_equal(
        bf16(a).view(np.uint32), expected.float().numpy().view(np.uint32)
    )
    expected = (expected * 0.5 + 0.5).clamp(0, 1).float().numpy()
    np.testing.assert_array_equal(image(a).view(np.uint32), expected.view(np.uint32))

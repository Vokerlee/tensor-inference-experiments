"""Exercise the installed SCM schedule validation through the component adapter."""

import sys
from pathlib import Path
from types import SimpleNamespace

from diffusers import SCMScheduler
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sana_component_pipeline import generate


@pytest.mark.parametrize("steps,override", [(2, False), (4, True)])
def test_native_schedule_options(monkeypatch, steps, override):
    class Generator:
        def __init__(self, device):
            pass

        def manual_seed(self, seed):
            return self

    class Pipeline:
        def __call__(self, **options):
            scheduler = SCMScheduler()
            scheduler.set_timesteps(options["num_inference_steps"], max_timesteps=1.5708,
                                    intermediate_timesteps=options.get("intermediate_timesteps", 1.3),
                                    device="cpu")
            return SimpleNamespace(images=scheduler.timesteps)

    monkeypatch.setattr(torch, "Generator", Generator)
    settings = dict(steps=steps, seed=1, height=1024, width=1024, guidance_scale=4.5)
    if override:
        settings["intermediate_timesteps"] = None
    result = generate(Pipeline(), None, None, settings)
    assert len(result) == steps + 1 and result[-1] == 0
    if steps == 2:
        assert result[1] == torch.tensor(1.3)

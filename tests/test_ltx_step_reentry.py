import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import array_identity, digest
from ltx_step_reentry import checked_latent, checked_scheduler, schedule

SETTINGS = dict(steps=50, frames=9, height=256, width=256)
CONFIG = dict(
    _class_name="FlowMatchEulerDiscreteScheduler",
    num_train_timesteps=1000,
    shift=1.0,
    use_dynamic_shifting=False,
    stochastic_sampling=False,
)


@pytest.mark.parametrize("dynamic", (False, True))
def test_isolated_step_uses_full_schedule_and_matches_original_euler_update(dynamic):
    config = dict(CONFIG, use_dynamic_shifting=dynamic)
    full, times, metadata = schedule(config, SETTINGS, device="cpu")
    state = torch.linspace(-1, 1, 32).reshape(1, 4, 8)
    before = expected = None
    for step in range(22):
        noise = torch.cos(state + step * 0.01)
        if step == 21:
            before = state.clone()
            expected_noise = noise.clone()
        state = full.step(noise, times[step], state, return_dict=False)[0]
        if step == 21:
            expected = state
    reentered, again, _ = schedule(config, SETTINGS, device="cpu")
    reentered.set_begin_index(21)
    actual = reentered.step(expected_noise, again[21], before, return_dict=False)[0]
    assert torch.equal(actual, expected)
    assert torch.equal(times, again)
    assert metadata["sequence_length"] == 128
    assert len(times) == 50
    if dynamic:
        assert float(times[21]) != pytest.approx(580.0)


def test_complete_native_timestep_provenance_is_required(tmp_path):
    (tmp_path / "scheduler").mkdir()
    path = tmp_path / "scheduler/scheduler_config.json"
    path.write_text(json.dumps(CONFIG))
    _, timesteps, _ = schedule(CONFIG, SETTINGS, device="cpu")
    parent = dict(
        settings=SETTINGS,
        checkpoint_files_sha256={"scheduler/scheduler_config.json": digest(path)},
        capture_steps=[
            dict(step=i, timestep=float(t)) for i, t in enumerate(timesteps)
        ],
    )
    checked_scheduler(tmp_path, parent, device="cpu")
    parent["capture_steps"][21]["timestep"] += 1
    with pytest.raises(ValueError, match="timesteps differ"):
        checked_scheduler(tmp_path, parent, device="cpu")
    parent["capture_steps"].pop()
    with pytest.raises(ValueError, match="complete native"):
        checked_scheduler(tmp_path, parent, device="cpu")


def test_saved_latent_checks_bytes_and_attachment_boundary(tmp_path):
    latent = np.arange(32, dtype=np.float32).reshape(1, 4, 8)
    path = tmp_path / "latent.npz"
    np.savez_compressed(path, latent=latent)
    entry = dict(
        arrays=path.name,
        arrays_sha256=digest(path),
        latent_identity=array_identity(latent),
    )
    np.testing.assert_array_equal(checked_latent(tmp_path, entry), latent)
    with pytest.raises(ValueError, match="inside"):
        checked_latent(tmp_path, dict(entry, arrays="../latent.npz"))
    with pytest.raises(ValueError, match="archive changed"):
        checked_latent(tmp_path, dict(entry, arrays_sha256="0" * 64))


def test_random_sampler_and_invalid_geometry_cannot_enter_native_gate():
    with pytest.raises(ValueError, match="deterministic Euler"):
        schedule(dict(CONFIG, stochastic_sampling=True), SETTINGS, device="cpu")
    with pytest.raises(ValueError, match="geometry"):
        schedule(CONFIG, dict(SETTINGS, frames=8), device="cpu")

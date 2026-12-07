"""Hash-checked latent reentry and the full native LTX Euler schedule.

This helper reconstructs all original timesteps before entering one selected
step. It never interprets a selected shifted timestep as a new short schedule.
"""

import json
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, digest


def checked_latent(directory, entry):
    relative = Path(entry["arrays"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("latent attachment must stay inside the native capture")
    path = directory / relative
    if digest(path) != entry["arrays_sha256"]:
        raise ValueError("native latent archive changed")
    with np.load(path) as arrays:
        latent = arrays["latent"]
    if latent.dtype != np.float32 or array_identity(latent) != entry["latent_identity"]:
        raise ValueError("native latent dtype or identity changed")
    return latent


def schedule(config, settings, *, device):
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.pipelines.ltx.pipeline_ltx import calculate_shift, retrieve_timesteps

    if (
        type(settings["steps"]) is not int
        or settings["steps"] < 2
        or settings["frames"] < 1
        or settings["frames"] % 8 != 1
        or min(settings["height"], settings["width"]) < 32
        or settings["height"] % 32
        or settings["width"] % 32
        or config.get("_class_name") != "FlowMatchEulerDiscreteScheduler"
        or config.get("stochastic_sampling", False)
    ):
        raise ValueError(
            "native deterministic Euler schedule and LTX geometry required"
        )
    scheduler = FlowMatchEulerDiscreteScheduler.from_config(config)
    if scheduler.order != 1:
        raise ValueError("single-step reentry requires a first-order scheduler")
    sequence = (
        ((settings["frames"] - 1) // 8 + 1)
        * (settings["height"] // 32)
        * (settings["width"] // 32)
    )
    mu = calculate_shift(
        sequence,
        scheduler.config.get("base_image_seq_len", 256),
        scheduler.config.get("max_image_seq_len", 4096),
        scheduler.config.get("base_shift", 0.5),
        scheduler.config.get("max_shift", 1.15),
    )
    sigmas = np.linspace(1.0, 1 / settings["steps"], settings["steps"])
    timesteps, count = retrieve_timesteps(
        scheduler, settings["steps"], device, sigmas=sigmas, mu=mu
    )
    assert count == settings["steps"]
    return scheduler, timesteps, dict(sequence_length=sequence, mu=mu)


def checked_scheduler(checkpoint, parent, *, device):
    name = "scheduler/scheduler_config.json"
    path = checkpoint / name
    if digest(path) != parent["checkpoint_files_sha256"][name]:
        raise ValueError("native scheduler configuration changed")
    scheduler, timesteps, metadata = schedule(
        json.loads(path.read_text()), parent["settings"], device=device
    )
    steps = sorted(parent["capture_steps"], key=lambda row: row["step"])
    if [row["step"] for row in steps] != list(range(parent["settings"]["steps"])):
        raise ValueError("complete native timestep provenance required")
    actual = timesteps.float().cpu().numpy()
    expected = np.array([row["timestep"] for row in steps], np.float32)
    if actual.tobytes() != expected.tobytes():
        raise ValueError("reconstructed full timesteps differ from native capture")
    return scheduler, timesteps, metadata

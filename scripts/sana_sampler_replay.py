"""Replay recorded SCM high paths without a neural model or weight loading.

Check every BF16 model input, actual timestep and final latent bit for bit.
Alternative clean-latent outputs are local same-input diagnostics; they cannot
be used as a new low-path rollout after its state diverges from the trace.
"""

import numpy as np
import torch
from diffusers import SCMScheduler
from diffusers.utils.torch_utils import randn_tensor

from array_evidence_audit import array_identity


def host(value):
    return value.detach().float().cpu().numpy()


def require_identical(actual, expected, label):
    if actual.dtype != np.float32 or expected.dtype != np.float32:
        raise ValueError("FP32 decoded observations required")
    if actual.shape != expected.shape or not np.array_equal(
        actual.view(np.uint32), expected.view(np.uint32)
    ):
        raise ValueError(f"bit identity failed: {label}")


@torch.inference_mode()
def replay(report, run, arrays, context):
    """Verify native SCM recurrence and derive same-state clean predictions."""
    scheduler = SCMScheduler.from_config(context["scheduler_configuration"])
    if run["steps"] == 2:
        schedule = [
            context["runs"][0]["sampler_timesteps"][0],
            context["two_step_intermediate_default"],
            0,
        ]
    else:
        schedule = run["sampler_timesteps"]
    scheduler.set_timesteps(
        run["steps"], timesteps=schedule, max_timesteps=None,
        intermediate_timesteps=None, device="cuda",
    )
    shape = arrays[run["calls"][0]["arguments"]["arg0"]["array"]].shape
    generator = torch.Generator("cuda").manual_seed(run["seed"])
    sigma = scheduler.config.sigma_data
    state = randn_tensor(
        shape, generator=generator, device=torch.device("cuda"), dtype=torch.float32
    ) * sigma
    clean = {name: [] for name in ("high", "a8", "a4")}
    input_checks = 0
    for index, call in enumerate(run["calls"]):
        angle = scheduler.timesteps[index]
        batch_angle = angle.expand(shape[0])
        u = torch.sin(batch_angle) / (torch.cos(batch_angle) + torch.sin(batch_angle))
        supplied = torch.from_numpy(arrays[call["arguments"]["timestep"]["array"]]).to("cuda")
        if not torch.equal(u, supplied):
            raise ValueError(f"timestep differs at seed {run['seed']}, step {index}")
        u = u.view(-1, 1, 1, 1)
        root = torch.sqrt(u**2 + (1 - u)**2)
        model_input = state / sigma * root
        actual_input = host(model_input.to(torch.bfloat16))
        saved = arrays[call["arguments"]["arg0"]["array"]]
        require_identical(actual_input, saved, f"model input at step {index}")
        input_checks += 1
        processed = {}
        for name in ("high", "a8", "a4"):
            record = call["outputs"][name]
            if record["status"] != "complete" or not record["finite"]:
                raise ValueError("a finite completed output is required")
            values = arrays[record["array"]]
            if array_identity(values) != record["identity"]:
                raise ValueError("recorded output identity differs")
            raw = torch.from_numpy(values).to("cuda", dtype=torch.bfloat16)
            # Preserve the pipeline expression: algebraic rewriting changes FP32 bits.
            noise = ((1 - 2 * u) * model_input + (1 - 2 * u + 2 * u**2) * raw) / root
            processed[name] = noise.float() * sigma
            denoised = torch.cos(angle) * state - torch.sin(angle) * processed[name]
            clean[name].append(host(denoised / sigma))
        state, denoised = scheduler.step(
            processed["high"], batch_angle, state, generator=generator, return_dict=False
        )
        require_identical(host(denoised / sigma), clean["high"][-1], "clean prediction")
    final = host(denoised / sigma)
    require_identical(final, arrays["native_final"], f"final latent for seed {run['seed']}")
    return clean, dict(input_checks=input_checks, final_bit_identical=True, schedule=schedule)

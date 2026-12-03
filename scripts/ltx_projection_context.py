"""Model-specific fixed-weight preparation and live LTX projection interception.

The controller observes current gates and carried residuals, not frozen native
masks. Accelerate loads leaf weights before the intercepted old forward executes.
Receiving kernels remain an explicit numerical backend, not a hardware timer.
"""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib

import numpy as np
import torch
import torch.nn.functional as functional

from array_evidence_audit import array_identity
from ltx_rms_statistics import SUPPORTED_FORWARD_SHA256, observe as observe_rms
from projection_mixed_precision import project
from projection_probe_data import arrays, fixed_weight
from projection_fp8 import UniformGeometry, prepare_weight as prepare_fp8_weight
from projection_risk_torch import Geometry, current_gate, current_row_gate
from stochastic_projection_risk import ProjectionGeometry


@dataclass(frozen=True)
class Target:
    name: str
    block: int
    operation: str
    geometry: Geometry | UniformGeometry


@dataclass
class ExecutionState:
    step: int = 0


@torch.no_grad()
def prepare(model, probe, probe_directory, *, device="cuda", weight_format="int8"):
    """Prepare selected fixed INT8/POT or FP8/POT weights before CPU offload.

    This is weight-only preparation, not activation calibration. Independent
    INT8 probe metadata must match its reconstructed receiving weight exactly.
    FP8 uniform controls do not reuse the INT8 weight's risk geometry.
    """
    if weight_format not in ("int8", "fp8-e4m3"):
        raise ValueError("known fixed weight format required")
    targets = {}
    records = []
    for entry in probe["weights"]:
        name = entry["checkpoint_key"].removesuffix(".weight")
        module = model.get_submodule(name)
        if module.weight.device.type != "cpu" or module.weight.dtype != torch.bfloat16:
            raise ValueError("prepare native CPU BF16 weights before offload")
        native = module.weight.detach().float().numpy()
        if array_identity(native) != entry["native_weight_identity"]:
            raise ValueError("loaded model weight differs from the audited checkpoint")
        if weight_format == "fp8-e4m3":
            stored, scales, active = prepare_fp8_weight(module.weight.detach())
            module.weight.data = stored
            n, k = stored.shape
            targets[name] = Target(
                name, entry["block"], entry["operation"], UniformGeometry(k, n)
            )
            records.append(
                {
                    "name": name,
                    "block": entry["block"],
                    "operation": entry["operation"],
                    "weight_format": weight_format,
                    "native_weight_identity": entry["native_weight_identity"],
                    "stored_weight_identity": array_identity(stored.float().numpy()),
                    "scales_identity": array_identity(scales.numpy()),
                    "scale_storage": "FP32 POT; K256 by N128 tiles",
                    "zero_groups": int((~active).sum()),
                }
            )
            continue
        grid, _ = fixed_weight(native.T)
        if array_identity(grid) != entry["fixed_weight_identity"]:
            raise ValueError(
                "prepared W8 receiving model differs from audited geometry"
            )
        metadata = arrays(probe_directory, entry)
        n, k = native.shape
        geometry = ProjectionGeometry(
            metadata["panel_frobenius_squared"],
            metadata["panel_spectral_squared_upper"],
            k,
            n,
            256,
            128,
        )
        module.weight.data = torch.from_numpy(np.ascontiguousarray(grid.T)).to(
            dtype=torch.bfloat16
        )
        expected = np.ascontiguousarray(grid.T, dtype=np.float32)
        if array_identity(module.weight.detach().float().numpy()) != array_identity(
            expected
        ):
            raise ValueError("fixed W8/POT values are not exactly stored as BF16")
        targets[name] = Target(
            name,
            entry["block"],
            entry["operation"],
            Geometry.from_numpy(geometry, device),
        )
        records.append(
            {
                "name": name,
                "block": entry["block"],
                "operation": entry["operation"],
                "native_weight_identity": entry["native_weight_identity"],
                "fixed_weight_identity": entry["fixed_weight_identity"],
                "stored_weight_identity": array_identity(expected),
                "metadata_sha256": entry["arrays_sha256"],
            }
        )
    return targets, records


def batch_seed(seed, step, name, row_start):
    payload = f"{seed}:{step}:{name}:{row_start}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") & (
        (1 << 63) - 1
    )


def gate_vector(block, context, operation):
    """Read parent gates while their direct parameters are materialized."""
    if block.scale_shift_table.device.type == "meta":
        raise ValueError("parent residual gate was offloaded before its projection")
    temb = context["temb"]
    batch = context["self_skip"].shape[0]
    modulation = block.scale_shift_table[None, None].to(temb.device) + temb.reshape(
        batch, temb.size(1), 6, -1
    )
    gate = modulation[:, :, 2 if operation == "self_attention_out" else 5]
    if gate.shape[1] != 1 or not torch.equal(
        gate[:, 0], gate[0, 0].expand_as(gate[:, 0])
    ):
        raise ValueError(
            "this initial adapter requires an invocation-wide broadcast gate"
        )
    return gate[0, 0]


def preserved_arrays(records, gate):
    result = {"gate": gate.detach().float().cpu().numpy()}
    for name in ("selected", "scales", "active"):
        values = [record[name] for record in records if record[name] is not None]
        if values:
            result[name] = torch.cat(values).detach().cpu().numpy()
    observations = [
        record["observation"] for record in records if record["observation"] is not None
    ]
    if observations:
        result["bound_squared"] = (
            torch.cat([o.bound_squared for o in observations]).detach().cpu().numpy()
        )
        result["residual_panel_squared"] = (
            torch.cat([o.residual_squared for o in observations]).detach().cpu().numpy()
        )
    result["batch_seeds"] = np.array(
        [
            record["activation_seed"] if record["activation_seed"] is not None else -1
            for record in records
        ],
        dtype=np.int64,
    )
    return result


@contextmanager
def modified(
    model,
    targets,
    state,
    collect,
    *,
    mode,
    rounding="sr16",
    tolerance=0.05,
    row_batch=128,
    granularity="panel",
    receiving_layout="panels",
    activation_format="int8",
    activation_scale_format="pot",
    residual_statistics="recomputed",
    seed=830291,
    linear=functional.linear,
):
    """Restore patched forwards/hooks even when a model or collector raises."""
    if residual_statistics not in ("recomputed", "producer-rms"):
        raise ValueError("known residual-statistic source required")
    if residual_statistics == "producer-rms" and (
        mode not in ("panel-a16", "adaptive-a8") or granularity != "row-bound"
    ):
        raise ValueError(
            "producer RMS statistics require a whole-row adaptive or A16 control"
        )
    contexts = {}
    handles = []
    originals = []
    relevant = sorted({target.block for target in targets.values()})

    def block_pre(number):
        def hook(layer, args, kwargs):
            hidden = args[0] if args else kwargs["hidden_states"]
            temb = kwargs["temb"] if "temb" in kwargs else args[2]
            contexts[number] = {"temb": temb, "self_skip": hidden}

        return hook

    def norm_pre(number):
        def hook(layer, args):
            contexts[number]["ffn_skip"] = args[0]

        return hook

    def block_post(number):
        def hook(layer, args, result):
            context = contexts.pop(number, {})
            if any(name.endswith("_statistic") for name in context):
                raise ValueError(
                    "producer statistic was not consumed by its projection"
                )

        return hook

    def normalization(module, number, operation, original):
        def forward(hidden_states):
            name = operation + "_statistic"
            if name in contexts[number]:
                raise ValueError("producer statistic overwritten before consumption")
            output, observation = observe_rms(module, hidden_states, forward=original)
            contexts[number][name] = observation
            return output

        return forward

    def replacement(module, target, block):
        def forward(input):
            context = contexts[target.block]
            gate = gate_vector(block, context, target.operation)
            residual = context[
                "self_skip" if target.operation == "self_attention_out" else "ffn_skip"
            ]
            budget = None
            if residual_statistics == "producer-rms":
                observation = context.pop(target.operation + "_statistic")
                budget = observation.consume(residual)
            shape = input.shape
            source = input.reshape(-1, shape[-1])
            carried = residual.reshape(-1, residual.shape[-1])
            prepare_gate = (
                current_row_gate if granularity == "row-bound" else current_gate
            )
            current = (
                prepare_gate(target.geometry, gate) if mode == "adaptive-a8" else None
            )
            output, records = project(
                source,
                module.weight,
                module.bias,
                target.geometry,
                current,
                carried,
                mode=mode,
                rounding=rounding,
                tolerance=tolerance,
                row_batch=row_batch,
                granularity=granularity,
                receiving_layout=receiving_layout,
                activation_format=activation_format,
                activation_scale_format=activation_scale_format,
                residual_budget=budget,
                seed_for_batch=lambda row: batch_seed(
                    seed, state.step, target.name, row
                ),
                linear=linear,
            )
            summary = {
                "step": state.step,
                "block": target.block,
                "operation": target.operation,
                "name": target.name,
                "input_shape": list(shape),
                "output_shape": [*shape[:-1], output.shape[-1]],
                "mode": mode,
                "rounding": rounding,
                "row_batch": row_batch,
                "selection_granularity": granularity,
                "receiving_backend": "caller-selected",
                "receiving_layout": receiving_layout,
                "activation_scale_format": activation_scale_format,
                "activation_format": (
                    "bf16" if mode == "panel-a16" else activation_format
                ),
                "residual_statistics": residual_statistics,
                "residual_norm_read_values": sum(
                    r["residual_norm_read_values"] for r in records
                ),
                "producer_statistic_rows": 0 if budget is None else len(budget.mean),
                "producer_domain_values_checked": (
                    0 if budget is None else residual.numel()
                ),
                "low_windows": sum(r["low_windows"] for r in records),
                "total_windows": sum(r["total_windows"] for r in records),
                "rows_with_any_low_panel": sum(
                    r["rows_with_any_low_panel"] for r in records
                ),
                "rows_with_all_low_panels": sum(
                    r["rows_with_all_low_panels"] for r in records
                ),
                "receiving_products": sum(r["receiving_products"] for r in records),
                "receiving_macs": sum(r["receiving_macs"] for r in records),
                "materialized_source_gather_values": sum(
                    r["materialized_source_gather_values"] for r in records
                ),
                "source_gather_policy": records[0]["source_gather_policy"],
                "generated_rng_values": sum(r["generated_rng_values"] for r in records),
                "useful_rng_source_values": sum(
                    r["useful_rng_source_values"] for r in records
                ),
            }
            evidence = preserved_arrays(records, gate)
            if budget is not None:
                summary.update(
                    producer_forward_sha256=SUPPORTED_FORWARD_SHA256,
                    producer_source_version_checked=True,
                    producer_source_shape=list(residual.shape),
                )
                evidence.update(
                    rms_mean=budget.mean.detach().cpu().numpy(),
                    rms_lower=budget.lower.detach().cpu().numpy(),
                    rms_valid=budget.valid.detach().cpu().numpy(),
                )
            collect(summary, evidence)
            return output.reshape(*shape[:-1], output.shape[-1])

        return forward

    try:
        for number in relevant:
            block = model.transformer_blocks[number]
            handles.extend(
                [
                    block.register_forward_pre_hook(
                        block_pre(number), with_kwargs=True
                    ),
                    block.norm2.register_forward_pre_hook(norm_pre(number)),
                    block.register_forward_hook(block_post(number)),
                ]
            )
            if residual_statistics == "producer-rms":
                operations = sorted(
                    {t.operation for t in targets.values() if t.block == number}
                )
                for operation in operations:
                    norm = (
                        block.norm1
                        if operation == "self_attention_out"
                        else block.norm2
                    )
                    attribute = (
                        "_old_forward" if hasattr(norm, "_old_forward") else "forward"
                    )
                    original = getattr(norm, attribute)
                    originals.append((norm, attribute, original))
                    setattr(
                        norm,
                        attribute,
                        normalization(norm, number, operation, original),
                    )
        for target in targets.values():
            module = model.get_submodule(target.name)
            if not hasattr(module, "_old_forward"):
                raise ValueError("enable sequential CPU offload before interception")
            originals.append((module, "_old_forward", module._old_forward))
            block = model.transformer_blocks[target.block]
            module._old_forward = replacement(module, target, block)
        yield
    finally:
        for module, attribute, original in originals:
            setattr(module, attribute, original)
        for handle in handles:
            handle.remove()
        contexts.clear()

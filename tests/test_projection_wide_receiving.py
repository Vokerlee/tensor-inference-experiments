"""Wide GPU execution must preserve source choices and physical work counts."""

import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import projection_mixed_precision as runtime
from projection_receiving_backend import ReceivingBackend
from projection_risk_torch import source_grid


@pytest.mark.parametrize("mode", ["panel-a16", "uniform-a8", "adaptive-a8"])
@pytest.mark.parametrize("native", [False, True])
@torch.inference_mode()
def test_wide_and_panel_calls_preserve_actual_engine_bytes_and_physical_work(
    monkeypatch, mode, native
):
    library = os.environ.get("TENSOR_ENGINE_LIBRARY")
    if native and not library:
        pytest.skip("set TENSOR_ENGINE_LIBRARY for the actual native receiver")
    device = "cuda" if native else "cpu"
    backend = ReceivingBackend(
        "engine-bf16linear" if native else "torch-bf16linear",
        Path(library) if native else None,
    )
    for k, n in [(4096, 4096), (16384, 4096)] if native else [(257, 129)]:
        generator = torch.Generator(device).manual_seed(83211)
        m = 128 if native else 17
        source = torch.randn((m, k), device=device, generator=generator).bfloat16()
        weight = torch.randn((n, k), device=device, generator=generator).bfloat16() / 31
        bias = torch.randn((n,), device=device, generator=generator).bfloat16()
        geometry = SimpleNamespace(output_size=n, reduction_size=k, panel_width=128)

        def observer(values, *args):
            scales, active = source_grid(values)
            selected = torch.arange(len(values), device=device).remainder(3) != 0
            return SimpleNamespace(
                scales=scales,
                active=active,
                accept=lambda tolerance: selected[:, None],
            )

        monkeypatch.setattr(runtime, "observe_row", observer)
        arguments = dict(
            mode=mode,
            rounding="sr16",
            row_batch=m,
            granularity="row-bound",
            seed_for_batch=lambda start: 18763 + start,
            linear=backend,
        )
        panel, old_records = runtime.project(
            source, weight, bias, geometry, None, source, **arguments
        )
        wide, new_records = runtime.project(
            source,
            weight,
            bias,
            geometry,
            None,
            source,
            receiving_layout="row-wide",
            **arguments,
        )
        assert np.array_equal(
            panel.view(torch.uint16).cpu().numpy(),
            wide.view(torch.uint16).cpu().numpy(),
        )
        old, new = old_records[0], new_records[0]
        for field in (
            "receiving_macs",
            "low_windows",
            "total_windows",
            "generated_rng_values",
            "materialized_source_gather_values",
        ):
            assert old[field] == new[field]
        assert torch.equal(old["selected"], new["selected"])
        assert old["receiving_products"] == new["receiving_products"] * (
            (n + 127) // 128
        )


def test_wide_execution_rejects_panel_specific_adaptivity_before_computation():
    with pytest.raises(ValueError, match="one precision"):
        runtime.project(
            torch.ones(2, 3),
            torch.ones(129, 3),
            None,
            SimpleNamespace(output_size=129, reduction_size=3),
            None,
            None,
            mode="adaptive-a8",
            receiving_layout="row-wide",
        )

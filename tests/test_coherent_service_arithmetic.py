"""Execute scheduled stages numerically against a serial Torch recurrence."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coherent_update_service import Contract, simulate


@pytest.mark.parametrize(
    "format,dtype",
    [("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16)],
)
@pytest.mark.parametrize("conversion", [None, 1])
@pytest.mark.parametrize("initialization", ["explicit-zero", "first-write"])
@pytest.mark.parametrize("zero_vectors", [None, 1])
def test_scheduled_prefixes_and_loaded_state_preserve_recurrent_output_words(
    format, dtype, conversion, initialization, zero_vectors
):
    rng = np.random.default_rng(42)
    r, n, g = 3, 5, 3
    support = tuple(
        (
            ((True, False, True),),
            ((True, False, True), (False, True, True), (True, False, True)),
        )
        for _ in range(g)
    )
    products = [
        [
            [
                rng.integers(-20, 21, (r, n), dtype=np.int32)
                * np.asarray(flags, np.int32)[:, None]
                for flags in orbit
            ]
            for orbit in group
        ]
        for group in support
    ]
    alpha = rng.uniform(1e-6, 0.1, (g, 2, r)).astype(np.float32)
    beta = rng.uniform(1e-4, 0.1, (g, 2, n)).astype(np.float32)
    alpha[:, :, 2] = 1e-6  # Half underflow and later explicit-zero updates.
    beta[:, :, 2] = 1e-4
    expected = torch.zeros((3, r, n), dtype=dtype)
    for group in range(g):
        for orbit in range(2):
            a = torch.from_numpy(products[group][orbit][0])
            terms = (
                [a]
                if orbit == 0
                else [
                    a - torch.from_numpy(products[group][orbit][1]),
                    torch.from_numpy(products[group][orbit][2])
                    - a
                    - torch.from_numpy(products[group][orbit][1]),
                ]
            )
            for component, integer in enumerate(terms):
                plane = 0 if orbit == 0 else component + 1
                value = integer.float() * torch.from_numpy(alpha[group, orbit])[:, None]
                value *= torch.from_numpy(beta[group, orbit])[None]
                expected[plane] = (expected[plane].float() + value).to(dtype)
    result = simulate(
        support,
        n,
        format,
        Contract(
            arithmetic_vectors=2,
            conversion_vectors=conversion,
            queue_packets=16,
            zero_vectors=zero_vectors,
        ),
        trace=True,
        initialization=initialization,
    )
    state = (
        torch.full_like(expected, float("nan"))
        if initialization == "first-write"
        else torch.zeros_like(expected)
    )
    prefix, live = {}, {}
    for frame in result["trace"]:
        for group, orbit, phase, row, stage in frame["operations"]:
            key = group, orbit, phase, row
            item = live[key]
            if stage == "save-a":
                prefix[0, row] = item["value"].copy()
            elif stage == "save-b":
                prefix[1, row] = item["value"].copy()
            elif stage == "read-a":
                item["temporary"] = prefix[0, row].copy()
            elif stage == "real":
                np.subtract(item.pop("temporary"), item["value"], out=item["value"])
            elif stage == "read-a-release":
                item["temporary"] = prefix.pop((0, row))
            elif stage == "read-b-release":
                item["temporary"] = prefix.pop((1, row))
            elif stage in ("subtract-a", "subtract-b"):
                item["value"] -= item.pop("temporary")
            elif stage == "state-read":
                plane = 0 if orbit == 0 else phase
                item["previous"] = state[plane, row].float().numpy().copy()
            elif stage == "first-acquire":
                assert group == 0
            elif stage == "source-scale":
                assert np.max(abs(item["value"])) < 2**24
                item["value"] *= alpha[group, orbit, row]
            elif stage == "weight-scale":
                item["value"] *= beta[group, orbit]
            elif stage == "state-add":
                item["value"] += item.pop("previous")
            elif stage == "zero-test":
                item["zero"] = item["value"] == np.float32(0)
            elif stage == "zero-select":
                item["value"][item.pop("zero")] = np.float32(0)
            elif stage == "narrow":
                item["stored"] = torch.from_numpy(item["value"]).to(dtype)
            elif stage == "state-write":
                plane = 0 if orbit == 0 else phase
                state[plane, row] = item.get("stored", torch.from_numpy(item["value"]))
            elif stage != "widen":
                raise AssertionError(stage)
            if stage == "state-write" or (
                phase == 0 and orbit == 1 and stage == "save-a"
            ):
                del live[key]
        if frame["incoming"] is not None:
            group, orbit, phase, row = frame["incoming"]
            live[group, orbit, phase, row] = dict(
                value=products[group][orbit][phase][row].astype(np.float32)
            )
    assert not prefix and not live
    np.testing.assert_array_equal(
        state.float().numpy().view(np.uint32), expected.float().numpy().view(np.uint32)
    )

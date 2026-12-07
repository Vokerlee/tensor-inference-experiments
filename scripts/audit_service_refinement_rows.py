"""Independent saved decisions via serial completion times, not admission code."""

import numpy as np

from array_evidence_audit import array_identity, digest
from post_control_geometry import geometry

POLICIES = {
    f"service-s8-{name}-b{capacity}": (step, capacity)
    for name, step in (("quarter", 16), ("half", 8), ("one", 4))
    for capacity in (8, 32)
}
PLANES = [4 * r + c for c in range(4) for r in range(4)]


def decisions(degrees, step, capacity):
    choices = np.zeros(len(degrees), bool)
    debts = np.zeros(len(degrees), np.int64)
    tail = 0
    for i, raw in enumerate(degrees):
        now = 4 * i
        degree = int(raw)
        completion = max(now, tail) + degree * step
        if 0 < degree <= 8 and completion <= now + capacity * step:
            choices[i] = True
            tail = completion
        debts[i] = max(0, tail - now)
    return choices, debts


def check_case(path, case):
    step, capacity = POLICIES[case["mode"]]
    trace = case["row_trace"]
    arrays_path = path.parent / trace["arrays"]
    assert digest(arrays_path) == trace["arrays_sha256"]
    assert [r["layer"] for r in trace["layers"]] == [l["layer"] for l in case["layers"]]
    keys = set()
    checked = 0
    with np.load(arrays_path, allow_pickle=False) as arrays:
        for indexed, layer in zip(trace["layers"], case["layers"], strict=True):
            layout = geometry(layer)
            assert [g["channel_start"] for g in indexed["groups"]] == layout.starts
            assert [b["locations_yx"] for b in indexed["batches"]] == [
                b["locations_yx"] for b in layer["source_batches"]
            ]
            total = sum(b["windows"] for b in indexed["batches"])
            groups = []
            for group in indexed["groups"]:
                fields = {}
                for name, dtype in (
                    ("selected_degree", np.uint8),
                    ("candidate_degree", np.uint16),
                    ("live", np.uint8),
                ):
                    meta = group["arrays"][name]
                    key = meta["key"]
                    assert key not in keys
                    keys.add(key)
                    value = arrays[key]
                    assert array_identity(value) == meta["identity"]
                    assert value.dtype == dtype and value.shape == (16, total)
                    fields[name] = value
                assert np.all(fields["candidate_degree"] <= 256)
                assert np.all(fields["live"] == 1)  # Explicit dense six-layer protocol.
                groups.append(fields)
                checked += 16 * total
            start = peak = entries = 0
            for bi, (batch, record) in enumerate(
                zip(indexed["batches"], layer["source_batches"], strict=True)
            ):
                assert batch["windows"] == 4 * len(batch["locations_yx"])
                end = start + batch["windows"]
                current = np.concatenate(
                    [g["candidate_degree"][PLANES, start:end].ravel() for g in groups]
                )
                chosen, debt = decisions(current, step, capacity)
                expected_stats = dict(
                    configuration=case["mode"],
                    source_rows=len(current),
                    live_rows=len(current),
                    eligible_rows=int(np.sum((current > 0) & (current <= 8))),
                    selected_rows=int(chosen.sum()),
                    selected_steps=int(current[chosen].astype(np.uint64).sum()),
                    maximum_outstanding_work_ticks=int(debt.max()),
                    final_outstanding_work_ticks=int(debt[-1]),
                    observation_finish_ticks=4 * (len(current) - 1),
                    capacity_work_ticks=capacity * step,
                    counter_bits=(capacity * step).bit_length(),
                    decision_order="K group / column / coordinate / window; identical source choice for every N panel",
                    protocol="fully drain LOW and HIGH at every N-panel boundary; restart empty for each batch",
                )
                assert record["stripes"][0]["panel_admission"] == expected_stats
                assert all("panel_admission" not in s for s in record["stripes"][1:])
                peak = max(peak, int(debt.max()))
                cursor = 0
                for gi, g in enumerate(groups):
                    stripe = record["stripes"][gi]
                    count = 16 * batch["windows"]
                    mask_order = chosen[cursor : cursor + count].reshape(
                        16, batch["windows"]
                    )
                    mask = np.empty_like(mask_order)
                    mask[PLANES] = mask_order
                    cursor += count
                    expected = np.where(
                        mask, g["candidate_degree"][:, start:end], 0
                    ).astype(np.uint8)
                    np.testing.assert_array_equal(
                        g["selected_degree"][:, start:end], expected
                    )
                    for field, value in g.items():
                        assert (
                            array_identity(value[:, start:end])
                            == stripe["row_identities"][field]
                        )
                    assert (
                        stripe["selected_degree_histogram"]
                        == np.bincount(expected.ravel(), minlength=9).tolist()
                    )
                    assert (
                        stripe["candidate_degree_histogram"]
                        == np.bincount(
                            g["candidate_degree"][:, start:end].ravel(), minlength=257
                        ).tolist()
                    )
                    assert (
                        array_identity(np.where(expected > 0, 9, 8).astype(np.uint8))
                        == stripe["precision"]
                    )
                    assert stripe["selection"]["refined_rows"] == np.count_nonzero(
                        expected
                    )
                    assert stripe["selection"]["sparse_high_entries"] == int(
                        expected.sum()
                    )
                    assert stripe["selection"][
                        "proposed_lazy_fallback_encoding_values"
                    ] == 256 * int((expected == 0).sum())
                    entries += int(expected.sum())
                assert cursor == len(current)
                start = end
            assert start == total
            assert (
                layer["work"]["padded_vector_correction_steps"]
                == layout.panels * entries
            )
            assert layer["work"]["peak_admitted_work_ticks"] == peak <= capacity * step
        assert set(arrays.files) == keys
    return checked

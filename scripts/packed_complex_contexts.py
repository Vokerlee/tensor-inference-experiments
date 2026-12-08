"""Project exclusive two-dot contexts from already audited coherent headers.

No activation values or receiving products choose modes. K<=128 and all three
old prepared forms live across every N panel admit an entire source orbit.
"""

import numpy as np

from convolution_residency import Context
from packed_complex_storage import Modes


def project(records, calls):
    selected = {}
    for record in records:
        layer = record["layer"]
        for group in record["groups"]:
            k = group["source_identity"]["shape"][-1]
            for index, orbit in enumerate(group["orbits"]):
                coordinate = tuple(orbit["coordinate"])
                key = (layer, group["channel_start"], coordinate)
                enabled = (
                    k <= 128
                    and len(orbit["code_support"]) == 3
                    and all(
                        all(panel["orbits"][index]["weight_support"])
                        for panel in group["panels"]
                    )
                )
                if key in selected and selected[key] != enabled:
                    raise ValueError(
                        "prepared support must stay constant across source cohorts"
                    )
                selected[key] = enabled
    banks = {layer: {} for layer in calls}
    for record in records:
        layer, first = record["layer"], record["batch_start"]
        call = calls[layer]
        total = call["input_shape"][-1] * call["input_shape"][-2] // 16
        outputs = call["output_shape"][1]
        for group in record["groups"]:
            k = group["source_identity"]["shape"][-1]
            for panel in group["panels"]:
                order = 0
                for orbit, weight in zip(group["orbits"], panel["orbits"], strict=True):
                    if orbit["coordinate"] != weight["coordinate"]:
                        raise ValueError(
                            "canonical source/weight coordinates must agree"
                        )
                    support = np.asarray(orbit["code_support"])
                    if support.dtype != bool:
                        raise ValueError("typed source support required")
                    enabled = selected[
                        layer, group["channel_start"], tuple(orbit["coordinate"])
                    ]
                    if enabled:
                        union = np.any(support[:2], axis=0).astype(np.uint8)
                        # Complete valid three-form codes require at least two
                        # live forms whenever either component is nonzero.
                        if np.any(support.sum(axis=0) < 2 * union):
                            raise ValueError(
                                "support contradicts a coherent three-form code"
                            )
                        pieces = [(union, 2 * k), (union, 2 * k)]
                    else:
                        pieces = [
                            (row.astype(np.uint8) * int(w), k)
                            for row, w in zip(
                                support, weight["weight_support"], strict=True
                            )
                        ]
                    for piece, (rows, width) in enumerate(pieces):
                        key = (
                            panel["panel_start"],
                            group["channel_start"],
                            order + piece,
                        )
                        if key not in banks[layer]:
                            banks[layer][key] = Context(
                                *key,
                                width,
                                min(128, outputs - panel["panel_start"]),
                                np.zeros(total, np.uint8),
                            )
                        banks[layer][key].region_rows[first : first + len(rows)] = rows
                    # Preserve original semantic order identifiers; removing a
                    # third product must not renumber later inverse coordinates.
                    order += len(support)
    modes = {
        layer: Modes(
            call["input_shape"][1],
            frozenset(
                (start, *coordinate)
                for (name, start, coordinate), enabled in selected.items()
                if name == layer and enabled
            ),
        )
        for layer, call in calls.items()
    }
    result = {}
    for layer, bank in banks.items():
        for context in bank.values():
            context.region_rows.flags.writeable = False
        result[layer] = tuple(bank.values())
    return modes, result

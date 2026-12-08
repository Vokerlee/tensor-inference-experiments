"""Exclusive packed-complex source inventory under the existing joint contract.

This is a declared storage projection, not a physical bank/port implementation.
The static mode must apply to every N panel of each selected orbit/K group.
"""

from dataclasses import dataclass

from complex_winograd import ORBITS
from joint_column_storage import JointColumnContract
from spatial_source_packet import align64

COMPLEX = frozenset((i, j) for i, j, pair in ORBITS if pair != (i, j))


@dataclass(frozen=True)
class Modes:
    channels: int
    selected: frozenset

    def __post_init__(self):
        if (
            type(self.channels) is not int
            or self.channels < 1
            or not isinstance(self.selected, frozenset)
            or any(
                not isinstance(key, tuple)
                or len(key) != 3
                or any(type(v) is not int for v in key)
                or key[0] not in range(0, self.channels, 256)
                or min(256, self.channels - key[0]) > 128
                or key[1:] not in COMPLEX
                for key in self.selected
            )
        ):
            raise ValueError(
                "static complete-N complex orbit modes with K<=128 required"
            )

    @property
    def all_complex(self):
        return self.selected == frozenset(
            (start, i, j) for start in range(0, self.channels, 256) for i, j in COMPLEX
        )


def footprint(modes, outputs, regions, contract, *, direct_components=False):
    if (
        not isinstance(modes, Modes)
        or not isinstance(contract, JointColumnContract)
        or type(direct_components) is not bool
    ):
        raise ValueError("declared modes, joint contract and prefix policy required")
    result = contract.footprint(modes.channels, outputs, regions)
    original = physical = 0
    for start in range(0, modes.channels, 256):
        k = min(256, modes.channels - start)
        width = 256 if contract.memory.padded_source else k
        for i, j, pair in ORBITS:
            pieces = 1 if pair == (i, j) else 3
            original += pieces * width
            physical += (
                (256 if contract.memory.padded_source else 2 * k)
                if (start, i, j) in modes.selected
                else pieces * width
            )
    if result["argument"]["source_code_bytes"] != align64(regions * original):
        raise ValueError(
            "baseline source inventory no longer matches the declared contract"
        )
    result["argument"]["source_code_bytes"] = align64(regions * physical)
    # Existing logical support/scale metadata stays reserved even when a
    # third code bank is no longer retained. No free new routing/scratch.
    result["argument"]["packed_mode_descriptor_bytes"] = align64(
        16 * len(modes.selected)
    )
    result["argument"]["packed_input_scratch_bytes"] = 256 * bool(modes.selected)
    if direct_components and modes.all_complex:
        result["result"]["raw_prefix_bytes"] = 0
        result["result"]["prefix_tag_reservation_bytes"] = 0
    result["argument_peak_bytes"] = sum(result["argument"].values())
    result["result_peak_bytes"] = sum(result["result"].values())
    return result


def maximum_cohort(modes, outputs, regions, contract, *, direct_components=False):
    if type(regions) is not int or regions < 1:
        raise ValueError("positive complete region coverage required")
    low, high = 0, min(regions, contract.region_limit)
    while low < high:
        middle = (low + high + 1) // 2
        use = footprint(
            modes, outputs, middle, contract, direct_components=direct_components
        )
        if (
            use["argument_peak_bytes"] <= contract.memory.argument_bytes
            and use["result_peak_bytes"] <= contract.memory.result_bytes
        ):
            low = middle
        else:
            high = middle - 1
    if not low:
        raise ValueError("one region does not fit the joint packed contract")
    return low

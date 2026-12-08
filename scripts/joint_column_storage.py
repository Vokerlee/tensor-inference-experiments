"""Runtime geometry planning with one joint queue/register/storage contract.

This projects an explicit hardware inventory; it does not assert that the host
oracle's global transformed arrays fit SRAM or establish physical bank ports.
No activation values, calibration data or future outputs select this plan.
"""

from dataclasses import asdict, dataclass

from convolution_residency import Contract
from ordered_column_storage import footprint as rowwise_footprint
from typed_convolution_storage import ResultLayout, ServiceStorage
from typed_convolution_storage import footprint as packed_footprint


@dataclass(frozen=True)
class JointColumnContract:
    memory: Contract = Contract(2097152, 2097152, padded_source=True, queue_vectors=32)
    service: ServiceStorage = ServiceStorage()
    format: str = "fp16"
    inverse_layout: str = "ordered-column-rows"
    row_engines: int = 4
    rhs_slots: int = 1
    region_limit: int = 128

    def __post_init__(self):
        if (
            not isinstance(self.memory, Contract)
            or not isinstance(self.service, ServiceStorage)
            or self.memory.queue_vectors < 1
            or self.format not in ("fp32", "fp16", "bf16")
            or self.inverse_layout
            not in ("packed-column", "ordered-column", "ordered-column-rows")
            or type(self.row_engines) is not int
            or not 1 <= self.row_engines <= 128
            or type(self.rhs_slots) is not int
            or not 1 <= self.rhs_slots <= 4096
            or type(self.region_limit) is not int
            or not 1 <= self.region_limit <= 128
        ):
            raise ValueError("a bounded explicit joint column contract required")

    def footprint(self, channels, outputs, regions):
        args = (
            ResultLayout("complex46", self.format),
            channels,
            outputs,
            regions,
            self.rhs_slots,
            self.memory,
            self.service,
        )
        rowwise = self.inverse_layout == "ordered-column-rows"
        use = (
            packed_footprint(*args)
            if self.inverse_layout == "packed-column"
            else rowwise_footprint(*args, rowwise=rowwise)
        )
        result = use["result"]
        # Fixed128-lane register capacity remains reserved for N tails and idle
        # engines. Input registers have no alias credit with update scratch.
        if rowwise:
            # The single-row vertical values themselves occupy engine registers.
            result["inverse_workspace_bytes"] -= 32 * min(outputs, 128)
        # Materialized global/column workspaces remain distinct; no alias credit.
        result["inverse_workspace_bytes"] += 4096 * self.row_engines
        result["inverse_input_register_capacity_bytes"] = 512 * self.row_engines
        # Explicit control reservation, not a synthesized minimum RTL cost.
        result["inverse_engine_control_reservation_bytes"] = 64 * self.row_engines
        use["result_peak_bytes"] = sum(result.values())
        return use

    def plan(self, *, channels, outputs, regions):
        if any(
            type(value) is not int or value < 1
            for value in (channels, outputs, regions)
        ):
            raise ValueError("positive current operator geometry required")
        cap = min(regions, self.region_limit)
        low, high = 0, cap
        while low < high:
            middle = (low + high + 1) // 2
            use = self.footprint(channels, outputs, middle)
            if self._fits(use):
                low = middle
            else:
                high = middle - 1
        if not low:
            raise ValueError("one region does not fit the joint memory contract")
        return dict(
            version=1,
            policy="joint-rowwise-column",
            geometry=dict(channels=channels, outputs=outputs, regions=regions),
            settings=asdict(self),
            regions_per_batch=low,
            inventory=self.footprint(channels, outputs, low),
            next_inventory=None
            if low == cap
            else self.footprint(channels, outputs, low + 1),
            limit="complete-coverage"
            if low == regions
            else "software-region-limit"
            if low == self.region_limit
            else "memory-budget",
        )

    def _fits(self, use):
        return (
            use["argument_peak_bytes"] <= self.memory.argument_bytes
            and use["result_peak_bytes"] <= self.memory.result_bytes
        )

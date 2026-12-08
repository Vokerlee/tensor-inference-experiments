"""Typed retained state and explicit service reservations under common budgets.

Input matrix geometry is independent of result format. This conditional byte
inventory does not establish physical ports, throughput, optimal aliasing or
numerical equivalence at new cohort sizes. Legacy layouts remain unchanged.
"""

from dataclasses import dataclass

from convolution_residency import Contract, footprint as input_footprint
from spatial_source_packet import align64


@dataclass(frozen=True)
class ResultLayout:
    input_geometry: str
    format: str

    def __post_init__(self):
        if (
            self.input_geometry not in ("complex46", "quadratic49", "f2-local")
            or self.format not in ("fp32", "fp16", "bf16")
            or (self.input_geometry == "f2-local" and self.format != "fp32")
        ):
            raise ValueError(
                "implemented packed/column state or unchanged FP32 localF2 required"
            )


@dataclass(frozen=True)
class ServiceStorage:
    inflight_state_bytes_per_packet: int = 512
    descriptor_bytes_per_packet: int = 64
    version_tag_bytes_per_vector: int = 8
    prefix_tag_bytes_per_vector: int = 8

    def __post_init__(self):
        if any(
            type(value) is not int or value < 1
            for value in (
                self.inflight_state_bytes_per_packet,
                self.descriptor_bytes_per_packet,
                self.version_tag_bytes_per_vector,
                self.prefix_tag_bytes_per_vector,
            )
        ):
            raise ValueError("positive explicit service-storage reservations required")


def footprint(
    layout, channels, outputs, regions, slots, contract, service=ServiceStorage()
):
    if (
        not isinstance(layout, ResultLayout)
        or not isinstance(contract, Contract)
        or not isinstance(service, ServiceStorage)
        or contract.queue_vectors < 1
    ):
        raise ValueError(
            "typed result layout, common contract and nonempty return queue required"
        )
    old = input_footprint(
        layout.input_geometry, channels, outputs, regions, slots, contract
    )
    n = min(outputs, 128)
    if layout.input_geometry == "f2-local":
        # Existing six-plane/four-window state and richer role metadata stay
        # charged. Do not pretend this receiver already has16-bit feedback.
        result = old["result"].copy()
    else:
        planes = 36 if layout.input_geometry == "complex46" else 49
        inverse = 160 if planes == 36 else 176
        prefix_planes = 2 if planes == 36 else 1
        width = 4 if layout.format == "fp32" else 2
        rounding = 4 if layout.format == "bf16" else 0
        result = dict(
            coordinate_owned_bytes=(planes * width + 4 + rounding) * regions * n,
            inverse_workspace_bytes=inverse * regions * n,
            output_copy_bytes=64 * regions * n,
            raw_prefix_bytes=prefix_planes * regions * 512,
            state_version_reservation_bytes=align64(
                planes * regions * service.version_tag_bytes_per_vector
            ),
            prefix_tag_reservation_bytes=align64(
                prefix_planes * regions * service.prefix_tag_bytes_per_vector
            ),
            metadata_bytes=align64(64 * regions),
            receiver_workspace_bytes=contract.receiver_workspace_bytes,
            fixed_return_queue_bytes=contract.queue_vectors * 512,
        )
    result.update(
        inflight_state_register_reservation_bytes=contract.queue_vectors
        * service.inflight_state_bytes_per_packet,
        queue_descriptor_reservation_bytes=align64(
            contract.queue_vectors * service.descriptor_bytes_per_packet
        ),
    )
    return dict(
        argument=old["argument"],
        result=result,
        weight_slot_bytes=old["weight_slot_bytes"],
        argument_peak_bytes=old["argument_peak_bytes"],
        result_peak_bytes=sum(result.values()),
    )


def maximum_cohort(
    layout, channels, outputs, regions, slots, contract, service=ServiceStorage()
):
    if type(regions) is not int or regions < 1:
        raise ValueError("positive complete region coverage required")
    low, high = 0, regions
    while low < high:
        middle = (low + high + 1) // 2
        use = footprint(layout, channels, outputs, middle, slots, contract, service)
        if (
            use["argument_peak_bytes"] <= contract.argument_bytes
            and use["result_peak_bytes"] <= contract.result_bytes
        ):
            low = middle
        else:
            high = middle - 1
    return low

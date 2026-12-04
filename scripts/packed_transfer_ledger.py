"""Explicit packed-payload versus fixed-transaction accounting.

This is a conditional interface ledger, not measured SRAM/NoC traffic or energy.
Stream packing assumes sufficient staging and legal cross-group concatenation.
"""

from dataclasses import dataclass


def _ceil_div(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


@dataclass(frozen=True)
class Packet:
    elements: int
    bits: int
    scale_bytes: int = 0
    header_bytes: int = 0

    def __post_init__(self):
        if (
            self.elements < 1
            or self.bits not in (4, 6, 8, 16, 32)
            or min(self.scale_bytes, self.header_bytes) < 0
        ):
            raise ValueError(
                "positive element count, declared width and nonnegative metadata required"
            )

    @property
    def payload(self):
        return _ceil_div(self.elements * self.bits, 8)

    @property
    def total(self):
        return self.payload + self.scale_bytes + self.header_bytes


def repeated(
    packet: Packet,
    count: int,
    *,
    transaction_bytes: int = 256,
    packing: str = "group-aligned"
) -> dict:
    if count < 0 or transaction_bytes < 1 or packing not in ("group-aligned", "stream"):
        raise ValueError(
            "nonnegative count, positive transaction and explicit packing required"
        )
    useful = count * packet.payload
    metadata = count * (packet.scale_bytes + packet.header_bytes)
    transactions = (
        count * _ceil_div(packet.total, transaction_bytes)
        if packing == "group-aligned"
        else _ceil_div(count * packet.total, transaction_bytes)
    )
    transferred = transactions * transaction_bytes
    return {
        "elements_per_packet": packet.elements,
        "bits": packet.bits,
        "packets": count,
        "payload_bytes": useful,
        "metadata_bytes": metadata,
        "encoded_bytes": useful + metadata,
        "packing": packing,
        "transaction_bytes": transaction_bytes,
        "transactions": transactions,
        "transferred_bytes": transferred,
        "padding_bytes": transferred - useful - metadata,
    }


def separate_planes(
    packet: Packet,
    count: int,
    *,
    code_batch_packets: int = 2,
    metadata_batch_packets: int = 128,
    transaction_bytes: int = 256
) -> dict:
    """Bounded code/metadata coalescing with independently flushed plane tails.

    Assumes a legal layout with separate contiguous planes and a write combiner
    for each. Does not price gathers, bank conflicts, scheduling or queue tags.
    Capacity counters are single buffers, not a claim that double buffering or
    independent ports are unnecessary.
    """
    if (
        count < 0
        or min(code_batch_packets, metadata_batch_packets, transaction_bytes) < 1
    ):
        raise ValueError(
            "nonnegative count and positive flush/transaction sizes required"
        )

    def transactions(bytes_per_packet, batch):
        full, tail = divmod(count, batch)
        return full * _ceil_div(
            batch * bytes_per_packet, transaction_bytes
        ) + _ceil_div(tail * bytes_per_packet, transaction_bytes)

    metadata = packet.scale_bytes + packet.header_bytes
    code_transactions = transactions(packet.payload, code_batch_packets)
    metadata_transactions = transactions(metadata, metadata_batch_packets)
    transferred = (code_transactions + metadata_transactions) * transaction_bytes
    encoded = count * packet.total
    return {
        "packing": "separate-planes",
        "packets": count,
        "bits": packet.bits,
        "elements_per_packet": packet.elements,
        "transaction_bytes": transaction_bytes,
        "code_batch_packets": code_batch_packets,
        "metadata_batch_packets": metadata_batch_packets,
        "payload_bytes": count * packet.payload,
        "metadata_bytes": count * metadata,
        "code_transactions": code_transactions,
        "metadata_transactions": metadata_transactions,
        "transactions": code_transactions + metadata_transactions,
        "transferred_bytes": transferred,
        "padding_bytes": transferred - encoded,
        "code_buffer_payload_capacity_bytes": min(count, code_batch_packets)
        * packet.payload,
        "metadata_buffer_payload_capacity_bytes": min(count, metadata_batch_packets)
        * metadata,
    }


def planes_retention(
    *,
    planes: int,
    rows: int,
    channels: int,
    outputs: int,
    block: int = 256,
    bits: int = 8,
    exponent_bytes: int = 2,
    resident_weight_planes: int = 1,
    rhs_buffers: int = 2
) -> dict:
    """Capacity ledger for an encoded activation cache shared across N windows."""
    if (
        min(planes, rows, channels, outputs, block, resident_weight_planes, rhs_buffers)
        < 1
        or resident_weight_planes > planes
        or bits not in (4, 8)
        or exponent_bytes < 0
    ):
        raise ValueError(
            "positive geometry, legal planes/width and nonnegative scales required"
        )
    groups = _ceil_div(channels, block)
    source_payload = _ceil_div(planes * rows * groups * block * bits, 8)
    source_scales = planes * rows * groups * exponent_bytes
    # Weight INT8 and one prepared exponent per column/K block are explicit.
    rhs = resident_weight_planes * rhs_buffers * (block * 128 + 128 * exponent_bytes)
    return {
        "K": block,
        "N": 128,
        "encoded_activation_bytes": source_payload,
        "activation_exponent_bytes": source_scales,
        "resident_weight_bytes": rhs,
        "shared_arguments_bytes": source_payload + source_scales + rhs,
        "shared_arguments_fit_2mib": source_payload + source_scales + rhs
        <= 2 * (1 << 20),
        "receiver_output_windows": _ceil_div(outputs, 128),
        "all_result_planes_fp32_bytes_per_n_window": planes * rows * 128 * 4,
    }


def encoding_edges(
    call: dict, *, transaction_bytes: int = 256, header_bytes: int = 0
) -> dict:
    """Describe hypothetical materialized encoded edges from recorded counts.

    No source-stage edge is assigned to a post-transform-only encoder. A source
    tile packet is not a unique input-pixel packet: overlapping windows repeat.
    """
    block = call["K"]
    bits = call.get("operand_bits", call.get("activation_bits"))
    groups = call.get("operand_groups", call.get("activation_groups"))
    if bits not in (4, 8) or groups is None or block < 1:
        raise ValueError(
            "integer encoding record with authoritative group count required"
        )

    def metadata_width(key):
        value = call.get(key, 16)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("nonnegative integer scale metadata width required")
        return value, _ceil_div(value, 8)

    scale_bits, scale_bytes = metadata_width("activation_scale_bits_per_group")
    packets = {
        "encoded_operands": (
            Packet(block, bits, scale_bytes, header_bytes),
            groups,
            scale_bits,
        )
    }
    if "source_bits" in call:
        extent = call["tile"] + 2
        source_group = call.get("source_group", block)
        source_bits, source_bytes = metadata_width("source_scale_bits_per_group")
        packets["independently_encoded_spatial_tiles"] = (
            Packet(
                source_group * extent**2,
                call["source_bits"],
                source_bytes,
                header_bytes,
            ),
            call["source_groups"],
            source_bits,
        )
    return {
        name: {
            packing: {
                **repeated(
                    packet, count, transaction_bytes=transaction_bytes, packing=packing
                ),
                "scale_bits_per_group": scale_bits,
                "scale_bytes_per_group": packet.scale_bytes,
                "scale_packing": "byte-aligned per group; no bit-level metadata coalescing",
            }
            for packing in ("group-aligned", "stream")
        }
        for name, (packet, count, scale_bits) in packets.items()
    }

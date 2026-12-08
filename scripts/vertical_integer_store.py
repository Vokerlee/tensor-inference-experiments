"""Dense/packet vertical-state references; no simulated allocator or free ports."""

import numpy as np

from integer_vector_packet import encode, decode


class Dense:
    def __init__(self, windows, outputs):
        self.values = np.empty((2, windows, outputs), np.int32)

    def read(self, plane, window):
        return self.values[plane, window].copy()

    def write(self, plane, window, value):
        self.values[plane, window] = value

    def overlaps(self, value):
        return np.shares_memory(value, self.values)

    @property
    def retained_bytes(self):
        return self.values.nbytes


class Packed:
    def __init__(self, windows, outputs):
        if (
            type(windows) is not int
            or type(outputs) is not int
            or windows < 1
            or not 1 <= outputs <= 128
            or 2 * windows * (2 + outputs * 4) >= 1 << 32
        ):
            raise ValueError(
                "positive bounded windows/N128 fitting32-bit offsets required"
            )
        self.outputs = outputs
        self.packets = [[None] * windows for _ in range(2)]
        self.live = self.peak = self.read_bytes = self.write_bytes = 0
        self.reads = self.writes = 0
        self.modes = [0] * 4
        self.read_modes = [0] * 4
        self.offset_table_bytes = 2 * windows * 4

    def read(self, plane, window):
        packet = self.packets[plane][window]
        if packet is None:
            raise ValueError("integer state was not initialized")
        self.reads += 1
        self.read_bytes += len(packet)
        self.read_modes[packet[0]] += 1
        return decode(packet)

    def write(self, plane, window, value):
        if value.shape != (self.outputs,):
            raise ValueError("matching integer output-vector length required")
        packet = encode(value)
        old = self.packets[plane][window]
        self.live += len(packet) - (len(old) if old is not None else 0)
        self.peak = max(self.peak, self.live)
        self.packets[plane][window] = packet
        self.writes += 1
        self.write_bytes += len(packet)
        self.modes[packet[0]] += 1

    def overlaps(self, value):
        return False  # decode returns independent owned INT32 scratch.

    @property
    def retained_bytes(self):
        return self.live + self.offset_table_bytes

    def report(self):
        return dict(
            reads=self.reads,
            writes=self.writes,
            packet_read_bytes=self.read_bytes,
            packet_write_bytes=self.write_bytes,
            write_modes=self.modes,
            read_modes=self.read_modes,
            peak_payload_bytes=self.peak,
            offset_table_bytes=self.offset_table_bytes,
            peak_logical_bytes=self.peak + self.offset_table_bytes,
            live_logical_bytes=self.retained_bytes,
            scope="Actual encoded vector payloads with INT32 fallback.32-bit logical offsets explicitly charged. Python objects are not hardware SRAM. Arena allocation/fragmentation, index/header ports and physical transaction packing unimplemented; counts are not memory energy or timing.",
        )

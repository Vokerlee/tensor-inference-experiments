"""K256 inverse-role packets and an explicit hypothetical byte-bank ledger.

No product or weight is read. Counts require separately verified nonzero prepared
weight packets. Bank mapping is a declared256x8-bit/single-read variant, not the
target's unknown physical banks. Scalar lane uses do not establish nonzero MACs,
bus toggles, energy or achieved schedule.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Packet:
    role: str
    coordinates: tuple
    signs: tuple
    start: int
    stop: int

    def segments(self, channels):
        result = []
        for offset, (coordinate, sign) in enumerate(zip(self.coordinates, self.signs)):
            begin = max(self.start, offset * channels)
            end = min(self.stop, (offset + 1) * channels)
            if begin < end:
                result.append(
                    (
                        coordinate,
                        sign,
                        begin - offset * channels,
                        end - offset * channels,
                    )
                )
        return tuple(result)

    def weight_key(self, channels, *, signs_on_source=False):
        return tuple(
            (i, 1 if signs_on_source else sign, first, last)
            for i, sign, first, last in self.segments(channels)
        )


@dataclass(frozen=True)
class Operation:
    parts: tuple
    routes: tuple

    def segments(self, channels):
        return self.parts

    def weight_key(self, channels, *, signs_on_source=False):
        return tuple(
            (i, 1 if signs_on_source else sign, first, last)
            for i, sign, first, last in self.parts
        )


def plan(channels, mode, outlier=0):
    if (
        type(channels) is not int
        or not 1 <= channels <= 256
        or mode not in (0, 1, 2)
        or outlier not in range(4)
    ):
        raise ValueError("one K<=256 group and declared grid mode/outlier required")
    if mode == 0:
        roles = [(f"p{i}", (i,), (1,)) for i in range(4)]
    else:
        # A fixed ordering puts the common middle term in the tail at C128.
        # It also makes full-sharing contexts match fixed-isolate1 contexts.
        roles = [("a", (0, 2, 1), (1, 1, 1)), ("b", (3, 2, 1), (-1, -1, 1))]
        if mode == 2:
            roles = [
                (
                    role,
                    tuple(i for i in coords if i != outlier),
                    tuple(sign for i, sign in zip(coords, signs) if i != outlier),
                )
                for role, coords, signs in roles
            ]
            roles.insert(0, ("isolated", (outlier,), (1,)))
    packets = []
    for role, coordinates, signs in roles:
        for first in range(0, len(coordinates) * channels, 256):
            packets.append(
                Packet(
                    role,
                    coordinates,
                    signs,
                    first,
                    min(first + 256, len(coordinates) * channels),
                )
            )
    return tuple(packets)


def compile_plan(channels, mode, outlier=0):
    """Share identical integer packets up to one global output sign.

    This established common-subexpression control is essential: full C128
    sharing needs three returns, not four, after its common tail is reused.
    Routing signs/additions remain receiver work; they are not free products.
    """
    operations = {}
    for packet in plan(channels, mode, outlier):
        parts = packet.segments(channels)
        polarity = parts[0][1]
        canonical = tuple(
            (i, sign * polarity, first, last) for i, sign, first, last in parts
        )
        operations.setdefault(canonical, []).append((packet.role, polarity))
    return tuple(
        Operation(parts, tuple(routes)) for parts, routes in operations.items()
    )


def materialize(codes, packet, rows, *, signs_on_source=False):
    parts = []
    for i, sign, first, last in packet.segments(codes.shape[-1]):
        part = codes[i, rows, first:last]
        parts.append(part * sign if signs_on_source else part)
    return np.ascontiguousarray(np.concatenate(parts, axis=1), dtype=np.int8)


def bank_reads(codes, packet, rows):
    """Maximum requests per bank; omit only entire knownzero coordinate slices."""
    channels = codes.shape[-1]
    if channels not in (32, 64, 128, 256):
        raise ValueError("bank proof restricted to aligned32/64/128/256 groups")
    requests = np.zeros((len(rows), 256), np.int16)
    for i, _, first, last in packet.segments(channels):
        active = np.any(codes[i, rows, first:last] != 0, axis=1)
        if channels <= 64:
            banks = i * channels + np.arange(first, last)
        elif channels == 128:
            banks = (128 if i in (1, 2) else 0) + np.arange(first, last)
        else:
            banks = np.arange(first, last)
        requests[:, banks] += active[:, None]
    return requests.max(1)


def admission_table():
    """Fixed10-bit address: C class, mode, isolated index, four presence bits.

    The logical Boolean table has1024bits; the NumPy reference uses bytes.
    It is derived from the declared bank map and packet grammar, not activation
    calibration. Invalid mode3 entries reject. Zero flags belong to the same
    selected grid; no second encoding or product informs this decision.
    """
    table = np.zeros((4, 4, 4, 16), bool)
    for ci, channels in enumerate((32, 64, 128, 256)):
        for mode in range(3):
            for outlier in range(4):
                operations = compile_plan(channels, mode, outlier)
                for mask in range(16):
                    issued = bank_cycles = 0
                    for operation in operations:
                        assert all(
                            first == 0 and last == channels
                            for _, _, first, last in operation.parts
                        )
                        active = {
                            i for i, _, _, _ in operation.parts if (mask >> i) & 1
                        }
                        if not active:
                            continue
                        issued += 1
                        bank_cycles += (
                            max(len(active & {0, 3}), len(active & {1, 2}))
                            if channels == 128
                            else 1
                        )
                    baseline = mask.bit_count()
                    table[ci, mode, outlier, mask] = (
                        issued < baseline and bank_cycles <= baseline
                    )
    table.flags.writeable = False
    return table


ADMISSION = admission_table()


def lookup(active, modes, outliers, channels):
    if (
        active.dtype != bool
        or active.ndim != 2
        or active.shape[0] != 4
        or channels not in (32, 64, 128, 256)
        or modes.shape != active.shape[1:]
        or outliers.shape != modes.shape
        or not np.isin(modes, [0, 1, 2]).all()
        or not np.isin(outliers, [0, 1, 2, 3]).all()
    ):
        raise ValueError(
            "four Boolean coordinate flags and valid current modes required"
        )
    masks = sum(active[i].astype(np.uint8) << i for i in range(4))
    ci = (32, 64, 128, 256).index(channels)
    return ADMISSION[ci, modes, outliers, masks]


def screen(codes, modes, outliers):
    if (
        codes.dtype != np.int32
        or codes.ndim != 3
        or codes.shape[0] != 4
        or codes.shape[-1] not in (32, 64, 128, 256)
        or np.any(np.abs(codes.astype(np.int64)) > 127)
        or modes.shape != (codes.shape[1],)
        or outliers.shape != modes.shape
        or not np.isin(modes, [0, 1, 2]).all()
        or not np.isin(outliers, [0, 1, 2, 3]).all()
    ):
        raise ValueError(
            "bounded four-coordinate aligned INT8-code rows and current modes required"
        )
    m, channels = codes.shape[1:]
    # columns: issue vectors, valid operand lanes, nonzero activation lane uses,
    # negative-sign operand lanes, hypothetical single-read bank cycles.
    unpacked = np.zeros((m, 5), np.int64)
    candidate = np.zeros_like(unpacked)
    records = []
    for mode in range(3):
        for outlier in range(4) if mode == 2 else (0,):
            rows = np.flatnonzero(
                (modes == mode) & ((outliers == outlier) if mode == 2 else True)
            )
            if not len(rows):
                continue
            for kind, packets, counts in (
                ("unpacked", compile_plan(channels, 0), unpacked),
                ("packed", compile_plan(channels, mode, outlier), candidate),
            ):
                for packet in packets:
                    payload = materialize(codes, packet, rows)
                    live = np.any(payload != 0, axis=1)
                    banks = bank_reads(codes, packet, rows)
                    negative = sum(
                        last - first
                        for _, sign, first, last in packet.segments(channels)
                        if sign == -1
                    )
                    counts[rows, 0] += live
                    counts[rows, 1] += live * payload.shape[1]
                    counts[rows, 2] += np.count_nonzero(payload, axis=1)
                    counts[rows, 3] += live * negative
                    counts[rows, 4] += banks
                    records.append(
                        dict(
                            kind=kind,
                            mode=mode,
                            outlier=outlier,
                            routes=[list(route) for route in packet.routes],
                            segments=[list(x) for x in packet.segments(channels)],
                            rows=rows[live].tolist(),
                            weight_key=[list(x) for x in packet.weight_key(channels)],
                            source_sign_weight_key=[
                                list(x)
                                for x in packet.weight_key(
                                    channels, signs_on_source=True
                                )
                            ],
                        )
                    )
    admitted = lookup(np.any(codes != 0, axis=-1), modes, outliers, channels)
    assert np.array_equal(
        admitted,
        (candidate[:, 0] < unpacked[:, 0]) & (candidate[:, 4] <= unpacked[:, 4]),
    )
    selected = np.where(admitted[:, None], candidate, unpacked)
    totals = {}
    for name, array in (
        ("unpacked", unpacked),
        ("packed", candidate),
        ("guarded", selected),
    ):
        totals[name] = dict(
            zip(
                (
                    "issue_vectors",
                    "valid_operand_lanes",
                    "nonzero_activation_lane_uses",
                    "source_sign_lane_operations",
                    "hypothetical_bank_cycles",
                ),
                map(int, array.sum(0)),
            )
        )
    selected_records = []
    for record in records:
        rows = [
            r
            for r in record["rows"]
            if (record["kind"] == "packed") == bool(admitted[r])
        ]
        if rows:
            selected_records.append(dict(record, rows=rows))
    keys = {tuple(tuple(x) for x in r["weight_key"]) for r in selected_records}
    source_keys = {
        tuple(tuple(x) for x in r["source_sign_weight_key"]) for r in selected_records
    }
    return dict(
        totals=totals,
        admitted=admitted.tolist(),
        unpacked_vectors_per_row=unpacked[:, 0].tolist(),
        packed_vectors_per_row=candidate[:, 0].tolist(),
        selected_packets=selected_records,
        selected_weight_contexts=len(keys),
        source_sign_weight_contexts=len(source_keys),
        selected_context_row_uses=sum(len(r["rows"]) for r in selected_records),
        scope="One oriented inverse column/original K group. Source-only exact packet support under separately verified aligned nonzero prepared-weight blocks; no numerical output or hardware execution. Guard minimizes issue vectors with a declared hypothetical bank-demand check, not energy.",
    )

"""Shape-bounded span tags within one separately drained command epoch."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Shape:
    rows: int
    panels: int
    groups: int

    def __post_init__(self):
        if any(type(value) is not int or not 1 <= value <= 65536
               for value in (self.rows, self.panels, self.groups)):
            raise ValueError("positive command domains bounded by65536 required")

    @property
    def widths(self):
        return tuple((value - 1).bit_length() for value in
                     (self.panels, self.rows, self.groups))

    @property
    def bits(self):
        return sum(self.widths) + 1

    @property
    def bytes(self):
        return (self.bits + 7) // 8


def encode(shape, span):
    panel, row, first, stop = span
    if any(type(value) is not int for value in span) or not (
        0 <= panel < shape.panels and 0 <= row < shape.rows
        and 0 <= first < stop <= shape.groups
        and (first == 0 or stop == first + 1)
    ):
        raise ValueError("one initial prefix or ordinary one-group span required")
    # A one-group initial partial is canonically represented as a prefix.
    # Both carry the same FP32 value under the declared positive-zero start.
    prefix = first == 0
    index = stop - 1 if prefix else first
    _, row_width, group_width = shape.widths
    tag = ((((panel << row_width) | row) << group_width) | index) << 1
    return (tag | int(prefix)).to_bytes(shape.bytes, "little")


def decode(shape, payload):
    if not isinstance(payload, bytes) or len(payload) != shape.bytes:
        raise ValueError("one exact fixed-length span tag required")
    value = int.from_bytes(payload, "little")
    if value >> shape.bits:
        raise ValueError("unused tag padding must be zero")
    prefix = bool(value & 1)
    value >>= 1
    panel_width, row_width, group_width = shape.widths
    index = value & ((1 << group_width) - 1)
    value >>= group_width
    row = value & ((1 << row_width) - 1)
    panel = value >> row_width
    if panel >= shape.panels or row >= shape.rows or index >= shape.groups:
        raise ValueError("decoded field outside the command domain")
    if not prefix and index == 0:
        raise ValueError("initial one-group span must use the canonical prefix code")
    return panel, row, 0 if prefix else index, index + 1

"""Independent geometry checks for complete K256/N128 post-transform panels."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Geometry:
    channels: int
    outputs: int
    height: int
    width: int

    @property
    def groups(self):
        return self.channels // 256

    @property
    def panels(self):
        return self.outputs // 128

    @property
    def starts(self):
        return list(range(0, self.channels, 256))

    @property
    def windows(self):
        return (self.height // 2) * (self.width // 2)

    @property
    def contexts(self):
        return 16 * self.windows * self.groups * self.panels


def geometry(row):
    b, c, h, w = row["input_shape"]
    ob, n, oh, ow = row["output_shape"]
    if (
        any(type(v) is not int or v < 1 for v in (b, c, h, w, ob, n, oh, ow))
        or b != 1
        or ob != 1
        or (h, w) != (oh, ow)
        or c % 256
        or n % 128
        or h % 4
        or w % 4
    ):
        raise ValueError(
            "single-image complete K256/N128 panels and four-output regions required"
        )
    return Geometry(c, n, h, w)

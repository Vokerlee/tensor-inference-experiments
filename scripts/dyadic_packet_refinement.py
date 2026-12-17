"""Incrementally price precision changes in one packet's residual moments."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PacketUpdate:
    groups: slice
    delta: np.ndarray
    column: np.ndarray
    local: int

    def change(self, projection):
        return 2 * int(projection[self.groups] @ self.delta) + self.local


@dataclass(frozen=True)
class RefinementEnvelope:
    """The packed receiver certificate as a function of sums and total energy."""

    quadratic: np.ndarray
    energy_price: int
    exponent: int
    denominator: int

    @classmethod
    def compile(cls, receiver):
        tail = 16 * receiver.tail_ceiling * receiver.center_denominator
        quadratic = 15 * (receiver.compact << receiver.compact_shift)
        diagonal = np.diag_indices_from(quadratic)
        quadratic[diagonal] -= tail * np.asarray(receiver.factors, dtype=object)
        return cls(quadratic, tail * receiver.common, 2 * receiver.weight_shift,
                   15 * receiver.center_denominator * receiver.common**2)

    def state(self, sums, energy):
        projection = self.quadratic @ sums
        return projection, int(sums @ projection) + self.energy_price * energy

    def update(self, groups, delta, energy_change):
        column = self.quadratic[:, groups] @ delta
        local = int(delta @ column[groups]) + self.energy_price * energy_change
        return PacketUpdate(groups, delta, column, local)

    def bound(self, value):
        assert value >= 0
        return value << self.exponent, self.denominator

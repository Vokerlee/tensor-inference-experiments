"""Integer observer for a declared binary-input, rounded half-weight filter.

This preserves hysteresis modes, not the numerical filter value. The reference
rounding graph, native source alphabet and initial-state premises are essential.
It is a research model, not an accelerator timing or energy implementation.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class State:
    magnitude: int
    mode: int


@dataclass(frozen=True)
class FilterSpec:
    precision: int
    lower_power: int
    exponent_bias: int

    def __post_init__(self):
        if not 2 <= self.lower_power <= self.precision:
            raise ValueError("Require 2 <= lower_power <= precision")
        if self.exponent_bias < self.precision + 2:
            raise ValueError("The critical midpoint and its half must be normal")

    @property
    def unit_word(self):
        return self.exponent_bias << (self.precision - 1)

    @property
    def lower_word(self):
        return (self.exponent_bias - self.lower_power) << (self.precision - 1)

    @property
    def upper_word(self):
        return (self.exponent_bias - 1) << (self.precision - 1)

    def initialize(self, word, mode):
        """Acquire the class from a supplied positive native word and mode.

        Supplying an unavailable reference word is not a cheap acquisition
        algorithm. The pair must already satisfy the post-guard invariant.
        """
        if not isinstance(word, int) or not 0 <= word <= self.unit_word:
            raise ValueError("Expected a finite nonnegative native word <= 1")
        if mode not in (0, 1):
            raise ValueError("Mode must be zero or one")
        if (mode == 0 and word >= self.upper_word) or (
            mode == 1 and word <= self.lower_word
        ):
            raise ValueError("Initial state violates the post-guard invariant")
        exponent, fraction = divmod(word, 1 << (self.precision - 1))
        magnitude = 0 if exponent == 0 else max(
            0, self.precision + exponent - self.exponent_bias + (fraction != 0)
        )
        return State(magnitude, mode)

    def step(self, state, observation):
        """Use one actual binary observation; reject alphabet expansion."""
        if observation not in (0, 1):
            raise ValueError("The exact input alphabet is {0, 1}")
        if not 0 <= state.magnitude <= self.precision or state.mode not in (0, 1):
            raise ValueError("Invalid observer state")
        if (state.mode == 0 and state.magnitude == self.precision) or (
            state.mode == 1 and state.magnitude <= self.precision - self.lower_power
        ):
            raise ValueError("Observer state violates the post-guard invariant")
        if observation == 1:
            magnitude = self.precision - 1 if state.magnitude == 0 else self.precision
            return State(magnitude, 1)
        magnitude = max(0, state.magnitude - 1)
        mode = 0 if magnitude <= self.precision - self.lower_power else state.mode
        return State(magnitude, mode)

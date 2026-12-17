"""Finite byte-credit controller for state precision decided at value birth."""

import argparse
from collections import Counter
from functools import lru_cache
import gzip
from itertools import product
import json
from math import frexp, ldexp
from pathlib import Path
from struct import Struct

from inverse_state_precision_plan import HORIZONTAL, influence, lifetimes, plan
from inverse_state_schedule import FLOAT, expression, identity, ready_program


FP32 = "fp32"
BF16 = "bf16"
HALF = "half"
HYBRID = "range16"
POT8 = "int8"
WIDTH = {FP32: 512, BF16: 256, HALF: 256, HYBRID: 256, POT8: 132}
U32 = Struct("<I")
F16 = Struct("<e")


def float32(value):
    return FLOAT.unpack(FLOAT.pack(value))[0]


def bf16(value):
    bits = U32.unpack(FLOAT.pack(value))[0]
    high = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return FLOAT.unpack(U32.pack(high))[0]


def int8_grid(peak):
    if not peak:
        return 0
    _, top = frexp(peak)
    exponent = top - 7
    if ldexp(127.0, exponent) < peak:
        exponent += 1
    return exponent


def radius(peak, mode):
    """Cover the conversion of a finite value at its observed maximum."""
    if peak == 0:
        return 0.0
    _, exponent = frexp(peak)
    if mode == FP32:
        return 0.0
    if mode == BF16:
        return ldexp(1.0, max(-134, exponent - 9))
    if mode == HALF:
        return ldexp(1.0, max(-25, exponent - 12))
    if mode == POT8:
        return ldexp(1.0, int8_grid(peak) - 1)
    raise ValueError(f"unknown format {mode}")


def encode(values, mode, peak):
    mode = actual_format(peak, mode)
    if mode == FP32:
        return values
    if mode == BF16:
        return [bf16(value) for value in values]
    if mode == HALF:
        return [F16.unpack(F16.pack(value))[0] for value in values]
    if mode == POT8:
        exponent = int8_grid(peak)
        return [ldexp(round(ldexp(value, -exponent)), exponent) for value in values]
    raise ValueError(f"unknown format {mode}")


def actual_format(peak, mode):
    if mode == HYBRID:
        return BF16 if peak > 65504.0 or radius(peak, BF16) < radius(peak, HALF) else HALF
    return BF16 if mode == HALF and peak > 65504.0 else mode


def actual_radius(peak, mode):
    return radius(peak, actual_format(peak, mode))


class WidthController:
    """A forward decision reads the current value and a compiled suffix table."""

    def __init__(self, nodes, sinks, order, budget, modes, forecast, readout=None, leaves=16):
        self.nodes = nodes
        self.sinks = sinks
        self.leaves = leaves
        program = ready_program(nodes, sinks, order, leaves)
        self.steps = program["steps"]
        self.events = tuple((index, frozenset(before), frozenset(after))
                            for index, before, after in lifetimes(nodes, sinks, self.steps, leaves))
        self.weights = influence(nodes, sinks, leaves, readout)
        self.budget = budget
        self.modes = modes
        self.forecast = forecast
        self.table = {}
        assert self.suffix(0, ()) is not None

    @staticmethod
    def occupied(live, encoded):
        return 512 * len(live) - sum(512 - WIDTH[mode] for _, mode in encoded)

    def actions(self, stage, encoded):
        node, before, after = self.events[stage]
        if node < self.leaves and self.occupied(before, encoded) + 512 > self.budget:
            return
        carried = tuple((key, mode) for key, mode in encoded if key in after)
        reads = (FP32,) if node in self.sinks else self.modes
        for mode in reads:
            next_state = carried if mode == FP32 else tuple(sorted((*carried, (node, mode))))
            if self.occupied(after, next_state) <= self.budget:
                yield mode, next_state

    @lru_cache(maxsize=None)
    def suffix(self, stage, encoded):
        if stage == len(self.steps):
            return 0
        node = self.steps[stage]
        feasible = []
        for mode, next_state in self.actions(stage, encoded):
            future = self.suffix(stage + 1, next_state)
            if future is not None:
                feasible.append((mode, next_state, future))
        self.table[stage, encoded] = tuple(feasible)
        return min((future + self.weights[node] * self.forecast[mode] for mode, _, future in feasible),
                   default=None)

    def choose(self, stage, state, peak, predictor):
        node = self.steps[stage]
        choices = self.table[stage, state]
        if len(choices) == 1:
            return choices[0]
        return min(choices, key=lambda row: (
            self.weights[node] * actual_radius(peak, row[0]) + predictor * row[2],
            row[0] != FP32,
            -WIDTH[row[0]],
        ))


def observations():
    selected = plan()
    contrasted = plan(HORIZONTAL)
    controllers = {}
    for cut, schedule, readout in (("spatial", selected, None), ("contrast", contrasted, HORIZONTAL)):
        nodes, sinks = expression("spatial", schedule["order"])
        controllers[cut] = {
            "fixed": schedule,
            "bf16": WidthController(nodes, sinks, schedule["order"], 2048, (FP32, BF16),
                                    {FP32: 0, BF16: 1}, readout),
            "float": WidthController(nodes, sinks, schedule["order"], 2048, (FP32, HALF),
                                     {FP32: 0, HALF: 1}, readout),
            "integer": WidthController(nodes, sinks, schedule["order"], 2048, (FP32, HALF, POT8),
                                       {FP32: 0, HALF: 1, POT8: 16}, readout),
            "hybrid": WidthController(nodes, sinks, schedule["order"], 2048, (FP32, HYBRID),
                                      {FP32: 0, HYBRID: 1}, readout),
            "hybrid_int": WidthController(nodes, sinks, schedule["order"], 2048, (FP32, HYBRID, POT8),
                                          {FP32: 0, HYBRID: 1, POT8: 16}, readout),
        }
    return controllers


def controls():
    checked = 0
    nodes = ((0, 1), (2, 3), (4, 5), (4, ~5))
    sinks = (6, 7)
    for budget in (1792, 2048, 2304):
        controller = WidthController(nodes, sinks, (0, 2, 1, 3), budget, (FP32, HALF, POT8),
                                     {FP32: 0, HALF: 1, POT8: 16}, leaves=4)
        scores = []
        for actions in product(controller.modes, repeat=6):
            state = ()
            score = 0
            for stage, node in enumerate(controller.steps):
                mode = actions[node] if node < 6 else FP32
                choices = dict(controller.actions(stage, state))
                if mode not in choices:
                    break
                score += controller.weights[node] * controller.forecast[mode]
                state = choices[mode]
            else:
                scores.append(score)
            checked += 1
        assert min(scores) == controller.suffix(0, ())
    for exponent in range(-60, 61):
        for mantissa in (0.5, 0.51, 0.75, 0.99999):
            value = float32(ldexp(mantissa, exponent))
            for mode in (BF16, HALF, POT8, HYBRID):
                out, = encode([value], mode, value)
                assert abs(value - out) <= actual_radius(value, mode)
                checked += 1
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checked = controls()
    brief = {}
    for cut, schedules in observations().items():
        brief[cut] = {mode: dict(states=len(c.table), expected=c.suffix(0, ()))
                      for mode, c in schedules.items() if isinstance(c, WidthController)}
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(gzip.compress(
        json.dumps(dict(controls=checked, controller=brief), allow_nan=False).encode(), mtime=0))
    print(f"Verified {checked} finite width and quantization controls", flush=True)


if __name__ == "__main__":
    main()

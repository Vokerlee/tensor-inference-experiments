"""Orthogonal receiver certificates for one cheap address contrast per packet."""

from dataclasses import dataclass
from math import gcd, lcm

import numpy as np

from dyadic_partition_receiver import PartitionReceiver
from dyadic_signed_observer import square_norm


@dataclass(frozen=True)
class Contrast:
    packet: int
    bit: int
    span: slice
    mask: np.ndarray
    centered: np.ndarray
    multiplier: int
    corrections: tuple[tuple[int, int], ...]
    divisor: int
    response: np.ndarray

    def value(self, signed, sums):
        total = sum(int(a)*int(b) for a, b in zip(self.mask, signed[self.span], strict=True))
        numerator = self.multiplier*total - sum(coeff*int(sums[index]) for index, coeff in self.corrections)
        assert numerator % self.divisor == 0
        return numerator // self.divisor


def candidate(columns, packet, first, last, groups, offset, bit):
    indices = np.arange(last-first)
    mask = np.where((indices >> bit) & 1, -1, 1)
    multiplier = lcm(*(len(g) for g in groups))
    centered = mask.astype(object) * multiplier
    corrections = []
    for j, group in enumerate(groups):
        local = np.asarray(group)-first
        coefficient = (multiplier // len(group)) * int(mask[local].sum())
        centered[local] -= coefficient
        corrections.append((offset+j, coefficient))
    divisor = gcd(*map(int, centered))
    if not divisor:
        return None
    centered //= divisor
    response = columns[:, first:last] @ centered
    return Contrast(packet, bit, slice(first, last), mask, centered, multiplier,
                    tuple(corrections), divisor, response)


def choose_contrasts(columns, sizes, layout, mode):
    result, choices, first, offset = [], [], 0, 0
    for j, (width, groups) in enumerate(zip(sizes, layout.packets, strict=True)):
        highest, best_num, best_den = None, -1, 1
        per_packet = []
        for bit in (range((width-1).bit_length()) if mode != "parity" else range(1)):
            trial = candidate(columns, j, first, first+width, groups, offset, bit)
            if trial is None:
                continue
            per_packet.append(trial)
            num, den = square_norm(trial.response), square_norm(trial.centered)
            if num*best_den > best_num*den:
                highest, best_num, best_den = trial, num, den
        if highest is not None:
            result.append(highest)
            choices.append(per_packet)
        first += width
        offset += len(groups)
    if mode == "minimax-bit" and result:
        return minimize_receiving_ceiling(columns, layout, result, choices)
    return tuple(result)


def minimize_receiving_ceiling(columns, layout, result, choices):
    """Reduce the largest hidden eigenvalue at the same address-probe count."""
    remaining = columns.astype(np.float64)
    normalization = max(1., float(np.max(np.abs(remaining))))
    remaining /= normalization
    for group in layout.groups:
        remaining[:, list(group)] -= remaining[:, list(group)].mean(axis=1, keepdims=True)
    root = remaining @ remaining.T

    def decrement(probe):
        response = probe.response.astype(np.float64) / (normalization*np.sqrt(float(square_norm(probe.centered))))
        return np.outer(response, response)

    options = [{probe.bit: (probe, decrement(probe)) for probe in packet} for packet in choices]
    current = root - sum(rows[probe.bit][1] for rows, probe in zip(options, result, strict=True))
    tolerance = max(1., float(np.trace(root))) * 1e-14
    for _ in range(3):
        changed = False
        for j, packet in enumerate(options):
            held = result[j].bit
            unobserved = current + packet[held][1]
            best = float(np.linalg.eigvalsh(current)[-1])
            for bit, (probe, change) in packet.items():
                if bit == held:
                    continue
                score = float(np.linalg.eigvalsh(unobserved-change)[-1])
                if score < best-tolerance:
                    result[j], current, best = probe, unobserved-change, score
                    changed = True
        if not changed:
            break
    return tuple(result)


@dataclass(frozen=True)
class AddressReceiver:
    base: PartitionReceiver
    contrasts: tuple[Contrast, ...]
    signs: np.ndarray

    @classmethod
    def compile(cls, matrix, gram, layout, signs, exponent, sizes, mode):
        columns = matrix.astype(object) * signs
        contrasts = choose_contrasts(columns, sizes, layout, mode)
        order = np.asarray([lane for group in layout.groups for lane in group])
        starts = np.cumsum((0, *layout.sizes[:-1]))
        responses = np.add.reduceat(columns[:, order], starts, axis=1)
        if contrasts:
            responses = np.column_stack((responses, *(c.response for c in contrasts)))
        norms = (*layout.sizes, *(square_norm(c.centered) for c in contrasts))
        common = lcm(*norms)
        factors = tuple(common//n for n in norms)
        lift = responses * np.asarray(factors, dtype=object)
        tail = common*gram - lift @ responses.T
        assert min(tail.diagonal()) >= 0
        base = PartitionReceiver.from_lift(order, starts, signs[order], common, factors, lift, tail, exponent)
        return cls(base, contrasts, signs)

    def observe(self, residual):
        sums = self.base.sums(residual)
        signed = residual * self.signs
        values = np.asarray([*sums, *(c.value(signed, sums) for c in self.contrasts)], dtype=object)
        energy = self.base.common*square_norm(residual)
        remaining = energy - sum(f*int(x)**2 for f, x in zip(self.base.factors, values, strict=True))
        assert remaining >= 0
        return values, remaining


def split_on_address(layout, sizes, bits):
    """Split every receiver group by the specified bit of its physical packet."""
    first, parts = 0, []
    for width, groups, bit in zip(sizes, layout.packets, bits, strict=True):
        divided = []
        for group in groups:
            bins = (tuple(i for i in group if ((i-first) >> bit) & 1 == klass) for klass in (0, 1))
            divided.extend(group for group in bins if group)
        first += width
        parts.append(tuple(divided))
    return type(layout)(tuple(parts))

"""Use position-sensitive energy buckets without additional linear probes."""

from dataclasses import dataclass
from math import lcm

import numpy as np

from dyadic_packet_ceiling import round_energy_up
from dyadic_partition_receiver import PartitionReceiver
from dyadic_signed_observer import ceil_sqrt
from observed_receiver_box import Box, ceil_ratio


@dataclass(frozen=True)
class BucketObservation:
    labels: np.ndarray
    count: int

    def energy(self, residual):
        squares = residual * residual
        return tuple(sum(map(int, squares[self.labels == bucket])) for bucket in range(self.count))


def split_energy(matrix, signs, layout, sizes, scheme):
    """Fixed routing from address parity or centered receiving column norms."""
    width = matrix.shape[1]
    labels = np.zeros(width, dtype=int)
    if scheme == "address":
        start = 0
        for size in sizes:
            labels[start:start + size] = np.arange(size) % 2
            start += size
    else:
        columns = np.asarray(matrix * signs, dtype=np.float64)
        magnitude = max(1., float(np.max(np.abs(columns))))
        columns /= magnitude
        for group in layout.groups:
            columns[:, list(group)] -= columns[:, list(group)].mean(axis=1, keepdims=True)
        scores = np.einsum("ij,ij->j", columns, columns)
        if scheme == "group":
            groups = sorted(layout.groups, key=lambda group: (float(np.mean(scores[list(group)])), group))
            middle = len(groups) // 2
            for group in groups[middle:]:
                labels[list(group)] = 1
        else:
            assert scheme == "lane"
            order = np.argsort(scores, kind="stable")
            labels[order[width // 2:]] = 1
    return BucketObservation(labels, 2)


@dataclass(frozen=True)
class BucketGeometry:
    order: np.ndarray
    starts: np.ndarray
    signs: np.ndarray
    exponent: int
    grams: tuple
    responses: tuple
    counts: tuple

    @classmethod
    def prepare(cls, matrix, layout, signs, exponent, observation):
        order = np.asarray([lane for group in layout.groups for lane in group])
        starts = np.cumsum((0, *layout.sizes[:-1]))
        signed = matrix[:, order] * signs[order]
        grams, responses, counts = [], [], []
        for bucket in range(observation.count):
            mask = observation.labels == bucket
            columns = matrix[:, mask]
            grams.append((columns @ columns.T).astype(object))
            counts.append(np.add.reduceat(mask[order].astype(int), starts))
            response = np.add.reduceat(signed * mask[order], starts, axis=1)
            responses.append(response.astype(object))
        return cls(order, starts, signs[order], exponent, tuple(grams), tuple(responses), tuple(counts))

    def weighted(self, powers):
        assert len(powers) == len(self.grams) and min(powers) >= 0
        # The metric has diagonal entries 2**power in the original
        # residual domain. Use integer reciprocals on a common scale.
        up = max(powers)
        scale = 1 << up
        inverse = tuple(1 << (up - power) for power in powers)
        gram = sum(factor * block for factor, block in zip(inverse, self.grams, strict=True))
        responses = sum(factor * block for factor, block in zip(inverse, self.responses, strict=True))
        counts = sum(factor * block for factor, block in zip(inverse, self.counts, strict=True))
        common = lcm(*map(int, counts))
        factors = tuple(common // int(count) for count in counts)
        lift = responses * np.asarray(factors, dtype=object)
        tail = common * gram - lift @ responses.T
        receiver = PartitionReceiver.from_lift(self.order, self.starts, self.signs, common, factors, lift, tail,
                                               self.exponent)
        return WeightedGroupReceiver(receiver, tuple(powers), scale, lift, tuple(map(int, tail.diagonal())))


@dataclass(frozen=True)
class WeightedGroupReceiver:
    receiver: PartitionReceiver
    powers: tuple[int, ...]
    metric_scale: int
    lift: np.ndarray
    tail_diagonal: tuple[int, ...]

    @classmethod
    def compile(cls, matrix, layout, signs, exponent, observation, powers):
        return BucketGeometry.prepare(matrix, layout, signs, exponent, observation).weighted(powers)

    def remaining(self, sums, energies):
        weighted = sum(int(value) << power for value, power in zip(energies, self.powers, strict=True))
        projected = sum(factor * int(value)**2 for factor, value in zip(self.receiver.factors, sums, strict=True))
        remaining = self.receiver.common * weighted - self.metric_scale * projected
        assert remaining >= 0
        return remaining

    def projected_remaining(self, numerator, divisor):
        plan = self.receiver
        assert plan.common % divisor == 0
        return (plan.common // divisor) * sum(int(value) << power
                                               for value, power in zip(numerator, self.powers, strict=True))

    def bounds(self, sums, energies):
        return self.bounds_remaining(sums, self.remaining(sums, energies))

    def bounds_remaining(self, sums, remaining):
        plan = self.receiver
        exact_center = int(sums @ plan.center @ sums)
        packed_center = int(sums @ plan.compact @ sums) << plan.compact_shift
        assert packed_center >= exact_center >= 0
        tail = 16 * plan.tail_ceiling * plan.center_denominator * remaining
        divisor = 15 * plan.center_denominator * plan.common**2 * self.metric_scale

        def enclose(center):
            return ((15 * center * self.metric_scale + tail) << (2 * plan.weight_shift), divisor)

        return {"exact": enclose(exact_center), "packed16": enclose(packed_center)}

    def diagnostic(self, sums, energies, candidate, candidate_energy):
        remaining = self.remaining(sums, energies) / self.metric_scale
        return self.receiver.diagnostic(sums, remaining, candidate, candidate_energy)


    def reference_boxes(self, sums, remaining, candidate):
        """Intersect the coordinate ellipsoid enclosure with the output lattice."""
        plan = self.receiver
        weight = 1 << plan.weight_shift
        centers = self.lift @ sums
        boxes = []
        for value, center, variance in zip(candidate, centers, self.tail_diagonal, strict=True):
            radius = ceil_sqrt(ceil_ratio(variance * remaining * weight**2, self.metric_scale))
            position = int(value) * plan.common - int(center) * weight
            boxes.append(Box(ceil_ratio(position - radius, plan.common),
                             (position + radius) // plan.common))
        return tuple(boxes)


@dataclass(frozen=True)
class CenteredBuckets:
    common: int
    groups: tuple[tuple[int, int, int], ...]

    @classmethod
    def compile(cls, layout, observation):
        labels = [tuple({int(observation.labels[lane]) for lane in group}) for group in layout.groups]
        if any(len(buckets) != 1 for buckets in labels):
            return None
        common = lcm(*layout.sizes)
        return cls(common, tuple((idx, buckets[0], common // size)
                                 for idx, (buckets, size) in enumerate(zip(labels, layout.sizes, strict=True))))

    def numerators(self, sums, energies):
        result = [self.common * int(energy) for energy in energies]
        for group, bucket, factor in self.groups:
            result[bucket] -= factor * int(sums[group])**2
        assert min(result) >= 0
        return tuple(result)


def compress_energies(energies, bits):
    return tuple(round_energy_up(int(value), bits) for value in energies)

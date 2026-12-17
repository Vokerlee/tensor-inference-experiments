"""Use position-sensitive energy buckets without additional linear probes."""

from dataclasses import dataclass
from math import lcm

import numpy as np

from dyadic_partition_receiver import PartitionReceiver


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
class WeightedGroupReceiver:
    receiver: PartitionReceiver
    powers: tuple[int, ...]
    metric_scale: int

    @classmethod
    def compile(cls, matrix, layout, signs, exponent, observation, powers):
        assert len(powers) == observation.count and min(powers) >= 0
        # The metric has diagonal entries 2**power in the original
        # residual domain. Use integer reciprocals on a common scale.
        up = max(powers)
        scale = 1 << up
        inverse = np.asarray([1 << (up - powers[int(bucket)]) for bucket in observation.labels], dtype=object)
        order = np.asarray([lane for group in layout.groups for lane in group])
        starts = np.cumsum((0, *layout.sizes[:-1]))
        denominators = tuple(map(int, np.add.reduceat(inverse[order], starts)))
        common = lcm(*denominators)
        factors = tuple(common // count for count in denominators)
        weighted = matrix * inverse
        responses = np.add.reduceat(weighted[:, order] * signs[order], starts, axis=1)
        lift = responses * np.asarray(factors, dtype=object)
        tail = common * (weighted @ matrix.T) - lift @ responses.T
        receiver = PartitionReceiver.from_lift(order, starts, signs[order], common, factors, lift, tail, exponent)
        return cls(receiver, tuple(powers), scale)

    def remaining(self, sums, energies):
        weighted = sum(int(value) << power for value, power in zip(energies, self.powers, strict=True))
        projected = sum(factor * int(value)**2 for factor, value in zip(self.receiver.factors, sums, strict=True))
        remaining = self.receiver.common * weighted - self.metric_scale * projected
        assert remaining >= 0
        return remaining

    def bounds(self, sums, energies):
        plan = self.receiver
        remaining = self.remaining(sums, energies)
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

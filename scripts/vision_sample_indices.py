"""Deterministic class-balanced cached-image splits, without model inputs."""

import random


def select(samples, per_class, *, offset=0):
    if per_class < 1 or offset < 0:
        raise ValueError("a positive class count and nonnegative offset are required")
    generator = random.Random(20261122)
    indices = []
    for label in range(10):
        available = [i for i, (_, target) in enumerate(samples) if target == label]
        generator.shuffle(available)
        selected = available[8 + offset : 8 + offset + per_class]
        if len(selected) != per_class:
            raise ValueError("insufficient cached class images")
        indices.extend(selected)
    generator.shuffle(indices)
    return indices

"""Fixed-rate projection fields and a finite-pair separation oracle."""

from heapq import heapify, heappop, heappush
from itertools import product
from math import ldexp


def spectral_bits(weights, total, low=2, high=16):
    """Minimize sum of weighted squared widths at exactly the given rate."""
    if not len(weights)*low <= total <= len(weights)*high:
        raise ValueError("the requested budget exceeds the field limits")
    fields = [low]*len(weights)
    gains = [(-ldexp(float(a),-2*low),i) for i,a in enumerate(weights)]
    heapify(gains)
    for _ in range(total-len(weights)*low):
        gain,index = heappop(gains)
        fields[index] += 1
        if fields[index] < high:
            heappush(gains,(gain/4,index))
    return tuple(fields)


def first_difference(left, right, cap=16):
    """First exact dyadic signed prefix distinguishing two normalized values."""
    for depth in range(2,cap+1):
        if ldexp(left,depth)//1 != ldexp(right,depth)//1:
            return depth
    return cap+1


def separate_pairs(requirements, fields, low=2, high=16):
    """Minimum total depth separating a finite list of known opposite-label pairs."""
    count = len(requirements)
    wanted = (1<<count)-1
    plans = {0: (0,())}
    for index in range(fields):
        levels = {}
        for depth in (low, *sorted({row[index] for row in requirements if low<row[index]<=high})):
            covered = sum(1<<j for j,row in enumerate(requirements) if row[index]<=depth)
            levels.setdefault(covered,depth)
        upcoming = {}
        for used,(cost,shape) in plans.items():
            for new,depth in levels.items():
                answer = used|new
                option = (cost+depth,shape+(depth,))
                if answer not in upcoming or option<upcoming[answer]:
                    upcoming[answer]=option
        plans = upcoming
    return plans.get(wanted)


def controls():
    checked = 0
    for weights in product((1.,3.,5.),repeat=3):
        for rate in range(6,13):
            picked = spectral_bits(weights,rate,low=2,high=4)
            assert sum(picked)==rate
            objective = sum(ldexp(a,-2*d) for a,d in zip(weights,picked,strict=True))
            exact = min(sum(ldexp(a,-2*d) for a,d in zip(weights,depth,strict=True))
                        for depth in product(range(2,5),repeat=3) if sum(depth)==rate)
            assert objective==exact
            checked+=1
    assert first_difference(-.375,-.0625)==2
    assert first_difference(.125,.14)==7
    assert first_difference(.125,.125)==17
    for barriers in product(product(range(2,6),repeat=2),repeat=3):
        exact = [sum(bits) for bits in product(range(2,5),repeat=2)
                 if all(any(a>=b for a,b in zip(bits,p,strict=True)) for p in barriers)]
        result = separate_pairs(barriers,2,2,4)
        assert (result[0] if result is not None else None)==(min(exact) if exact else None)
        checked+=1
    return checked+3

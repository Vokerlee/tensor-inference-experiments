"""Nonnegative capacity prices certify joint memory and service bounds."""

from itertools import chain


SCALE = 64
RESOURCES = ("resident", "scratch", "encode", "decode", "refill")


def flatten(values):
    return tuple(chain.from_iterable(values))


def priced_options(candidates):
    horizon = len(candidates[0][0].resident)
    return tuple(tuple((option.cost * SCALE, flatten(
        (option.resident, option.temporary,
         *(tuple(mask >> tick & 1 for tick in range(horizon)) for mask in option.leases))
    )) for option in layer) for layer in candidates)


def limits(horizon, capacity, service):
    return tuple(value for value in (capacity, service.scratch, *service.lanes) for _ in range(horizon))


def certificate(options, bounds, prices):
    """Return a cost bound in scaled units, with the minimizing relaxed usage."""
    assert len(bounds) == len(prices) and min(prices) >= 0
    nonzero = [(i, price) for i, price in enumerate(prices) if price]
    bound = -sum(bounds[i] * price for i, price in nonzero)
    usage = [0] * len(bounds)
    for layer in options:
        score, value = min((cost + sum(row[i] * price for i, price in nonzero), row)
                           for cost, row in layer)
        bound += score
        for i, amount in enumerate(value):
            usage[i] += amount
    return bound, tuple(usage)


def one_cut_prices(horizon, tick, values):
    prices = [0] * (len(RESOURCES) * horizon)
    for resource, price in values.items():
        prices[RESOURCES.index(resource) * horizon + tick] = price
    return tuple(prices)


def optimize(candidates, capacity, service, *, include_service=True):
    """Search inexpensive integer certificates. Each scored iterate is sound."""
    horizon = len(candidates[0][0].resident)
    bounds = limits(horizon, capacity, service)
    options = priced_options(candidates)
    divisor = [64] * (2 * horizon) + [1] * (3 * horizon)
    restrict = len(bounds) if include_service else horizon
    blank = tuple(0 for _ in bounds)
    best = (0, blank)
    prices = blank
    for rate in (8, 4, 2, 1):
        for _ in range(10):
            bound, usage = certificate(options, bounds, prices)
            if bound > best[0]:
                best = (bound, prices)
            update = []
            for index, (price, used, limit, unit) in enumerate(zip(prices, usage, bounds, divisor, strict=True)):
                diff = used - limit
                move = (1 if diff > 0 else -1) * ((abs(diff) + unit - 1) // unit)
                update.append(max(0, price + rate * move) if index < restrict else 0)
            prices = tuple(update)
    bound, usage = certificate(options, bounds, prices)
    if bound > best[0]:
        best = (bound, prices)
    value, proof = best
    max_cost = sum(max(cost for cost, _ in layer) for layer in options)
    assert certificate(options, bounds, proof)[0] == value
    return dict(bound=value, scale=SCALE, infeasible=value > max_cost,
                prices=[[index, price] for index, price in enumerate(proof) if price])

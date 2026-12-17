"""Check operand gap capacity certificates against exact complete schedules."""

from dataclasses import replace
from itertools import product
from random import Random

from exact_gap_capacity_certificate import (
    SCALE, certificate, limits, one_cut_prices, optimize, priced_options,
)
from exact_operand_gap import Gap, Service, menus, minimum


def targeted_cases():
    gaps = (Gap(0, 5, 256, None), Gap(1, 5, 256, None), Gap(2, 4, None, None))
    service = Service()
    candidates = menus(gaps, service, "codec")
    cap = 1024
    options = priced_options(candidates)
    bound, _ = certificate(options, limits(5, cap, service),
                           one_cut_prices(5, 3, {"resident": 4, "decode": 512}))
    max_cost = sum(max(value.cost for value in choices) for choices in candidates)
    assert bound == 14 * SCALE and max_cost == 6 and bound > max_cost * SCALE
    high = replace(service, lanes=(1, 2, 1))
    w = minimum(candidates, cap, high)
    assert w["cost"] == 6

    extras = []
    for case in range(3):
        spread = case + 1
        rows = (Gap(0, 5 + spread, 272, 5 + spread),
                Gap(1, 6 + spread, 352, 6 + spread), Gap(3, 5, None, None))
        results = []
        for scratch, codec_cost, refill_cost in product((False, True), (2, 6), (4, 8)):
            settings = Service(decode=2, shared=scratch, codec_cost=codec_cost, refill_cost=refill_cost)
            candidates = menus(rows, settings, "both")
            for capacity in (896, 1024, 1280):
                result = minimum(candidates, capacity, settings)
                prices = optimize(candidates, capacity, settings)
                if result["cost"] is not None:
                    assert 0 <= prices["bound"] <= result["cost"] * SCALE
                    assert not prices["infeasible"]
                results.append(dict(settings=vars(settings), capacity=capacity,
                                    exact=result["cost"], certificate=prices))
        extras.append(results)
    return dict(serial_bound=bound, serial_max=max_cost, scale=SCALE, parallel=w, cases=extras)


def control_duals():
    rng = Random(23004)
    results = dict(checked=0, feasible=0, relaxed_feasible=0, joint_proves_extra=0,
                   exact_bound=0, infeasible=0, infeasible_proved=0, witness=None)
    for _ in range(96):
        rows = []
        for _ in range(3):
            start = rng.randrange(3)
            end = start + rng.randrange(2, 5)
            rows.append(Gap(start, end, rng.choice((192, 256, 384, None)), rng.choice((end, None))))
        service = Service(decode=rng.choice((1, 2, 3)), scratch=rng.choice((512, 1024)),
                          shared=rng.choice((False, True)))
        cap = rng.choice((640, 768, 896, 1024, 1152, 1280, 1536))
        candidates = menus(rows, service, "both")
        truth = minimum(candidates, cap, service)
        proof = optimize(candidates, cap, service)
        memory = optimize(candidates, cap, service, include_service=False)
        relaxed = minimum(candidates, cap, replace(service, scratch=4096, lanes=(3, 3, 3)))
        results["checked"] += 1
        results["relaxed_feasible"] += relaxed["cost"] is not None
        if truth["cost"] is None:
            results["infeasible"] += 1
            results["infeasible_proved"] += proof["infeasible"]
        else:
            assert not proof["infeasible"] and not memory["infeasible"]
            assert max(proof["bound"], memory["bound"]) <= truth["cost"] * SCALE
            results["feasible"] += 1
            results["exact_bound"] += (proof["bound"] + SCALE - 1) // SCALE == truth["cost"]
            if ((proof["bound"] + SCALE - 1) // SCALE > (memory["bound"] + SCALE - 1) // SCALE
                    and proof["bound"] > (relaxed["cost"] or 0) * SCALE):
                results["joint_proves_extra"] += 1
                if results["witness"] is None:
                    results["witness"] = dict(gaps=[vars(row) for row in rows], service=vars(service),
                                              cap=cap, actual=truth, relaxed=relaxed, dual=proof, memory=memory)
    return results

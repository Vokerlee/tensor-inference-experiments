"""One exact fallback can protect a numerical choice made after a report."""

from exact_operand_gap import Gap, Service
from fallback_substitution import contained, families
from receiver_safe_fallback_masks import compare_numerical


def best_cardinality(safe, available):
    return max((sum(row) for row in safe if contained(row, available)), default=-1)


def minimum_reservations(safe, target):
    """Minimum cardinality of a union that supports the target in every report."""
    joined = {0}
    for masks in safe:
        sufficient = {sum(1 << i for i, enabled in enumerate(mask) if enabled)
                      for mask in masks if sum(mask) >= target}
        if not sufficient:
            return None
        candidates = {prior | mask for prior in joined for mask in sufficient}
        joined = set()
        for option in sorted(candidates, key=lambda x: (x.bit_count(), x)):
            if not any(other & option == other for other in joined):
                joined.add(option)
    return min(map(int.bit_count, joined))


def robust_selection(domain, bins, label):
    """Choose one fallback envelope and one safe subset in each report bin."""
    assert bins
    feasible = [row for row in domain["masks"] if row["fallback"] is not None]
    timed = [row for row in domain["masks"] if row["joint"] is not None]
    safe = [set(tuple(row["mask"]) for row in result["outcomes"] if row[label]) for result in bins]
    independently = [max((sum(row["mask"]) for row in timed if tuple(row["mask"]) in at), default=-1)
                     for at in safe]
    unaware = max((sum(row["mask"]) for row in timed if all(tuple(row["mask"]) in at for at in safe)), default=-1)
    fixed = max((sum(row["mask"]) for row in feasible if all(tuple(row["mask"]) in at for at in safe)), default=-1)
    reserved = max((sum(row["mask"]) for row in feasible), default=-1)
    needed = [minimum_reservations(safe, target)
              for target in range(len(domain["masks"][0]["mask"]) + 1)]
    width_ceiling = max((target for target, width in enumerate(needed) if width is not None and width <= reserved),
                        default=-1)
    choices = [(min(best_cardinality(at, row["mask"]) for at in safe), -row["fallback"], row["mask"])
               for row in feasible]
    if not choices:
        return dict(robust=-1, fixed=fixed, independent=min(independently), unaware=unaware, envelope=None,
                    reservation_width=reserved, minimum_widths=needed, width_ceiling=width_ceiling)
    score, neg_cost, envelope = max(choices)
    responses = [max((mask for mask in at if contained(mask, envelope)), key=lambda mask: (sum(mask), mask))
                 for at in safe]
    assert fixed <= score <= min(independently) and score <= width_ceiling
    assert unaware <= min(independently)
    return dict(robust=score, fixed=fixed, independent=min(independently), unaware=unaware,
                individual_bins=independently, envelope=envelope, responses=responses, fallback_cost=-neg_cost,
                reservation_width=reserved, minimum_widths=needed, width_ceiling=width_ceiling)


def learned_signs(result):
    routes = {}
    for name in ("gemm", "convolution"):
        rows = []
        for record in result[name]:
            settings = ({"gemm": record} if name == "gemm" else record["routes"])
            views = {}
            for route, data in settings.items():
                results = [item for item in data["results"] if item["sector"] in ((-1, 0), (0, 1))]
                levels = sorted({item["divisor"] for item in results})
                reports = []
                for level in levels:
                    bins = [item for item in results if item["divisor"] == level]
                    assert len(bins) == 2
                    reports.append(dict(divisor=level,
                                        **{which: robust_selection(data["domain"], bins, which)
                                           for which in ("exact", "certified")}))
                views[route] = reports
            rows.append(dict(key=record.get("rows", record.get("pairs")), lead=record["lead"],
                             reveal=record["reveal"], capacity=record["capacity"], routes=views))
        routes[name] = rows
    return routes


def counterexample():
    gaps = tuple(Gap(0, 4, 256, None) for _ in range(4))
    service = Service(encode=1, decode=1, lanes=(2, 1, 1))
    domain = families(gaps, 132, 2, 2048, service)
    groups = tuple(dict(reference=(8, 0, 8), exact=(16, sign * 32, 16), bound=(16, sign * 32, 16))
                   for sign in (1, -1))
    bins = compare_numerical(groups, domain, (((-1, -1), 8), ((1, 1), 8)))
    result = robust_selection(domain, bins, "exact")
    assert result["independent"] == 2
    assert result["robust"] == result["fixed"] == 0
    assert result["reservation_width"] == 2 and result["minimum_widths"][2] == 4
    assert tuple(bins[0]["outcomes"][3]["mask"]) == (True, True, False, False)
    assert bins[0]["outcomes"][3]["exact"] and not bins[0]["outcomes"][1]["exact"]
    assert bins[1]["outcomes"][12]["exact"] and not bins[1]["outcomes"][4]["exact"]
    return dict(witness=result, bins=bins, domain=domain)


def study(receivers):
    return dict(control=counterexample(), cases=learned_signs(receivers))

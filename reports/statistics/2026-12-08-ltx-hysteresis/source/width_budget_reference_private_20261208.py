"""Offline convex relaxation of one ordinary precision choice per cohort."""


def hull(points):
    unique = {}
    for cost, gain in points:
        assert cost >= 0
        unique[cost] = max(gain, unique.get(cost, float("-inf")))
    result = []
    for cost, gain in sorted(unique.items()):
        if result and gain <= result[-1][1]:
            continue
        while len(result) >= 2:
            a, b = result[-2:]
            if (b[1] - a[1]) * (cost - b[0]) > (gain - b[1]) * (b[0] - a[0]):
                break
            result.pop()
        result.append((cost, gain))
    assert result and result[0][0] == 0
    return result


def allocate(cohorts, budget):
    assert budget >= 0
    segments, whole = [], 0
    for cohort, points in enumerate(cohorts):
        curve = hull(points)
        whole += curve[0][1]
        for level, (a, b) in enumerate(zip(curve, curve[1:])):
            cost, gain = b[0] - a[0], b[1] - a[1]
            assert cost > 0 and gain > 0
            segments.append((cost / gain, cohort, level, cost, gain))
    remaining, fractional = budget, 0.
    completed = set()
    for _, cohort, level, cost, gain in sorted(segments):
        assert level == 0 or (cohort, level - 1) in completed
        if cost <= remaining:
            remaining -= cost
            whole += gain
            completed.add((cohort, level))
        else:
            fractional = gain * remaining / cost
            break
    return dict(whole_choice_updates_avoided=whole,
                fractional_upper_updates_avoided=whole + fractional,
                whole_choice_source_sse_used=budget - remaining,
                completed_hull_segments=len(completed))

"""Independent literal graph/source audit; no candidate or feeder imports."""

from collections import Counter

from audit_cohort_native import require


def graph(count, edges):
    require(type(count) is int and count >= 0, "Invalid source universe")
    seen = set()
    for a, b, weight in edges:
        require(all(type(x) is int for x in (a, b, weight)) and 0 <= a < b < count
                and weight > 0 and (a, b) not in seen, "Invalid or repeated source edge")
        seen.add((a, b))
    return seen


def is_bipartite(count, edges):
    labels = {}
    for root in range(count):
        if root in labels:
            continue
        labels[root] = 0
        stack = [root]
        while stack:
            vertex = stack.pop()
            for a, b, _ in edges:
                other = b if vertex == a else a if vertex == b else None
                if other is None:
                    continue
                if other in labels:
                    if labels[other] == labels[vertex]:
                        return False
                else:
                    labels[other] = 1 - labels[vertex]
                    stack.append(other)
    return True


def certificate(count, edges, claim):
    support = graph(count, edges)
    require(claim["bipartite"] is is_bipartite(count, edges), "Wrong graph class")
    touched = set()
    for a, b in claim["matching"]:
        require(tuple(sorted((a, b))) in support and a not in touched and b not in touched,
                "Invalid matching edge or reused endpoint")
        touched.update((a, b))
    size = len(claim["matching"])
    if not claim["bipartite"]:
        require(claim["maximum_claim"] is False, "Unproved general-graph matching maximum")
        return size
    require(claim["maximum_claim"] is True, "Missing matching/cover equality claim")
    colors = claim["colors"]
    require(len(colors) == count and all(c in (0, 1) for c in colors) and
            all(colors[a] != colors[b] for a, b, _ in edges), "Invalid bipartition")
    cover = claim["cover"]
    require(len(cover) == len(set(cover)) == size and all(0 <= v < count for v in cover),
            "Wrong cover size/source domain")
    require(all(a in cover or b in cover for a, b, _ in edges), "Uncovered graph edge")
    require(claim["independent"] == [v for v in range(count) if v not in set(cover)],
            "Wrong independent-set complement")
    return size


def counterexample(count, edges, safe, vertices):
    require(len(vertices) == safe and len(set(vertices)) == safe
            and all(type(v) is int and 0 <= v < count for v in vertices), "Wrong source counterexample")
    require(not any(a in vertices and b in vertices for a, b, _ in edges),
            "Claimed zero-saving source has a fully safe request")


def cube(record):
    count, edges, tails = record["count"], record["edges"], record["tails"]
    graph(count, edges)
    require(type(tails) is int and tails >= 0, "Invalid common tails")
    baseline = 2 * sum(row[2] for row in edges) + tails
    require(record["baseline"] == baseline, "Wrong complete native baseline")
    require(len(record["points"]) == 1 << count, "Incomplete literal source cube")
    extrema = [[None, None] for _ in range(count + 1)]
    for mask, row in enumerate(record["points"]):
        flags = [(mask >> vertex) & 1 for vertex in range(count)]
        safe = sum(flags)
        saving = sum(weight * flags[a] * flags[b] for a, b, weight in edges)
        require(row == [safe, baseline, baseline - saving], "Wrong native source point/alias profile")
        lower, upper = extrema[safe]
        extrema[safe] = [saving if lower is None else min(lower, saving),
                         saving if upper is None else max(upper, saving)]
    require(record["extrema"] == extrema, "Wrong safe-count-conditioned exact extrema")
    size = certificate(count, edges, record["certificate"])
    for safe, (lower, _) in enumerate(extrema):
        require(lower >= max(0, safe - count + size), "Invalid matching lower bound")
        if record["certificate"]["bipartite"]:
            require((lower > 0) == (safe > count - size), "Bipartite positivity threshold failed")
    return extrema


def literal_layout(height, width, channels):
    groups = channels // 128
    occurrences = []
    for y in range(height - 2):
        for x in range(width - 2):
            cells = [((y + dy) * width + x + dx) * groups + c
                     for dy in range(3) for dx in range(3) for c in range(groups)]
            for start in range(0, len(cells), 2):
                occurrences.append(dict(window=y * (width - 2) + x, cells=cells[start:start + 2]))
    weights = Counter(tuple(sorted(row["cells"])) for row in occurrences if len(row["cells"]) == 2)
    edges = [[a, b, weight] for (a, b), weight in sorted(weights.items())]
    tails = sum(len(row["cells"]) == 1 for row in occurrences)
    return height * width * groups, occurrences, edges, tails


def layout(record):
    height, width, channels = record["shape"]
    count, occurrences, edges, tails = literal_layout(height, width, channels)
    require(record["count"] == count and record["occurrences"] == occurrences,
            "Foreign or missing convolution source aliases")
    require(record["edges"] == edges and record["tails"] == tails,
            "Wrong aggregated native requests or common tails")
    require(record["baseline"] == 2 * sum(e[2] for e in edges) + tails,
            "Wrong canonical native baseline")
    size = certificate(count, edges, record["certificate"])
    require(record["certificate"]["bipartite"] and len(record["counts"]) == count + 1,
            "Missing canonical count certificates")
    for safe, claim in enumerate(record["counts"]):
        positive = safe > count - size
        require(claim["safe"] == safe and claim["positive"] is positive and
                claim["lower"] == max(0, safe - count + size), "Wrong count certificate")
        if positive:
            require(claim["counterexample"] is None, "Invented positive-case counterexample")
        else:
            counterexample(count, edges, safe, claim["counterexample"])
    return dict(shape=record["shape"], source_cells=count, matching=size,
                positive_from=count - size + 1, count_certificates=count + 1)

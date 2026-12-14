"""Source-count certificates for a fixed BF16/FP8 native request menu.

Counts describe input-vector issues and their LHS payload, not device cycles
or energy. Matching is an existing algorithmic baseline. Source classification,
conversion and actual safe-pair identification remain paid operations.
"""

from collections import Counter, deque

from finite_window_feeder import Geometry


def edges_checked(count, edges):
    if type(count) is not int or count < 0:
        raise ValueError("Nonnegative source-cell count required")
    result = []
    seen = set()
    for left, right, weight in edges:
        if (any(type(x) is not int for x in (left, right, weight))
                or not 0 <= left < right < count or weight <= 0
                or (left, right) in seen):
            raise ValueError("Unique ordered positive-weight source pairs required")
        result.append([left, right, weight])
        seen.add((left, right))
    return sorted(result)


def point_saving(count, edges, mask):
    if type(mask) is not int or not 0 <= mask < 1 << count:
        raise ValueError("Mask outside the shared source universe")
    # Literal adaptive native command count, separately from the quadratic law.
    baseline = adaptive = 0
    for left, right, weight in edges:
        baseline += 2 * weight
        pair_safe = bool(mask & (1 << left)) and bool(mask & (1 << right))
        adaptive += weight * (1 if pair_safe else 2)
    return baseline - adaptive


def matching_certificate(count, edges):
    edges = edges_checked(count, edges)
    neighbors = [[] for _ in range(count)]
    for left, right, _ in edges:
        neighbors[left].append(right)
        neighbors[right].append(left)
    colors = [-1] * count
    bipartite = True
    for root in range(count):
        if colors[root] != -1:
            continue
        colors[root] = 0
        queue = deque([root])
        while queue:
            vertex = queue.popleft()
            for other in neighbors[vertex]:
                if colors[other] == -1:
                    colors[other] = colors[vertex] ^ 1
                    queue.append(other)
                elif colors[other] == colors[vertex]:
                    bipartite = False
    if not bipartite:
        used, pairs = set(), []
        for left, right, _ in edges:
            if left not in used and right not in used:
                pairs.append([left, right])
                used.update((left, right))
        return dict(bipartite=False, matching=pairs, maximum_claim=False)

    # Standard augmenting-path baseline, sufficient for these small graphs.
    # This is not a new algorithm or a claimed Hopcroft--Karp implementation.
    left_part = [v for v in range(count) if colors[v] == 0]
    matched_right = {}

    def augment(left, seen):
        for right in neighbors[left]:
            if right in seen:
                continue
            seen.add(right)
            if right not in matched_right or augment(matched_right[right], seen):
                matched_right[right] = left
                return True
        return False

    for left in left_part:
        augment(left, set())
    matched_left = {left: right for right, left in matched_right.items()}
    reachable_left = set(left_part) - set(matched_left)
    reachable_right = set()
    queue = deque(sorted(reachable_left))
    while queue:
        left = queue.popleft()
        for right in neighbors[left]:
            if matched_left.get(left) == right or right in reachable_right:
                continue
            reachable_right.add(right)
            partner = matched_right.get(right)
            if partner is not None and partner not in reachable_left:
                reachable_left.add(partner)
                queue.append(partner)
    cover = sorted((set(left_part) - reachable_left) | reachable_right)
    matching = sorted([left, right] for left, right in matched_left.items())
    return dict(bipartite=True, colors=colors, matching=matching,
                maximum_claim=True, cover=cover,
                independent=[v for v in range(count) if v not in set(cover)])


def count_certificates(count, certificate):
    if not certificate["bipartite"]:
        raise ValueError("Exact positive-saving threshold requires bipartiteness")
    matching_size = len(certificate["matching"])
    independent = certificate["independent"]
    result = []
    for safe in range(count + 1):
        positive = safe > count - matching_size
        result.append(dict(safe=safe, positive=positive,
                           lower=max(0, safe - count + matching_size),
                           counterexample=None if positive else independent[:safe]))
    return result


def matching_extrema(weights, isolates, safe):
    if (type(isolates) is not int or isolates < 0
            or any(type(w) is not int or w <= 0 for w in weights)):
        raise ValueError("Positive repeated-request weights and nonnegative isolates required")
    pairs = len(weights)
    if type(safe) is not int or not 0 <= safe <= 2 * pairs + isolates:
        raise ValueError("Safe count outside the complete source universe")
    ordered = sorted(weights)
    smallest = max(0, safe - pairs - isolates)
    largest = min(pairs, safe // 2)
    return [sum(ordered[:smallest]), sum(ordered[pairs - largest:])]


def cube_record(count, edges, *, tails=0):
    edges = edges_checked(count, edges)
    baseline = 2 * sum(weight for _, _, weight in edges) + tails
    extrema = [[None, None] for _ in range(count + 1)]
    points = []
    for mask in range(1 << count):
        safe = mask.bit_count()
        saving = point_saving(count, edges, mask)
        points.append([safe, baseline, baseline - saving])
        low, high = extrema[safe]
        extrema[safe] = [saving if low is None else min(low, saving),
                         saving if high is None else max(high, saving)]
    return dict(count=count, edges=edges, tails=tails, baseline=baseline,
                points=points, extrema=extrema,
                certificate=matching_certificate(count, edges))


def canonical_layout(height, width, channels):
    if channels not in (128, 256, 384):
        raise ValueError("Frozen full-cell channel menu required")
    # Reuse only source IDs from this older feeder. Its packed storage and
    # declared service phases are not the new native precision/cost model.
    geometry = Geometry(height, width, channels, tile=1, packing=2,
                        request_mode="reduction")
    occurrences = []
    weights = Counter()
    tails = 0
    for item in geometry.work_items():
        cells = list(dict.fromkeys(word // geometry.cell_words for word in item["words"]))
        if len(cells) not in (1, 2):
            raise ValueError("Each fixed source group must contain one/two cells")
        occurrences.append(dict(window=item["window"], cells=cells))
        if len(cells) == 1:
            tails += 1
        else:
            weights[tuple(sorted(cells))] += 1
    count = height * width * (channels // 128)
    edges = [[left, right, weight] for (left, right), weight in sorted(weights.items())]
    certificate = matching_certificate(count, edges)
    return dict(shape=[height, width, channels], count=count, occurrences=occurrences,
                edges=edges, tails=tails,
                baseline=2 * sum(weights.values()) + tails,
                certificate=certificate, counts=count_certificates(count, certificate))

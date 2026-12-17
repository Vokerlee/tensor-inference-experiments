"""Exact selection for binary choices coupled by a receiving graph."""

from collections import defaultdict, deque
from itertools import product
from random import Random


def cost(unary, pairs, labels):
    return sum(row[label] for row, label in zip(unary, labels, strict=True)) + sum(
        values[2 * labels[i] + labels[j]] for i, j, values in pairs)


def interaction(values):
    return values[0] + values[3] - values[1] - values[2]


def gauge(count, pairs):
    """Return a consistent label reversal or an endpoint of a conflict."""
    edges = [[] for _ in range(count)]
    for i, j, values in pairs:
        coefficient = interaction(values)
        if coefficient:
            flip = int(coefficient > 0)
            edges[i].append((j, flip))
            edges[j].append((i, flip))
    labels = [None] * count
    for root in range(count):
        if labels[root] is not None:
            continue
        labels[root] = 0
        pending = [root]
        while pending:
            i = pending.pop()
            for j, flip in edges[i]:
                expected = labels[i] ^ flip
                if labels[j] is None:
                    labels[j] = expected
                    pending.append(j)
                elif labels[j] != expected:
                    return None, j
    return labels, None


def residual_cut(network, source, sink):
    """Augment paths and return the source side of the final residual cut."""
    while True:
        parent = {source: source}
        queue = deque([source])
        while queue and sink not in parent:
            i = queue.popleft()
            for j, available in network[i].items():
                if available > 0 and j not in parent:
                    parent[j] = i
                    queue.append(j)
        if sink not in parent:
            return set(parent)
        edge = sink
        path = []
        while edge != source:
            prev = parent[edge]
            path.append((prev, edge))
            edge = prev
        step = min(network[i][j] for i, j in path)
        for i, j in path:
            network[i][j] -= step
            network[j][i] += step


def cut_labels(unary, pairs, flips):
    n = len(unary)
    source, sink = n, n + 1
    network = [defaultdict(int) for _ in range(n + 2)]
    unary_delta = [row[1 ^ flip] - row[flip] for row, flip in zip(unary, flips, strict=True)]

    def arc(a, b, weight):
        assert weight >= 0
        if weight:
            network[a][b] += weight
            network[b][a] += 0

    for i, j, values in pairs:
        a, b, c, d = (values[2 * (x ^ flips[i]) + (y ^ flips[j])] for x, y in product(range(2), repeat=2))
        unary_delta[i] += c - a
        unary_delta[j] += d - c
        arc(i, j, b + c - a - d)
    for i, weight in enumerate(unary_delta):
        if weight >= 0:
            arc(source, i, weight)
        else:
            arc(i, sink, -weight)
    reached = residual_cut(network, source, sink)
    return tuple(int(i not in reached) ^ flip for i, flip in enumerate(flips))


def pin(unary, pairs, vertex, label):
    """Eliminate one fixed variable and incorporate incident costs."""
    rows = [list(row) for i, row in enumerate(unary) if i != vertex]
    edges = []
    for i, j, values in pairs:
        u, v = i - (i > vertex), j - (j > vertex)
        if i == vertex:
            for other in range(2):
                rows[v][other] += values[2 * label + other]
        elif j == vertex:
            for other in range(2):
                rows[u][other] += values[2 * other + label]
        else:
            edges.append((u, v, values))
    return rows, edges


def minimize(unary, pairs):
    flips, vertex = gauge(len(unary), pairs)
    if vertex is None:
        return cut_labels(unary, pairs, flips), 1

    candidates = []
    cuts = 0
    for fixed in range(2):
        rows, edges = pin(unary, pairs, vertex, fixed)
        labels, subcuts = minimize(rows, edges)
        whole = labels[:vertex] + (fixed,) + labels[vertex:]
        candidates.append((cost(unary, pairs, whole), whole))
        cuts += subcuts
    return min(candidates)[1], cuts


def controls():
    random = Random(230917)
    results = dict(checked=0, one_cut=0, maximum_cuts=0)
    for n in range(2, 10):
        for _ in range(40):
            unary = [tuple(random.randrange(-4, 5) for _ in range(2)) for _ in range(n)]
            pairs = [(i, j, tuple(random.randrange(-4, 5) for _ in range(4)))
                     for i in range(n) for j in range(i + 1, n) if random.randrange(3) == 0]
            labels, cuts = minimize(unary, pairs)
            assert cost(unary, pairs, labels) == min(cost(unary, pairs, row) for row in product(range(2), repeat=n))
            results["checked"] += 1
            results["one_cut"] += cuts == 1
            results["maximum_cuts"] = max(results["maximum_cuts"], cuts)
    positive = (0, 0, 0, 1)
    negative = (0, 0, 0, -1)
    assert gauge(4, ((0, 1, positive), (1, 2, negative), (2, 3, negative), (0, 3, negative)))[0] is None
    assert gauge(4, ((0, 1, positive), (1, 2, positive), (2, 3, negative), (0, 3, negative)))[0] is not None
    return results

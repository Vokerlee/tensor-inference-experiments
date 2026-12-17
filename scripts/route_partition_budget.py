"""Exact work/error frontiers on a compiled forest with optional pinned choices."""

from itertools import product

from route_partition_feedback import feedback_vertices
from route_partition_topology import adjacency, labels_agree, partition_edges


def add(a, b):
    return a[0] + b[0], a[1] + b[1]


def lower_frontier(points):
    best = None
    result = []
    for work, error in sorted(points):
        if best is None or error < best:
            result.append((work, error))
            best = error
    return tuple(result)


def combine(a, b):
    return lower_frontier(add(x, y) for x, y in product(a, b))


def compile_partition(groups, work, unary, pairs, switch):
    count = max(groups) + 1
    vertices = [[(0, 0), (0, 0)] for _ in range(count)]
    edges = {}
    for g, local in zip(groups, unary, strict=True):
        for bit in (0, 1):
            vertices[g][bit] = add(vertices[g][bit], (work[bit], local[bit]))
    for i, j, errors in pairs:
        a, b = groups[i], groups[j]
        if a == b:
            for bit in (0, 1):
                vertices[a][bit] = add(vertices[a][bit], (0, errors[3 * bit]))
        else:
            edge = tuple(sorted((a, b)))
            terms = edges.setdefault(edge, [(0, 0)] * 4)
            for x, y in product(range(2), repeat=2):
                k = 2 * x + y if a < b else 2 * y + x
                terms[k] = add(terms[k], (switch * (x != y), errors[2 * x + y]))
    return vertices, edges


def reduce_pins(vertices, edges, known):
    local = [list(item) for item in vertices]
    constant = (0, 0)
    for vertex, bit in known.items():
        constant = add(constant, vertices[vertex][bit])
    links = [[] for _ in vertices]
    for (i, j), values in edges.items():
        if i in known and j in known:
            constant = add(constant, values[2 * known[i] + known[j]])
        elif i in known:
            for label in (0, 1):
                local[j][label] = add(local[j][label], values[2 * known[i] + label])
        elif j in known:
            for label in (0, 1):
                local[i][label] = add(local[i][label], values[2 * label + known[j]])
        else:
            links[i].append((j, values))
            links[j].append((i, (values[0], values[2], values[1], values[3])))
    return local, links, constant


def forest_frontier(unary, links, known, constant):
    seen = set(known)

    def visit(i, parent):
        assert i not in seen
        seen.add(i)
        current = [(unary[i][0],), (unary[i][1],)]
        for j, edge in links[i]:
            if j == parent:
                continue
            child = visit(j, i)
            for label in (0, 1):
                options = lower_frontier(add(term, edge[2 * label + other])
                                         for other in (0, 1) for term in child[other])
                current[label] = combine(current[label], options)
        return current

    result = (constant,)
    for i in range(len(unary)):
        if i not in seen:
            first, second = visit(i, None)
            result = combine(result, first + second)
    return result


def exact_frontier(vertices, edges, pinned):
    union = []
    for bits in product(range(2), repeat=len(pinned)):
        known = dict(zip(pinned, bits, strict=True))
        local, links, constant = reduce_pins(vertices, edges, known)
        union.extend(forest_frontier(local, links, known, constant))
    return lower_frontier(union)


def compare_partitions(unary, pairs, work, switch, oracle):
    """Check exact hard budgets on one cyclic and one acyclic partition."""
    groups = ((0, 1, 2, 3, 0, 1, 2, 3), (0, 1, 1, 1, 1, 1, 1, 2))
    results = []
    for group in groups:
        vertices, edges = compile_partition(group, work, unary, pairs, switch)
        topology = partition_edges(group, [(i, j) for i, j, _ in pairs])
        pinned = feedback_vertices(adjacency(len(vertices), topology))
        exact = exact_frontier(vertices, edges, pinned)
        brute = lower_frontier((c, e) for c, e, label in oracle if labels_agree(label, group))
        assert exact == brute
        results.append(dict(groups=len(vertices), pins=len(pinned), frontier=len(exact)))
    return results

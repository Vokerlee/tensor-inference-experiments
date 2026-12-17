"""Connected route partitions and capacity constraints on forest quotients."""

from itertools import product


def adjacency(count, edges):
    graph = [set() for _ in range(count)]
    for i, j in edges:
        assert 0 <= i < j < count
        graph[i].add(j)
        graph[j].add(i)
    return graph


def connected_parts(graph, vertices):
    pending = set(vertices)
    while pending:
        seed = min(pending)
        pending.remove(seed)
        reached = {seed}
        todo = [seed]
        while todo:
            u = todo.pop()
            for v in graph[u] & pending:
                pending.remove(v)
                reached.add(v)
                todo.append(v)
        yield tuple(sorted(reached))


def partition_edges(groups, edges):
    return tuple(sorted({tuple(sorted((groups[i], groups[j]))) for i, j in edges if groups[i] != groups[j]}))


def quotient(count, group, edges):
    assert len(group) == count
    return adjacency(max(group) + 1, partition_edges(group, edges))


def forest(graph):
    return sum(map(len, graph)) // 2 == len(graph) - sum(1 for _ in connected_parts(graph, range(len(graph))))


def partitions(count):
    """Enumerate canonical unlabeled partitions, with the first block numbered zero."""
    def generate(prefix, blocks):
        if len(prefix) == count:
            yield prefix
            return
        for g in range(blocks + 1):
            yield from generate(prefix + (g,), max(blocks, g + 1))

    yield from generate((0,), 1)


def connected_forest_partitions(graph, edges):
    for group in partitions(len(graph)):
        if not forest(quotient(len(graph), group, edges)):
            continue
        members = [[i for i, value in enumerate(group) if value == g] for g in range(max(group) + 1)]
        if all(sum(1 for _ in connected_parts(graph, part)) == 1 for part in members):
            yield group


def monochromatic(graph, labels):
    assignment = [None] * len(graph)
    members = []
    for label in sorted(set(labels)):
        for part in connected_parts(graph, (i for i, value in enumerate(labels) if value == label)):
            for vertex in part:
                assignment[vertex] = len(members)
            members.append(part)
    return tuple(assignment), members


def interfaces(groups, edges):
    endpoints = {}
    for i, j in edges:
        a, b = groups[i], groups[j]
        if a != b:
            endpoints.setdefault((a, b), set()).add(i)
            endpoints.setdefault((b, a), set()).add(j)
    return endpoints


def tree_capacity(graph, ports, size, windows):
    """Minimum capacity after closing mandatory port sets along unique paths."""
    parent = [-1] * len(graph)
    depth = [0] * len(graph)
    parent[0] = 0
    queue = [0]
    for i in queue:
        for j in graph[i]:
            if parent[j] < 0:
                parent[j] = i
                depth[j] = depth[i] + 1
                queue.append(j)
    assert len(queue) == len(graph)
    roots = list(range(len(graph)))

    def find(i):
        while i != roots[i]:
            roots[i] = roots[roots[i]]
            i = roots[i]
        return i

    for group in ports:
        if not group:
            continue
        a, *others = group
        for b in others:
            i, j = a, b
            while i != j:
                if depth[i] < depth[j]:
                    i, j = j, i
                up = parent[i]
                roots[find(i)] = find(up)
                i = up
    total = [0] * len(graph)
    partition = tuple(find(vertex) for vertex in range(len(graph)))
    if windows is not None and not fits(partition, windows):
        return None
    for root, weight in zip(partition, size, strict=True):
        total[root] += weight
    return max(total)


def fits(group, windows):
    bounds = {}
    for i, g in enumerate(group):
        begin, end = windows[i]
        a, b = bounds.get(g, (begin, end))
        bounds[g] = max(a, begin), min(b, end)
        if bounds[g][0] > bounds[g][1]:
            return False
    return True


def minimum_local_capacity(vertices, edges, attachments, size, windows):
    """Solve one monochromatic component, with its external ports tied."""
    width = len(vertices)
    indices = {vertex: i for i, vertex in enumerate(vertices)}
    local = [(indices[i], indices[j]) for i, j in edges if i in indices and j in indices]
    graph = adjacency(width, local)
    constraints = [tuple(indices[i] for i in ports) for ports in attachments]
    local_windows = None if windows is None else tuple(windows[v] for v in vertices)
    if len(local) == width - 1:
        return tree_capacity(graph, constraints, [size[v] for v in vertices], local_windows)
    best = None
    for group in connected_forest_partitions(graph, local):
        if any(len({group[i] for i in ports}) > 1 for ports in constraints):
            continue
        if local_windows is not None and not fits(group, local_windows):
            continue
        counts = [0] * (max(group) + 1)
        for i, vertex in enumerate(vertices):
            counts[group[i]] += size[vertex]
        peak = max(counts)
        best = peak if best is None else min(best, peak)
    return best


def minimum_capacity(graph, edges, labels, size, windows=None):
    """Decompose a compatible forest refinement along monochromatic interfaces."""
    groups, members = monochromatic(graph, labels)
    if not forest(quotient(len(graph), groups, edges)):
        return None
    attachments = interfaces(groups, edges)
    local = [minimum_local_capacity(part, edges,
                                    [ports for (u, _), ports in attachments.items() if u == i],
                                    size, windows) for i, part in enumerate(members)]
    return None if any(value is None for value in local) else max(local)


def labels_agree(labels, group):
    observed = {}
    for bit, owner in zip(labels, group, strict=True):
        if observed.setdefault(owner, bit) != bit:
            return False
    return True


def assignment_menu(graph, edges, size):
    """All compatible partitions per binary assignment, sorted by capacity."""
    menu = {labels: [] for labels in product(range(2), repeat=len(graph))}
    layouts = tuple(connected_forest_partitions(graph, edges))
    for group in layouts:
        counts = [0] * (max(group) + 1)
        for i, g in enumerate(group):
            counts[g] += size[i]
        cap = max(counts)
        for bits in product(range(2), repeat=len(counts)):
            labels = tuple(bits[g] for g in group)
            menu[labels].append((cap, group))
    return layouts, {labels: sorted(programs) for labels, programs in menu.items()}


def controls():
    checked = 0
    connected = 0
    for n in range(2, 6):
        all_edges = tuple((i, j) for i in range(n) for j in range(i + 1, n))
        for support in product(range(2), repeat=len(all_edges)):
            edges = tuple(edge for edge, keep in zip(all_edges, support, strict=True) if keep)
            graph = adjacency(n, edges)
            if sum(1 for _ in connected_parts(graph, range(n))) != 1:
                continue
            connected += 1
            size = tuple(i % 3 + 1 for i in range(n))
            _, menu = assignment_menu(graph, edges, size)
            for labels, programs in menu.items():
                derived = minimum_capacity(graph, edges, labels, size)
                expected = programs[0][0] if programs else None
                assert derived == expected
                checked += 1
    square = ((0, 1), (0, 2), (1, 3), (2, 3))
    graph = adjacency(4, square)
    assert minimum_capacity(graph, square, (0, 0, 1, 1), (1, 1, 1, 1)) == 2
    assert minimum_capacity(graph, square, (0, 1, 1, 0), (1, 1, 1, 1)) is None
    return dict(graphs=connected, labels=checked)

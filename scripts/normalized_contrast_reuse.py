"""Price shared exact scales when contrasts may replace their consumers."""

from collections import defaultdict

from binary_receiver_cut import residual_cut


def components(vertices, edges):
    """Return original graph components, including all exact consumers."""
    adjacent = [[] for _ in range(vertices)]
    for index,(left,right) in enumerate(edges):
        assert 0 <= left < right < vertices
        adjacent[left].append((right,index))
        adjacent[right].append((left,index))

    visited = set()
    result = []
    for first in range(vertices):
        if first in visited or not adjacent[first]:
            continue
        pending = [first]
        group = {first}
        incident = set()
        visited.add(first)
        while pending:
            vertex = pending.pop()
            for neighbor,index in adjacent[vertex]:
                incident.add(index)
                if neighbor not in visited:
                    visited.add(neighbor)
                    group.add(neighbor)
                    pending.append(neighbor)
        result.append((tuple(sorted(group)),tuple(sorted(incident))))
    return result


def eliminated(vertices, edges, selected, anchors):
    keep = set(anchors)
    active = set(anchors)
    for index,(left,right) in enumerate(edges):
        active.update((left,right))
        if index not in selected:
            keep.update((left,right))
    assert all(0 <= vertex < vertices for vertex in active)
    return active-keep


def optimal_fusion(root_costs, edges, edge_costs, eligible, anchors):
    """Maximum-weight closure for an already-known admission outcome."""
    n,m = len(root_costs),len(edges)
    source,sink = n+m,n+m+1
    network = [defaultdict(int) for _ in range(n+m+2)]
    prohibition = 1+sum(root_costs)+sum(edge_costs)

    def arc(left,right,cost):
        if cost:
            network[left][right] += cost
            network[right][left] += 0

    active = {vertex for edge in edges for vertex in edge}
    for vertex,weight in enumerate(root_costs):
        if vertex not in anchors and vertex in active:
            arc(source,vertex,weight)
        else:
            arc(vertex,sink,prohibition)
    for index,((left,right),cost) in enumerate(zip(edges,edge_costs,strict=True)):
        arc(n+index,sink,cost if index in eligible else prohibition)
        arc(left,n+index,prohibition)
        arc(right,n+index,prohibition)
    chosen = residual_cut(network,source,sink)
    selected = {i for i in range(m) if n+i in chosen}
    saved = eliminated(n,edges,selected,anchors)
    assert selected <= eligible
    optimum = sum(root_costs[v] for v in saved)-sum(edge_costs[i] for i in selected)
    assert optimum >= 0
    return selected,saved,optimum


def select_trees(vertices, edges, anchors):
    """Only these components can save equal-price roots with one root per fusion."""
    return [(group,incident) for group,incident in components(vertices,edges)
            if len(incident)==len(group)-1 and not (set(group)&anchors)]


def causal_tree(incident, early_refusals, eligible, root, probe, gate):
    """One-root-per-edge policy with paid checks in a fixed order.

    All branch masses are assumed available at component admission.
    Knowing only whether each can be within the imbalance limit is
    enough to skip the entire component before any cross reduction.
    """
    if set(incident)&early_refusals or len(incident)*(probe+gate) >= root:
        return (),False,0
    attempted = []
    for address in incident:
        attempted.append(address)
        if address not in eligible:
            return tuple(attempted),False,-len(attempted)*(probe+gate)
    return tuple(attempted),True,root-len(attempted)*(probe+gate)

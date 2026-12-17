"""Count matched hardware convolution issues after resolving receiver support."""

from itertools import combinations, product

from paired_convolution_lowering import OUTPUT


def ceil_ratio(n, d):
    return -(-n // d)


def dependencies(sites):
    """Transform coordinates needed to materialize the requested output sites."""
    return frozenset((i, j) for y, x in sites for i, j in product(range(4), repeat=2)
                     if OUTPUT[y][i] and OUTPUT[x][j])


def materialization(channels, width, sites):
    """Assume ideal input coalescing for im2col, separate planes for Winograd."""
    return dict(
        direct=len(sites) * ceil_ratio(9 * channels, width),
        winograd=len(dependencies(sites)) * ceil_ratio(channels, width),
    )


def study():
    tile = tuple(product(range(2), repeat=2))
    results = []
    for count in range(1, 5):
        for sites in combinations(tile, count):
            planes = len(dependencies(sites))
            row = dict(sites=sites, planes=planes, issue_crossover={})
            for width in (128, 256):
                first = width * (planes // count) // 9 + 1
                expected = list(range(first, width + 1))
                measured = [c for c in range(1, width + 1)
                            if (issue := materialization(c, width, sites))["winograd"] < issue["direct"]]
                assert measured == expected
                row["issue_crossover"][width] = first if measured else None
            results.append(row)
    assert {(len(row["sites"]), row["planes"]) for row in results} == {
        (1, 9), (2, 12), (2, 14), (3, 15), (4, 16)}
    return results

"""Check the directed cut used for an arbitrary spatial scan.

Only mask geometry is involved. No parameter or quantizer implementation
is used. The frozen target is 2N-13. Also test the stronger 2N-8 argument
at the first time either orientation has three complete lines.
"""

from collections import deque
from itertools import combinations
import argparse
import json
from pathlib import Path


def require(ok, *args):
    if not ok:
        raise AssertionError(args)


def all_binary_lines():
    """Finite automaton for the two assertions on all binary line lengths.

    At each one, count its exposure to a zero one or two steps to its
    left. A right exposure is counted two steps later or on termination.
    Counts saturate at two. No length bound or locality hypothesis about
    the scan is used.
    """
    start = ("", 0, False, 0, 0)
    todo, seen = deque([start]), {start}
    while todo:
        tail, ones, has_zero, left, right = todo.popleft()
        if ones == 2 and has_zero:
            total_right = right + int(tail == "10")
            require(total_right + left >= 2, tail, left, right)
            if tail.endswith("0"):
                require(total_right >= 2, tail, right)
        for bit in "01":
            state = (
                (tail + bit)[-2:],
                min(2, ones + int(bit == "1")),
                has_zero or bit == "0",
                min(2, left + int(bit == "1" and "0" in tail)),
                min(2, right + int(len(tail) == 2 and tail[0] == "1"
                                   and "0" in tail[1:] + bit)),
            )
            if state not in seen:
                seen.add(state)
                todo.append(state)
    return len(seen)


class Square:
    def __init__(self, n):
        self.n = n
        self.board = (1 << (n*n)) - 1
        self.rows = [((1 << n) - 1) << (j*n) for j in range(n)]
        self.cols = [sum(1 << (i*n + j) for i in range(n)) for j in range(n)]

    def score(self, earlier):
        """Expand the unseen set to all affected output centers, then
        count earlier taps independently in each of four corner roles.
        """
        n = self.n
        later = self.board ^ earlier
        strip = later | ((later & ~self.cols[0]) >> 1) | ((later & ~self.cols[-1]) << 1)
        centers = strip | (strip >> n) | (strip << n & self.board)
        left = (centers & ~self.cols[0]) >> 1
        right = (centers & ~self.cols[-1]) << 1
        return max((earlier & mask).bit_count() for mask in
                   (left >> n, right >> n, left << n, right << n))

    def direct(self, earlier):
        """Coordinate definition for checking boundary shifts."""
        n = self.n
        late = {divmod(j, n) for j in range(n*n) if not (earlier >> j & 1)}
        affected = {
            (i + u, j + v) for i, j in late for u in (-1, 0, 1) for v in (-1, 0, 1)
            if 0 <= i + u < n and 0 <= j + v < n
        }
        def count(u, v):
            return sum(0 <= i + u < n and 0 <= j + v < n and (i+u, j+v) not in late
                       for i, j in affected)
        return max(count(u, v) for u in (-1, 1) for v in (-1, 1))

    def minimum_peak(self):
        """Minimize the largest score on a path through the subset lattice."""
        best = [0] * (1 << (self.n**2))
        for mask in range(1, len(best)):
            score = self.score(mask)
            require(score == self.direct(mask), self.n, mask)
            previous = min(best[mask ^ (1 << j)] for j in range(self.n**2) if mask >> j & 1)
            best[mask] = max(score, previous)
        return dict(n=self.n, subsets=len(best), minimum_peak=best[-1])

    def complete_line_cuts(self):
        """Every first-third-line cut, up to transposition, plus a superset."""
        n = self.n
        checked, least = 0, n*n
        for indices in combinations(range(n), 3):
            fixed = sum(self.rows[j] for j in indices)
            # All subsets of the remaining n-3 rows.
            free = self.board ^ fixed
            extra = free
            while True:
                mask = fixed | extra
                if (all(j in indices or mask & row != row for j, row in enumerate(self.rows))
                        and sum(mask & col == col for col in self.cols) <= 3):
                    score = self.score(mask)
                    if checked % 8191 == 0:
                        require(score == self.direct(mask), n, mask)
                    require(score >= 2*n - 8, n, mask, score)
                    least = min(least, score)
                    checked += 1
                if extra == 0:
                    break
                extra = (extra - 1) & free
        return dict(n=n, cuts=checked, least_score=least, lower=2*n - 8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = dict(line_states=all_binary_lines(),
                  optimum=[Square(n).minimum_peak() for n in (3, 4)],
                  cuts=[Square(n).complete_line_cuts() for n in (5, 6)])
    for loss in (13, 8):
        digits = (2 * 1024 - loss) * 128
        bits = (25**digits - 1).bit_length()
        result[f"loss_{loss}"] = dict(bits=bits, bytes=(bits+7)//8,
                                      bytes_above_budget=(bits+7)//8 - 131072)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(result)


if __name__ == "__main__":
    main()

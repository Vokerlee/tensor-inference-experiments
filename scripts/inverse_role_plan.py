"""Known signed inverse roles after structural zero omission.

Plans describe a proposed local reduction before the wide return interface.
They do not reduce ordinary array products or establish a realizable schedule.
Mode0 requires ordinary already-scaled handling outside this raw-role contract.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RoleReturn:
    terms: tuple
    routes: tuple


def plan(mode, outlier, support):
    if (
        type(mode) is not int
        or mode not in (0, 1, 2)
        or type(outlier) is not int
        or outlier not in range(4)
        or type(support) is not int
        or support not in range(16)
    ):
        raise ValueError("declared mode/index and four-bit structural support required")
    if mode == 0:
        roles = [(f"p{i}", ((i, 1),)) for i in range(4)]
    else:
        roles = [("a", ((0, 1), (1, 1), (2, 1))), ("b", ((1, 1), (2, -1), (3, -1)))]
        if mode == 2:
            roles = [("isolated", ((outlier, 1),))] + [
                (name, tuple((i, sign) for i, sign in terms if i != outlier))
                for name, terms in roles
            ]
    returns = {}
    for role, terms in roles:
        live = tuple((i, sign) for i, sign in terms if support & (1 << i))
        if live:
            polarity = live[0][1]
            key = tuple((i, sign * polarity) for i, sign in live)
            returns.setdefault(key, []).append((role, polarity))
    return tuple(RoleReturn(terms, tuple(routes)) for terms, routes in returns.items())


COUNTS = np.asarray(
    [
        [[len(plan(mode, index, mask)) for mask in range(16)] for index in range(4)]
        for mode in range(3)
    ],
    np.uint8,
)
COUNTS.flags.writeable = False

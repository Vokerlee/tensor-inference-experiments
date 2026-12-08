"""Finite row-engine witness for the literal complex Winograd inverse.

Each engine owns4/8 vertical vectors and reuses an existing row scratch vector.
One scratch input broadcasts to its vertical consumers; the next load waits
for them. Spatial targets are read serially into that scratch, receive one/two
literal FP32 operations, then write once. This is an explicit hardware mapping,
not chip clocks, optimal scheduling or the host array implementation's SRAM IO.
All K updates must be drained before this column program starts.
"""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from packed_complex_inverse import COMPLEX_ROWS, LAYOUT, REAL_ROWS


@dataclass(frozen=True)
class Node:
    operation: str
    operands: tuple
    dependencies: frozenset
    resources: tuple
    destination: tuple | None = None


def program(column, format):
    if column not in (0, 1, 2, 3, 5) or format not in ("fp32", "fp16", "bf16"):
        raise ValueError("a known column and state format required")
    nodes, vertical = [], {}

    def add(operation, operands=(), after=(), resources=(), destination=None):
        dependencies = frozenset(after) | frozenset(
            v for v in operands if type(v) is int
        )
        nodes.append(
            Node(
                operation, tuple(operands), dependencies, tuple(resources), destination
            )
        )
        return len(nodes) - 1

    barrier = ()
    sources = (
        [(LAYOUT[i, column][0], 1, i) for i in (0, 1, 2)]
        + [
            (LAYOUT[3, column][0], 1, 3),
            (LAYOUT[3, column][1], LAYOUT[3, column][2], 4),
            (LAYOUT[5, column][0], 1, 5),
        ]
        if column != 3
        else [
            (
                LAYOUT[i, 3][component],
                LAYOUT[i, 3][2] if component else 1,
                (i, component),
            )
            for i in range(6)
            for component in (0, 1)
        ]
    )
    for plane, sign, source in sources:
        current = add("state-read", (("coordinate", plane),), barrier, ("state-read",))
        if format != "fp32":
            current = add("widen-" + format, (current,), resources=("conversion",))
        if sign == -1:
            current = add("negative", (current,), resources=("arithmetic",))
        users = []
        if column != 3:
            terms = [
                (row, coefficient)
                for row, entries in enumerate(REAL_ROWS)
                for index, coefficient in entries
                if index == source
            ]
        else:
            i, component = source
            terms = [
                (2 * row + output, a or (-b if output == 0 else b))
                for row, entries in enumerate(COMPLEX_ROWS)
                for index, a, b in entries
                if index == i
                for output in (0, 1)
                if component == (output if a else 1 - output)
            ]
        for target, coefficient in terms:
            if target in vertical:
                operation = "add" if coefficient == 1 else "subtract"
                operands, resources = (
                    (vertical[target], current),
                    ("arithmetic", "rf-read", "rf-write"),
                )
            else:
                operation = "copy" if coefficient == 1 else "negative"
                operands, resources = (current,), ("arithmetic", "rf-write")
            vertical[target] = add(operation, operands, resources=resources)
            users.append(vertical[target])
        barrier = tuple(users) or (current,)
    barrier = tuple(vertical.values())
    for row in range(4):
        for col in (0,) if column == 0 else (3,) if column == 5 else range(4):
            target = ("spatial", row, col)
            source = vertical[2 * row + (col % 2)] if column == 3 else vertical[row]
            initialized = column == 0 or (column == 1 and col != 0)
            if initialized:
                value = add("copy", (source,), barrier, ("arithmetic", "rf-read"))
            else:
                value = add("spatial-read", (target,), barrier, ("spatial-read",))
                coefficient = (
                    (1, -1, 1, -1)[col]
                    if column == 2
                    else (1, -1, -1, 1)[col]
                    if column == 3
                    else 1
                )
                for _ in range(2 if column == 3 else 1):
                    value = add(
                        "add" if coefficient == 1 else "subtract",
                        (value, source),
                        resources=("arithmetic", "rf-read"),
                    )
            write = add(
                "spatial-write",
                (value,),
                resources=("spatial-write",),
                destination=target,
            )
            barrier = (write,)
    return tuple(nodes)


@dataclass(frozen=True)
class Contract:
    engines: int = 1
    arithmetic: int = 1
    conversion: int | None = 1
    state_reads: int = 1
    spatial_reads: int = 1
    spatial_writes: int = 1
    register_reads: int = 1
    register_writes: int = 1

    def __post_init__(self):
        if any(
            type(value) is not int or value < 1
            for value in (
                self.engines,
                self.arithmetic,
                self.state_reads,
                self.spatial_reads,
                self.spatial_writes,
                self.register_reads,
                self.register_writes,
            )
        ) or (
            self.conversion is not None
            and (type(self.conversion) is not int or self.conversion < 1)
        ):
            raise ValueError(
                "positive finite resources and explicit conversion sharing required"
            )


def simulate(nodes, rows, contract=Contract(), *, trace=False):
    if (
        not nodes
        or type(rows) is not int
        or rows < 1
        or not isinstance(contract, Contract)
        or type(trace) is not bool
    ):
        raise ValueError("nonempty program, region rows and finite resources required")
    for index, node in enumerate(nodes):
        if any(
            type(dep) is not int or not 0 <= dep < index for dep in node.dependencies
        ):
            raise ValueError("topologically ordered finite dependencies required")
    capacities = dict(
        arithmetic=contract.arithmetic,
        conversion=contract.conversion,
        **{
            "state-read": contract.state_reads,
            "spatial-read": contract.spatial_reads,
            "spatial-write": contract.spatial_writes,
            "rf-read": contract.register_reads,
            "rf-write": contract.register_writes,
        },
    )
    active, issued, slots, peak, work, history = [], 0, 0, 0, Counter(), []
    while issued < rows or active:
        active = [(row, done) for row, done in active if len(done) != len(nodes)]
        while issued < rows and len(active) < contract.engines:
            active.append((issued, set()))
            issued += 1
        if not active:
            break
        peak = max(peak, len(active))
        used, retiring = Counter(), []
        for row, done in active:
            selected = []
            for index, node in enumerate(nodes):
                if index in done or not node.dependencies <= done:
                    continue
                needed = Counter(
                    "arithmetic"
                    if resource == "conversion" and contract.conversion is None
                    else resource
                    for resource in node.resources
                )
                if all(
                    used[key] + value <= capacities[key]
                    for key, value in needed.items()
                ):
                    selected.append(index)
                    used.update(needed)
                    work.update(needed)
            retiring.append((done, selected))
            if trace and selected:
                history.append(dict(slot=slots, row=row, instructions=selected))
        if not any(selected for _, selected in retiring):
            raise ValueError("resource contract cannot execute a ready instruction")
        for done, selected in retiring:
            done.update(selected)
        slots += 1
    result = dict(
        slots=slots, peak_active_rows=peak, resource_vector_operations=dict(work)
    )
    if trace:
        result["trace"] = history
    return result


def evaluate(nodes, coordinates, spatial, *, order=None):
    """Numerical debug control retains nodes; it is not register allocation."""
    order = tuple(range(len(nodes))) if order is None else tuple(order)
    if len(order) != len(nodes) or set(order) != set(range(len(nodes))):
        raise ValueError("a complete instruction permutation required")
    values = {}
    for index in order:
        node = nodes[index]
        if not node.dependencies <= values.keys():
            raise ValueError("instruction order violates a dependency")
        operands = [
            values[v]
            if type(v) is int
            else coordinates[v[1]]
            if v[0] == "coordinate"
            else spatial[v[1], v[2]]
            for v in node.operands
        ]
        operation = node.operation
        if operation == "widen-bf16":
            value = (operands[0].astype(np.uint32) << 16).view(np.float32)
        elif operation == "widen-fp16":
            value = operands[0].astype(np.float32)
        elif operation in ("copy", "state-read", "spatial-read", "spatial-write"):
            value = operands[0].copy()
        elif operation == "negative":
            value = np.negative(operands[0])
        else:
            value = (np.add if operation == "add" else np.subtract)(*operands)
        if node.destination is not None:
            spatial[node.destination[1], node.destination[2]] = value
        values[index] = value

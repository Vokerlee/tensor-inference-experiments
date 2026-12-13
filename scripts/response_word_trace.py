"""Lossless scalar IEEE FP32 traces for the frozen response-basis experiment.

This module describes a scalar arithmetic graph, not accelerator arithmetic or
device timing. Array/tree interning reduces verification storage only: physical
service counts must still expand every source occurrence and output column.
"""

from fractions import Fraction
from hashlib import sha256
import json

from directed_packing import from_word32, word32


MAX_FINITE = 0x7f7fffff
MIN_SUBNORMAL = 1
UNIT_ROUNDOFF = 0x33800000
ONE = 0x3f800000


def finite(word: int) -> bool:
    return type(word) is int and 0 <= word <= 0xffffffff and word & 0x7f800000 != 0x7f800000


def scalar(word: int) -> Fraction:
    if not finite(word):
        raise ValueError("A finite FP32 word is required")
    return Fraction(from_word32(word))


def native(operation: str, left: int, right: int) -> int:
    """Use separate RNE binary32 operations, without contraction or FTZ."""
    if not finite(left) or not finite(right):
        raise ValueError("Finite scalar operands are required")
    a, b = from_word32(left), from_word32(right)
    if operation == "add":
        result = a + b
    elif operation == "sub":
        result = a - b
    elif operation == "mul":
        result = a * b
    elif operation == "div":
        if not b:
            raise ValueError("Division by zero is not a valid response query")
        result = a / b
    else:
        raise ValueError("Unknown scalar arithmetic operation")
    try:
        output = word32(result)
    except OverflowError as error:
        raise ValueError("The declared scalar graph overflowed") from error
    if not finite(output):
        raise ValueError("The declared scalar graph is not finite")
    return output


def adjacent(word: int, direction: int) -> int:
    """One representable finite step, with both zero encodings identified."""
    if not finite(word) or direction not in (-1, 1):
        raise ValueError("A finite word and a signed unit direction are required")
    if word & 0x7fffffff == 0:
        return 1 if direction > 0 else 0x80000001
    step = direction if word < 0x80000000 else -direction
    output = word + step
    if not finite(output):
        raise ValueError("An outward endpoint would overflow")
    return output


def upward_constant(value: Fraction) -> int:
    """Prepare one exact, nonnegative design constant; not a query oracle."""
    value = Fraction(value)
    if not 0 <= value <= scalar(MAX_FINITE):
        raise ValueError("A finite nonnegative design constant is required")
    output = word32(float(value))
    while scalar(output) < value:
        output += 1
    while output and scalar(output - 1) >= value:
        output -= 1
    return output


def gamma_constant(depth: int) -> int:
    if type(depth) is not int or not 0 <= depth < 2**24:
        raise ValueError("A bounded, nonnegative addition-tree depth is required")
    return upward_constant(Fraction(depth, 2**24 - depth))


def rle(words: list[int]) -> list[list[int]]:
    runs = []
    for word in words:
        if not finite(word):
            raise ValueError("Only finite scalar words may be archived")
        if runs and runs[-1][0] == word:
            runs[-1][1] += 1
        else:
            runs.append([word, 1])
    return runs


class WordTrace:
    """Record rounded scalar operations and conservative upward operations."""

    def __init__(self) -> None:
        self.operations = []

    def binary(self, operation: str, left: int, right: int) -> int:
        output = native(operation, left, right)
        self.operations.append([operation, left, right, output])
        return output

    def up(self, operation: str, left: int, right: int) -> int:
        if operation not in ("add", "mul", "div"):
            raise ValueError("Only positive add, multiply and divide bounds are supported")
        if not finite(left) or not finite(right) or scalar(left) < 0 or scalar(right) < 0:
            raise ValueError("Nonnegative finite bound operands are required")
        if operation == "div" and not right:
            raise ValueError("A positive bound denominator is required")
        # Structural zeros are exact. Every other result is bumped upward;
        # even an exactly representable operation may therefore be conservative.
        if operation == "add" and not (left & 0x7fffffff):
            output = right & 0x7fffffff
        elif operation == "add" and not (right & 0x7fffffff):
            output = left & 0x7fffffff
        elif operation != "add" and (not (left & 0x7fffffff) or
                                     operation == "mul" and not (right & 0x7fffffff)):
            output = 0
        else:
            output = adjacent(native(operation, left, right), 1)
        self.operations.append(["up_" + operation, left, right, output])
        return output

    def endpoint(self, center: int, radius: int, direction: int) -> int:
        if not finite(radius) or scalar(radius) < 0 or direction not in (-1, 1):
            raise ValueError("A nonnegative radius and signed unit direction are required")
        if not radius:
            output = center
        else:
            operation = "add" if direction > 0 else "sub"
            output = adjacent(native(operation, center, radius), direction)
        self.operations.append(["endpoint", center, radius, direction, output])
        return output


class TreeArchive:
    """Keep every padded leaf and every balanced addition level, losslessly."""

    def __init__(self) -> None:
        self.arrays = []
        self.trees = []
        self.products = []
        self._array_ids = {}
        self._tree_ids = {}
        self._product_ids = {}

    def array(self, words: list[int]) -> int:
        encoded = rle(words)
        payload = json.dumps(encoded, separators=(",", ":")).encode()
        digest = sha256(payload).hexdigest()
        if digest not in self._array_ids:
            self._array_ids[digest] = len(self.arrays)
            self.arrays.append(dict(length=len(words), runs=encoded, sha256=digest))
        index = self._array_ids[digest]
        if self.arrays[index]["runs"] != encoded:
            raise ValueError("An array hash collision cannot be used as evidence")
        return index

    def tree(self, leaves: list[int]) -> tuple[int, int, int]:
        count = len(leaves)
        padded = max(1, 1 << (count - 1).bit_length()) if count else 1
        current = leaves + [0] * (padded - count)
        leaf_id = self.array(current)
        key = count, leaf_id
        if key in self._tree_ids:
            index = self._tree_ids[key]
            record = self.trees[index]
            return record["root"], index, record["depth"]
        levels = [leaf_id]
        while len(current) > 1:
            current = [native("add", current[i], current[i + 1])
                       for i in range(0, len(current), 2)]
            levels.append(self.array(current))
        index = len(self.trees)
        self._tree_ids[key] = index
        self.trees.append(dict(count=count, padded=padded, levels=levels,
                               depth=len(levels) - 1, root=current[0]))
        return current[0], index, len(levels) - 1

    def multiply(self, left: list[int], right: list[int]) -> tuple[list[int], int]:
        if len(left) != len(right):
            raise ValueError("Both complete product operand arrays are required")
        inputs = self.array(left), self.array(right)
        if inputs in self._product_ids:
            index, output = self._product_ids[inputs]
            return list(output), index
        output = [native("mul", a, b) for a, b in zip(left, right, strict=True)]
        index = len(self.products)
        self.products.append(dict(left=inputs[0], right=inputs[1], output=self.array(output)))
        self._product_ids[inputs] = index, tuple(output)
        return output, index

    def export(self) -> dict:
        return dict(arrays=self.arrays, trees=self.trees, products=self.products,
                    interning="verification reuse; physical service remains expanded")

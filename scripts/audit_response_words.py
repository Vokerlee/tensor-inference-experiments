"""Independent exact-IEEE replay of lossless response word graphs.

Only immutable earlier rational IEEE primitives are imported. In particular,
this verifier imports no candidate response compiler, circuit or producer.
"""

from array import array
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
import json

from audit_prepared_probability import binary, value


U = Fraction(1, 2**24)
ETA = Fraction(1, 2**150)


def finite(word):
    return type(word) is int and 0 <= word < 2**32 and (word & 0x7f800000) != 0x7f800000


@lru_cache(maxsize=131072)
def operation(name, left, right):
    assert finite(left) and finite(right)
    assert name in ("add", "sub", "mul", "div")
    return binary(left, right, name)


def step(word, direction):
    assert finite(word) and direction in (-1, 1)
    if word & 0x7fffffff == 0:
        return 1 if direction == 1 else 0x80000001
    result = word + (direction if word < 0x80000000 else -direction)
    assert finite(result)
    return result


def gamma(depth):
    assert type(depth) is int and 0 <= depth < 2**24
    return Fraction(depth, 2**24 - depth)


def validate_instruction(instruction):
    name = instruction[0]
    if name == "endpoint":
        assert len(instruction) == 5
        _, center, radius, direction, result = instruction
        assert finite(center) and finite(radius) and value(radius) >= 0
        assert direction in (-1, 1)
        expected = center if not radius else step(operation("add" if direction > 0 else "sub", center, radius), direction)
    else:
        assert len(instruction) == 4
        _, left, right, result = instruction
        if name.startswith("up_"):
            name = name[3:]
            assert name in ("add", "mul", "div")
            assert finite(left) and finite(right) and min(value(left), value(right)) >= 0
            if name == "div":
                assert value(right) > 0
            if name == "add" and not (left & 0x7fffffff):
                expected = right & 0x7fffffff
            elif name == "add" and not (right & 0x7fffffff):
                expected = left & 0x7fffffff
            elif name != "add" and (not (left & 0x7fffffff) or name == "mul" and not (right & 0x7fffffff)):
                expected = 0
            else:
                expected = step(operation(name, left, right), 1)
            exact = {"add": lambda: value(left) + value(right),
                     "mul": lambda: value(left) * value(right),
                     "div": lambda: value(left) / value(right)}[name]()
            assert value(expected) >= exact
        else:
            expected = operation(name, left, right)
    assert finite(result) and result == expected


def decode_array(record):
    assert type(record["length"]) is int and 0 <= record["length"] <= 65536
    assert sha256(json.dumps(record["runs"], separators=(",", ":")).encode()).hexdigest() == record["sha256"]
    result, previous = array("I"), None
    for word, count in record["runs"]:
        assert finite(word) and type(count) is int and count > 0 and word != previous
        assert len(result) + count <= record["length"]
        result.extend(array("I", [word]) * count)
        previous = word
    assert len(result) == record["length"]
    return result


class WordGraph:
    def __init__(self, record):
        self.record = record
        self.arrays = [decode_array(item) for item in record["arrays"]]
        self.trees = record["trees"]
        self.products = record["products"]
        self.instructions = record["scalar_instructions"]
        self.referenced_instructions = set()
        for item in self.instructions:
            validate_instruction(item)
        for product in self.products:
            left, right, output = (self.arrays[product[key]] for key in ("left", "right", "output"))
            assert len(left) == len(right) == len(output)
            assert all(operation("mul", a, b) == result for a, b, result in zip(left, right, output, strict=True))
        for tree in self.trees:
            count = tree["count"]
            assert type(count) is int and count >= 0
            padded = (1 << (count - 1).bit_length()) if count else 1
            assert tree["padded"] == padded
            assert tree["depth"] == padded.bit_length() - 1 == len(tree["levels"]) - 1
            levels = [self.arrays[index] for index in tree["levels"]]
            assert len(levels[0]) == padded and not any(levels[0][count:])
            for left, right in zip(levels, levels[1:]):
                assert len(left) == 2 * len(right)
                assert all(operation("add", left[2 * i], left[2 * i + 1]) == result for i, result in enumerate(right))
            assert len(levels[-1]) == 1 and tree["root"] == levels[-1][0]

    def leaves(self, index):
        tree = self.trees[index]
        return self.arrays[tree["levels"][0]][:tree["count"]]

    def trace(self, record, allowed=None):
        assert "operations" not in record and "operation_ids" in record
        instructions = []
        known = set(allowed) if allowed is not None else None
        for index in record["operation_ids"]:
            assert type(index) is int and 0 <= index < len(self.instructions)
            self.referenced_instructions.add(index)
            instruction = self.instructions[index]
            if known is not None:
                assert all(word in known for word in instruction[1:3])
                known.add(instruction[-1])
            instructions.append(instruction)
        return instructions

    def product_binding(self, index, left, right):
        product = self.products[index]
        assert list(self.arrays[product["left"]]) == list(left)
        assert list(self.arrays[product["right"]]) == list(right)
        return self.arrays[product["output"]]

    def tree_binding(self, index, leaves):
        assert list(self.leaves(index)) == list(leaves)
        return self.trees[index]["root"], self.trees[index]["depth"]

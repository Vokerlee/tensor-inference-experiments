"""Lossless typed-array encoding for response evidence JSON, without compression.

This changes storage representation only. Decoding recovers the original JSON
lists, integer words, scalar instructions, ordering and multiplicities exactly.
It neither reruns arithmetic nor removes failed or refused queries.
"""

import base64
from collections import Counter
import json
from pathlib import Path
import struct


MARKER = "__response_capsule_type__"
OPCODES = ("add", "sub", "mul", "div", "up_add", "up_mul", "up_div", "endpoint-", "endpoint+")


def _bytes(values, width):
    code = {1: "B", 2: "H", 4: "I"}[width]
    return struct.pack("<" + code * len(values), *values)


def _unsigned(values):
    maximum = max(values, default=0)
    width = 1 if maximum < 256 else 2 if maximum < 65536 else 4
    raw = _bytes(values, width)
    runs = []
    for word in values:
        if runs and runs[-1][0] == word:
            runs[-1][1] += 1
        else:
            runs.append([word, 1])
    repeated = b"".join(_bytes([word], width) + struct.pack("<I", count) for word, count in runs)
    use_runs = len(repeated) < len(raw)
    return {MARKER: "unsigned", "width": width, "count": len(values),
            "encoding": "runs" if use_runs else "raw",
            "data": base64.b64encode(repeated if use_runs else raw).decode()}


def _smaller(candidate, original):
    return candidate if len(json.dumps(candidate, separators=(",", ":"))) < len(json.dumps(original, separators=(",", ":"))) else original


def encode_json(value, key=None):
    if isinstance(value, dict):
        if MARKER in value:
            raise ValueError("An input document cannot contain a reserved encoding marker")
        return {name: encode_json(item, name) for name, item in value.items()}
    if not isinstance(value, list):
        return value
    if value and value[0] == "$r":
        raise ValueError("An input list cannot begin with a reserved record marker")
    if key == "scalar_instructions":
        tags, operands = [], []
        for instruction in value:
            if instruction[0] == "endpoint":
                _, left, right, direction, output = instruction
                name = "endpoint+" if direction == 1 else "endpoint-"
                if direction not in (-1, 1):
                    raise ValueError("An endpoint direction is not a signed unit")
            else:
                name, left, right, output = instruction
            tags.append(OPCODES.index(name))
            operands.extend((left, right, output))
        return {MARKER: "instructions", "tags": _unsigned(tags), "operands": _unsigned(operands)}
    if key == "runs" and value:
        pairs = {MARKER: "word-runs", "words": _unsigned([item[0] for item in value]),
                 "counts": _unsigned([item[1] for item in value])}
        return _smaller(pairs, value)
    if len(value) >= 8 and all(type(item) is int and 0 <= item < 2**32 for item in value):
        return _smaller(_unsigned(value), value)
    if len(value) >= 8 and any(isinstance(item, (list, dict)) for item in value):
        runs = []
        previous = None
        for item in value:
            if runs and item == previous:
                runs[-1][1] += 1
            else:
                runs.append([encode_json(item), 1])
                previous = item
        if len(runs) < len(value) // 2:
            return {MARKER: "list-runs", "runs": runs}
    return [encode_json(item) for item in value]


def decode_json(value):
    if isinstance(value, list):
        return [decode_json(item) for item in value]
    if not isinstance(value, dict):
        return value
    if MARKER not in value:
        return {key: decode_json(item) for key, item in value.items()}
    kind = value[MARKER]
    if kind == "unsigned":
        width, count = value["width"], value["count"]
        if width not in (1, 2, 4) or type(count) is not int or not 0 <= count <= 2**22:
            raise ValueError("A packed unsigned array has an invalid extent")
        data = base64.b64decode(value["data"], validate=True)
        code = {1: "B", 2: "H", 4: "I"}[width]
        if value["encoding"] == "raw":
            if len(data) != count * width:
                raise ValueError("A packed unsigned array is truncated")
            return list(struct.unpack("<" + code * count, data))
        if value["encoding"] != "runs" or len(data) % (width + 4):
            raise ValueError("A packed run stream is truncated")
        result = []
        for start in range(0, len(data), width + 4):
            word = struct.unpack_from("<" + code, data, start)[0]
            repeats = struct.unpack_from("<I", data, start + width)[0]
            if not repeats or len(result) + repeats > count:
                raise ValueError("A packed run stream exceeds its declared extent")
            result.extend([word] * repeats)
        if len(result) != count:
            raise ValueError("A packed run stream is incomplete")
        return result
    if kind == "word-runs":
        words, counts = decode_json(value["words"]), decode_json(value["counts"])
        if len(words) != len(counts):
            raise ValueError("Both complete word-run columns are required")
        return [[word, count] for word, count in zip(words, counts, strict=True)]
    if kind == "list-runs":
        result = []
        for item, count in value["runs"]:
            if type(count) is not int or count < 1 or len(result) + count > 2**22:
                raise ValueError("A repeated list exceeds its declared storage limit")
            result.extend([decode_json(item)] * count)
        return result
    if kind == "instructions":
        tags, operands = decode_json(value["tags"]), decode_json(value["operands"])
        if len(operands) != 3 * len(tags):
            raise ValueError("Every scalar instruction needs both operands and its result")
        result = []
        for i, tag in enumerate(tags):
            if not 0 <= tag < len(OPCODES):
                raise ValueError("An instruction opcode is not defined")
            name = OPCODES[tag]
            left, right, output = operands[3 * i:3 * i + 3]
            result.append(["endpoint", left, right, 1 if name == "endpoint+" else -1, output]
                          if name.startswith("endpoint") else [name, left, right, output])
        return result
    raise ValueError("An evidence encoding marker is not defined")


def pack_shapes(value):
    """Store recurring record field names once; primitive values stay unchanged."""
    counts = Counter()

    def collect(item):
        if isinstance(item, dict):
            counts[tuple(item)] += 1
            for child in item.values():
                collect(child)
        elif isinstance(item, list):
            for child in item:
                collect(child)

    collect(value)
    shapes = [keys for keys, count in counts.items() if count > 1 and sum(map(len, keys)) >= 16]
    if not shapes:
        return value
    indices = {keys: i for i, keys in enumerate(shapes)}

    def transform(item):
        if isinstance(item, dict):
            children = [transform(child) for child in item.values()]
            if tuple(item) in indices:
                return ["$r", indices[tuple(item)], children]
            return dict(zip(item, children, strict=True))
        return [transform(child) for child in item] if isinstance(item, list) else item

    return {MARKER: "shapes", "shapes": shapes, "value": transform(value)}


def unpack_shapes(value):
    if not isinstance(value, dict) or value.get(MARKER) != "shapes":
        return value
    shapes = value["shapes"]

    def restore(item):
        if isinstance(item, list) and item and item[0] == "$r":
            if len(item) != 3 or type(item[1]) is not int or not 0 <= item[1] < len(shapes):
                raise ValueError("A shared record schema is malformed")
            keys, children = shapes[item[1]], item[2]
            if len(keys) != len(children) or len(keys) != len(set(keys)):
                raise ValueError("A shared record schema loses fields")
            return {key: restore(child) for key, child in zip(keys, children, strict=True)}
        if isinstance(item, list):
            return [restore(child) for child in item]
        if isinstance(item, dict):
            return {key: restore(child) for key, child in item.items()}
        return item

    return restore(value["value"])


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(pack_shapes(encode_json(value)), separators=(",", ":")) + "\n")


def read_json(path: Path):
    return decode_json(unpack_shapes(json.loads(path.read_text())))

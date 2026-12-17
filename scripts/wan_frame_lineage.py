"""Reconstruct frame identities through the native Wan cache copy graph."""

from collections import Counter, defaultdict
from math import prod


def signature(tensor):
    return tuple(tensor["shape"]), tuple(tensor["stride"]), tensor["offset"], tensor["dtype"]


def frame_slice(base, frames, view):
    """Resolve a complete, unit-stride temporal slice by its storage geometry."""
    shape, strides, offset, dtype = signature(base)
    small, steps, displacement, kind = signature(view)
    if base["storage"] != view["storage"] or len(shape) != 5 or len(small) != 5:
        raise ValueError("a view must address the same five-dimensional frame storage")
    if kind != dtype or shape[:2]+shape[3:] != small[:2]+small[3:] or strides[1:] != steps[1:]:
        raise ValueError("a copy path must preserve the frame geometry and dtype")
    first, gap = divmod(displacement-offset, strides[2])
    if gap or first < 0 or first+small[2] > len(frames):
        raise ValueError("the view is not a slice of complete tracked frames")
    return frames[first:first+small[2]]


def padded_frames(event, frames):
    args = event.get("operator_options", {})
    padding = args.get("pad", [])
    source, = event["inputs"]
    result, = event["outputs"]
    assert args.get("mode", "constant") == "constant" and args.get("value") in (None, 0)
    assert len(padding) in (0, 2, 4, 6) and all(type(n) is int and n >= 0 for n in padding)
    widths = list(zip(padding[::2], padding[1::2], strict=True)) + [(0, 0)]*(5-len(padding)//2)
    assert source["dtype"] == result["dtype"]
    assert [n+a+b for n, (a, b) in zip(source["shape"], reversed(widths), strict=True)] == result["shape"]
    leading, trailing = widths[2]
    return (None,)*leading+frames+(None,)*trailing


def expected_reads(calls):
    states = {}
    expected = {}
    for call in calls:
        layer = call["name"]
        shape = call["input"]["shape"]
        current = tuple((call["id"], index) for index in range(shape[2]))
        history = states.get(layer, ())
        expected[call["id"]] = dict(layer=layer, shape=shape, output=call["output"][0]["shape"],
                                    history=history, current=current, retained=(history+current)[-2:])
        states[layer] = expected[call["id"]]["retained"]
    return expected, states


def trace_frames(record, eligible_layers):
    """Audit only the layer states that have a matched direct packed receiver."""
    roots_by_event = defaultdict(list)
    calls = [call for call in record["calls"] if call["name"] in eligible_layers]
    expected, final = expected_reads(calls)
    for call in calls:
        source = call["input"]
        assert call["candidate"] and source["shape"][0] == 1 and source["dtype"] == "torch.bfloat16"
        event = record["storages"][source["storage"]]["created_event"]
        assert event is not None and event < call["start_event"]
        roots_by_event[event].append((source, expected[call["id"]]["current"]))

    state = {}
    seen_consumers = set()
    readers = Counter()
    copied = Counter()
    terminal_uses = set()
    barriers = []
    for index, event in enumerate(record["events"]):
        assert event["id"] == index
        for root, frames in roots_by_event.get(index, ()):
            assert root["storage"] not in state
            assert any(row["storage"] == root["storage"] and signature(row) == signature(root)
                       for row in event["outputs"])
            state[root["storage"]] = root, frames
        observed = [row for row in event["inputs"] if row["storage"] in state]
        if not observed or event["alias_only"]:
            # Aliases make no new owning record. Their descriptors are checked
            # at the first consumption of each actual five-dimensional view.
            assert not observed or not event["mutable"]
            continue
        operation = event["operation"]
        seen_consumers.update(tensor["storage"] for tensor in observed)
        if event["mutable"]:
            barriers.append((index, operation))
            continue
        origins = [frame_slice(*state[tensor["storage"]], tensor) for tensor in observed]
        if operation == "aten.conv3d.default" and event["convolution_call"] in expected:
            call = event["convolution_call"]
            assert observed == event["inputs"][:1] and call not in terminal_uses
            info = expected[call]
            history = info["history"]
            assert origins[0] == (None,)*(2-len(history))+history+info["current"]
            assert event["outputs"][0]["shape"] == info["output"]
            readers.update(frame for frame in origins[0] if frame is not None)
            terminal_uses.add(call)
            continue
        assert observed == event["inputs"]
        if operation == "aten.clone.default":
            frames, = origins
            assert event["inputs"][0]["shape"] == event["outputs"][0]["shape"]
        elif operation == "aten.cat.default" and event["operator_options"].get("dim") == 2:
            frames = tuple(item for group in origins for item in group)
            before = [tuple(x["shape"][:2]+x["shape"][3:]) for x in observed]
            assert all(shape == before[0] for shape in before)
        elif operation in ("aten.pad.default", "aten.constant_pad_nd.default"):
            frames = padded_frames(event, origins[0])
        else:
            barriers.append((index, operation))
            continue
        result, = event["outputs"]
        assert result["storage"] not in state and record["storages"][result["storage"]]["created_event"] == index
        assert result["shape"][2] == len(frames) and result["dtype"] == "torch.bfloat16"
        assert prod(result["shape"])*2 == result["logical_bytes"]
        copied[operation] += result["logical_bytes"]
        state[result["storage"]] = result, frames

    assert terminal_uses == set(expected) and not barriers
    output_storage = {row["storage"] for row in record["output"]}
    assert not output_storage.intersection(state)
    leaves = {identifier: frames for identifier, (_, frames) in state.items() if identifier not in seen_consumers}
    assert Counter(leaves.values()) == Counter(final.values())
    return expected, dict(root_calls=len(calls), layers=len(final), terminal_leaves=len(leaves),
                          copied_bytes=copied, graph_outputs_exposing_state=0,
                          frame_windows=sum(readers.values()), unique_frames=len(readers))

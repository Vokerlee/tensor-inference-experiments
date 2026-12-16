"""Compile a single GEMM feeding two independently normalized output paths."""

from conv_link_event_program import Program, previous
from gemm_rms_periodic_program import feed_row


def acquire(program, kind, service):
    credit = previous(program.input_ends, service["input_slots"])
    return program.add(kind, service["read"], (credit,), server="read")


def group(program, action, settings, service, stages, projected=False):
    mask, observed, early = action
    slots, converter = settings
    earlier = previous(program.faces, slots)
    frame = program.add("frame", 0, () if earlier is None else (earlier[-1],))
    advanced = []
    for tile in range(4):
        if early & (1 << tile):
            probe = acquire(program, "scan_read", service)
            observation = program.add("observe", service["observation"], (probe,), server="observe")
            advanced.append(observation)
            program.input_ends.append(observation)
    partials = [[], []]
    for tile in range(4):
        bit = 1 << tile
        read = acquire(program, "read", service)
        ready = read
        if (observed ^ early) & bit:
            ready = program.add("observe", service["observation"], (read,), server="observe")
        if mask & bit:
            # An early-observed narrow input is reread. Its issue also
            # waits for every observation credited before the first tile.
            ready = program.add("admit", 0, (ready, *advanced[-1:]))
        for _ in range(4):
            matrix = feed_row(program, ready, frame, bool(mask & bit), converter, service)
            for path, (reduce, _, _) in enumerate(stages):
                op = f"reduce_{path}"
                partials[path].append(program.add(op, reduce, (matrix,), server=op))
        program.input_ends.append(matrix)
    outgoing = []
    for path, (_, scalar, norm) in enumerate(stages):
        if path == 1 and projected:
            summaries = [program.add("project_tile", scalar, partials[path][i:i + 4], server="reduce_1")
                         for i in range(0, len(partials[path]), 4)]
            packed = program.add("project_pack", norm, summaries, server="project_pack")
            outgoing.append(program.return_vector(packed))
            continue
        scale_op = f"scale_{path}"
        normalized = f"normalize_{path}"
        scale = program.add(scale_op, scalar, partials[path], server=scale_op)
        for row in partials[path]:
            value = program.add(normalized, norm, (row, scale), server=f"reduce_{path}")
            outgoing.append(program.return_vector(value))
    program.faces.append(tuple(outgoing))
    program.tile_boundaries.append(len(program.events))


def dual_stream(action, settings, count, parent, spec):
    mask, observed, early = action
    assert mask & observed == mask and early & observed == early
    program = Program()
    for _ in range(count):
        group(program, action, settings, parent["service"], spec["receiver_stages"], spec.get("projected_output", False))
    return program

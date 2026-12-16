"""Compile a GEMM, residual reduction and RMSNorm event program."""

from itertools import product

from conv_link_event_program import Program, previous


def hardware_settings(spec):
    return product(spec["vector_ports"], spec["converter_slots"], spec["frame_slots"])


def feed_row(program, ready, frame, narrow, cast_slots, service):
    if narrow:
        interval = service["cast_interval"]
        lag = ((program.cast, interval),) if program.cast is not None else ()
        program.cast = program.add("cast_launch", 0, (ready, previous(program.staged, cast_slots)), lag)
        committed = program.add("cast_commit", 0, (previous(program.staged, 1), program.last.get("matrix")),
                                ((program.cast, service["cast_latency"]),))
        program.staged.append(committed)
    for _ in range(1 if narrow else 2):
        fed = program.add("input_ready", 0, (ready, frame, previous(program.staged, 1),
                                              previous(program.matrix_starts, service["lhs_slots"])))
        transfer = program.token("F", fed)
        start = program.add("issue_start", 0, (transfer, program.last.get("matrix")))
        program.matrix_starts.append(start)
        matrix = program.add("matrix", service["matrix"], (start,), server="matrix")
    return matrix


def frame(program, mask, observed, early, ports, cast_slots, slots, service):
    returns = previous(program.faces, slots)
    gate = program.add("frame", 0, () if returns is None else (returns[-1],))
    for tile in range(4):
        if early & (1 << tile):
            probe = program.add("scan_read", service["read"], (previous(program.input_ends, service["input_slots"]),),
                                server="read")
            done = program.add("observe", service["observation"], (probe,), server="observe")
            program.input_ends.append(done)
    partials = []
    for tile in range(4):
        bit = 1 << tile
        reader = program.add("read", service["read"], (previous(program.input_ends, service["input_slots"]),),
                             server="read")
        inline = (observed ^ early) & bit
        ready = program.add("observe", service["observation"], (reader,), server="observe") if inline else reader
        for _ in range(4):
            matrix = feed_row(program, ready, gate, bool(mask & bit), cast_slots, service)
            partials.append(program.add("residual_reduce", service["residual_reduce"], (matrix,), server="reduce"))
        program.input_ends.append(matrix)
    scale = program.add("rms_scale", service["scale"], partials, server="scale")
    outputs = []
    for value in partials:
        normalized = program.add("normalize", service["normalize"], (value, scale),
                                 server="reduce" if ports == "shared" else "normalize")
        outputs.append(program.return_vector(normalized))
    program.faces.append(tuple(outputs))
    program.tile_boundaries.append(len(program.events))


def compile_stream(mask, setting, count, spec, observed=None, early=0):
    program = Program()
    ports, cast_slots, slots = setting
    observed = mask if observed is None else observed
    assert mask & observed == mask
    assert early & (observed ^ mask) == early
    for _ in range(count):
        frame(program, mask, observed, early, ports, cast_slots, slots, spec["service"])
    return program

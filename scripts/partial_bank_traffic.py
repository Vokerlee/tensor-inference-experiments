"""Conditional bank transactions and bounded work-conserving store service.

A transaction accesses one32-bit word in each lane bank. Data and compact
metadata share a writer. Service ticks are explicit model assumptions, never
GPU timings or a cycle prediction for an unspecified physical implementation.
"""

from collections import deque

import numpy as np

from partial_bank_stream import HEADER


def transactions(classes, lengths, *, mode="adaptive", lanes=128, random_access=True):
    classes = np.asarray(classes)
    if (
        classes.ndim != 1
        or not classes.size
        or classes.dtype.kind not in "iu"
        or not np.isin(classes, (0, 16, 24)).all()
        or mode not in ("adaptive", "fixed24", "fp32")
        or type(lanes) is not int
        or lanes < 1
        or not lengths
        or any(type(n) is not int or n < 1 for n in lengths)
        or sum(lengths) != len(classes)
    ):
        raise ValueError(
            "supported widths and complete positive stream lengths required"
        )
    widths = (
        classes
        if mode == "adaptive"
        else np.full(len(classes), 24 if mode == "fixed24" else 32)
    )
    word_bytes = 4 * lanes
    indexed = mode == "adaptive" and random_access and len(lengths) > 1
    prefix = HEADER.size + (4 if indexed else 0) if mode != "fp32" else 0
    metadata_bytes = metadata_pending = prefix
    metadata_words = data_words = phase = 0
    events = np.zeros(len(classes), dtype=np.uint8)
    ends = set(np.cumsum(lengths).tolist())
    for index, width in enumerate(widths):
        width = int(width)
        phase += width
        data, phase = divmod(phase, 32)
        if index + 1 in ends:
            data += int(phase > 0)
            phase = 0
        extra = 3 if mode == "adaptive" else 2 if mode == "fixed24" else 0
        extra += 4 if indexed and index + 1 in ends else 0
        metadata_bytes += extra
        metadata_pending += extra
        meta, metadata_pending = divmod(metadata_pending, word_bytes)
        if index + 1 == len(classes) and metadata_pending:
            meta += 1
            metadata_pending = 0
        events[index] = data + meta
        data_words += data
        metadata_words += meta
    return {
        "mode": mode,
        "vectors": len(classes),
        "streams": len(lengths),
        "word_bytes": word_bytes,
        "logical_data_bits_per_lane": int(widths.sum(dtype=np.uint64)),
        "data_transactions": data_words,
        "metadata_transactions": metadata_words,
        "metadata_bytes": metadata_bytes,
        "offset_directory_bytes": 4 * (len(lengths) + 1) if indexed else 0,
        "write_transactions": data_words + metadata_words,
        "physical_store_bytes": (data_words + metadata_words) * word_bytes,
        "per_vector_transactions": events,
    }


def serve(
    events, *, ingress_period=1, service_period=1, queue_capacity=4, observer_latency=0
):
    """One backpressurable producer, one writer and bounded waiting entries.

    A batch includes the vector's complete data/metadata writes. One write can
    enter service immediately; the rest need waiting slots. This atomic-batch
    contract is deliberately explicit. Completion is at the end of service.
    """
    events = np.asarray(events)
    if (
        events.ndim != 1
        or not events.size
        or events.dtype.kind not in "iu"
        or any(type(x) is not int or x < 1 for x in (ingress_period, service_period))
        or type(queue_capacity) is not int
        or queue_capacity < 0
        or type(observer_latency) is not int
        or observer_latency < 0
    ):
        raise ValueError(
            "nonempty transaction counts and bounded positive service required"
        )
    if int(events.max()) > queue_capacity + 1:
        raise ValueError("atomic output batch exceeds writer plus waiting capacity")
    completions = deque()
    admissions = np.empty(len(events), dtype=np.int64)
    stalls = peak_waiting = 0
    previous = observer_latency - ingress_period
    for index, count in enumerate(events):
        ready = max(
            observer_latency + index * ingress_period, previous + ingress_period
        )
        tick = ready
        while completions and completions[0] <= tick:
            completions.popleft()
        while len(completions) + int(count) > queue_capacity + 1:
            tick = completions[0]
            while completions and completions[0] <= tick:
                completions.popleft()
        stalls += tick - ready
        start = completions[-1] if completions else tick
        for _ in range(int(count)):
            start += service_period
            completions.append(start)
        peak_waiting = max(peak_waiting, max(0, len(completions) - 1))
        admissions[index] = tick
        previous = tick
    finish = max(previous + 1, completions[-1] if completions else 0)
    return {
        "finish_tick": finish,
        "backpressure_ticks": stalls,
        "peak_waiting_transactions": peak_waiting,
        "admission_ticks": admissions,
        "writer_transaction_count": int(events.sum(dtype=np.uint64)),
    }

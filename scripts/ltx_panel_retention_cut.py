"""Audit operand versus partial retention at a native multi-panel LTX projection."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

from retained_bf16_packet import (
    PREFIX, PREFIX_BYTES, RAW_BYTES, decode, e4m3_prefix, encode_exponent, encode_prefix,
)
from wan_history_preparation_deadline import (
    METADATA, SLOTS, ceil_div, dp, online, optimal, options,
)
from learned_wan_receiver_admission import read_npz

import numpy as np


DEFICIT = 1600
RAW_PARTIAL = 512
ARGUMENT_BYTES = 2 * 1024**2
RESULT_PORT = 256
WEIGHT_PORT = 256
BACKING_PORT = 32
HISTORY_PORT = 32
ORDERS = ("wide", "narrow", "both")
LAYOUTS = ("shared", "separate")


def extract_rows(directory):
    report_path = directory / "report.json.gz"
    report = json.loads(gzip.decompress(report_path.read_bytes()))
    if report["status"] != "complete" or not report["native_repeat_matches_bytes"]:
        raise ValueError("the native projection capture is not verified")
    for call in report["calls"]:
        if call["block"] != 0:
            continue
        path = directory / call["arrays"]
        blob = path.read_bytes()
        if sha256(blob).hexdigest() != call["arrays_sha256"]:
            raise ValueError("captured row checksum mismatch")
        header, payload = read_npz(blob, "source_rows")
        k, n = call["input_shape"][-1], call["output_shape"][-1]
        if (header["descr"] != "<f4" or header["shape"] != (4, k)
                or call["source_dtype"] != "torch.bfloat16" or k % 512 or n % 128):
            raise ValueError("unexpected projection geometry")
        words = np.frombuffer(payload, dtype="<u4", count=k)
        if np.any(words & 65535):
            raise ValueError("source is not on the BF16 lattice")
        prefixes = (words[:k // 2] >> 16).reshape(-1, 256)
        packets = []
        for source in prefixes:
            lanes = tuple(int(word) for word in source)
            exponent, prefix = encode_exponent(lanes), encode_prefix(lanes)
            if decode(exponent) != lanes or decode(prefix) != lanes:
                raise ValueError("the reversible packet changed captured BF16 words")
            if prefix[0] == PREFIX and prefix[:PREFIX_BYTES] != e4m3_prefix(lanes):
                raise ValueError("direct prefix differs from canonical E4M3 codes")
            packets.append((exponent, prefix))
        yield call, packets, n // 128


def partial_budget(packets, panels, deficit, request, layout):
    """Necessary cut capacity and timed work, with free packet forwarding."""
    modes = ("wide", "narrow") if request == "both" else (request,)
    state_bytes = panels * len(modes) * RAW_PARTIAL
    charge = state_bytes if layout == "shared" else 0
    count = ceil_div(deficit + charge, RAW_BYTES)
    target = ARGUMENT_BYTES
    if count > packets:
        return dict(feasible=False, required_packets=count, available_packets=packets,
                    partial_bytes=state_bytes, history_saved_max=packets * RAW_BYTES - charge)
    # Each K256 packet needs either two BF16 RHS blocks or one FP8 block
    # per panel. Distinct K and N tiles cannot all be warm in 2 MiB.
    rhs_blocks = count * panels * (2 * ("wide" in modes) + ("narrow" in modes))
    matrix_issues = rhs_blocks
    rhs_program_bytes = rhs_blocks * 32768
    # Low-precision RHS may be derived from its wide copy. Do not count
    # a duplicate backing object for an undisclosed command.
    backing_weights = count * panels * (2 if "wide" in modes else 1) * 32768
    cold_bytes = max(0, backing_weights - target)
    history_service = count * ceil_div(RAW_BYTES, HISTORY_PORT)
    matrix_service = ceil_div(rhs_program_bytes, WEIGHT_PORT) + matrix_issues
    backing_service = ceil_div(cold_bytes, BACKING_PORT)
    write_service = ceil_div(state_bytes, RESULT_PORT)
    shared_port = history_service + write_service if layout == "shared" else max(history_service, write_service)
    return dict(feasible=True, required_packets=count, available_packets=packets,
                partial_bytes=state_bytes, net_shared_saved=count * RAW_BYTES - state_bytes,
                matrix_issues=matrix_issues, weight_program_bytes=rhs_program_bytes,
                cold_rhs_bytes_lower=cold_bytes,
                optimistic_lead=max(shared_port, matrix_service, backing_service),
                history_service=history_service, matrix_service=matrix_service,
                cold_backing_service=backing_service, result_write_service=write_service)


def backing_control(deficit):
    """Spill a static prefix and pay for later reload, at bounded scratch."""
    count = ceil_div(deficit, RAW_BYTES)
    local = count * ceil_div(RAW_BYTES, HISTORY_PORT)
    backing = count * ceil_div(RAW_BYTES, BACKING_PORT)
    return dict(packets=count, preparation_serial=local + backing,
                subsequent_reload_serial=local + backing, backing_bytes=count * RAW_BYTES)


def grouped_receiver(panels, packets, read_ticks, reload_ticks=0):
    """Minimize serialized operand reads and FP32 feedback in a static menu."""
    # A singleton panel can complete the K loop in the sole core context.
    # A larger group reads each operand packet once and saves its partial
    # state between packets. The constant RHS programming and arithmetic
    # are identical across partitions and left outside this comparison.
    feedback_per_panel = ceil_div(2 * (packets - 1) * RAW_PARTIAL, RESULT_PORT)
    best = [(0, ())]
    for count in range(1, panels + 1):
        choices = []
        for width in range(1, count + 1):
            feedback = feedback_per_panel * width if width > 1 else 0
            before, groups = best[count - width]
            choices.append((before + read_ticks + reload_ticks + feedback, groups + (width,)))
        best.append(min(choices, key=lambda row: (row[0], len(row[1]))))
    service, groups = best[-1]
    direct = len(groups) * read_ticks
    reload_total = len(groups) * reload_ticks
    return dict(service=service - reload_total, groups=groups, operand_ticks=direct,
                feedback_ticks=service - direct - reload_total, late_reload=reload_total)


def delayed_plans(raw, packed, panels, packets):
    result = []
    spill = backing_control(DEFICIT)
    for mode in ("wide", "narrow"):
        ordinary_read = packets * getattr(raw, mode) + int(mode == "narrow")
        # Give each group the same staged reload opportunity. In the
        # winning one-group control, a spilled packet is reloaded once.
        schedule = grouped_receiver(panels, packets, ordinary_read,
                                    reload_ticks=spill["subsequent_reload_serial"])
        result.append(dict(mode=mode, placement="spill", preparation=spill["preparation_serial"],
                           **schedule))
        for kind, selection in packed.items():
            ready = selection["source_order"]
            if ready:
                result.append(dict(mode=mode, placement=kind, preparation=ready["preparation"],
                                   **grouped_receiver(
                                       panels, packets, ready["late_" + mode])))
    return result


def evaluate(call, packets, panels):
    raw, available = options(packets, HISTORY_PORT, "two_slot")
    budget = 2 * len(packets) * RAW_BYTES + SLOTS + METADATA - DEFICIT
    packed = {}
    for kind in ("exponent", "prefix", "either"):
        allowed = ("raw", kind) if kind != "either" else ("raw", "exponent", "prefix")
        frontier = dp(available, raw, frozenset(allowed))
        packed[kind] = dict(
            oracle=optimal(frontier, raw, DEFICIT, "both", len(packets), budget, "two_slot"),
            source_order=online(available, raw, DEFICIT, "both", len(packets), budget,
                                kind, HISTORY_PORT, "two_slot"),
        )
    return dict(operation=call["operation"], step=call["step"], input_shape=call["input_shape"],
                output_shape=call["output_shape"], prefix_packets=len(packets), output_panels=panels,
                history_cut_budget=budget, source_sha256=call["arrays_sha256"],
                packed=packed, spilling=backing_control(DEFICIT),
                delayed=delayed_plans(raw, packed, panels, 2 * len(packets)),
                partials=[dict(request=request, layout=layout, **partial_budget(
                    len(packets), panels, DEFICIT, request, layout))
                          for request in ORDERS for layout in LAYOUTS])


def split_audit(directory):
    """Check that changing the N visit order preserves archived ascending-K sums."""
    report = json.loads(gzip.decompress((directory / "report.json.gz").read_bytes()))
    if report["status"] != "complete":
        raise ValueError("partial arithmetic archive is incomplete")
    wanted = {"self_attention_out", "ffn_last"}
    chosen = []
    for call in report["calls"]:
        if call["operation"] in wanted:
            chosen.append(audit_projection(directory, call))
            wanted.remove(call["operation"])
    if wanted:
        raise ValueError("missing archived projection family")
    return chosen


def audit_projection(directory, call):
    path = directory / call["arrays"]
    if sha256(path.read_bytes()).hexdigest() != call["arrays_sha256"]:
        raise ValueError("partial arithmetic archive changed")
    results = []
    with np.load(path, allow_pickle=False) as data:
        for mode in ("rne", "sr16"):
            partials = data[mode + "_scaled_partials"]
            reference = data[mode + "_partial_fp32"]
            rows, blocks, columns = partials.shape
            if columns % 128 or reference.shape != (rows, columns):
                raise ValueError("unexpected partial archive geometry")
            state = np.zeros_like(reference)
            cuts = (1, blocks // 2, blocks - 1)
            for cut in cuts:
                state.fill(0)
                for k in range(cut):
                    for panel in range(0, columns, 128):
                        section = slice(panel, panel + 128)
                        state[:, section] += partials[:, k, section]
                # Other output panels can issue while this FP32 state is held.
                # Preserve the K order inside each panel while changing N order.
                for panel in range(columns - 128, -1, -128):
                    section = slice(panel, panel + 128)
                    for k in range(cut, blocks):
                        state[:, section] += partials[:, k, section]
                if state.tobytes() != reference.tobytes():
                    raise ValueError("partial continuation changed the archived result")
            results.append(dict(mode=mode, cut_blocks=cuts, checked_values=rows * columns * len(cuts),
                                panels=columns // 128, k_blocks=blocks))
    return dict(operation=call["operation"], source=call["arrays_sha256"], results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--arithmetic", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    profiles = [evaluate(*case) for case in extract_rows(args.capture)]
    if len(profiles) != 6:
        raise ValueError("the six retained projection witnesses changed")
    audit = split_audit(args.arithmetic)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "result.json").write_text(json.dumps(
        dict(status="complete", source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
             capture_report_sha256=sha256((args.capture / "report.json.gz").read_bytes()).hexdigest(),
             deficit_bytes=DEFICIT, history_port=HISTORY_PORT, rhs_port=WEIGHT_PORT,
             backing_port=BACKING_PORT, result_port=RESULT_PORT, argument_cap=ARGUMENT_BYTES,
             cases=profiles, split_audit=audit), indent=2) + "\n")


if __name__ == "__main__":
    main()

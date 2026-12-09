"""Directly separate final-addend normalization orders, with exact rationals."""

import argparse
import ctypes as ct
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from experiment_evidence import source_provenance
from normalization_separator import generate_cases, rounded
import probe_carry_instructions as runtime

ROOT = Path(__file__).resolve().parents[1]


def trunc32(value):
    return rounded(value, 24, "toward_zero")


def half_pair(first, second):
    return int.from_bytes(struct.pack("<ee", float(first), float(second)), "little")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pack-pair", action="store_true",
                        help="Place both final addends in alternating columns of one MMA.")
    args = parser.parse_args()
    destination = args.output.resolve()
    destination.relative_to(ROOT / "results")
    destination.mkdir(parents=True, exist_ok=False)
    provenance = source_provenance(ROOT, (Path(__file__).name, "normalization_separator.py",
                                           "probe_carry_instructions.py", "normalization_separator.cu.in",
                                           "experiment_evidence.py", "array_evidence_audit.py"))
    maximum = Fraction(2047, 1024)
    records = []
    paired_case = next(row for row in generate_cases() if row["k"] == 8)
    for changed in (False, True):
        a = [maximum] * 8
        if changed:
            a[-1] = Fraction(2046, 1024)
        b = [maximum] * 8
        subtotal = sum(x * y for x, y in zip(a, b, strict=True))
        output_unit = Fraction(1, 2 ** 18)
        anchor = 1 + ((-subtotal) % output_unit)
        for offset in ((Fraction(0), Fraction(-1, 2 ** 21)) if changed else (Fraction(0),)):
            c = anchor + offset
            assert Fraction(struct.unpack("<f", struct.pack("<f", float(c)))[0]) == c
            full = trunc32(subtotal + c)
            early = trunc32(trunc32(subtotal) + c)
            assert subtotal + c > 32
            assert (full != early) == (changed and offset == 0)
            records.append(dict(changed=changed, a=[str(x) for x in a], b=[str(x) for x in b],
                                c=str(c), subtotal=str(subtotal), full=str(full), early=str(early),
                                c_offset=str(offset), raw_alignment_exponent=0, final_carry_threshold=32))
    assert [row["c"] for row in records[1:]] == paired_case["c"]
    assert [row["full"] for row in records[1:]] == paired_case["target_outputs"]
    if args.pack_pair:
        records = [records[1]]
    for row in records:
        partner = Fraction(paired_case["c"][1] if args.pack_pair else row["c"])
        subtotal = Fraction(row["subtotal"])
        row["partner_c"] = str(partner)
        row["partner_full"] = str(trunc32(subtotal + partner))
        row["partner_early"] = str(trunc32(trunc32(subtotal) + partner))
    cuda = ct.CDLL("libcuda.so.1")
    nvrtc = ct.CDLL(str(runtime.NVRTC))
    bind = runtime.bound
    bind(cuda, "cuInit", [ct.c_uint])(0)
    device = ct.c_int()
    bind(cuda, "cuDeviceGet", [ct.POINTER(ct.c_int), ct.c_int])(ct.byref(device), 0)
    device_name = ct.create_string_buffer(256)
    bind(cuda, "cuDeviceGetName", [ct.c_void_p, ct.c_int, ct.c_int])(device_name, 256, device)
    major, minor = ct.c_int(), ct.c_int()
    attribute = bind(cuda, "cuDeviceGetAttribute", [ct.POINTER(ct.c_int), ct.c_int, ct.c_int])
    attribute(ct.byref(major), 75, device)
    attribute(ct.byref(minor), 76, device)
    architecture = major.value * 10 + minor.value
    assert architecture >= 80
    driver = ct.c_int()
    bind(cuda, "cuDriverGetVersion", [ct.POINTER(ct.c_int)])(ct.byref(driver))
    nv_major, nv_minor = ct.c_int(), ct.c_int()
    bind(nvrtc, "nvrtcVersion", [ct.POINTER(ct.c_int), ct.POINTER(ct.c_int)])(ct.byref(nv_major), ct.byref(nv_minor))
    context = ct.c_void_p()
    bind(cuda, "cuCtxCreate_v2", [ct.POINTER(ct.c_void_p), ct.c_uint, ct.c_int])(ct.byref(context), 0, device)
    module, function = ct.c_void_p(), ct.c_void_p()
    allocation = ct.c_uint64()
    outputs = []
    try:
        source = (ROOT / "scripts/normalization_separator.cu.in").read_text()
        ptx, log = runtime.compile_ptx(nvrtc, source, architecture)
        (destination / "probe.ptx").write_bytes(ptx)
        bind(cuda, "cuModuleLoadData", [ct.POINTER(ct.c_void_p), ct.c_void_p])(ct.byref(module), ct.create_string_buffer(ptx))
        bind(cuda, "cuModuleGetFunction", [ct.POINTER(ct.c_void_p), ct.c_void_p, ct.c_char_p])(ct.byref(function), module, b"normalization_probe")
        bind(cuda, "cuMemAlloc_v2", [ct.POINTER(ct.c_uint64), ct.c_size_t])(ct.byref(allocation), 512)
        launch = bind(cuda, "cuLaunchKernel", [ct.c_void_p, ct.c_uint, ct.c_uint, ct.c_uint,
                                                ct.c_uint, ct.c_uint, ct.c_uint, ct.c_uint,
                                                ct.c_void_p, ct.POINTER(ct.c_void_p), ct.c_void_p])
        for row in records:
            a = list(map(Fraction, row["a"]))
            values = (allocation, ct.c_uint(half_pair(a[0], a[1])), ct.c_uint(half_pair(a[6], a[7])),
                      ct.c_uint(half_pair(maximum, maximum)), ct.c_float(float(Fraction(row["c"]))),
                      ct.c_float(float(Fraction(row["partner_c"]))))
            row["packed_full"] = values[1].value
            row["packed_last"] = values[2].value
            row["packed_weight"] = values[3].value
            row["accumulator_bits"] = struct.unpack("<I", struct.pack("<f", values[4].value))[0]
            row["partner_accumulator_bits"] = struct.unpack("<I", struct.pack("<f", values[5].value))[0]
            arguments = (ct.c_void_p * len(values))(*(ct.addressof(value) for value in values))
            launch(function, 1, 1, 1, 32, 1, 1, 0, None, arguments, None)
            bind(cuda, "cuCtxSynchronize", [])()
            result = np.empty(128, dtype=np.float32)
            bind(cuda, "cuMemcpyDtoH_v2", [ct.c_void_p, ct.c_uint64, ct.c_size_t])(result.ctypes.data, allocation, result.nbytes)
            expected = np.tile(np.array([float(Fraction(row["full"])),
                                        float(Fraction(row["partner_full"]))], dtype=np.float32), 64)
            early = np.tile(np.array([float(Fraction(row["early"])),
                                     float(Fraction(row["partner_early"]))], dtype=np.float32), 64)
            row["matches_full"] = bool(np.all(result.view(np.uint32) == expected.view(np.uint32)))
            row["matches_early"] = bool(np.all(result.view(np.uint32) == early.view(np.uint32)))
            row["observed_values"] = np.unique(result).tolist()
            outputs.append(result)
    finally:
        if allocation.value:
            bind(cuda, "cuMemFree_v2", [ct.c_uint64])(allocation)
        if module.value:
            bind(cuda, "cuModuleUnload", [ct.c_void_p])(module)
        bind(cuda, "cuCtxDestroy_v2", [ct.c_void_p])(context)
    np.savez_compressed(destination / "outputs.npz", outputs=np.stack(outputs))
    report = dict(status="complete", records=records, compile_log=log,
                  **provenance, device=device_name.value.decode(), compute_capability=architecture,
                  driver_version=driver.value, nvrtc_version=[nv_major.value, nv_minor.value],
                  kernel_sha256=hashlib.sha256(source.encode()).hexdigest(),
                  packed_pair=args.pack_pair, mma_instructions=len(records),
                  scope="Scalar observation count differs from MMA instruction count; no arbitrary hardware width identification.")
    (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(status="complete", packed_pair=args.pack_pair,
                          mma_instructions=len(records), device=report["device"],
                          matches_full=all(row["matches_full"] for row in records))))


if __name__ == "__main__":
    main()

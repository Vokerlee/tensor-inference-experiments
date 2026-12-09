"""One-warp explicit-MMA probes via installed NVRTC; no models or timing claim."""

import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import struct
import sysconfig

import numpy as np

from experiment_evidence import source_provenance

ROOT = Path(__file__).resolve().parents[1]
NVRTC = Path(sysconfig.get_paths()["purelib"]) / "nvidia/cuda_nvrtc/lib/libnvrtc.so.12"


def bound(library, name, arguments):
    function = getattr(library, name)
    function.argtypes = arguments
    function.restype = ct.c_int

    def checked(*values):
        result = function(*values)
        if result:
            raise RuntimeError(f"{name} returned {result}")
        return result

    return checked


def compile_ptx(library, source, architecture):
    create = bound(library, "nvrtcCreateProgram", [ct.POINTER(ct.c_void_p), ct.c_char_p, ct.c_char_p,
                                                    ct.c_int, ct.c_void_p, ct.c_void_p])
    destroy = bound(library, "nvrtcDestroyProgram", [ct.POINTER(ct.c_void_p)])
    size_log = bound(library, "nvrtcGetProgramLogSize", [ct.c_void_p, ct.POINTER(ct.c_size_t)])
    get_log = bound(library, "nvrtcGetProgramLog", [ct.c_void_p, ct.c_void_p])
    size_ptx = bound(library, "nvrtcGetPTXSize", [ct.c_void_p, ct.POINTER(ct.c_size_t)])
    get_ptx = bound(library, "nvrtcGetPTX", [ct.c_void_p, ct.c_void_p])
    program = ct.c_void_p()
    create(ct.byref(program), source.encode(), b"carry_probe.cu", 0, None, None)
    try:
        options = (ct.c_char_p * 2)(b"--std=c++14", f"--gpu-architecture=compute_{architecture}".encode())
        compile_function = library.nvrtcCompileProgram
        compile_function.argtypes = [ct.c_void_p, ct.c_int, ct.POINTER(ct.c_char_p)]
        compile_function.restype = ct.c_int
        status = compile_function(program, len(options), options)
        length = ct.c_size_t()
        size_log(program, ct.byref(length))
        log = ct.create_string_buffer(length.value)
        get_log(program, log)
        if status:
            raise RuntimeError(f"NVRTC {status}: {log.value.decode()}")
        size_ptx(program, ct.byref(length))
        ptx = ct.create_string_buffer(length.value)
        get_ptx(program, ptx)
        return ptx.raw, log.value.decode()
    finally:
        destroy(ct.byref(program))


def packed(value, kind):
    word = int.from_bytes(struct.pack("<e", value), "little") if kind == "f16" else struct.unpack("<I", struct.pack("<f", value))[0] >> 16
    return word | (word << 16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    destination = args.output.resolve()
    destination.relative_to(ROOT / "results")
    destination.mkdir(parents=True, exist_ok=False)
    provenance = source_provenance(ROOT, (Path(__file__).name, "carry_instruction_probe.cu.in",
                                           "experiment_evidence.py", "array_evidence_audit.py"))
    cuda = ct.CDLL("libcuda.so.1")
    nvrtc = ct.CDLL(str(NVRTC))
    bound(cuda, "cuInit", [ct.c_uint])(0)
    device = ct.c_int()
    bound(cuda, "cuDeviceGet", [ct.POINTER(ct.c_int), ct.c_int])(ct.byref(device), 0)
    device_name = ct.create_string_buffer(256)
    bound(cuda, "cuDeviceGetName", [ct.c_void_p, ct.c_int, ct.c_int])(device_name, 256, device)
    get_attribute = bound(cuda, "cuDeviceGetAttribute", [ct.POINTER(ct.c_int), ct.c_int, ct.c_int])
    major, minor = ct.c_int(), ct.c_int()
    get_attribute(ct.byref(major), 75, device)
    get_attribute(ct.byref(minor), 76, device)
    architecture = major.value * 10 + minor.value
    assert architecture >= 80
    driver = ct.c_int()
    bound(cuda, "cuDriverGetVersion", [ct.POINTER(ct.c_int)])(ct.byref(driver))
    nv_major, nv_minor = ct.c_int(), ct.c_int()
    bound(nvrtc, "nvrtcVersion", [ct.POINTER(ct.c_int), ct.POINTER(ct.c_int)])(ct.byref(nv_major), ct.byref(nv_minor))
    context = ct.c_void_p()
    bound(cuda, "cuCtxCreate_v2", [ct.POINTER(ct.c_void_p), ct.c_uint, ct.c_int])(ct.byref(context), 0, device)
    destroy_context = bound(cuda, "cuCtxDestroy_v2", [ct.c_void_p])
    report = dict(status="running", device=device_name.value.decode(), compute_capability=architecture,
                  driver_version=driver.value, nvrtc_version=[nv_major.value, nv_minor.value], records=[],
                  **provenance)
    outputs = []
    try:
        allocate = bound(cuda, "cuMemAlloc_v2", [ct.POINTER(ct.c_uint64), ct.c_size_t])
        release = bound(cuda, "cuMemFree_v2", [ct.c_uint64])
        load_module = bound(cuda, "cuModuleLoadData", [ct.POINTER(ct.c_void_p), ct.c_void_p])
        unload_module = bound(cuda, "cuModuleUnload", [ct.c_void_p])
        get_function = bound(cuda, "cuModuleGetFunction", [ct.POINTER(ct.c_void_p), ct.c_void_p, ct.c_char_p])
        launch = bound(cuda, "cuLaunchKernel", [ct.c_void_p, ct.c_uint, ct.c_uint, ct.c_uint,
                                                 ct.c_uint, ct.c_uint, ct.c_uint, ct.c_uint,
                                                 ct.c_void_p, ct.POINTER(ct.c_void_p), ct.c_void_p])
        synchronize = bound(cuda, "cuCtxSynchronize", [])
        copy = bound(cuda, "cuMemcpyDtoH_v2", [ct.c_void_p, ct.c_uint64, ct.c_size_t])
        template = (ROOT / "scripts/carry_instruction_probe.cu.in").read_text()
        for kind in ("f16", "bf16"):
            source = template.replace("INPUT", kind)
            ptx, log = compile_ptx(nvrtc, source, architecture)
            (destination / f"probe-{kind}.cu").write_text(source)
            (destination / f"probe-{kind}.ptx").write_bytes(ptx)
            report[kind + "_compile_log"] = log
            module, function = ct.c_void_p(), ct.c_void_p()
            load_module(ct.byref(module), ct.create_string_buffer(ptx))
            allocation = ct.c_uint64()
            try:
                get_function(ct.byref(function), module, b"carry_probe")
                allocate(ct.byref(allocation), 128 * 4)
                for active, magnitude in ((4, 1.75), (8, 1.875), (16, 1.875)):
                    for sign in (-1, 1):
                        for c_sign in (0, -1, 1):
                            activation = ct.c_uint(packed(sign * magnitude, kind))
                            one = ct.c_uint(packed(1., kind))
                            count = ct.c_int(active)
                            accumulator = ct.c_float(c_sign * magnitude)
                            values = (allocation, activation, one, count, accumulator)
                            arguments = (ct.c_void_p * len(values))(*(ct.addressof(value) for value in values))
                            launch(function, 1, 1, 1, 32, 1, 1, 0, None, arguments, None)
                            synchronize()
                            result = np.empty(128, dtype=np.float32)
                            copy(result.ctypes.data, allocation, result.nbytes)
                            expected = np.float32((active * sign + c_sign) * magnitude)
                            np.testing.assert_array_equal(result.view(np.uint32), np.full(128, expected).view(np.uint32))
                            report["records"].append(dict(format=kind, active_products=active, activation=sign * magnitude,
                                                           accumulator=c_sign * magnitude, expected=float(expected),
                                                           packed_activation=activation.value, packed_one=one.value,
                                                           accumulator_bits=struct.unpack("<I", struct.pack("<f", accumulator.value))[0],
                                                           output_index=len(outputs)))
                            outputs.append(result)
            finally:
                if allocation.value:
                    release(allocation)
                unload_module(module)
    finally:
        destroy_context(context)
    path = destination / "outputs.npz"
    np.savez_compressed(path, outputs=np.stack(outputs))
    report.update(status="complete", arrays=path.name, arrays_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  observations="Distinguishes declared fixed-exponent modular-width candidates; does not identify physical carry width or Ampere behavior from this Ada card.")
    (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(status="complete", device=report["device"], records=len(outputs),
                          words=len(outputs) * 128, driver=driver.value, nvrtc=report["nvrtc_version"])))


if __name__ == "__main__":
    main()

"""One-warp dense/sparse numerical substitution test; no performance claim."""

import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path

import numpy as np

from experiment_evidence import source_provenance
from probe_carry_instructions import NVRTC, bound, compile_ptx
from sparse_embedding_cases import base_cases, fixtures, integer_contract_fixtures, output_matrix


ROOT = Path(__file__).resolve().parents[1]


def execute(words, destination, report):
    cuda, nvrtc = ct.CDLL('libcuda.so.1'), ct.CDLL(str(NVRTC))
    bound(cuda, 'cuInit', [ct.c_uint])(0)
    device = ct.c_int()
    bound(cuda, 'cuDeviceGet', [ct.POINTER(ct.c_int), ct.c_int])(ct.byref(device), 0)
    name = ct.create_string_buffer(256)
    bound(cuda, 'cuDeviceGetName', [ct.c_void_p, ct.c_int, ct.c_int])(name, 256, device)
    major, minor = ct.c_int(), ct.c_int()
    attribute = bound(cuda, 'cuDeviceGetAttribute', [ct.POINTER(ct.c_int), ct.c_int, ct.c_int])
    attribute(ct.byref(major), 75, device)
    attribute(ct.byref(minor), 76, device)
    architecture = major.value * 10 + minor.value
    assert architecture >= 80
    driver = ct.c_int()
    bound(cuda, 'cuDriverGetVersion', [ct.POINTER(ct.c_int)])(ct.byref(driver))
    nv_major, nv_minor = ct.c_int(), ct.c_int()
    bound(nvrtc, 'nvrtcVersion', [ct.POINTER(ct.c_int), ct.POINTER(ct.c_int)])(ct.byref(nv_major), ct.byref(nv_minor))
    report.update(device=name.value.decode(), compute_capability=architecture,
                  driver_version=driver.value, nvrtc_version=[nv_major.value, nv_minor.value])
    source = (ROOT / 'scripts/sparse_embedding_probe.cu.in').read_text()
    report['kernel_sha256'] = hashlib.sha256(source.encode()).hexdigest()
    ptx, report['compile_log'] = compile_ptx(nvrtc, source, architecture)
    (destination / 'probe.ptx').write_bytes(ptx)
    context, module, function = ct.c_void_p(), ct.c_void_p(), ct.c_void_p()
    device_input, device_output = ct.c_uint64(), ct.c_uint64()
    outputs = np.empty((len(words), 3, 32, 4), dtype=np.float32)
    assert words.nbytes + outputs.nbytes < 8 * 1024**2
    report['explicit_device_allocation_bytes'] = words.nbytes + outputs.nbytes
    bound(cuda, 'cuCtxCreate_v2', [ct.POINTER(ct.c_void_p), ct.c_uint, ct.c_int])(ct.byref(context), 0, device)
    try:
        bound(cuda, 'cuModuleLoadData', [ct.POINTER(ct.c_void_p), ct.c_void_p])(ct.byref(module), ct.create_string_buffer(ptx))
        bound(cuda, 'cuModuleGetFunction', [ct.POINTER(ct.c_void_p), ct.c_void_p, ct.c_char_p])(ct.byref(function), module, b'sparse_embedding_probe')
        allocate = bound(cuda, 'cuMemAlloc_v2', [ct.POINTER(ct.c_uint64), ct.c_size_t])
        allocate(ct.byref(device_input), words.nbytes)
        allocate(ct.byref(device_output), outputs.nbytes)
        bound(cuda, 'cuMemcpyHtoD_v2', [ct.c_uint64, ct.c_void_p, ct.c_size_t])(device_input, words.ctypes.data, words.nbytes)
        parameters = (ct.c_void_p * 2)(ct.addressof(device_input), ct.addressof(device_output))
        launch = bound(cuda, 'cuLaunchKernel', [ct.c_void_p, ct.c_uint, ct.c_uint, ct.c_uint,
                                                ct.c_uint, ct.c_uint, ct.c_uint, ct.c_uint,
                                                ct.c_void_p, ct.POINTER(ct.c_void_p), ct.c_void_p])
        launch(function, len(words), 1, 1, 32, 1, 1, 0, None, parameters, None)
        bound(cuda, 'cuCtxSynchronize', [])()
        bound(cuda, 'cuMemcpyDtoH_v2', [ct.c_void_p, ct.c_uint64, ct.c_size_t])(outputs.ctypes.data, device_output, outputs.nbytes)
    finally:
        release = bound(cuda, 'cuMemFree_v2', [ct.c_uint64])
        if device_input.value:
            release(device_input)
        if device_output.value:
            release(device_output)
        if module.value:
            bound(cuda, 'cuModuleUnload', [ct.c_void_p])(module)
        bound(cuda, 'cuCtxDestroy_v2', [ct.c_void_p])(context)
    return outputs


def run(destination, *, integer_contract=False):
    destination.mkdir(parents=True, exist_ok=False)
    words, records = integer_contract_fixtures() if integer_contract else fixtures()
    np.savez_compressed(destination / 'inputs.npz', words=words)
    report = dict(status='running', records=records,
                  **source_provenance(ROOT, ('probe_sparse_embedding.py', 'sparse_embedding_cases.py',
                                            'sparse_embedding_probe.cu.in', 'probe_carry_instructions.py',
                                            'experiment_evidence.py', 'array_evidence_audit.py')),
                  scope='finite normal FP16 fixtures, common ordered nonzero products, one FP32 C; numerical evidence only, no timing/energy/model inference')
    try:
        outputs = execute(words, destination, report)
        np.savez_compressed(destination / 'outputs.npz', outputs=outputs)
        expected_integer = [a.astype(np.int32) @ b.astype(np.int32) + c.astype(np.int32)
                            for metadata, a, b, c in base_cases() if metadata['kind'] == 'integer_layout']
        integer_checks = 0
        for index, row in enumerate(records):
            if row['kind'] == 'integer_layout':
                for path in range(3):
                    actual = output_matrix(outputs[index, path])
                    expected = expected_integer[row['index']].astype(np.float32)
                    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
                    integer_checks += actual.size
        report['integer_output_words_checked'] = integer_checks
        witness_checks = 0
        for index, row in enumerate(records):
            if 'expected_path_values' in row:
                for path, number in enumerate(row['expected_path_values']):
                    expected = np.full((32, 4), number, dtype=np.float32)
                    np.testing.assert_array_equal(outputs[index, path].view(np.uint32), expected.view(np.uint32))
                    witness_checks += 128
        report['prespecified_witness_words_checked'] = witness_checks
        raw = outputs.view(np.uint32)
        report['comparisons'] = {
            label: dict(different_cases=int(np.any(raw[:, first] != raw[:, second], axis=(1, 2)).sum()),
                        different_words=int(np.count_nonzero(raw[:, first] != raw[:, second])))
            for label, first, second in (('compact_vs_expanded', 0, 1), ('compact_vs_sparse', 0, 2), ('expanded_vs_sparse', 1, 2))}
        report['by_kind'] = {}
        for kind in sorted({row['kind'] for row in records}):
            selected = np.asarray([row['kind'] == kind for row in records])
            report['by_kind'][kind] = dict(cases=int(selected.sum()),
                                          compact_sparse_mismatches=int(np.any(raw[selected, 0] != raw[selected, 2], axis=(1, 2)).sum()),
                                          expanded_sparse_mismatches=int(np.any(raw[selected, 1] != raw[selected, 2], axis=(1, 2)).sum()))
        report['status'] = 'complete'
    except Exception as error:
        report.update(status='failed', error=repr(error))
        raise
    finally:
        for name in ('inputs.npz', 'outputs.npz', 'probe.ptx'):
            if (destination / name).exists():
                report[name + '_sha256'] = hashlib.sha256((destination / name).read_bytes()).hexdigest()
        (destination / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in ('status', 'device', 'integer_output_words_checked', 'comparisons', 'by_kind')}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--integer-contract', action='store_true')
    arguments = parser.parse_args()
    run(arguments.destination.resolve(), integer_contract=arguments.integer_contract)

"""Retain the frozen directed source/codec/tolerance comparison falsification."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import platform
import subprocess

from directed_packing import (bf16_word, compile_plans, guarded_record, native_case,
                              polynomial, profile, reduction, small_support_range)
from packing_comparison import occurrences

ROOT = Path(__file__).resolve().parents[1]
EPSILONS = [0, 1 / 512, 1 / 256, 1 / 128, 1 / 4]
CODECS = ['symmetric8', 'zero-point8']
FILLERS = ['ones', 'zeros']
FILES = ['scripts/directed_packing.py', 'tests/test_directed_packing.py',
         'scripts/probe_directed_packing.py', 'scripts/audit_directed_packing.py',
         '.github/workflows/directed-packing.yml', 'scripts/research_log_capsule.py',
         'scripts/packing_comparison.py', 'scripts/finite_window_feeder.py',
         'scripts/audit_packing_comparison.py', 'scripts/common_k_precision.py', 'scripts/producer_affine_quant.py']


def save(path, value):
    path.write_text(json.dumps(value, separators=(',', ':')) + '\n')


def key(codec, filler, phases):
    return codec + '/' + filler + '/' + ''.join(map(str, phases))


def matrix_sources():
    x = [[0.0] * 128 for _ in range(16)]
    for row in x:
        row[0], row[4] = 63.5, 1.0
    x[9][1:4] = [1 / 8, 2**-19, 2**-19]
    x = [list(map(bf16_word, row)) for row in x]
    weights, traces, cache, sources = {}, [], {}, []
    for filler in FILLERS:
        w = [[0.0] * 256 for _ in range(128)]
        for k in range(4):
            w[k][0] = 1.0
        for column in range(1, 256):
            w[4][column] = 1.0 if filler == 'ones' else 0.0
        w = [list(map(bf16_word, row)) for row in w]
        weights[filler] = w
        columns = list(map(list, zip(*w, strict=True)))
        for order in ('H', 'L'):
            bindings, output_words, bf16_words = [], [], []
            for row in x:
                for column in columns:
                    identity = (tuple(row), tuple(column), order)
                    if identity not in cache:
                        identifier = len(traces)
                        cache[identity] = identifier
                        traces.append(dict(id=identifier, row_words=row, column_words=column, order=order,
                                           trace=reduction(row, column, order)))
                    identifier = cache[identity]
                    result = traces[identifier]['trace']
                    bindings.append(identifier)
                    output_words.append(result['output_word'])
                    bf16_words.append(result['bf16_word'])
            phases = [int(bf16_words[i * 256] == bf16_word(63.75)) for i in range(16)]
            assert all(bf16_words[i * 256] in (bf16_word(63.5), bf16_word(63.75)) for i in range(16))
            sources.append(dict(id=filler + '/' + order, filler=filler, order=order,
                                bindings=bindings, output_words=output_words, bf16_words=bf16_words, phases=phases))
    return dict(shape=[16, 128, 256], x_words=x, weights=weights, traces=traces, sources=sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    items = occurrences(4, 4, 256, 256)
    selections = ({(0, 3), (2, 1), (3, 1)}, {(1, 2)})
    plans = [[dict(window=i['window'], position=i['position'], merge=(i['window'], i['position']) in selection)
              for i in items] for selection in selections]
    save(output / 'inputs.json', dict(geometry=[4, 4, 256, 256], epsilons=EPSILONS, codecs=CODECS, fillers=FILLERS,
                                     source_variables=[6, 7, 8, 9], record_header='<Bf11x', source_words=[0x427e, 0x427f]))
    save(output / 'geometry.json', dict(occurrences=items, plans=plans, source_count=16))
    native, records, native_index = [], [], {}
    for codec, filler in product(CODECS, FILLERS):
        for size in (1, 2):
            for phases in product((0, 1), repeat=size):
                identifier = key(codec, filler, phases)
                n = native_case(codec, filler, phases)
                native.append(dict(id=identifier, native=n))
                native_index[identifier] = n
                for e, eps in enumerate(EPSILONS):
                    records.append(dict(native=identifier, epsilon=e, record=guarded_record(n, eps)))
    save(output / 'native.json', native)
    save(output / 'records.json', records)
    matrix = matrix_sources()
    save(output / 'matrix.json', matrix)
    comparisons, traces = [], []
    for codec, filler, e in product(CODECS, FILLERS, range(len(EPSILONS))):
        costs = {tuple(n['phases']): guarded_record(n, EPSILONS[e])['bytes']
                 for identifier, n in native_index.items() if identifier.startswith(codec + '/' + filler + '/')}
        compiled = compile_plans(items, plans, costs, 16)
        exact = small_support_range(compiled, 16)
        assert exact is not None and set(exact['support']) <= {6, 7, 8, 9}
        case = f'{codec}/{filler}/{e}'
        comparisons.append(dict(id=case, codec=codec, filler=filler, epsilon=e, compiled=compiled, exact=exact))
        profiles = []
        for bits in product((0, 1), repeat=4):
            phases = [0] * 16
            for i, bit in zip((6, 7, 8, 9), bits, strict=True):
                phases[i] = bit
            profiles.append(('cube/' + ''.join(map(str, bits)), phases))
        profiles.extend(('matrix/' + source['id'], source['phases'])
                        for source in matrix['sources'] if source['filler'] == filler)
        for source, phases in profiles:
            result = profile(items, plans, costs, phases)
            assert result['difference'] == polynomial(compiled, phases)
            traces.append(dict(case=case, source=source, phases=phases, profile=result))
    save(output / 'comparisons.json', comparisons)
    save(output / 'traces.json', traces)
    report = dict(source_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                  python=platform.python_version(), local_cases=len(native), records=len(records),
                  occurrences=len(items), comparisons=len(comparisons), cube_profiles=320, matrix_profiles=40,
                  traces=len(traces), matrix_sources=len(matrix['sources']), unique_reductions=len(matrix['traces']),
                  operand_words=len(matrix['x_words']) * 128 + sum(len(w) * 256 for w in matrix['weights'].values()),
                  source_sha256={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES},
                  not_claimed=['new generic scientific apparatus', 'NumPy/backend conformance', 'native INT MAC',
                               'final-task quality', 'NN prevalence', 'target timing or energy',
                               'optimal reference acquisition', 'simulator speedup', 'positive-tolerance continuation identity'])
    save(output / 'report.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()

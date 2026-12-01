"""Strict complete-array/counter equality across pinned native engine versions.

The archive caller verifies numerical source closure and native references.
Engine and library identities may differ; workload/settings/call ledgers may
not. Equality does not establish hardware arithmetic or chip performance.
"""

import re

from backend_replay import BACKENDS, IDENTITY, settings


def compare(current, reference, current_arrays, reference_arrays):
    if any(current.get(key) != reference.get(key) for key in IDENTITY):
        raise ValueError('engine version replay changed workload identity')
    if settings(current) != settings(reference):
        raise ValueError('engine version replay changed non-engine settings')
    for report in (current, reference):
        if (report.get('status') != 'complete' or report.get('engine', {}).get('dirty', True)
                or not re.fullmatch('[0-9a-f]{40}', report.get('engine', {}).get('commit', ''))
                or not re.fullmatch('[0-9a-f]{64}', report.get('product_library_sha256', ''))
                or any(settings(report)[key] != 'engine' for key in BACKENDS)):
            raise ValueError('complete pinned native engine versions required')
    controls = {case['case']: case for case in reference['cases']}
    if len(controls) != len(reference['cases']):
        raise ValueError('duplicate engine reference case')
    results, seen = [], set()
    for case in current['cases']:
        name = case['case']
        if name in seen or name not in controls:
            raise ValueError('duplicate or unmatched engine version case')
        seen.add(name)
        control = controls[name]
        if (case.get('status') != 'complete' or control.get('status') != 'complete'
                or case.get('weight_preparation') != control.get('weight_preparation')
                or case.get('encoded_history_state') != control.get('encoded_history_state')
                or case['calls'] != control['calls']):
            raise ValueError('engine version changed prepared weights, state or call counters')
        contrasts = []
        for key in ('raw', 'images'):
            a, b = current_arrays[name][key], reference_arrays[name][key]
            if a.shape != b.shape or a.dtype != b.dtype or a.tobytes() != b.tobytes():
                raise ValueError('complete engine version output bytes differ')
            contrasts.append({'array': key, 'shape': list(a.shape), 'bit_identical': True})
        results.append({'case': name, 'arrays': contrasts, 'owned_state': [],
                        'strict_call_ledgers': len(case['calls']),
                        'reference_engine': reference['engine'], 'current_engine': current['engine'],
                        'reference_library_sha256': reference['product_library_sha256'],
                        'current_library_sha256': current['product_library_sha256']})
    if not results:
        raise ValueError('nonempty engine version replay required')
    return results

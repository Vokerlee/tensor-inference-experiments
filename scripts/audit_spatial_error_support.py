"""Price directional information about upstream error at a shared receiver."""

import argparse
from array import array
import gzip
import json
from math import fsum, isclose
from pathlib import Path

from audit_ltx_return_cut import frozen_quality, score
from audit_spatial_precision_credit import DIVISORS, source_vectors
from ltx_banked_lowering_schedule import load_ledger
from ltx_common_mode_gate import NATIVE, read_files
from ltx_inverse_precision_state import read_operator
from ltx_lowering_receiver_comparison import ARCHIVE
from ltx_norm2_lowering_comparison import EPSILON
from ltx_return_codec import CODECS
from spatial_error_support import GROUPS, controls, error_bounds, normalized_error
from spatial_precision_credit import MENU, decide, panel


ADAPTIVE = tuple((k, shared) for k in DIVISORS for shared in (False, True))
POLICIES = (*MENU, *(f'{k}/{"shared" if shared else "local"}' for k, shared in ADAPTIVE))
OBSERVATIONS = ('norm', *(f'radial/{g}' for g in (0, *GROUPS)))


def receiver(channels, source, reference):
    credits = {key: [0]*32 for key in ADAPTIVE}
    signals = [0.] * 32
    traces = {policy: [[] for _ in range(32)] for policy in POLICIES}
    realized = {policy: array('f', [0]) * (32*channels) for policy in POLICIES}
    sizes = dict.fromkeys(POLICIES, 0)
    for segment, positions, vectors in source:
        for pos, uncoded in zip(positions, vectors, strict=True):
            selection = slice(segment*4096 + pos, (segment+1)*4096 + pos, 32)
            mass, estimates, candidates = panel(uncoded)
            signal, outcomes = error_bounds(reference[selection], uncoded, candidates)
            signals[pos] += signal
            names = {mode: mode for mode in MENU}
            for k, shared in ADAPTIVE:
                old = credits[k, shared][pos] if shared else 0
                mode, credit = decide(old, mass, estimates['cover'], k)
                credits[k, shared][pos] = credit
                names[f'{k}/{"shared" if shared else "local"}'] = mode
            for policy, mode in names.items():
                traces[policy][pos].append(outcomes[mode])
                realized[policy][selection] = array('f', candidates[mode])
                sizes[policy] += CODECS[mode] + int(policy not in MENU)

    results = {}
    for policy, positions in traces.items():
        bounds = {obs: [] for obs in (*OBSERVATIONS, 'oracle')}
        lower = {obs: [] for obs in OBSERVATIONS}
        signs = 0
        for x_energy, columns in zip(signals, positions, strict=True):
            q_energy = fsum(x[0] for x in columns)
            signs += int(fsum(x[3] for x in columns) < 0.)
            for obs in OBSERVATIONS:
                lo = fsum(x[1][obs][0] for x in columns)
                hi = fsum(x[1][obs][1] for x in columns)
                lower[obs].append(normalized_error(x_energy, q_energy, lo, channels, EPSILON))
                bounds[obs].append(normalized_error(x_energy, q_energy, hi, channels, EPSILON))
            exact = fsum(x[2] for x in columns)
            bounds['oracle'].append(normalized_error(x_energy, q_energy, exact, channels, EPSILON))
        pre = score(realized[policy], reference, channels)[1]
        result = {key: fsum(values) for key, values in bounds.items()}
        floors = {key: fsum(values) for key, values in lower.items()}
        assert isclose(result['oracle'], pre, rel_tol=1e-8, abs_tol=1e-11)
        assert all(result['oracle'] <= result[obs]+1e-11 for obs in OBSERVATIONS)
        assert all(floor <= result['oracle']+1e-11 for floor in floors.values())
        results[policy] = dict(bounds=result, lower=floors, bytes=sizes[policy], opposite=signs)

    # A separate, favorable baseline observes both exact post-receiver
    # residual norms and discards only their angle.
    upstream = results['fp32']['bounds']['oracle']
    for policy, result in results.items():
        added = score(realized[policy], realized['fp32'], channels)[1]
        result['bounds']['receiver_triangle'] = (upstream**0.5 + added**0.5)**2
        assert result['bounds']['oracle'] <= result['bounds']['receiver_triangle'] + 1e-11
    return results


def targeted(candidates, limit, observation, budget):
    """Diagnostic protocol querying only ambiguous candidates cheaper than fallback."""
    ordered = sorted(candidates, key=lambda mode: candidates[mode]['bytes'])
    fallback = next((mode for mode in ordered if candidates[mode]['bounds'][observation] <= limit), None)
    queries = []
    for mode in ordered:
        if mode == fallback:
            break
        choice = candidates[mode]
        if choice['lower'][observation] > limit:
            continue
        if len(queries) >= budget:
            break
        queries.append(mode)
        # Acquiring the candidate-aligned projection would give this
        # verdict. Here the archived reference supplies the answer.
        if choice['bounds']['oracle'] <= limit:
            return dict(mode=mode, queries=queries)
    return dict(mode=fallback, queries=queries)


def query_controls():
    def case(size, lower, actual, upper):
        return dict(bytes=size, lower={'norm':lower}, bounds={'oracle':actual,'norm':upper})

    candidates = {'failed':case(50, 2, 2, 3), 'ambiguous':case(65, 0, 0, 2),
                  'fallback':case(100, 0, 0, 0)}
    assert targeted(candidates, 1, 'norm', 0) == dict(mode='fallback', queries=[])
    assert targeted(candidates, 1, 'norm', 1) == dict(mode='ambiguous', queries=['ambiguous'])
    candidates['ambiguous']['bounds']['oracle'] = 1.5
    assert targeted(candidates, 1, 'norm', 1) == dict(mode='fallback', queries=['ambiguous'])
    return 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    checks = controls() + query_controls()
    ledger = load_ledger()
    quality = frozen_quality()
    encoded, native = read_files(ARCHIVE), read_files(NATIVE)
    cases = []
    for call in ledger['operators']:
        if not call['layer'].endswith('.conv1.conv'):
            continue
        planes, bias, reference, direct, _ = read_operator(call, encoded, native)
        channels = call['outputs']
        size = 32 * channels
        for region in sorted({0, call['samples'] - 1}):
            want = reference[region*size:(region+1)*size]
            row = quality[call['operator'], region]
            signal = row['reference']['norm2']
            for cut, name in (('direct', 'direct'), ('spatial', 'horizontal32')):
                values = ((segment, positions, kinds[cut])
                          for _, segment, positions, kinds in source_vectors(call, region, planes, bias, direct))
                outcomes = receiver(channels, values, want)
                assert isclose(outcomes['fp32']['bounds']['oracle'], row['errors'][name]['norm2'],
                               rel_tol=1e-8, abs_tol=1e-11)
                trials = {}
                for k in DIVISORS:
                    limit = signal / (k*k)
                    for observation in ('norm', 'radial/0', 'radial/8', 'radial/2'):
                        for budget in (0, 1, 2, len(POLICIES)):
                            trial = targeted(outcomes, limit, observation, budget)
                            if trial['mode'] is not None:
                                assert outcomes[trial['mode']]['bounds']['oracle'] <= limit + 1e-11
                            if budget == len(POLICIES):
                                optimum = min((entry['bytes'] for entry in outcomes.values()
                                               if entry['bounds']['oracle'] <= limit), default=None)
                                mode = trial['mode']
                                assert optimum == (outcomes[mode]['bytes'] if mode is not None else None)
                            trials[f'{k}/{observation}/{budget}'] = trial
                cases.append(dict(operator=call['operator'], region=region, cut=cut, channels=channels,
                                  signal=signal, candidates=outcomes, trials=trials))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(controls=checks, observations=OBSERVATIONS, candidates=POLICIES, cases=cases)
    args.output.write_bytes(gzip.compress(json.dumps(report, allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    main()

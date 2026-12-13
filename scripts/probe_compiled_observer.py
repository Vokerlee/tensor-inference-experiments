"""Frozen compilation and finite-observer test using immutable native evidence."""

import argparse
import base64
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import platform
import struct
import subprocess
import zipfile

from compiled_observer import (ETA, U, arithmetic_guard, compile_certificate, cut_accept,
                               evaluate_service, floor_word, prepare_service, scalar)
from directed_packing import from_bf16, from_word32, word32
from prepared_probability import accumulation_allowance, bf16_fraction, encode, gamma

ROOT = Path(__file__).resolve().parents[1]
OLD = 'reports/statistics/2026-12-13-prepared-probability/evidence.zip'
OLD_SHA = '2c1d82f2861817e563398dcf3e1f174df4c9f55d62a60ed892fee6828e525668'
FILES = ['scripts/compiled_observer.py', 'scripts/probe_compiled_observer.py', 'scripts/audit_compiled_observer.py',
         'tests/test_compiled_observer.py', '.github/workflows/compiled-observer.yml',
         'scripts/research_log_capsule.py', 'scripts/directed_packing.py', 'scripts/prepared_probability.py',
         'scripts/audit_packing_comparison.py', 'scripts/audit_prepared_probability.py', OLD]


def load_old(expected=OLD_SHA):
    assert sha256((ROOT / OLD).read_bytes()).hexdigest() == expected
    with zipfile.ZipFile(ROOT / OLD) as archive:
        return {Path(name).stem: json.loads(archive.read(name)) for name in archive.namelist()}


def unpack(text, width=4):
    raw = base64.b64decode(text, validate=True)
    return list(struct.unpack('<' + ('H' if width == 2 else 'I') * (len(raw) // width), raw))


def save(path, value):
    path.write_text(json.dumps(encode(value), separators=(',', ':')) + '\n')


def direct(compiled, amount, k):
    """Original unsimplified receiver radii with exact BF16 endpoint rounding."""
    if not 1 <= k < compiled['cap']:
        return False
    if compiled['mode'] == 'matched' and amount == 0:
        return True
    s, d, eps = compiled['stored_mass'], compiled['raw_mass'], compiled['eps']
    for row in compiled['coordinates']:
        c, a = row['center'], row['amplitude']
        radius = (row['width'] * min(F(1), amount / s) + 2 * a * eps if compiled['mode'] == 'matched' else
                  k * a * amount / d + abs(c) * (k - 1) + k * s * a * eps / d + k * (s + amount) * a * eps / d)
        if bf16_fraction(c - radius) != row['code'] or bf16_fraction(c + radius) != row['code']:
            return False
    return True


def probe_values(compiled):
    values = {F(1), compiled['cap'], compiled['cap'] + F(1, 100)}
    for piece in compiled['regions']:
        lo, hi, bound = piece['low'], piece['high'], piece['predicate']
        values.add(lo)
        if piece['kind'] == 'open':
            values.add((lo + hi) / 2)
            if 'limit' in bound and lo < bound['limit'] < hi:
                root = bound['limit']
                values.update((root, (lo + root) / 2, (root + hi) / 2))
    return sorted(values)


def amount_at(compiled, k):
    for p in compiled['regions']:
        if p['kind'] == 'point' and k == p['low'] or p['kind'] == 'open' and p['low'] < k < p['high']:
            return p['amount']
    return None


def scalar_controls():
    result = []
    for name, query, anchor, d, theta in (
        ('boundary', [0x3c00] * 128, [0] * 128, F(1), F(1)),
        ('slack', [0x3c00] * 128, [0] * 128, F(1), F(2)),
        ('underflow', [1] + [0] * 127, [0] * 128, F(1, 2), F(0)),
        ('structural-zero-refusal', [0x3c00] * 128, [0] * 128, F(0), F(0)),
        ('overflow', [0x7f7f] * 128, [0xff7f] * 128, F(1), F(1))):
        rho = 512 * ETA / (1 - 10 * U)
        service = dict(anchor=anchor, D=[word32(float(d))] * 128, E=[0] * 128,
                       R0=0, threshold=floor_word((1 - gamma(10)) * theta - rho), closed=True)
        result.append(dict(name=name, query=query, theta=theta, service=service,
                           result=arithmetic_guard(service, query)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    old = load_old()
    assert old['audit']['passed'] and old['report']['source_revision'] == '0be01f9ecd12cdbe6300582a2b34673fa39edcc5'
    qwords = unpack(old['inputs']['queries'], 2)
    queries = [qwords[i:i + 128] for i in range(0, len(qwords), 128)]
    profile, stats = old['profile'], old['statistics']
    epoch = dict(keys=0, values=0, anchor=0, codec=profile['identity'], graph='frozen-two-pass-balanced-fp32-bf16-v1')
    plans, services, probes, rows = {}, {}, {}, []
    for mode in ('raw', 'matched'):
        centers = list(map(scalar, unpack(old['native'][0]['outputs'][mode])))
        for kind in ('exact', 'bucketed'):
            key = mode + '/' + kind
            plan = compile_certificate(profile, centers, stats['value_min'], stats['value_max'], mode, kind == 'bucketed')
            service = prepare_service(plan, queries[0], stats, epoch)
            plans[key], services[key] = plan, service
            checks = []
            for k in probe_values(plan):
                amount = amount_at(plan, k)
                accepted = direct(plan, amount, k) if amount is not None else False
                assert accepted == cut_accept(plan, k)
                checks.append(dict(multiplier=k, amount=amount, accepted=accepted))
            probes[key] = checks
            for i, query in enumerate(queries):
                r = service['r0'] + sum((a * abs(F(from_bf16(q)) - F(from_bf16(q0))) + b * abs(F(from_bf16(q)))
                                      for a, b, q, q0 in zip(service['d'], service['b'], query, queries[0], strict=True)), F(0))
                assert r == F(old['traces'][i]['source_bound']['radius'])
                result = evaluate_service(service, query, epoch)
                rational = bool(old['traces'][i].get('certificates', {}).get(mode, {}).get(kind, {}).get('accepted'))
                if result['accepted']:
                    assert rational and old['native'][i]['stored'][mode] == old['native'][0]['stored'][mode]
                duplicate = query == queries[0]
                policy = duplicate or result['accepted']
                fallback = {} if policy else dict(common=old['cache'][i]['common_work'], model=old['cache'][i]['model_work'][mode])
                rows.append(dict(query=i, predicate=key, exact_source_radius=r, rational_accepted=rational,
                    filter=result, duplicate=duplicate, policy_accepted=policy,
                    policy_work=dict(query_word_comparisons=128, reused_output_bf16_words=128 if policy else 0,
                                     duplicate_epoch_field_comparisons=5 if duplicate else 0),
                    policy_executes_filter=not duplicate,
                    fallback=fallback))
    save(output / 'plans.json', plans)
    save(output / 'services.json', services)
    save(output / 'probes.json', probes)
    save(output / 'rows.json', rows)
    controls = scalar_controls()
    save(output / 'controls.json', controls)
    epoch_controls = []
    for field in ('values', 'codec'):
        altered = dict(epoch)
        altered[field] = 1 if field == 'values' else 'changed-codebook'
        epoch_controls.append(dict(field=field, supplied_epoch=altered,
            result=evaluate_service(services['matched/exact'], queries[2], altered)))
    save(output / 'epochs.json', epoch_controls)
    source = dict(path=OLD, sha256=OLD_SHA, revision=old['report']['source_revision'],
                  reused_members=list(old), full_native_recomputed=False, epoch=epoch,
                  shared_preparation=old['traces'][0]['preparation'],
                  earlier_audit=dict(passed=old['audit']['passed'], source_words=old['audit']['source_words'],
                                     qk_products=old['audit']['qk_products'], pv_products=old['audit']['pv_products']))
    save(output / 'source.json', source)
    report = dict(source_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        python=platform.python_version(), source_sha256={f: sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES},
        predicates=4, rows=len(rows), probe_counts={key: len(value) for key, value in probes.items()},
        filter_accepted={key: [r['query'] for r in rows if r['predicate'] == key and r['filter']['accepted']] for key in plans},
        policy_accepted={key: [r['query'] for r in rows if r['predicate'] == key and r['policy_accepted']] for key in plans},
        compiled_cuts={key: value['cut'] for key, value in plans.items()},
        enabled={key: value['enabled'] for key, value in services.items()},
        scalar_controls={c['name']: dict(stage=c['result']['stage'], accepted=c['result']['accepted']) for c in controls},
        full_anchor_and_source_preparation='paid immutable earlier source ledger; four predicates are alternatives, not four free policies',
        duplicate_policy='epoch and query-word checks first; filter on duplicate rows is diagnostic only and is not executed by the reuse policy',
        source_preparation_scalar_upper=16 * 66560,
        interface=dict(lhs_bytes=256, bf16_K=128, N=128, return_fp32_values=128, return_bytes=512),
        no_observer_static_panel_baseline=True, packet_max_stronger_for_zero_only=True,
        work_scope='declared scalar graph and conservative preparation bounds; heterogeneous operations and verification resources are not device time or energy',
        not_claimed=['new generic scientific apparatus', 'NN prevalence/quality', 'hardware correspondence',
                     'whole-path speed/energy benefit', 'optimal preparation/reference', 'old native arithmetic replayed anew'])
    save(output / 'report.json', report)
    print(json.dumps(encode(report)), flush=True)


if __name__ == '__main__':
    main()

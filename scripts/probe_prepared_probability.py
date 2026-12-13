"""Frozen integrated source, prepared-response and exact-cache falsification."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import platform
import subprocess

from directed_packing import from_bf16, from_word32, word32
from prepared_probability import (Profile, accumulation_allowance, e4m3_book, encode,
                                  gamma, quotient_certificate, source_multiplier)
from prepared_probability_native import (SCALE_WORD, cached_evaluate, evaluate, pack_words,
                                         record_native, source_words)

ROOT = Path(__file__).resolve().parents[1]
FILES = ['scripts/prepared_probability.py', 'scripts/prepared_probability_native.py',
         'scripts/probe_prepared_probability.py', 'scripts/audit_prepared_probability.py',
         'tests/test_prepared_probability.py', '.github/workflows/prepared-probability.yml',
         'scripts/research_log_capsule.py', 'scripts/directed_packing.py', 'scripts/audit_packing_comparison.py']


def save(path, value):
    path.write_text(json.dumps(encode(value), separators=(',', ':')) + '\n')


def lsb(value):
    value = abs(F(value))
    if not value:
        return None
    n = value.numerator
    return (n & -n).bit_length() - value.denominator.bit_length()


def local_cases(book):
    sources = list(book.values) + [F(0), F(1)]
    triples = []
    for i, boundary in enumerate(book.midpoints):
        bits = word32(float(boundary))
        triple = [F(from_word32(bits + delta)) for delta in (-1, 0, 1)]
        sources.extend(triple)
        if i in (0, len(book.midpoints) // 2, len(book.midpoints) - 1):
            triples.extend(triple)
    specifications = [([w], F(1), False) for w in sources]
    specifications += [(triples, F(1), True)]
    specifications += [([b * F(99, 100), b], b, True) for b in book.midpoints[:2]]
    result = []
    for weights, upper, exhaustive in specifications:
        p = Profile(book, weights, upper)
        queries = {F(1), (1 + book.cap) / 2, book.cap, book.cap + F(1, 100)}
        for threshold, _, _, _ in p.events:
            queries.add(threshold)
            if threshold > 1:
                queries.add((1 + threshold) / 2)
            queries.add((threshold + book.cap) / 2)
        rows = []
        for k in sorted(queries):
            found, coarse = p.query(k), p.query(k, bucketed=True)
            row = dict(multiplier=k, result=found, bucketed=coarse)
            if found is not None:
                direct = p.direct(k)
                assert found[0] == direct and coarse[0] >= direct
                row['direct'] = direct
                if exhaustive:
                    pairs = [(book.quantize(w / k), book.quantize(min(upper, w * k))) for w in weights]
                    origin = list(map(book.quantize, weights))
                    sums = [sum((abs(pair[bit] - q) for pair, bit, q in zip(pairs, bits, origin, strict=True)), F(0))
                            for bits in product((0, 1), repeat=len(weights))]
                    assert max(sums) == direct
                    row.update(endpoint_codes=pairs, combination_distances=sums)
            rows.append(row)
        result.append(dict(weights=weights, upper=upper, profile=p.record(), queries=rows))
    return result


def statistics(queries, keys, values, book):
    k = [[F(from_bf16(w)) for w in row] for row in keys]
    v = [[F(from_bf16(w)) for w in row] for row in values]
    maximum = [max(abs(row[h]) for row in k) for h in range(128)]
    ranges = [max(row[h] for row in k) - min(row[h] for row in k) for h in range(128)]
    lows = [min(row[j] for row in v) for j in range(128)]
    highs = [max(row[j] for row in v) for j in range(128)]
    key_lsb = min(lsb(x) for row in k for x in row if x)
    value_lsb = min(lsb(x) for row in v for x in row if x)
    book_lsb = min(lsb(x) for x in book.values if x)
    scale = F(from_word32(SCALE_WORD))
    guards = []
    tiny, largest = F(2) ** -126, F((2**24 - 1) * 2**104)
    for query in queries:
        q = [F(from_bf16(w)) for w in query]
        q_lsb = min(lsb(x) for x in q if x)
        amplitude = sum((abs(x) * a for x, a in zip(q, maximum, strict=True)), F(0))
        quantum = F(2) ** (q_lsb + key_lsb)
        scaled_quantum = quantum * F(2) ** lsb(scale)
        numerator_quantum = F(2) ** (book_lsb + value_lsb)
        numerator_bound = 256 * max(max(abs(x) for x in lows), max(abs(x) for x in highs)) * (1 + gamma(8))
        checks = dict(qk_grid=quantum >= tiny, scaled_grid=scaled_quantum >= tiny,
                      qk_range=amplitude * (1 + gamma(7)) * max(F(1), scale) < largest / 4,
                      numerator_grid=numerator_quantum >= tiny, numerator_range=numerator_bound < largest / 4,
                      division_grid=numerator_quantum / (256 * (1 + gamma(8))) >= tiny)
        guards.append(dict(query_lsb=q_lsb, key_lsb=key_lsb, value_lsb=value_lsb, book_lsb=book_lsb,
                           quantum=quantum, scaled_quantum=scaled_quantum, numerator_quantum=numerator_quantum,
                           numerator_bound=numerator_bound, checks=checks, passed=all(checks.values())))
    return dict(maxabs=maximum, ranges=ranges, value_min=lows, value_max=highs, guards=guards,
                source_entries_visited=8 * 128 + 256 * 128 * 2,
                statistic_reduction_scalar_upper_bound=16 * (8 * 128 + 256 * 128 * 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    queries, keys, values = source_words()
    book = e4m3_book()
    save(output / 'inputs.json', dict(shape=[8, 128, 256, 128], scale_word=SCALE_WORD,
                                     queries=pack_words([w for row in queries for w in row], 2),
                                     keys=pack_words([w for row in keys for w in row], 2),
                                     values=pack_words([w for row in values for w in row], 2),
                                     tree_layout='leaves then successive balanced levels, root last',
                                     normalizers=['raw', 'matched'], array_packets=dict(K=128, N=128, pv_k_packets=2)))
    save(output / 'book.json', dict(values=book.values, owners=book.owners, midpoints=book.midpoints,
                                   cap=book.cap, identity=book.identity, scale=256))
    local = local_cases(book)
    save(output / 'local.json', local)
    stats = statistics(queries, keys, values, book)
    save(output / 'statistics.json', stats)
    native = [evaluate(query, keys, values, book) for query in queries]
    save(output / 'native.json', [record_native(row) for row in native])
    anchor = native[0]
    weights = [F(from_word32(w)) for w in anchor['raw']]
    profile = Profile(book, weights)
    save(output / 'profile.json', profile.record())
    cached = [cached_evaluate(query, queries[0], keys, values, anchor, row, book)
              for query, row in zip(queries, native, strict=True)]
    save(output / 'cache.json', cached)
    traces = []
    q0 = [F(from_bf16(w)) for w in queries[0]]
    for i, query in enumerate(queries):
        q = [F(from_bf16(w)) for w in query]
        bound = source_multiplier(q, q0, stats['maxabs'], stats['ranges'], F(from_word32(SCALE_WORD)))
        bound['normal_guard'] = stats['guards'][i]['passed']
        if not bound['normal_guard']:
            bound['domain'] = False
            bound['multiplier'] = None
        k = bound['multiplier']
        row = dict(query=i, source_bound=bound, duplicate=query == queries[0],
                   preparation=dict(source_statistics=stats['statistic_reduction_scalar_upper_bound'],
                                    global_sort_comparator_calls=profile.comparisons,
                                    coordinate_sort_comparison_upper_bound=2 * len(weights),
                                    profile_codec_lookups=2 * len(weights), event_prefix_additions=len(profile.events),
                                    profile_scalar_operation_upper_bound=256 * len(weights),
                                    bucket_initializations=32, bucket_event_updates=len(profile.events), bucket_prefix_additions=32,
                                    profile_event_upper_bound=2 * len(weights)),
                   query_work_upper=dict(bound_scalar_operations=64 * 128, certificate_scalar_operations_per_model=96 * 128))
        if k is None:
            row['status'] = 'source-domain-abstain'
        else:
            for actual, old in zip(native[i]['raw'], anchor['raw'], strict=True):
                value, original = F(from_word32(actual)), F(from_word32(old))
                assert original / k <= value <= min(F(1), original * k)
            row['packets'] = profile.packet_bounds(k)
            exact, coarse = profile.query(k), profile.query(k, bucketed=True)
            row.update(response=exact, bucketed_response=coarse)
            if exact is None:
                row['status'] = 'profile-cap-abstain'
            else:
                assert profile.direct(k) == exact[0] <= coarse[0]
                certificates = {}
                for mode in ('raw', 'matched'):
                    center = [F(from_word32(w)) for w in anchor['outputs'][mode]]
                    certificates[mode] = {}
                    for label, amount in (('exact', exact[0]), ('bucketed', coarse[0])):
                        c = quotient_certificate(k, amount, weights, profile.codes, center, stats['value_min'], stats['value_max'], mode)
                        if c['accepted']:
                            assert native[i]['stored'][mode] == anchor['stored'][mode]
                        certificates[mode][label] = c
                row.update(status='profile-admitted', certificates=certificates,
                           direct_endpoint_codec_lookups=2 * len(weights))
        traces.append(row)
    save(output / 'traces.json', traces)
    cache_words = sum(sum(map(len, tree)) for tree in anchor['qk'] + anchor['pv'])
    cache_words += sum(len(level) for level in anchor['maxima'])
    cache_words += sum(sum(len(level) for level in t) for t in anchor['denominators'].values())
    cache_words += sum(len(anchor[k]) for k in ('scores', 'shifts', 'raw', 'decoded'))
    report = dict(source_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                  python=platform.python_version(), local_cases=len(local), source_queries=8,
                  scalar_control_queries=sum(len(row['queries']) for row in local),
                  full_native_operand_words=66560, native_cache_serialized_word_bytes=4 * cache_words + 4 * 256 + 2 * 256,
                  cache_byte_scope='serialized FP32 heaps/vectors/outputs and BF16 outputs; excludes shared inputs, addresses and Python objects',
                  prepared_memory=dict(anchor_weight_scalars=256, anchor_code_scalars=256, anchor_output_scalars_per_model=128,
                                       key_statistic_scalars=256, value_statistic_scalars=256,
                                       event_records=len(profile.events), prefix_scalars=len(profile.events) + 1,
                                       bucket_prefix_scalars=32, packet_max_scalars=2),
                  controls=dict(direct_endpoint_codec_lookups_per_query=512,
                                packet_max_codec_lookups_per_query=4, packet_max_comparisons_preparation=254,
                                static_ungated_numerical_observations=0, qk_panels=2, pv_panels=2,
                                ones_column_N129_panels=2, ordinary_N128_panels=1),
                  full_native_work_per_query_per_model=dict(multiply=65536, add=65407, maximum=255,
                       scale_multiply=256, subtract=256, exponential=256, codec=256, divide=128, bf16_cast=128),
                  work_scope='native graph nodes, cache/control accesses and conservative scalar bounds; exact rationals are variable-bit verification arithmetic, not fixed-cost hardware operations; excludes interpreter/allocator costs',
                  nonidentical_queries=6, profile_events=len(profile.events), profile_cap=str(book.cap),
                  domain_abstentions=sum(t['status'] == 'source-domain-abstain' for t in traces),
                  cap_abstentions=sum(t['status'] == 'profile-cap-abstain' for t in traces),
                  accepted={mode: {kind: [t['query'] for t in traces if t.get('certificates', {}).get(mode, {}).get(kind, {}).get('accepted')]
                                   for kind in ('exact', 'bucketed')} for mode in ('raw', 'matched')},
                  source_sha256={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES},
                  not_claimed=['new general scientific apparatus', 'NN prevalence/quality', 'target hardware correspondence',
                               'online attention transfer', 'target cycles/energy', 'simulator/runtime speedup',
                               'nontrivial static-cost certificate benefit', 'optimal source reference'])
    save(output / 'report.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()

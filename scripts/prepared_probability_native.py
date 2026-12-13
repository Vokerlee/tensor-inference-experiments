"""Declared balanced IEEE two-pass attention and an exact static-anchor cache.

This path is a finite reference model, not an accelerator timing model. Full
native heaps and dirty-operation masks can be retained compactly without loss.
"""

import base64
from collections import Counter
from fractions import Fraction as F
import math
import struct

from directed_packing import bf16_word, fp32, from_bf16, from_word32, word32

SCALE_WORD = 0x3db504f3


def pack_words(words, width=4):
    return base64.b64encode(struct.pack('<' + ('I' if width == 4 else 'H') * len(words), *words)).decode()


def unpack_words(encoded, width=4):
    raw = base64.b64decode(encoded, validate=True)
    return list(struct.unpack('<' + ('I' if width == 4 else 'H') * (len(raw) // width), raw))


def mask(indices, length):
    data = bytearray((length + 7) // 8)
    for i in indices:
        data[i // 8] |= 1 << (i % 8)
    return base64.b64encode(data).decode()


def make_tree(leaves, operation='add'):
    if not leaves or len(leaves) & (len(leaves) - 1):
        raise ValueError('Power-of-two native tree required')
    levels = [list(leaves)]
    while len(levels[-1]) > 1:
        previous = levels[-1]
        if operation == 'add':
            following = [word32(fp32(from_word32(a) + from_word32(b))) for a, b in zip(previous[::2], previous[1::2], strict=True)]
        else:
            following = [a if from_word32(a) >= from_word32(b) else b for a, b in zip(previous[::2], previous[1::2], strict=True)]
        levels.append(following)
    return levels


def flat(tree):
    return [word for level in tree for word in level]


def update_tree(anchor, changes, operation, work):
    overlay, dirty, changed = {}, set(), set()
    offsets, offset = [], 0
    for level in anchor:
        offsets.append(offset)
        offset += len(level)
    for i, word in changes.items():
        dirty.add(i)
        overlay[i] = word
        work['cache_leaf_writes'] += 1
        work['cache_reads'] += 1
        work['cache_comparisons'] += 1
        if word != anchor[0][i]:
            changed.add(i)
    for level in range(1, len(anchor)):
        parents = sorted({i // 2 for i in changed})
        changed = set()
        for i in parents:
            positions = [offsets[level - 1] + 2 * i, offsets[level - 1] + 2 * i + 1]
            a, b = [overlay.get(p, anchor[level - 1][p - offsets[level - 1]]) for p in positions]
            word = (word32(fp32(from_word32(a) + from_word32(b))) if operation == 'add' else
                    (a if from_word32(a) >= from_word32(b) else b))
            address = offsets[level] + i
            work['add' if operation == 'add' else 'maximum'] += 1
            work['cache_reads'] += 3
            work['cache_comparisons'] += 1
            work['cache_node_writes'] += 1
            overlay[address] = word
            dirty.add(address)
            if word != anchor[level][i]:
                changed.add(i)
    root = overlay.get(offset - 1, anchor[-1][0])
    return root, dict(mask=mask(dirty, offset), updated_nodes=len(dirty)), overlay


def source_words():
    q0 = [bf16_word((-1 if h % 2 else 1) * (32 + (7 * h) % 17) / 512) for h in range(128)]
    queries = [q0, q0.copy()]
    for selected in ([0], list(range(0, 128, 16)), list(range(0, 128, 4)), list(range(128))):
        q = q0.copy()
        for h in selected:
            q[h] += -1 if q[h] & 0x8000 else 1
        queries.append(q)
    queries.extend([[bf16_word(2 * from_bf16(x)) for x in q0], [x ^ 0x8000 for x in q0]])
    keys = [[bf16_word(((17 * t + 13 * h + (t * h) % 19) % 65 - 32) / 16) for h in range(128)] for t in range(256)]
    values = [[bf16_word(8 + ((11 * t + 7 * j + (t * j) % 13) % 17 - 8) / 32) for j in range(128)] for t in range(256)]
    return queries, keys, values


def evaluate(query, keys, values, book):
    q = list(map(from_bf16, query))
    k = [list(map(from_bf16, row)) for row in keys]
    v = [list(map(from_bf16, row)) for row in values]
    qk = [make_tree([word32(fp32(a * b)) for a, b in zip(q, row, strict=True)]) for row in k]
    scores = [word32(fp32(from_word32(t[-1][0]) * from_word32(SCALE_WORD))) for t in qk]
    maxima = make_tree(scores, 'maximum')
    maximum = from_word32(maxima[-1][0])
    shifts = [word32(fp32(from_word32(s) - maximum)) for s in scores]
    raw = [word32(fp32(math.exp(from_word32(s)))) for s in shifts]
    decoded = [word32(float(book.quantize(F(from_word32(w))))) for w in raw]
    pv = [make_tree([word32(fp32(from_word32(decoded[t]) * v[t][j])) for t in range(256)]) for j in range(128)]
    denominators = {name: make_tree(words) for name, words in (('raw', raw), ('matched', decoded))}
    outputs = {mode: [word32(fp32(from_word32(tree[-1][0]) / from_word32(d[-1][0]))) for tree in pv]
               for mode, d in denominators.items()}
    stored = {mode: [bf16_word(from_word32(w)) for w in words] for mode, words in outputs.items()}
    return dict(qk=qk, scores=scores, maxima=maxima, shifts=shifts, raw=raw, decoded=decoded,
                pv=pv, denominators=denominators, outputs=outputs, stored=stored)


def record_native(record):
    return dict(qk=pack_words([w for t in record['qk'] for w in flat(t)]),
                pv=pack_words([w for t in record['pv'] for w in flat(t)]),
                scores=pack_words(record['scores']), maxima=pack_words(flat(record['maxima'])),
                shifts=pack_words(record['shifts']), raw=pack_words(record['raw']), decoded=pack_words(record['decoded']),
                denominators={m: pack_words(flat(t)) for m, t in record['denominators'].items()},
                outputs={m: pack_words(w) for m, w in record['outputs'].items()}, stored=record['stored'])


def cached_evaluate(query, anchor_query, keys, values, anchor, expected, book):
    changed_query = [h for h in range(128) if query[h] != anchor_query[h]]
    work = Counter(query_word_comparisons=128)
    if not changed_query:
        assert expected['stored'] == anchor['stored']
        return dict(duplicate=True, common_work=dict(work), model_work={m: {} for m in ('raw', 'matched')},
                    qk=[], pv=[], denominator={}, outputs=expected['outputs'])
    def checked(tree, changes, operation, region):
        root, trace, overlay = update_tree(tree, changes, operation, region)
        return root, trace, overlay
    qk_masks, scores, qk_verified = [], anchor['scores'].copy(), 0
    work['cache_vector_copy_words'] += 768
    work['control_comparisons'] += 256 + 256 + 1 + 256
    for t, key in enumerate(keys):
        changes = {h: word32(fp32(from_bf16(query[h]) * from_bf16(key[h]))) for h in changed_query}
        work['multiply'] += len(changes)
        work['operand_reads'] += 2 * len(changes)
        root, trace, overlay = checked(anchor['qk'][t], changes, 'add', work)
        target_flat = flat(expected['qk'][t])
        assert all(target_flat[i] == word for i, word in overlay.items())
        qk_verified += len(overlay)
        if root != anchor['qk'][t][-1][0]:
            scores[t] = word32(fp32(from_word32(root) * from_word32(SCALE_WORD)))
            work['scale_multiply'] += 1
        qk_masks.append(trace)
    assert scores == expected['scores']
    changes = {i: w for i, w in enumerate(scores) if w != anchor['scores'][i]}
    maximum_word, max_trace, overlay = checked(anchor['maxima'], changes, 'maximum', work)
    assert all(flat(expected['maxima'])[i] == word for i, word in overlay.items())
    dirty = list(range(256)) if maximum_word != anchor['maxima'][-1][0] else list(changes)
    raw, decoded = anchor['raw'].copy(), anchor['decoded'].copy()
    for t in dirty:
        shift = fp32(from_word32(scores[t]) - from_word32(maximum_word))
        work['subtract'] += 1
        work['control_comparisons'] += 1
        if word32(shift) == anchor['shifts'][t]:
            continue
        raw[t] = word32(fp32(math.exp(shift)))
        work['exponential'] += 1
        work['control_comparisons'] += 1
        if raw[t] != anchor['raw'][t]:
            decoded[t] = word32(float(book.quantize(F(from_word32(raw[t])))))
            work['codec'] += 1
    assert raw == expected['raw'] and decoded == expected['decoded']
    q_changes = [i for i in range(256) if decoded[i] != anchor['decoded'][i]]
    pv_masks, numerator_roots = [], []
    for j in range(128):
        changes = {t: word32(fp32(from_word32(decoded[t]) * from_bf16(values[t][j]))) for t in q_changes}
        work['multiply'] += len(changes)
        work['operand_reads'] += 2 * len(changes)
        root, trace, overlay = checked(anchor['pv'][j], changes, 'add', work)
        target_flat = flat(expected['pv'][j])
        assert all(target_flat[i] == word for i, word in overlay.items())
        numerator_roots.append(root)
        pv_masks.append(trace)
    model_work, denominator_masks, outputs = {}, {}, {}
    for mode, words in (('raw', raw), ('matched', decoded)):
        local = Counter(control_comparisons=256)
        changes = {i: word for i, word in enumerate(words) if word != anchor[mode if mode == 'raw' else 'decoded'][i]}
        denominator, trace, overlay = checked(anchor['denominators'][mode], changes, 'add', local)
        assert all(flat(expected['denominators'][mode])[i] == word for i, word in overlay.items())
        outputs[mode] = []
        for j, root in enumerate(numerator_roots):
            local['control_comparisons'] += 1 + (root == anchor['pv'][j][-1][0])
            if root != anchor['pv'][j][-1][0] or denominator != anchor['denominators'][mode][-1][0]:
                word = word32(fp32(from_word32(root) / from_word32(denominator)))
                local['divide'] += 1
                local['control_comparisons'] += 1
                if word != anchor['outputs'][mode][j]:
                    local['bf16_cast'] += 1
            else:
                word = anchor['outputs'][mode][j]
            outputs[mode].append(word)
        assert outputs[mode] == expected['outputs'][mode]
        denominator_masks[mode], model_work[mode] = trace, dict(local)
    return dict(duplicate=False, common_work=dict(work), model_work=model_work, qk=qk_masks,
                pv=pv_masks, maximum=max_trace, denominator=denominator_masks,
                exponent_indices=dirty, code_changes=q_changes, outputs=outputs,
                qk_overlay_words_verified=qk_verified)

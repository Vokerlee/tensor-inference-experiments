"""Preserve the frozen finite receiving-context experiment, including controls."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from lossless_source_cache import frames
from receiver_contexts import (
    FORMATS, PRECISIONS, Cache, Refused, T, common_actions, decode_label,
    evaluate, label, native_value, nearest_grid, observations, power,
    prepare, read, round_odd, round_word, trace,
)


ROOT = Path(__file__).resolve().parents[1]
BINDINGS = [
    'scripts/receiver_contexts.py', 'scripts/probe_receiver_contexts.py',
    'scripts/audit_receiver_contexts.py', 'tests/test_receiver_contexts.py',
    '.github/workflows/receiver-contexts.yml', 'scripts/research_log_capsule.py',
    'scripts/lossless_source_cache.py', 'scripts/finite_native_cache.py',
    'scripts/floating_observations.py', 'scripts/safe_retargeting.py',
    'scripts/scalar_witnesses.py',
]


def encoded(value):
    word = round_word(value, 8)
    if native_value(word, 8) != value:
        raise ValueError('the fixed source must be exact BF16')
    return word


def row(value):
    return [0, encoded(value)] + [0] * 126


def biases(value, precision):
    return [round_word(F(57344), precision), round_word(value, precision)] + [0] * 126


def source_values(precision):
    delta = power(-4 - precision)
    positives = [power(-133), power(-126), delta / 2, delta,
                 F(127, 128) * delta, F(129, 128) * delta,
                 F(7, 4) * delta, F(3, 4) * delta, F(1), 128 * delta]
    return [F(0)] + [sign * value for value in positives for sign in (1, -1)]


def bias_values(precision):
    center = round_word(T, precision)
    maximum = (254 << (precision - 1)) | ((1 << (precision - 1)) - 1)
    return [F(0), T, -T, native_value(center - 1, precision),
            native_value(center + 1, precision), F(57344), F(-57344), native_value(maximum, precision)]


def json_file(path, value):
    path.write_text(json.dumps(value, separators=(',', ':')) + '\n')


def action_masks(actions):
    return {name: actions[name]['mask'] for name in FORMATS}


def laboratory_control(name, value, gain=F(1), *, alternative='rto', bias=T, precision=8):
    source = row(value)
    cache = prepare(source, precision, source_id=name)
    alternate_source = read(cache, precision, source_id=name, epoch=0)
    alternate_precision = precision
    wide = alternative == 'wide-bias'
    if alternative in ('nearest', 'coarser'):
        delta = power(-4 - precision)
        changed = (nearest_grid(value, delta / 2) if alternative == 'nearest'
                   else round_odd(value, delta))
        alternate_source = row(changed)
    if alternative == 'wrong-receiver':
        precision, alternate_precision = 24, 8
        alternate_source = source
    if alternative == 'fused':
        alternate_source = source
    original_bias = biases(bias, 24 if wide else precision)
    alternate_bias = biases(bias, 24 if wide else alternate_precision)
    original = trace(source, precision, gain, original_bias, wide_bias=wide)
    if alternative == 'fused':
        represented_trace = dict(products=None, outputs=[round_word(native_value(w, 8) * gain + native_value(b, 24), 24)
                                                       for w, b in zip(source, alternate_bias)])
    else:
        represented_trace = trace(alternate_source, alternate_precision, gain, alternate_bias, wide_bias=wide)
    refused = None
    if alternative not in ('nearest', 'coarser'):
        try:
            evaluate(cache, precision, gain, original_bias, source_id=name, epoch=0)
            refused = False
        except Refused:
            refused = True
    return dict(name=name, alternative=alternative, source=source,
                alternate_source=list(alternate_source), original_precision=precision,
                alternate_precision=alternate_precision, gain=[gain.numerator, gain.denominator],
                original_bias=original_bias, alternate_bias=alternate_bias,
                original=original, represented=represented_trace, safe_runtime_refused=refused,
                original_actions=common_actions(original['outputs'], precision),
                represented_actions=common_actions(represented_trace['outputs'], alternate_precision, force_stars=True))


def controls():
    delta = power(-12)
    x = 129 * power(-38)
    return [
        laboratory_control('nearest', F(129, 128) * delta, alternative='nearest'),
        laboratory_control('above-gain', F(127, 128) * delta, F(2)),
        laboratory_control('nonpot-gain', F(7, 4) * delta, F(5, 8)),
        laboratory_control('wide-bias', F(7, 8) * delta, alternative='wide-bias', bias=T + delta / 4),
        laboratory_control('wrong-receiver', power(-13), alternative='wrong-receiver'),
        laboratory_control('coarser-left', F(127, 128) * delta, alternative='coarser'),
        laboratory_control('coarser-right', F(129, 128) * delta, alternative='coarser'),
        laboratory_control('normal-fma', x, 1 - power(-24), alternative='fused',
                           bias=-(x - power(-54)), precision=24),
    ]


def collect(directory, protocol):
    directory.mkdir(parents=True, exist_ok=False)
    report = dict(status='building', protocol_sha256=protocol,
                  source_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                  source_files={path: sha256((ROOT / path).read_bytes()).hexdigest() for path in BINDINGS},
                  target_kernel_invoked=False, target_cycles=None, target_energy=None)
    json_file(directory / 'report.json', report)
    try:
        images = {precision: set() for precision in PRECISIONS}
        with (directory / 'source-map.jsonl').open('w') as stream:
            for source in list(range(0x3F81)) + [word | 0x8000 for word in range(1, 0x3F81)]:
                record = [source]
                for precision in PRECISIONS:
                    index = label(source, precision)
                    representative = decode_label(index, precision)
                    images[precision].add(index)
                    record.extend([index, representative])
                stream.write(json.dumps(record, separators=(',', ':')) + '\n')
        sources = []
        for precision in PRECISIONS:
            for index, value in enumerate(source_values(precision)):
                identity = f'p{precision}-s{index:02d}'
                source = row(value)
                cache = prepare(source, precision, source_id=identity)
                sources.append(dict(id=identity, precision=precision, source=source, epoch=0, frame=cache.frame.hex()))
        json_file(directory / 'sources.json', sources)
        count, changed, last = 0, 0, None
        with (directory / 'trajectories.jsonl').open('w') as stream:
            for source in sources:
                precision = source['precision']
                cache = Cache(source['id'], 0, bytes.fromhex(source['frame']))
                for exponent in (0, -1, -20, -126):
                    for slot, bias in enumerate(bias_values(precision)):
                        gain, bias_words = power(exponent), biases(bias, precision)
                        original = trace(source['source'], precision, gain, bias_words)
                        represented_trace = evaluate(cache, precision, gain, bias_words, source_id=source['id'], epoch=0)
                        original_actions = common_actions(original['outputs'], precision)
                        represented_actions = common_actions(represented_trace['outputs'], precision, force_stars=True)
                        last = dict(id=count, source_id=source['id'], precision=precision,
                                    gain_exponent=exponent, bias_slot=slot, biases=bias_words,
                                    original=original, represented=represented_trace,
                                    original_actions=original_actions, represented_actions=represented_actions)
                        stream.write(json.dumps(last, separators=(',', ':')) + '\n')
                        stream.flush()
                        assert observations(original['outputs'], precision) == observations(represented_trace['outputs'], precision)
                        assert action_masks(original_actions) == action_masks(represented_actions)
                        changed += sum(left != right for left, right in zip(original['outputs'], represented_trace['outputs']))
                        count += 1
        json_file(directory / 'controls.json', controls())
        wire = []
        examples = [('zero', [0] * 128), ('signs', [0x3F80, 0xBF80] * 64),
                    ('dispersed', [((251 * i) % 0x3F81) | ((i & 1) << 15) for i in range(128)])]
        for name, source in examples:
            options = frames(source)
            wire.append(dict(name=name, source=source, exact_frames=[data.hex() for data in options],
                             selected_exact=min(range(3), key=lambda mode: (len(options[mode]), mode)),
                             rto_frames={str(p): prepare(source, p, source_id=name).frame.hex() for p in PRECISIONS},
                             bounded_lossless_payload_bytes=240, identity_epoch_descriptors_external=True))
        json_file(directory / 'wire-controls.json', wire)
        assert count == 1344 and {p: len(values) for p, values in images.items()} == {8: 1793, 24: 5889}
        report.update(status='complete', source_words=32513, source_rows=len(sources),
                      trajectories=count, action_queries=count * 2 * 2 * 255,
                      native_output_word_changes=changed, image_states={str(p): len(v) for p, v in images.items()},
                      control_traces=8, wire_examples=3)
    except Exception as error:
        report.update(status='failed', error=repr(error))
        raise
    finally:
        json_file(directory / 'report.json', report)
    print(json.dumps(report, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--protocol-sha256', required=True)
    args = parser.parse_args()
    if len(args.protocol_sha256) != 64:
        parser.error('the frozen protocol SHA256 is required')
    collect(args.output, args.protocol_sha256)


if __name__ == '__main__':
    main()

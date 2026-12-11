"""Independent receiving-word, dyadic-bound and scalar-decision replay.

Does not import the numerical producer, native scalar or receiving modules.
Shared IEEE NumPy primitives remain part of the trusted arithmetic model.
"""

import argparse
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np

from audit_full_operator_geometry import load_tensor, prepare


ROOT = Path(__file__).resolve().parents[1]


def parent(name):
    directory = ROOT / 'reports/statistics' / name
    manifest = json.loads((directory / 'manifest.json').read_text())
    raw = (directory / 'evidence.zip').read_bytes()
    assert sha256(raw).hexdigest() == manifest['capsule_sha256']
    archive = zipfile.ZipFile(io.BytesIO(raw))
    assert set(archive.namelist()) == set(manifest['members'])
    assert all(sha256(archive.read(k)).hexdigest() == v for k, v in manifest['members'].items())
    return manifest, archive


def fraction(x):
    return F.from_float(float(x))


def exact_squared(values):
    """Integer superaccumulator for exact squared norms of binary floats."""
    parts = [float(v).as_integer_ratio() for v in np.asarray(values).flat if v]
    if not parts:
        return F(0)
    shift = max(d.bit_length() - 1 for _, d in parts)
    return F(sum((n << (shift - (d.bit_length() - 1))) ** 2 for n, d in parts), 1 << (2 * shift))


def encode(value, up=True):
    result = np.float32(float(value))
    if (fraction(result) < value if up else fraction(result) > value):
        result = np.nextafter(result, np.float32(math.inf if up else -math.inf))
    return result


def gamma(n):
    return F(n, 2 ** 24 - n)


class Replay:
    def __init__(self):
        self.work = Counter()

    def primitive(self, op, x, y=None, up=True):
        x = np.float32(x)
        y = None if y is None else np.float32(y)
        self.work[op] += 1
        if op == 'add':
            value, zero = x + y, x == y == 0
        elif op == 'mul':
            value, zero = x * y, x == 0 or y == 0
        elif op == 'div':
            value, zero = x / y, x == 0
        else:
            assert op == 'sqrt'
            value, zero = np.sqrt(x, dtype=np.float32), x == 0
        if zero:
            return np.float32(0)
        self.work['ulp_step'] += 1
        return np.nextafter(np.float32(value), np.float32(math.inf if up else -math.inf))

    def norm(self, values):
        a = np.asarray(values, dtype=np.float32).reshape(-1)
        size = len(a)
        level = np.square(a)
        # A complete zero-padded tree is a different reduction interpreter
        # from the producer's pair-and-carry tree, with identical real edges.
        size2 = 1 << (size - 1).bit_length()
        level = np.pad(level, (0, size2 - size))
        while len(level) > 1:
            level = level.reshape(-1, 2).sum(axis=1, dtype=np.float32)
        self.work.update(mul=size, add=size - 1, norm_input_read_bytes=4 * size)
        traffic, length = size, size
        while length > 1:
            length = (length + 1) // 2
            traffic += length
        self.work.update(reduction_scratch_read_bytes=4 * traffic,
                         reduction_scratch_write_bytes=4 * traffic)
        depth = 1 + (size - 1).bit_length()
        lower = self.primitive('sqrt', self.primitive('div', level[0], encode(1 + gamma(depth)), up=False), up=False)
        upper = self.primitive('sqrt', self.primitive('div', level[0], encode(1 - gamma(depth), False)))
        truth = exact_squared(a)
        assert fraction(lower) ** 2 <= truth <= fraction(upper) ** 2
        return lower, upper


def words(a):
    return np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)


def compare_words(a, b):
    np.testing.assert_array_equal(words(a), words(b))
    return a.size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--transient-cache', type=Path, required=True)
    args = parser.parse_args()
    path = args.directory / 'report.json'
    report = json.loads(path.read_text())
    assert report['status'] == 'complete' and len(report['cases']) == 8
    im, iz = parent('2026-12-11-full-output-inputs')
    dm, dz = parent('2026-12-11-exact-residual-observation')
    direct = json.loads(dz.read('report.json'))
    comparisons, decision_count, kernel_enclosures, static_values = 0, 0, 0, 0
    cache, measured_cases = {}, []
    for spec, result, old in zip(im['cases'], report['cases'], direct['cases'], strict=True):
        index, wi = spec['index'], spec['weight_index']
        assert index == result['index'] == old['index']
        raw = np.load(io.BytesIO(iz.read(spec['source'])), allow_pickle=False)
        # Independently reproduce BF16 RNE from FP32 bits.
        bits = raw.astype(np.float32).view(np.uint32)
        source = (((bits + np.uint32(32767) + ((bits >> 16) & 1)) >> 16) << 16).view(np.float32)
        if wi not in cache:
            ws = im['weight_selection']['cases'][wi]
            original = load_tensor(args.transient_cache, ws, report['parameters']['cases'][wi], 'weight')
            cache[wi] = prepare(original.reshape(original.shape[0], -1))
        weight, we = cache[wi]
        stat = args.directory / result['statistics']
        assert sha256(stat.read_bytes()).hexdigest() == result['statistics_sha256']
        with np.load(stat, allow_pickle=False) as archive:
            a = {name: archive[name] for name in archive.files}
        m, k, n = result['shape']
        assert source.shape == (m, k) and weight.shape == (n, k)
        high, low = np.zeros((m, n), dtype=np.float32), np.zeros((m, n), dtype=np.float32)
        q = np.empty_like(source)
        steps = []
        for g, first in enumerate(range(0, k, 256)):
            x = source[:, first:first + 256]
            maximum = np.max(np.abs(x), axis=1)
            e = np.array([math.ceil(math.log2(float(v) / 127)) if v else 0 for v in maximum], dtype=np.int32)
            xc = np.rint(np.ldexp(x.astype(float), -e[:, None])).astype(np.int64)
            wc = np.ldexp(weight[:, first:first + 256], -we[g]).astype(np.int64)
            q[:, first:first + 256] = np.ldexp(xc.astype(np.float32), e[:, None])
            low += np.ldexp((xc @ wc.T).astype(np.float32), e[:, None] + we[g])
            steps.append(e)
        for first in range(0, k, 128):
            products = source[:, first:first + 128].T[:, :, None] * weight[:, first:first + 128].astype(np.float32).T[:, None, :]
            high += np.add.accumulate(products, axis=0, dtype=np.float32)[-1]
        comparisons += compare_words(high, a['high_output']) + compare_words(low, a['low_output'])
        assert result['retained_quantizer_matches_exactly']
        assert result['native_candidate_identity'] == dict(dtype=q.dtype.str, shape=list(q.shape),
            sha256=sha256(np.ascontiguousarray(q).tobytes()).hexdigest())
        # Exact integer full-product oracle on a shared dyadic lattice.
        nonzero = np.abs(source[source != 0])
        qx = int(np.frexp(nonzero)[1].min()) - 8 if len(nonzero) else 0
        qw = min(we)
        xi = np.ldexp(source.astype(float), -qx).astype(np.int64)
        qi = np.ldexp(q.astype(float), -qx).astype(np.int64)
        wi_codes = np.ldexp(weight, -qw).astype(np.int64)
        assert int(np.abs(xi).max(initial=0)) * int(np.abs(wi_codes).max(initial=0)) * k < 2 ** 62
        assert int(np.abs(qi).max(initial=0)) * int(np.abs(wi_codes).max(initial=0)) * k < 2 ** 62
        truths = (xi @ wi_codes.T, qi @ wi_codes.T)
        errors, output_units = [], []
        for output, truth in zip((high, low), truths, strict=True):
            units = np.ldexp(output.astype(float), -qx - qw)
            assert np.max(np.abs(units)) < 2 ** 53
            integers = units.astype(np.int64)
            np.testing.assert_array_equal(integers.astype(float), units)
            output_units.append(integers)
            differences = integers - truth
            errors.append(F(sum(int(v) ** 2 for v in differences.flat)) * F(2) ** (2 * (qx + qw)))
        bridge = result['receiving_bridge']
        assert errors[0] <= fraction(bridge['high']) ** 2 and errors[1] <= fraction(bridge['low']) ** 2
        # Native HIGH and LOW are binary32 dyadics, so both full error and
        # reference norms are exact offline quantities rather than FP64 GEMMs.
        native_difference = output_units[1] - output_units[0]
        native_error2 = F(sum(int(v) ** 2 for v in native_difference.flat)) * F(2) ** (2 * (qx + qw))
        reference2 = exact_squared(high)
        violations = []
        for b, tolerance in enumerate(report['budgets']):
            inaccurate = native_error2 > F(tolerance) ** 2 * reference2
            violations.append([int(np.count_nonzero(a['accepted'][scope, b])) if inaccurate else 0
                               for scope in range(2)])
        measured_cases.append(dict(index=index,
            high_kernel_error_squared=[str(errors[0].numerator), str(errors[0].denominator)],
            low_kernel_error_squared=[str(errors[1].numerator), str(errors[1].denominator)],
            native_low_high_error_squared=[str(native_error2.numerator), str(native_error2.denominator)],
            native_high_norm_squared=[str(reference2.numerator), str(reference2.denominator)],
            empirical_inaccurate_admissions_by_budget_scope=violations,
            scope='Sixteen retained banks; no native RNG or distributional failure-rate validation'))
        kernel_enclosures += 2
        common, sums = Replay(), []
        for position, width, values in ((0, 128, source), (1, 256, q)):
            total = np.float32(0)
            for block, first in enumerate(range(0, k, width)):
                bounds = common.norm(values[:, first:first + width])
                compare_words(np.array(bounds), np.array(bridge['source_norm_bounds'][position][block]))
                metadata = bridge['weight_norm_up'][str(width)][block]
                codes = np.ldexp(weight[:, first:first + width], -we[first // 256]).astype(np.int64)
                truth = F(int(np.square(codes).sum())) * F(2) ** (2 * we[first // 256])
                assert fraction(metadata) ** 2 >= truth
                static_values += 1
                common.work['weight_norm_metadata_read_bytes'] += 4
                total = common.primitive('add', total, common.primitive('mul', bounds[1], metadata))
            sums.append(total)
        gh, gm = gamma(128), gamma(math.ceil(k / 128))
        rh = common.primitive('mul', encode(gh + gm + gh * gm), sums[0])
        rl = common.primitive('mul', encode(gamma(math.ceil(k / 256))), sums[1])
        kernel = common.primitive('add', rh, rl)
        compare_words(np.array([rh, rl, kernel]), np.array([bridge['high'], bridge['low'], a['kernel_radius']]))
        zlo, zhi = common.norm(low)
        compare_words(np.array([zlo, zhi]), a['low_norm_bounds'])
        assert dict(common.work) == result['common_work']
        old_npz = dz.read(old['statistics'])
        assert sha256(old_npz).hexdigest() == old['statistics_sha256']
        with np.load(io.BytesIO(old_npz), allow_pickle=False) as ar:
            observations = ar['direct_error_observations'][0].copy()
        for scope, table in enumerate(result['tables']):
            j, s, r, denominator = (table[t] for t in ('j', 'count', 'resolution', 'risk_denominator'))
            assert table['enabled'] and fraction(table['lower_sum']) == F(3 * j, r)
            # Independent Fraction construction retains the full exact tail.
            def passing(at):
                width = s * r
                return F(width, 3 * at) ** at * F(2 * width, 3 * (width - at)) ** (width - at) <= F(1, denominator) ** r
            assert passing(j) and not passing(j + 1)
            assert denominator == 100 * (1 if scope == 0 else result['union_groups'])
        for bank in range(16):
            observer = Replay()
            rows = np.zeros(m, dtype=np.float32)
            for row in range(m):
                total = np.float32(0)
                for block, e in enumerate(steps):
                    scalar = np.ldexp(np.float32(.5), int(e[row]) + we[block])
                    meta = min(256, k - 256 * block) * int(a['observation_digit_maxima'][bank, block])
                    observer.work['observation_metadata_read_bytes'] += 4
                    total = observer.primitive('add', total, observer.primitive('mul', scalar, encode(F(meta))))
                rows[row] = observer.primitive('mul', encode(gamma(128 + 2 * math.ceil(k / 128))), total)
            _, normup = observer.norm(rows)
            root = np.float32(math.sqrt(63))
            if fraction(root) ** 2 < 63:
                root = np.nextafter(root, np.float32(math.inf))
            allowance = observer.primitive('mul', normup, root)
            compare_words(rows, a['observation_row_bounds'][bank])
            compare_words(np.array([allowance]), a['observation_radius'][bank:bank + 1])
            exact = old['rational_direct_allowances'][0][1][bank]
            assert fraction(allowance) ** 2 >= 63 * F(int(exact[0]), int(exact[1]))
            assert dict(observer.work) == result['bank_work'][bank]
            for scope, table in enumerate(result['tables']):
                for b, tolerance in enumerate(report['budgets']):
                    scalar = Replay()
                    _, upper = scalar.norm(observations[bank])
                    total = scalar.primitive('add', upper, allowance)
                    sq = scalar.primitive('mul', total, total)
                    lhs = scalar.primitive('add', scalar.primitive('sqrt', scalar.primitive('div', sq, table['lower_sum'])), kernel)
                    eps = F(tolerance)
                    rhs = scalar.primitive('mul', encode(eps / (1 + eps), False), zlo, up=False)
                    scalar.work['compare'] += 1
                    assert bool(lhs <= rhs and rhs > 0) == bool(a['accepted'][scope, b, bank])
                    compare_words(np.array([lhs, rhs]), np.array([a['gate_lhs'][scope, b, bank], a['gate_rhs'][scope, b, bank]]))
                    assert dict(scalar.work) == result['gate_work'][bank][scope][b]
                    count = common.work + observer.work + scalar.work
                    assert sum(count[k] for k in ('add', 'mul', 'div', 'sqrt', 'ulp_step', 'compare')) == a['scalar_primitive_operations'][scope, b, bank]
                    decision_count += 1
        # Resource formulas are reconstructed independently from dimensions.
        kh, kl, panels = math.ceil(k / 128), math.ceil(k / 256), math.ceil(n / 128)
        groups = (result['full_rows'] or m) // m
        bh, bl, bank_bytes = 2 * kh * panels * 128 ** 2, 2 * kl * 256 * panels * 128, 2 * kh * 128 ** 2
        for variant in range(6):
            row, pack, visits, paid = ((True, 1, 1, False), (True, 1, 1, True),
                (False, 1, 1, True), (False, 2, 2, True), (False, 2, 1, True), (True, 2, 2, True))[variant]
            prep = (pack * 63 * panels * kh if row else k * panels) / (visits * (result['full_rows'] or m) * kh * panels)
            extra = (bh if row else 2 * panels * 128 ** 2) / (visits * groups) if paid else 0
            base = kl / kh + 1 / panels + prep
            enabled = base < 1
            assert enabled == bool(a['enabled'][variant])
            expected = np.where(a['accepted'], base, 1 + base) if enabled else np.ones(a['accepted'].shape)
            np.testing.assert_allclose(expected, a['issue_cost'][variant], rtol=0, atol=2e-16)
            low_price = (np.where(a['accepted'], bl - bh, bl) + bank_bytes) / groups
            high_price = np.full(a['accepted'].shape, (bl + bank_bytes) / groups) if groups > 1 else low_price
            expected_program = np.stack((low_price, high_price), axis=-1) + extra if enabled else np.zeros(a['accepted'].shape + (2,))
            np.testing.assert_array_equal(expected_program, a['extra_program_bytes'][variant])
            np.testing.assert_array_equal(a['served_low'][variant], a['accepted'] & enabled)
    iz.close(); dz.close()
    audit = dict(status='passed', receiving_output_words=comparisons,
        exact_kernel_frobenius_enclosures=kernel_enclosures, static_norm_descriptors=static_values,
        native_decisions_replayed=decision_count, complete_scalar_work_replayed=True,
        exact_measured_cases=measured_cases,
        report_sha256=sha256(path.read_bytes()).hexdigest(),
        source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        limitation='Declared IEEE NumPy arithmetic; no custom-device, iid PRNG, final task, energy or complete schedule proof')
    (args.directory / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit), flush=True)


if __name__ == '__main__':
    main()

"""Boundary ownership, whole-predicate compilation and finite-guard contracts."""

from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from compiled_observer import arithmetic_guard, compile_certificate, cut_accept
from directed_packing import bf16_word, word32
from prepared_probability import Codebook, Profile


class CompiledObserverTests(unittest.TestCase):
    def compiled(self, owner=True, mode='matched', center=F(1), bucketed=False, low=0, high=1):
        profile = Profile(Codebook([0, 1, 2], [owner, False]), [F(1)]).record()
        return compile_certificate(profile, [center], [low], [high], mode, bucketed)

    def test_closed_event(self):
        c = self.compiled()
        self.assertEqual(c['cut'], dict(empty=False, value=F(2), closed=True))
        self.assertTrue(cut_accept(c, 2))
        self.assertFalse(cut_accept(c, F(2001, 1000)))

    def test_open_event(self):
        c = self.compiled(owner=False)
        self.assertEqual(c['cut'], dict(empty=False, value=F(2), closed=False))
        self.assertFalse(cut_accept(c, 2))

    def test_raw_interior_cut(self):
        c = self.compiled(mode='raw')
        row = c['coordinates'][0]
        self.assertEqual(c['cut']['value'], (1 + row['margin']) / row['beta'])
        self.assertTrue(cut_accept(c, c['cut']['value']))
        odd = self.compiled(mode='raw', center=F(129, 128))
        self.assertFalse(odd['cut']['closed'])

    def test_empty_raw(self):
        c = self.compiled(mode='raw', center=F(257, 256))
        self.assertTrue(c['cut']['empty'])
        self.assertFalse(cut_accept(c, 1))

    def test_exact_codes_override(self):
        c = self.compiled(center=F(257, 256))
        self.assertTrue(cut_accept(c, 1))
        self.assertTrue(cut_accept(c, 2))
        self.assertFalse(cut_accept(c, F(5, 2)))

    def test_domain_and_identity(self):
        c = self.compiled(center=8, low=8, high=8)
        self.assertEqual(c['cut']['value'], 3)
        self.assertFalse(cut_accept(c, 3))
        self.assertFalse(cut_accept(c, F(999, 1000)))
        profile = Profile(Codebook([0, 1, 2], [True, False]), [F(1)]).record()
        self.assertEqual(c['identity'], profile['identity'])

    def test_bucket_is_no_stronger(self):
        fine, coarse = self.compiled(), self.compiled(bucketed=True)
        self.assertEqual(fine['cut']['value'], coarse['cut']['value'])
        self.assertTrue(fine['cut']['closed'])
        self.assertFalse(coarse['cut']['closed'])

    def test_finite_boundary_and_overflow(self):
        s = dict(anchor=[0] * 128, D=[word32(1)] * 128, E=[0] * 128,
                 R0=0, threshold=word32(1), closed=True)
        q = [bf16_word(F(1, 128))] * 128
        self.assertTrue(arithmetic_guard(s, q)['accepted'])
        s['closed'] = False
        self.assertFalse(arithmetic_guard(s, q)['accepted'])
        s['anchor'] = [0xff7f] * 128
        result = arithmetic_guard(s, [0x7f7f] * 128)
        self.assertEqual(result['stage'], 'difference-nonfinite')
        self.assertFalse(result['accepted'])


if __name__ == '__main__':
    unittest.main()

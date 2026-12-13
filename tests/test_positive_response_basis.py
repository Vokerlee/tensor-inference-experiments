"""Eight contracts of the frozen positive-response/native-certificate gate."""

from fractions import Fraction
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from directed_packing import from_bf16, word32
from future_rescale_carrier import encode_word
from positive_response_basis import (QUANTUM, compile_basis, exact_response,
                                     make_book, positive_coefficients, positive_decoder,
                                     power_of_two)
from positive_response_native import (bf16_code, certify, feature_metadata,
                                      prepare_mass)
from prepared_probability import e4m3_book
from response_basis_circuits import copy_sums, weighted_sums
from response_capsule_io import decode_json, encode_json, pack_shapes, unpack_shapes
from response_word_trace import (MIN_SUBNORMAL, TreeArchive, WordTrace,
                                 gamma_constant, native, scalar)


class PositiveResponseContracts(unittest.TestCase):
    def test_book_and_source_bindings(self):
        cap, full = make_book("cap1"), make_book("finite-sat")
        self.assertEqual(cap.values, e4m3_book().values)
        self.assertEqual(cap.owners, e4m3_book().owners)
        self.assertEqual((len(cap.values), len(full.values)), (121, 127))
        self.assertEqual((cap.values[-1], full.values[-1]), (1, Fraction(7, 4)))
        self.assertEqual(full.values[:121], cap.values)
        self.assertEqual(cap.quantize(QUANTUM / 2), 0)
        self.assertEqual(full.quantize(3 * QUANTUM / 2), 2 * QUANTUM)
        for ceiling in (1, 2):
            compiled = compile_basis(ceiling, "cap1")
            for code, word in enumerate(compiled["representatives"]):
                self.assertEqual(encode_word(word << 16, ceiling), code)

    def test_endpoints_and_tie_flags(self):
        decoder = positive_decoder()
        points = [Fraction(0), QUANTUM / 2, 3 * QUANTUM / 2, 15 * QUANTUM / 2,
                  Fraction(31, 32), Fraction(1)]
        points += [QUANTUM / 2 + sign * QUANTUM / 256 for sign in (-1, 1)]
        for mode in ("cap1", "finite-sat"):
            book = make_book(mode)
            for source in points:
                coefficients, description = positive_coefficients(source, book)
                self.assertLessEqual(description["copies"], 9)
                for request, row in enumerate(decoder):
                    result = sum((a * b for a, b in zip(coefficients, row, strict=True)), Fraction(0))
                    self.assertEqual(result, book.quantize(source * power_of_two(-request)))

    def test_complete_positive_factorization(self):
        for ceiling in (1, 2):
            for mode in ("cap1", "finite-sat"):
                compiled, book = compile_basis(ceiling, mode), make_book(mode)
                self.assertEqual(compiled["feature_count"], 35 if ceiling == 1 else 36)
                for code, word in enumerate(compiled["representatives"]):
                    source = Fraction(from_bf16(word))
                    self.assertTrue(all(value >= 0 for value in compiled["features"][code]))
                    self.assertLessEqual(compiled["descriptions"][code]["copies"], 9)
                    for request in range(compiled["requests"] + 2):
                        self.assertEqual(exact_response(compiled, code, request),
                                         book.quantize(source * power_of_two(-request)))

    def test_initial_headroom_and_book_change(self):
        cap, full = compile_basis(2, "cap1"), compile_basis(2, "finite-sat")
        source = Fraction(171, 128)
        code = encode_word(word32(float(source)), 2)
        self.assertNotEqual(cap["features"][code][0], full["features"][code][0])
        self.assertEqual(cap["features"][code][1:], full["features"][code][1:])
        self.assertEqual(cap["decoder"], full["decoder"])
        for request in range(1, 19):
            self.assertEqual(exact_response(cap, code, request), exact_response(full, code, request))

    def test_native_copy_scaling_and_zero(self):
        storage = dict(words=[0x80000000] * 4096 + [1],
                       scalar_instructions=[["mul", 1, 0x3f000000, 0], ["endpoint", 0, 1, -1, 0x80000002]],
                       runs=[[0x3f800000, 1], [0, 4096]] * 256)
        storage["rows"] = [[1, 2, 3, 4, 5, 6, 7, 8]] * 4096
        storage["records"] = [dict(low=1, high=2, accepted=False, operation_ids=list(range(10))) for _ in range(64)]
        self.assertEqual(decode_json(unpack_shapes(pack_shapes(encode_json(storage)))), storage)
        archive = TreeArchive()
        sums = copy_sums(archive, [[word32(0.5)], [word32(-0.25)]], [2, 1])
        self.assertEqual((sums["count"], sums["depth"]), (3, 2))
        self.assertEqual(scalar(sums["roots"][0]), Fraction(3, 4))
        tiny = weighted_sums(archive, [[0x00010000], [0x80010000]], [QUANTUM, QUANTUM])
        products = archive.products[tiny["columns"][0]["product"]]
        self.assertEqual(archive.arrays[products["output"]]["runs"], [[0, 1], [0x80000000, 1]])
        trace = WordTrace()
        self.assertEqual(trace.up("mul", MIN_SUBNORMAL, word32(0.5)), MIN_SUBNORMAL)
        self.assertEqual(trace.up("mul", 0, word32(1.0)), 0)
        self.assertEqual(native("add", 0x80000000, 0x80000000), 0x80000000)
        self.assertEqual(gamma_constant(0), 0)

    def test_mass_conversion_and_overflow(self):
        mass = prepare_mass([Fraction(2**24 + 1, 2**17)], "unit", "epoch")
        self.assertEqual(mass["residual_integer"], 1)
        self.assertGreater(mass["delta"], 0)
        self.assertEqual(prepare_mass([QUANTUM], "unit", "epoch")["delta"], 0)
        with self.assertRaises(ValueError):
            prepare_mass([Fraction(2**32 - 1, 2**17), QUANTUM], "unit", "epoch")
        with self.assertRaises(ValueError):
            prepare_mass([-QUANTUM], "unit", "epoch")
        with self.assertRaises(ValueError):
            prepare_mass([QUANTUM / 2], "unit", "epoch")

    def test_bf16_cell_admission_and_tie_ownership(self):
        mass = prepare_mass([QUANTUM], "unit", "epoch")
        metadata = feature_metadata(mass, [(word32(float(QUANTUM)), 1, 0)], 0)
        result = certify(word32(2**-30), word32(1.0), mass, metadata,
                         book="unit", epoch="epoch", range_epoch="epoch")
        self.assertTrue(result["accepted"])
        self.assertEqual(result["code"], bf16_code(word32(2**-13)))
        self.assertEqual(bf16_code(0x3f808000), 0x3f80)
        self.assertEqual(bf16_code(0x3f808001), 0x3f81)
        zero = certify(0, 0, mass, metadata, book="unit", epoch="epoch", range_epoch="epoch")
        self.assertTrue(zero["accepted"])
        self.assertEqual(zero["code"], 0)

    def test_metadata_epochs_and_domain_refusals(self):
        mass = prepare_mass([QUANTUM], "unit", "epoch")
        metadata = feature_metadata(mass, [(word32(float(QUANTUM)), 1, 0)], 0)
        for overrides, reason in [({"book": "other"}, "book-mismatch"),
                                  ({"epoch": "old"}, "source-or-range-epoch-mismatch"),
                                  ({"range_epoch": "old"}, "source-or-range-epoch-mismatch")]:
            context = dict(book="unit", epoch="epoch", range_epoch="epoch")
            context.update(overrides)
            self.assertEqual(certify(0, word32(1.0), mass, metadata, **context)["reason"], reason)
        empty_mass = prepare_mass([], "unit", "epoch")
        empty_meta = feature_metadata(empty_mass, [], 0)
        self.assertEqual(certify(0, 0, empty_mass, empty_meta, book="unit", epoch="epoch",
                                 range_epoch="epoch")["reason"], "zero-mass")
        with self.assertRaises(ValueError):
            compile_basis(True, "cap1")
        with self.assertRaises(ValueError):
            positive_coefficients(Fraction(2), make_book("cap1"))
        with self.assertRaises(ValueError):
            make_book("undeclared")
        with self.assertRaises(ValueError):
            native("mul", word32(2.0), 0x7f7fffff)


if __name__ == "__main__":
    unittest.main()

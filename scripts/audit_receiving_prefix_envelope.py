"""Independent exact-grid replay of the fixed prepared-profile pilot.

No producer, quantizer, envelope or upward-codec implementation is imported.
NumPy is used for containers and bounded integer operations. Floating values
only seed scalar encodings, which are corrected and checked against integers.
"""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import struct

import numpy as np


INF = 0x7F800000
INPUT_PATH = "reports/statistics/2026-12-01-shared-source-adaptive/decoder-inputs-holdout-20261123/inputs.npz"
INPUT_SHA = "f6c6997829c3afb520c1ee9d7bd9e3e08039208bf5da16c24574e38364bf11a2"
POSITIONS = ((0, 0), (0, 31), (15, 15), (31, 31))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer149(word):
    require(type(word) is int and 0 <= word < INF, "invalid positive finite FP32 word")
    exponent, fraction = divmod(word, 1 << 23)
    return fraction if not exponent else (fraction + (1 << 23)) * 2**(exponent - 1)


def at_least(word, integer, exponent):
    if word == INF:
        return True
    decoded = integer149(word)
    power = exponent + 149
    return decoded >= integer << power if power >= 0 else decoded << -power >= integer


def ceiling(integer, exponent):
    require(type(integer) is int and integer >= 0, "negative exact target")
    if not integer:
        return 0
    estimate = math.ldexp(float(integer), exponent)
    try:
        word = struct.unpack("<I", struct.pack("<f", estimate))[0]
    except OverflowError:
        word = INF
    while not at_least(word, integer, exponent):
        word += 1
    while word and at_least(word - 1, integer, exponent):
        word -= 1
    return word


def root_ceiling(integer, exponent):
    estimate = math.sqrt(math.ldexp(float(integer), exponent))
    try:
        word = struct.unpack("<I", struct.pack("<f", estimate))[0]
    except OverflowError:
        word = INF
    def covers(candidate):
        if candidate == INF:
            return True
        square = integer149(candidate)**2
        shift = exponent + 298
        return square >= integer << shift if shift >= 0 else square << -shift >= integer
    while not covers(word):
        word += 1
    while word and covers(word - 1):
        word -= 1
    return word


def product(left, right):
    if not left or not right:
        return 0
    if left == INF or right == INF:
        return INF
    return ceiling(integer149(left) * integer149(right), -298)


def addition(left, right):
    if left == INF or right == INF:
        return INF
    return ceiling(integer149(left) + integer149(right), -149)


def components(words):
    words = np.asarray(words, dtype=np.uint32)
    field = (words >> 23).astype(np.int32)
    mantissa = (words & 0x7FFFFF).astype(np.uint64)
    return np.where(field > 0, mantissa | np.uint64(1 << 23), mantissa), np.where(field > 0, field - 150, -149)


def pack_integer_arrays(mantissa, exponent):
    """Upward integer-bit rounding, with no producer FP64 product conversion."""
    mantissa, exponent = np.broadcast_arrays(mantissa, exponent)
    _, length = np.frexp(mantissa.astype(np.float64))  # Integers are at most 49 bits.
    discarded = np.maximum.reduce((length - 24, -149 - exponent, np.zeros_like(length)))
    shift = np.minimum(discarded, 63).astype(np.uint64)
    quotient = mantissa >> shift
    mask = (np.uint64(1) << shift) - np.uint64(1)
    quotient += (mantissa & mask) != 0
    quotient = np.where(discarded > 63, mantissa != 0, quotient).astype(np.uint64)
    # The rounded result is exactly representable in FP32 or is infinity.
    exact = np.ldexp(quotient.astype(np.float64), exponent + discarded)
    with np.errstate(over="ignore", under="ignore"):
        return exact.astype(np.float32).view(np.uint32)


def products(left, right):
    a, ea = components(left)
    b, eb = components(right)
    return pack_integer_arrays(a * b, ea + eb)


def additions(left, right):
    a, ea = components(left)
    b, eb = components(right)
    gap = np.abs(ea - eb)
    low = np.minimum(ea, eb)
    # At exponent gaps >24, a positive smaller operand takes the upward sum
    # to the next word. Smaller gaps fit in an exact <=49-bit integer sum.
    sa = np.minimum(ea - low, 24).astype(np.uint64)
    sb = np.minimum(eb - low, 24).astype(np.uint64)
    ordinary = pack_integer_arrays((a << sa) + (b << sb), low)
    exceptional = np.maximum(left, right) + ((a > 0) & (b > 0)).astype(np.uint32)
    return np.where(gap > 24, exceptional, ordinary).astype(np.uint32)


def reduce_tree(words):
    while words.shape[-1] > 1:
        words = additions(words[..., 0::2], words[..., 1::2])
    return words[..., 0]


def independent_statistics(residual):
    result = np.empty((4, 32, 32, 3, 3), dtype=np.uint32)
    for part in range(3):
        row = residual[..., 128 * part:128 * (part + 1)]
        row = np.pad(row, [(0, 0)] * 3 + [(0, 128 - row.shape[-1])])
        targets = np.abs(row)
        rounded = targets.astype(np.float32)
        rounded = np.nextafter(rounded, np.float32(np.inf), where=rounded.astype(np.float64) < targets,
                               out=rounded.copy())
        words = rounded.view(np.uint32)
        a = words.max(axis=-1)
        s = reduce_tree(words)
        sq = reduce_tree(products(words, words))
        target = sq.view(np.float32).astype(np.float64)
        roots = np.sqrt(target).astype(np.float32)
        roots = np.nextafter(roots, np.float32(np.inf), where=roots.astype(np.float64)**2 < target,
                             out=roots.copy())
        previous = np.maximum(roots.view(np.uint32), 1) - 1
        require(bool(np.all((target == 0) | (previous.view(np.float32).astype(np.float64)**2 < target))),
                "source root is not the least upper word")
        result[..., part, :] = np.stack((a, s, roots.view(np.uint32)), axis=-1)
    return result


def signed_grid(words):
    flat = [(-1 if word >> 31 else 1) * integer149(int(word & 0x7FFFFFFF)) for word in words.flat]
    shift = min(((abs(value) & -abs(value)).bit_length() - 1 for value in flat if value), default=149)
    return np.array([value // 2**shift for value in flat], dtype=object).reshape(words.shape), shift - 149


def gathered(values):
    # Explicit slice construction, independent of the producer stride view.
    padded = np.empty((4, 32, 34, 34), dtype=object)
    padded.fill(0)
    padded[:, :, 1:33, 1:33] = values
    parts = [padded[:, channel, dy:dy + 32, dx:dx + 32]
             for channel in range(32) for dy in range(3) for dx in range(3)]
    return np.stack(parts, axis=-1)


def encode_source(source, bits):
    exact, exponent = signed_grid(source.view(np.uint32))
    limit = (1 << (bits - 1)) - 1
    output = np.empty_like(exact)
    scales = np.empty((4, 32, 32), dtype=np.int32)
    for image in range(4):
        for y in range(32):
            for x in range(32):
                values = [int(value) for value in exact[image, :, y, x]]
                maximum = max(map(abs, values))
                if maximum:
                    scale = maximum.bit_length() + exponent - (bits - 1)
                    while (limit << max(scale - exponent, 0)) < (maximum << max(exponent - scale, 0)):
                        scale += 1
                    while (limit << max(scale - 1 - exponent, 0)) >= (maximum << max(exponent - scale + 1, 0)):
                        scale -= 1
                else:
                    scale = 0
                scales[image, y, x] = scale
                for channel, value in enumerate(values):
                    shift = scale - exponent
                    if shift <= 0:
                        code = abs(value) << -shift
                    else:
                        code, remainder = divmod(abs(value), 1 << shift)
                        halfway = 1 << (shift - 1)
                        code += remainder > halfway or (remainder == halfway and code % 2 == 1)
                    code = min(code, limit) * (-1 if value < 0 else 1)
                    reconstructed = math.ldexp(code, scale)
                    word = struct.unpack("<I", struct.pack("<f", reconstructed))[0]
                    require((word & 0xFFFF) == 0 and (word & 0x7F800000) != 0x7F800000,
                            "independent reconstruction is not finite BF16")
                    if shift < 0:
                        require(code % (1 << -shift) == 0, "quantized source needs a finer independent grid")
                    output[image, channel, y, x] = value - (code << shift) if shift >= 0 else value - code // (1 << -shift)
    return output, exponent, scales


def vector_metadata(vector, exponent):
    values = list(map(int, vector))
    maximum = max(map(abs, values))
    witness = next(index for index, value in enumerate(values) if abs(value) == maximum)
    canonical = json.dumps({"integers": list(map(str, values)), "exponent": exponent},
                           separators=(",", ":"), sort_keys=True).encode()
    return dict(exponent=exponent, maximum_integer=str(maximum), witness=witness,
                witness_integer=str(values[witness]), vector_sha256=sha256(canonical).hexdigest())


def distribution(values):
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    return dict(count=int(values.size), finite_count=int(finite.size),
                infinite_count=int(np.isinf(values).sum()),
                quantiles=None if not finite.size else {
                    key: float(value) for key, value in zip(("min", "median", "p90", "max"),
                                                           np.quantile(finite, [0, .5, .9, 1]))})


def audit(directory, temporary):
    root = Path(__file__).resolve().parents[1]
    report = json.loads((directory / "report.json").read_text())
    require(report["status"] == "complete", "incomplete producer result")
    require(report["axes"] == ["context", "bits", "input", "y", "x", "Kpart", "Ntile"], "changed axes")
    require(report["bits"] == [4, 8] and report["contexts"] == ["ideal-conv", "ideal-conv-plus-repeat"], "changed contexts")
    require(report["fixed_spot_positions"] == [list(item) for item in POSITIONS], "changed spot positions")
    for name, digest in report["provenance"]["source_sha256"].items():
        require(sha256((root / "scripts" / name).read_bytes()).hexdigest() == digest, "source hash changed")
    require(sha256((directory / "arrays.npz").read_bytes()).hexdigest() == report["arrays_sha256"], "array container changed")
    archive_path = root / INPUT_PATH
    require(sha256(archive_path.read_bytes()).hexdigest() == INPUT_SHA == report["input"]["sha256"], "input changed")
    with np.load(archive_path, allow_pickle=False) as archive:
        source = archive["inputs"]
    require(source.shape == (4, 32, 32, 32) and source.dtype == np.dtype("<f4"), "input layout changed")
    require(bool(np.isfinite(source).all() and not np.any(source.view(np.uint32) & 0xFFFF)), "invalid BF16 input")
    selected = (temporary / "decoder-conv-in.f32").read_bytes()
    require(len(selected) == 1179648 and sha256(selected).hexdigest() == report["weight_source"]["selected_sha256"], "weight slice changed")
    fixed_weight_fields = dict(repository="Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers",
        revision="aa76e7f4f4928f378716b6716a2130fba3caf5b1",
        filename="vae/diffusion_pytorch_model.safetensors", tensor="decoder.conv_in.weight",
        descriptor=dict(dtype="F32", shape=[1024, 32, 3, 3], data_offsets=[4096, 1183744]),
        full_file_bytes=1249044836, full_file_bytes_verified=False,
        full_file_sha_from_lfs_metadata="dfd991d1b54ffabf22745c5885589d8f2a7bc59930d95d92bd741c4fc64454bb",
        ranges=[[0, 7], [8, 43735], [47832, 1227479]], selected_bytes=1179648)
    require(all(report["weight_source"].get(key) == value for key, value in fixed_weight_fields.items()),
            "pinned weight acquisition contract changed")
    original_words = np.frombuffer(selected, dtype="<u4")
    require(bool(np.all((original_words & 0x7F800000) != 0x7F800000)), "nonfinite original weights")
    high, low = original_words >> 16, original_words & 0xFFFF
    high = high + ((low > 0x8000) | ((low == 0x8000) & ((high & 1) != 0)))
    weight_words = (high << 16).reshape(1024, 288).T.copy()
    require(bool(np.all((weight_words & 0x7F800000) != 0x7F800000)), "BF16 weight overflow")
    w, exponent = signed_grid(weight_words)
    if exponent > 0:
        w, exponent = w * 2**exponent, 0
    require(exponent == report["weight_exponent"], "weight grid changed")
    with np.load(directory / "arrays.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    require(set(arrays) == {"phi", "three_norm", "step", "left", "source_statistics", "quantizer_exponents"}, "changed array members")
    for name, value in arrays.items():
        expected_shape = (2, 4, 32, 32, 3, 3) if name == "source_statistics" else (
            (2, 4, 32, 32) if name == "quantizer_exponents" else (2, 2, 4, 32, 32, 3, 8))
        require(value.shape == expected_shape and value.dtype == np.dtype("<i4" if name == "quantizer_exponents" else "<u4"), "array layout changed")
    errors = []
    error_exponents = []
    for bit_index, bits in enumerate((4, 8)):
        integer, error_exponent, scales = encode_source(source, bits)
        require(np.array_equal(scales, arrays["quantizer_exponents"][bit_index]), "POT quantizer changed")
        # Producer may choose a finer common grid because a quantized source
        # contains finer powers; compare exact values, never just grid labels.
        errors.append(gathered(integer))
        error_exponents.append(error_exponent)
        residual = np.ldexp(np.asarray(errors[-1], dtype=np.float64), error_exponent)
        expected = independent_statistics(residual)
        require(np.array_equal(expected, arrays["source_statistics"][bit_index]), "source statistic pipeline changed")
    profile_lookup = {(item["context"], item["part"], item["tile"]): item for item in report["profiles"]}
    require(len(profile_lookup) == len(report["profiles"]) == 48, "incomplete prepared profiles")
    spot_lookup = {(item["context"], item["bits"], item["image"], item["y"], item["x"], item["part"], item["tile"]): item
                   for item in report["spots"]}
    require(len(spot_lookup) == len(report["spots"]) == 1536, "incomplete exact spot checks")
    full_lookup = {(item["context"], item["bits"], item["image"], item["y"], item["x"], item["tile"]): item
                   for item in report["full_reductions"]}
    require(len(full_lookup) == len(report["full_reductions"]) == 512, "incomplete full reductions")
    checked = 0
    ideal_ratios = {(context, bit, part): [] for context in range(2) for bit in range(2) for part in range(3)}
    native_inflation = {key: [] for key in ideal_ratios}
    sample_ratios = {key: [] for key in ideal_ratios}
    zero_sharp = zero_actual = 0
    for context in range(2):
        receiving = w.copy()
        if context:
            for output in range(1024):
                receiving[9 * (output // 32) + 4, output] += 2**-exponent
        full_vectors = {}
        for part in range(3):
            for tile in range(8):
                block = receiving[128 * part:128 * (part + 1), 128 * tile:128 * (tile + 1)]
                full_block = np.empty((128, 128), dtype=object)
                full_block.fill(0)
                full_block[:block.shape[0]] = block
                block = full_block
                columns = [sorted((abs(int(value)) for value in column), reverse=True) for column in block.T.tolist()]
                prefixes = []
                for column in columns:
                    prefix = [0]
                    for value in column:
                        prefix.append(prefix[-1] + value)
                    prefixes.append(prefix)
                ranks = [1, 2, 4, 8, 16, 32, 64, 128]
                f = [max(prefix[rank] for prefix in prefixes) for rank in ranks]
                v = [max(column[rank] for column in columns) if rank < 128 else 0 for rank in ranks]
                fw, vw = [ceiling(value, exponent) for value in f], [ceiling(value, exponent) for value in v]
                norms = [[ceiling(sum(column), exponent), ceiling(column[0], exponent),
                          root_ceiling(sum(value * value for value in column), 2 * exponent)] for column in columns]
                expected_metadata = dict(size=128, exponent=exponent, ranks=ranks,
                    maxima=list(map(str, f)), tails=list(map(str, v)), maximum_words=fw, tail_words=vw, norm_words=norms)
                recorded_metadata = {key: value for key, value in profile_lookup[context, part, tile].items()
                                     if key not in ("context", "part", "tile")}
                require(expected_metadata == recorded_metadata, "prepared profile changed")
                norm_array = np.array(norms, dtype=np.uint32)
                for bit_index, bits in enumerate((4, 8)):
                    stats = arrays["source_statistics"][bit_index, ..., part, :].reshape(-1, 3)
                    norm_bound = np.minimum.reduce([products(stats[:, i, None], norm_array[None, :, i]) for i in range(3)]).max(axis=1)
                    require(np.array_equal(norm_bound.reshape(4, 32, 32), arrays["three_norm"][context, bit_index, ..., part, tile]), "three-norm bound changed")
                    for row, (aw, sw, _) in enumerate(stats):
                        aw, sw = int(aw), int(sw)
                        a = min(integer149(aw), integer149(sw))
                        s = min(integer149(sw), 128 * a)
                        if not a:
                            phi = step = left = 0
                            zero_sharp += 1
                        else:
                            q, r = divmod(s, a)
                            sharp = max(a * prefix[q] + r * (column[q] if q < 128 else 0)
                                        for prefix, column in zip(prefixes, columns))
                            right = next(index for index, rank in enumerate(ranks) if a * rank >= s)
                            lo = right if a * ranks[right] == s else right - 1
                            ideal_step = a * f[right]
                            ideal_left = a * f[lo] + (s - ranks[lo] * a) * v[lo]
                            ideal = min(ideal_step, ideal_left)
                            require(sharp <= ideal and ideal * ideal <= 2 * sharp * sharp, "ideal factor failed")
                            phi = ceiling(sharp, exponent - 149)
                            step = product(min(aw, sw), fw[right])
                            left = addition(product(min(aw, sw), fw[lo]), product(ceiling(s - ranks[lo] * a, -149), vw[lo]))
                            require(min(step, left) >= phi, "native prefix bound is unsound")
                            if sharp:
                                key = context, bit_index, part
                                ideal_ratios[key].append(float(ideal) / float(sharp))
                                native = min(step, left)
                                native_inflation[key].append(math.inf if native == INF else
                                    math.ldexp(float(integer149(native)) / float(ideal), -exponent))
                            else:
                                zero_sharp += 1
                        index = context, bit_index, row // 1024, row // 32 % 32, row % 32, part, tile
                        require((phi, step, left) == tuple(int(arrays[name][index]) for name in ("phi", "step", "left")), "per-row bound changed")
                        checked += 1
                    for image in range(4):
                        for y, x in POSITIONS:
                            error = errors[bit_index][image, y, x, 128 * part:128 * (part + 1)]
                            error = [int(value) for value in error] + [0] * (128 - len(error))
                            # Explicit signed integer contraction; no producer
                            # matmul implementation is reused by this oracle.
                            vector = np.array([sum(int(error[k]) * int(block[k, j]) for k in range(128))
                                               for j in range(128)], dtype=object)
                            key = context, bits, image, y, x, part, tile
                            saved = spot_lookup[key]
                            own_exponent = error_exponents[bit_index] + exponent
                            saved_exponent = saved["exponent"]
                            require(own_exponent >= saved_exponent, "producer grid lost exact source information")
                            metadata = vector_metadata(vector * 2**(own_exponent - saved_exponent), saved_exponent)
                            require(metadata == {key: saved[key] for key in metadata}, "exact dot vector changed")
                            actual = int(metadata["maximum_integer"])
                            array_index = context, bit_index, image, y, x, part, tile
                            require(all(at_least(int(arrays[name][array_index]), actual, saved_exponent)
                                        for name in ("phi", "three_norm", "step", "left")), "bound below sampled actual error")
                            if actual:
                                sample_ratios[context, bit_index, part].append(
                                    math.ldexp(float(integer149(int(arrays["phi"][array_index]))) / float(actual),
                                               -149 - saved_exponent))
                            else:
                                zero_actual += 1
                            sum_key = bits, image, y, x, tile
                            full_vectors[sum_key] = full_vectors.get(sum_key, 0) + vector
                print(json.dumps(dict(audited=checked, context=context, part=part, tile=tile)), flush=True)
        for (bits, image, y, x, tile), vector in full_vectors.items():
            saved = full_lookup[context, bits, image, y, x, tile]
            own_exponent = error_exponents[(0 if bits == 4 else 1)] + exponent
            metadata = vector_metadata(vector * 2**(own_exponent - saved["exponent"]), saved["exponent"])
            require(metadata == {key: saved[key] for key in metadata}, "full reduction vector changed")
    require(checked == report["ideal_checks"] == 393216, "incomplete complete-case audit")
    result = dict(status="complete", per_row_bounds=checked, source_rows=24576,
                  prepared_profiles=48, signed_dot_vectors=1536, full_reduction_vectors=512,
                  producer_imports=False, oracle="exact integers, least-word neighbours and separate uint64 upward arithmetic")
    (directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    summary = dict(interpretation="descriptive operator bounds, not neural quality or energy", groups=[],
                   zero_sharp=zero_sharp, sampled_zero_actual=zero_actual,
                   metadata_payload=dict(prefix_scalars_per_K128_N128=15,
                       prefix_scalar_bytes=60, full_three_norm_bytes=1536,
                       excludes="headers, scales, alignment, preparation, fetching, service and source retention"))
    for (context, bit, part), ratios in ideal_ratios.items():
        phi = arrays["phi"][context, bit, ..., part, :].view(np.float32).astype(np.float64).ravel()
        t3 = arrays["three_norm"][context, bit, ..., part, :].view(np.float32).astype(np.float64).ravel()
        combined_words = np.minimum(arrays["step"][context, bit, ..., part, :], arrays["left"][context, bit, ..., part, :])
        combined = combined_words.view(np.float32).astype(np.float64).ravel()
        positive_phi, positive_t3 = phi > 0, t3 > 0
        stat = arrays["source_statistics"][bit, ..., part, :].view(np.float32).astype(np.float64).reshape(-1, 3)
        positive_source = stat[:, 0] > 0
        summary["groups"].append(dict(context=context, bits=(4, 8)[bit], Kpart=part,
            rows=int(phi.size), zero_phi=int((phi == 0).sum()), zero_T3=int((t3 == 0).sum()),
            prefix_infinite=int(np.isinf(combined).sum()),
            prefix_below_T3=int((combined < t3).sum()), prefix_equal_T3=int((combined == t3).sum()),
            prefix_above_T3=int((combined > t3).sum()),
            ideal_compression_over_sharp=distribution(ratios),
            native_over_ideal=distribution(native_inflation[context, bit, part]),
            prefix_over_sharp_upper_word=distribution(combined[positive_phi] / phi[positive_phi]),
            T3_over_sharp_upper_word=distribution(t3[positive_phi] / phi[positive_phi]),
            prefix_over_T3=distribution(combined[positive_t3] / t3[positive_t3]),
            source_L1_over_max=distribution(stat[positive_source, 1] / stat[positive_source, 0]),
            sampled_sharp_upper_word_over_actual=distribution(sample_ratios[context, bit, part])))
    (directory / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--temporary", type=Path, required=True)
    args = parser.parse_args()
    audit(args.directory, args.temporary)


if __name__ == "__main__":
    main()

"""Logical-state controls for the promised native order-word family.

Reverse input access is an external, paid capability. These routines neither
implement a hardware observer nor measure its physical storage or performance.
"""


def bit(value):
    if type(value) is not int or value not in (0, 1):
        raise ValueError("a source bit must be the integer zero or one")
    return value


def reverse_cut(length, reversed_bits, threshold):
    """Consume externally reversed bits; retain only counters and the cut.

The cut is the last i with length-i+suffixones(i) >= threshold. Read the
entire iterator to validate the promised length, including after finding it.
No reversed copy or source storage is included in this working-state claim.
"""
    if type(length) is not int or length < 0:
        raise ValueError("length must be a nonnegative integer")
    if type(threshold) is not int or threshold < 0:
        raise ValueError("threshold must be a nonnegative integer")
    index, level = length, 0
    cut = length if threshold == 0 else -1
    for value in reversed_bits:
        if index == 0:
            raise ValueError("too many source bits")
        index -= 1
        level += 1 + bit(value)
        if cut == -1 and level >= threshold:
            cut = index
    if index:
        raise ValueError("too few source bits")
    return cut


def pack_forward(bits):
    """Retain the complete forward word: n logical bits, plus a length."""
    length, word = 0, 0
    for value in bits:
        word = (word << 1) | bit(value)
        length += 1
    return length, word


def packed_cut(length, word, threshold):
    if type(length) is not int or length < 0:
        raise ValueError("length must be a nonnegative integer")
    if type(word) is not int or word < 0 or word.bit_length() > length:
        raise ValueError("packed word exceeds its declared source length")
    return reverse_cut(length, ((word >> index) & 1 for index in range(length)),
                       threshold)

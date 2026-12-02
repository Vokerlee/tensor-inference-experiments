"""46-real-product SFC-4 control reconstructed using Hermitian symmetry.

He etal., ICML2024 AppendixA Eq18 reports49 separable or46 Hermitian products.
The paper does not print this flat46 descriptor. This implementation derives
it from C tensor C = C direct-sum C and Gauss complex multiplication, then
checks every exact coefficient. It is not a new convolution algorithm or a
bitwise reproduction of unpublished author code.
"""

import numpy as np

from bilinear_filter_forms import BilinearForms
from symbolic_fourier import sfc4


def sfc4_46():
    original = sfc4()
    b = np.array(original.input, dtype=np.int64)
    g = np.array(original.weight, dtype=np.int64)
    a = np.array(original.output, dtype=np.float64)
    sources, kernels, outputs = [], [], []
    for i in range(7):
        for j in range(7):
            if i in (2, 3, 4) and j in (2, 3, 4):
                continue
            sources.append(np.outer(b[i], b[j]))
            kernels.append(np.outer(g[i], g[j]))
            outputs.append(np.outer(a[:, i], a[:, j]))
    # Central3x3 product block is multiplication in C tensor C. Evaluating
    # the second imaginary unit as +i/-i gives two complex products.
    u, v = b[4], -b[3]
    c, d = g[3], -g[4]
    e, f = a[:, 2], (a[:, 4] - a[:, 3]) / 2
    for sign in (1, -1):
        xr = np.outer(u, u) - sign * np.outer(v, v)
        xi = sign * np.outer(u, v) + np.outer(v, u)
        wr = np.outer(c, c) - sign * np.outer(d, d)
        wi = -sign * np.outer(c, d) - np.outer(d, c)
        yr = (np.outer(e, e) - sign * np.outer(f, f)) / 2
        yi = (np.outer(f, e) + sign * np.outer(e, f)) / 2
        for source, kernel, output in (
            (xr, wr, yr - yi),
            (xi, wi, -yr - yi),
            (xr + xi, wr + wi, yi),
        ):
            sources.append(source)
            kernels.append(kernel)
            outputs.append(output)
    numerator = np.stack(outputs).reshape(46, 16) * 16
    if not np.array_equal(numerator, numerator.astype(np.int64)):
        raise ValueError("exact dyadic output representation changed")
    result = BilinearForms(
        np.stack(sources).reshape(46, 36),
        np.stack(kernels).reshape(46, 9),
        numerator.astype(np.int64),
        16,
    )
    result.verify()
    return result

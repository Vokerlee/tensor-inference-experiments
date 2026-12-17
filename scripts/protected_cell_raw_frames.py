"""Inner real-valued Winograd cell restrictions from unchanged raw frame ranges."""

import numpy as np


def low_high(frame, group_width):
    """Return displacement limits, freezing one location at each extremum."""
    left,right = np.empty_like(frame),np.empty_like(frame)
    for start in range(0,len(frame),group_width):
        end = min(len(frame),start+group_width)
        packet = frame[start:end]
        left[start:end] = np.min(packet)-packet
        right[start:end] = np.max(packet)-packet
        for location in (np.argmin(packet),np.argmax(packet)):
            left[start+location] = right[start+location] = 0.
    return left,right


def restrict(residual, lower, upper, frames, group_width):
    """Keep raw frame 1 fixed and share frame 0's slack between two planes."""
    width = frames.shape[1]
    assert len(residual) == 3*width
    a,b = low_high(frames[0],group_width)
    c,d = low_high(frames[2],group_width)
    e,f = low_high(frames[3],group_width)
    minimum = np.concatenate((-b/2,np.maximum(-b/2,-d),e))
    maximum = np.concatenate((-a/2,np.minimum(-a/2,-c),f))
    return np.maximum(lower,residual+minimum),np.minimum(upper,residual+maximum)


def reconstruct(terms, gauge):
    p0,p1,p2 = terms
    second = gauge+p1
    return np.stack((second+p0,gauge,second,gauge-p2))


def verify(terms, original, group_width):
    width = original.shape[1]
    rebuilt = reconstruct(terms.reshape(3,width),original[1])
    for prior,frame in zip(original,rebuilt,strict=True):
        for start in range(0,len(frame),group_width):
            stop = min(len(frame),start+group_width)
            np.testing.assert_allclose((min(frame[start:stop]),max(frame[start:stop])),
                                       (min(prior[start:stop]),max(prior[start:stop])),
                                       rtol=2e-10,atol=2e-13)
    mapped = np.stack((rebuilt[0]-rebuilt[2],rebuilt[2]-rebuilt[1],rebuilt[1]-rebuilt[3]))
    np.testing.assert_allclose(mapped.ravel(),terms,rtol=2e-10,atol=2e-13)

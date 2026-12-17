"""Finite mixed error bounds at a contrast between normalized vectors."""

from dataclasses import dataclass
from math import e, exp, fsum, hypot, sqrt


def dot(a, b):
    return fsum(x*y for x,y in zip(a,b,strict=True))


def norm(values):
    return sqrt(dot(values, values))


def difference(left, right):
    return tuple(b-a for a,b in zip(left,right,strict=True))


def normalize(values, epsilon):
    scale = sqrt(dot(values,values)/len(values)+epsilon)
    return tuple(value/scale for value in values)


def sigmoid(value):
    exp_abs = exp(-abs(value))
    return (1. if value >= 0 else exp_abs)/(1+exp_abs)


def silu(values):
    return tuple(value*sigmoid(value) for value in values)


def silu_derivative(value):
    p = sigmoid(value)
    return p+value*p*(1-p)


def segment_floor(start, delta):
    """Minimum norm on the known candidate segment."""
    size = dot(delta,delta)
    fraction = min(1.,max(0.,-dot(start,delta)/size)) if size else 0.
    return norm(tuple(a+fraction*d for a,d in zip(start,delta,strict=True)))


def jacobian_gap(left, right, epsilon):
    """Spectral norm of the difference from a scalar and two rank-one terms."""
    n = len(left)
    p,q = norm(left),norm(right)
    a,b = hypot(p,sqrt(n*epsilon)),hypot(q,sqrt(n*epsilon))
    shift = 1/b-1/a
    radial_left,radial_right = (p/a)**2/a,(q/b)**2/b
    if p and q:
        inner = max(-1.,min(1.,dot(tuple(v/p for v in left),tuple(v/q for v in right))))
        turn = max(0.,(1-inner)*(1+inner))
        if abs(inner) > .5:
            sign = 1 if inner >= 0 else -1
            chord = fsum((x/p-sign*y/q)**2 for x,y in zip(left,right,strict=True))
            turn = max(0.,chord*(1-chord/4))
    else:
        turn = 0.
    center = (radial_left-radial_right)/2
    radius = hypot(center,sqrt(radial_left*radial_right*turn))
    return sqrt(n)*(abs(shift+center)+radius)


@dataclass(frozen=True)
class Region:
    channels: int
    epsilon: float
    left_norm: float
    right_norm: float
    separation: float
    joint_floor: float
    known_jacobian_gap: float
    outer_slope: float = 1.
    outer_curvature: float = 0.

    @classmethod
    def from_outputs(cls, left, right, epsilon, composed=False):
        assert len(left) == len(right) >= 2 and epsilon > 0
        delta = difference(left,right)
        a,b = norm(left),norm(right)
        gap = jacobian_gap(left,right,epsilon)
        common = (len(left),epsilon,a,b,norm(delta),segment_floor(left,delta))
        if not composed:
            return cls(*common,gap)
        slopes_left = tuple(silu_derivative(z) for z in normalize(left,epsilon))
        slopes_right = tuple(silu_derivative(z) for z in normalize(right,epsilon))
        delta_slope = max(abs(x-y) for x,y in zip(slopes_left,slopes_right,strict=True))
        n = len(left)
        factor_left = sqrt(n)/hypot(a,sqrt(n*epsilon))
        factor_right = sqrt(n)/hypot(b,sqrt(n*epsilon))
        chain_gap = min(max(map(abs,slopes_left))*gap+delta_slope*factor_right,
                        max(map(abs,slopes_right))*gap+delta_slope*factor_left)
        return cls(*common,chain_gap,1+1/e,.5)

    def smoothness_numerator(self):
        return 2*sqrt(self.channels/3)*self.outer_slope+self.channels*self.outer_curvature

    def bounds(self, left, right, common, differential):
        """Upper bounds from individual and shared pre-normalization radii."""
        n = self.channels
        regularizer = sqrt(n*self.epsilon)

        def augmented_floor(length, radius):
            return hypot(max(0.,length-radius),regularizer)

        left_floor = augmented_floor(self.left_norm,left)
        right_floor = augmented_floor(self.right_norm,right)
        separate = min(4*sqrt(n), self.outer_slope*sqrt(n)*(left/left_floor+right/right_floor))
        joint = augmented_floor(self.joint_floor,max(left,right))
        # The differential term only needs the original two trajectories.
        first = self.outer_slope*sqrt(n)/2 * (1/left_floor+1/right_floor) * differential
        second = (self.smoothness_numerator()/(joint*joint))*common*(self.separation+differential/2)
        return separate, first+second

    def local_gap_bound(self, left, right, common, differential):
        """Keep the exact candidate Jacobian gap and enclose endpoint motion."""
        n = self.channels
        regularizer = sqrt(n*self.epsilon)
        left_floor = hypot(max(0.,self.left_norm-left),regularizer)
        right_floor = hypot(max(0.,self.right_norm-right),regularizer)
        first = self.outer_slope*sqrt(n)/2*(1/left_floor+1/right_floor)*differential
        drift = self.smoothness_numerator()/2*(left/left_floor**2+right/right_floor**2)
        return first+(self.known_jacobian_gap+drift)*common


def hessian_norm(values, epsilon):
    """Exact bilinear operator norm of the RMSNorm Hessian for n >= 2."""
    n = len(values)
    length = norm(values)
    augmented = hypot(length,sqrt(n*epsilon))
    t = length/augmented
    radial_factor = 3*t*(1-t*t) if t*t <= 1/3 else 2/sqrt(3)
    return sqrt(n)*radial_factor / augmented**2


def contrast_parameters(ratio, higher_order):
    """Polynomial contrast weights and outward remainder coefficients."""
    imbalance = abs(ratio)
    ratio_sq = ratio*ratio
    if higher_order:
        contrast_weight = 1+3*ratio_sq/8
        common_weight = ratio*(1+5*ratio_sq/8)
        if imbalance <= .125:
            even,odd = .5,1.125
        elif imbalance <= .25:
            even,odd = 1.125,2.5
        else:
            even,odd = 6.25,22.5
        remainder = imbalance**4
    else:
        contrast_weight = 1.
        common_weight = ratio
        if imbalance <= .125:
            even,odd = .625,1.
        elif imbalance <= .25:
            even,odd = .875,1.75
        else:
            even,odd = 2.25,7.25
        remainder = imbalance**2
    return contrast_weight,common_weight,even*remainder,odd*remainder*imbalance


def contrast_guard(left, right, epsilon, divisors, higher_order=False):
    """Certify the one-scale contrast before evaluating its reciprocal norm."""
    ls,rs,cross = dot(left,left),dot(right,right),dot(left,right)
    ratio = (rs-ls)/(ls+rs+2*len(left)*epsilon)
    if abs(ratio) > .5:
        return ()
    diff_sq = max(0.,ls+rs-2*cross)
    mean_sq = max(0.,(ls+rs+2*cross)/4)
    cross_dm = (rs-ls)/2
    a,b,u,v = contrast_parameters(ratio,higher_order)
    energy = a*a*diff_sq+b*b*mean_sq-2*a*b*cross_dm
    diagonal = u*u*diff_sq+v*v*mean_sq
    cross_sq = 4*u*u*v*v*diff_sq*mean_sq
    admitted = []
    for k in divisors:
        rate = (1+k)**2
        margin = energy-rate*diagonal
        if margin > 0 and margin**2 > rate**2*cross_sq*(1+1e-13):
            admitted.append(k)
    return tuple(admitted)


def single_scale_contrast(left, right, epsilon, higher_order=False):
    """Use one RMS scale and a bounded correction for a difference."""
    left_sq,right_sq = dot(left,left),dot(right,right)
    n = len(left)
    average = (left_sq+right_sq)/2+n*epsilon
    ratio = (right_sq-left_sq)/(2*average)
    imbalance = abs(ratio)
    if imbalance > .5:
        return None
    scale = sqrt(n/average)
    delta = difference(left,right)
    mean = tuple((a+b)/2 for a,b in zip(left,right,strict=True))
    a,b,u,v = contrast_parameters(ratio,higher_order)
    result = tuple(scale*(a*d-b*m) for d,m in zip(delta,mean,strict=True))
    cap = scale*(u*norm(delta)+v*norm(mean))
    return result,cap,imbalance

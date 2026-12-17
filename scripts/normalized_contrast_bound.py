"""Finite mixed error bounds at a contrast between normalized vectors."""

from dataclasses import dataclass
from math import fsum, hypot, sqrt


def dot(a, b):
    return fsum(x*y for x,y in zip(a,b,strict=True))


def norm(values):
    return sqrt(dot(values, values))


def difference(left, right):
    return tuple(b-a for a,b in zip(left,right,strict=True))


def normalize(values, epsilon):
    scale = sqrt(dot(values,values)/len(values)+epsilon)
    return tuple(value/scale for value in values)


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

    @classmethod
    def from_outputs(cls, left, right, epsilon):
        assert len(left) == len(right) >= 2 and epsilon > 0
        delta = difference(left,right)
        return cls(len(left),epsilon,norm(left),norm(right),norm(delta),
                   segment_floor(left,delta),jacobian_gap(left,right,epsilon))

    def bounds(self, left, right, common, differential):
        """Upper bounds from individual and shared pre-normalization radii."""
        n = self.channels
        regularizer = sqrt(n*self.epsilon)

        def augmented_floor(length, radius):
            return hypot(max(0.,length-radius),regularizer)

        left_floor = augmented_floor(self.left_norm,left)
        right_floor = augmented_floor(self.right_norm,right)
        separate = min(4*sqrt(n), sqrt(n)*(left/left_floor+right/right_floor))
        joint = augmented_floor(self.joint_floor,max(left,right))
        # The differential term only needs the original two trajectories.
        first = sqrt(n)/2 * (1/left_floor+1/right_floor) * differential
        second = (2*sqrt(n/3)/(joint*joint))*common*(self.separation+differential/2)
        return separate, first+second

    def local_gap_bound(self, left, right, common, differential):
        """Keep the exact candidate Jacobian gap and enclose endpoint motion."""
        n = self.channels
        regularizer = sqrt(n*self.epsilon)
        left_floor = hypot(max(0.,self.left_norm-left),regularizer)
        right_floor = hypot(max(0.,self.right_norm-right),regularizer)
        first = sqrt(n)/2*(1/left_floor+1/right_floor)*differential
        drift = sqrt(n/3)*(left/left_floor**2+right/right_floor**2)
        return first+(self.known_jacobian_gap+drift)*common


def hessian_norm(values, epsilon):
    """Exact bilinear operator norm of the RMSNorm Hessian for n >= 2."""
    n = len(values)
    length = norm(values)
    augmented = hypot(length,sqrt(n*epsilon))
    t = length/augmented
    radial_factor = 3*t*(1-t*t) if t*t <= 1/3 else 2/sqrt(3)
    return sqrt(n)*radial_factor / augmented**2

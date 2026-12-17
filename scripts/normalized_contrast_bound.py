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


@dataclass(frozen=True)
class Region:
    channels: int
    epsilon: float
    left_norm: float
    right_norm: float
    separation: float
    joint_floor: float

    @classmethod
    def from_outputs(cls, left, right, epsilon):
        assert len(left) == len(right) >= 2 and epsilon > 0
        delta = difference(left,right)
        return cls(len(left),epsilon,norm(left),norm(right),norm(delta),segment_floor(left,delta))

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


def hessian_norm(values, epsilon):
    """Exact bilinear operator norm of the RMSNorm Hessian for n >= 2."""
    n = len(values)
    length = norm(values)
    augmented = hypot(length,sqrt(n*epsilon))
    t = length/augmented
    radial_factor = 3*t*(1-t*t) if t*t <= 1/3 else 2/sqrt(3)
    return sqrt(n)*radial_factor / augmented**2

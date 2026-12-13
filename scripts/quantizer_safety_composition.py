"""Typed fixed-query safety summaries; product merges require independent atoms."""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

from adaptive_adverse_sources import ceiling, power, quantize


@dataclass(frozen=True)
class Query:
    positive: int
    negative: int
    tolerance: Fraction

    def __post_init__(self):
        if any(type(q) is not int or q < 1 for q in (self.positive, self.negative)):
            raise ValueError("positive integer code bounds are required")
        if type(self.tolerance) not in (int, Fraction) or self.tolerance <= 0:
            raise ValueError("a positive exact common tolerance is required")
        object.__setattr__(self, "tolerance", Fraction(self.tolerance))

    def as_dict(self):
        return dict(positive=self.positive, negative=self.negative, tolerance=self.tolerance)


def at_least(cover, failure):
    """None means minus infinity for cover, plus infinity for failure."""
    return cover is not None and failure is not None and cover >= failure


@dataclass(frozen=True)
class Summary:
    query: Query
    cover: int | None
    failure: int | None
    may_unsafe: bool

    def __post_init__(self):
        if not isinstance(self.query, Query):
            raise ValueError("a declared query type is required")
        if any(x is not None and type(x) is not int for x in (self.cover, self.failure)):
            raise ValueError("levels must be extended integers")
        if type(self.may_unsafe) is not bool:
            raise ValueError("the safety field must be Boolean")
        if self.may_unsafe and not at_least(self.cover, self.failure):
            raise ValueError("an unsafe source cannot have separated marginal levels")

    def as_dict(self):
        return dict(query=self.query.as_dict(), cover=self.cover, failure=self.failure,
                    may_unsafe=self.may_unsafe)


@lru_cache(maxsize=1024)
def first_failure(value, tolerance):
    if abs(value) <= tolerance:
        return None
    exponent = ceiling(2 * tolerance)
    if power(exponent - 1) <= tolerance:
        exponent += 1
    while abs(value - round(value / power(exponent)) * power(exponent)) <= tolerance:
        exponent += 1
    return exponent


def point_record(values, query):
    if any(type(value) not in (int, Fraction) for value in values):
        raise ValueError("source values must be exact integers or fractions")
    values = tuple(Fraction(value) for value in values)
    actual = quantize(values, query.positive, query.negative)
    failures = tuple(first_failure(value, query.tolerance) for value in values)
    finite = [level for level in failures if level is not None]
    failure = min(finite) if finite else None
    unsafe = actual["error"] > query.tolerance
    if unsafe != at_least(actual["exponent"], failure):
        raise ValueError("literal encoding and first-failure predicate disagree")
    return dict(actual=actual, failures=failures, failure=failure, unsafe=unsafe)


def observe(states, query):
    """Enumerate a finite uncertainty atom; this preparation is paid work."""
    states = tuple(tuple(values) for values in states)
    if not states or len({len(values) for values in states}) != 1:
        raise ValueError("a nonempty atom of fixed-length vectors is required")
    records = [point_record(values, query) for values in states]
    covers = [r["actual"]["exponent"] for r in records if r["actual"]["exponent"] is not None]
    failures = [r["failure"] for r in records if r["failure"] is not None]
    summary = Summary(query, max(covers) if covers else None,
                      min(failures) if failures else None, any(r["unsafe"] for r in records))
    values = sum(map(len, states))
    ledger = dict(source_states=len(states), source_values_observed=values,
                  reference_quantizations=len(states), first_failure_requests=values)
    return dict(summary=summary, states=records, preparation=ledger)


def merge_independent(left, right):
    """Cartesian source choices only; this function does not infer independence."""
    if left.query != right.query:
        raise ValueError("query types must agree before merging")
    covers = [x for x in (left.cover, right.cover) if x is not None]
    failures = [x for x in (left.failure, right.failure) if x is not None]
    cross_left = at_least(left.cover, right.failure)
    cross_right = at_least(right.cover, left.failure)
    unsafe = left.may_unsafe | right.may_unsafe | cross_left | cross_right
    return Summary(left.query, max(covers) if covers else None,
                   min(failures) if failures else None, unsafe)


MERGE_LEDGER = dict(extrema=2, cross_level_comparisons=2, boolean_ors=3)

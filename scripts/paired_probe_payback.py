"""Moment-based paired-probe opportunity bounds with paid preparation.

All scalar error/reference energies are offline controls. This does not
implement a hardware probe, certify finite arithmetic or validate reuse.
"""

import math

import numpy as np

from norm_probe_ceiling import calibration, coefficient_planes


COUNTS = tuple(range(1,128))
TOTAL_RISKS = (.002,.02,.1)
ERROR_RISK_FRACTIONS = (.1,.25,.5,.75,.9)
BUDGETS = (.005,.01,.02,.05)
PRICES = (1.,1.25,1.5)
PREPARATION_USES = (None,1,16,64)
PREPARATION_LABELS = ("unpaid_prepared_bank", "fresh_per_cohort", "reuse16_unverified", "reuse64_unverified")


def binary_divergence(q,p):
    left = q*math.log(q/p) if q else 0.
    right = (1-q)*(math.log1p(-q)-math.log1p(-p)) if q<1 else 0.
    return left+right


def lower_calibration(probes,risk,kappa=3.):
    """Return a conservative-side FP64 root, not an outward-certified table."""
    if type(probes) is not int or probes<1 or not 0<risk<1 or not math.isfinite(kappa) or kappa<1:
        raise ValueError("Positive count, risk in (0,1) and finite kappa>=1 required")
    if kappa==1:
        return float(probes)
    if math.log(risk)<=probes*math.log1p(-1/kappa):
        return 0.
    target=-math.log(risk)
    lower,upper=0.,float(probes)
    for _ in range(90):
        middle=(lower+upper)/2
        if probes*binary_divergence(middle/(kappa*probes),1/kappa)>=target:
            lower=middle
        else:
            upper=middle
    return math.nextafter(lower,0.)


def constants():
    table=np.empty((3,5,127,2))
    for risk,total in enumerate(TOTAL_RISKS):
        for split,fraction in enumerate(ERROR_RISK_FRACTIONS):
            for i,count in enumerate(COUNTS):
                table[risk,split,i]=[lower_calibration(count,total*fraction),
                    calibration(count,total*(1-fraction),"optimized_mgf")]
    return table


def acceptance_interval(error_squared,reference_squared,epsilon,lower,upper,probes):
    if error_squared<0 or reference_squared<=0 or epsilon<=0 or probes<1 or upper<=0:
        raise ValueError("Nonnegative error and positive reference/tolerance/count/calibration required")
    if lower<=0:
        return np.array([0.,0.])
    ratio=epsilon**2*lower/upper
    difference=error_squared-ratio*reference_squared
    variance=2*(error_squared+ratio*reference_squared)**2
    separation=probes*difference**2
    denominator=variance+separation
    if difference<0:
        return np.array([separation/denominator,1.])
    if difference>0:
        return np.array([0.,variance/denominator])
    return np.array([0.,1.])


def native_prices(shape,probes,paired_price,uses):
    rows,reduction,columns=shape
    slots=coefficient_planes(columns)*probes
    if min(shape)<1 or probes<1 or not 0<slots<128 or paired_price<1 or (uses is not None and uses<1):
        raise ValueError("Legal single-panel signed-byte plan and nonnegative preparation use required")
    panels=(columns+127)//128
    high_k,low_k=(reduction+127)//128,(reduction+255)//256
    preparation=0. if uses is None else probes/(rows*uses)
    accepted=2/panels+low_k/high_k+preparation
    rejected=paired_price+2/panels+preparation
    profile=dict(slots=slots,high_issues=rows*panels*high_k,
        fresh_preparation_issues=probes*panels*high_k,charged_preparation_ratio=preparation,
        probe_weight_bf16_bytes=2*slots*reduction,
        prepared_raw_fp32_bytes=4*probes*reduction,
        high_phase_argument_bytes=5*rows*reduction+2*slots*reduction,
        low_phase_argument_bytes=3*rows*reduction+128*reduction,
        high_probe_result_fp32_bytes=2*rows*128*4,
        native_argument_capacity_bytes=2*1024**2,native_result_capacity_bytes=2*1024**2,
        storage_is_priced_as_energy=False,weight_load_and_conversion_cost_paid=False)
    return accepted,rejected,profile


def service_interval(admission,accepted,rejected):
    if accepted>rejected:
        raise ValueError("This bound requires cost nonincreasing with admission")
    return np.array([rejected+(accepted-rejected)*admission[1],
                     rejected+(accepted-rejected)*admission[0]])

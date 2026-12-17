"""Evaluate the explicit bounds for the crossing-marginal example."""

import json
from pathlib import Path

from mpmath import iv


def binary_relative_entropy(q, p):
    one = iv.mpf(1)
    return q * iv.ln(q / p) + (one - q) * iv.ln((one - q) / (one - p))


def main():
    iv.dps = 50
    radius = iv.mpf("0.8")
    fallback = iv.mpf("0.6")
    multiplier = iv.mpf("0.25")
    exponential_moment = (
        iv.mpf("0.6")
        + iv.mpf("0.3") * iv.exp(iv.mpf("1.4"))
        + iv.mpf("0.1") * iv.exp(iv.mpf("3.4"))
    )
    mixture_upper = radius * multiplier + multiplier * iv.ln(exponential_moment)
    first_cost = binary_relative_entropy(iv.mpf("0.61"), iv.mpf("0.1"))
    second_cost = binary_relative_entropy(iv.mpf("0.9"), iv.mpf("0.4"))
    coupling_coefficient = (iv.exp(iv.mpf(2)) - 1) * (iv.exp(iv.mpf("1.4")) - 1)
    checks = {
        "coupling_moment_increases": bool(coupling_coefficient > iv.mpf(0)),
        "mixture_loss_upper_below_0_593": bool(mixture_upper < iv.mpf("0.593")),
        "first_singleton_shift_cost_below_0_777": bool(first_cost < iv.mpf("0.777")),
        "second_singleton_shift_cost_below_0_551": bool(second_cost < iv.mpf("0.551")),
    }
    if not all(checks.values()):
        raise ArithmeticError("An interval comparison did not establish a manuscript bound.")
    result = {
        "method": "50-decimal interval evaluation of explicit analytic expressions",
        "mechanism_radius": "0.8",
        "fallback_loss": "0.6",
        "mixture_loss_upper_interval": str(mixture_upper),
        "mixture_comparative_risk_upper_interval": str(mixture_upper - fallback),
        "first_singleton_target_loss": "0.61",
        "first_singleton_target_relative_entropy_interval": str(first_cost),
        "second_singleton_target_loss": "0.63",
        "second_singleton_target_relative_entropy_interval": str(second_cost),
        "checks": checks,
        "scope": "Explicit variational upper bound and feasible singleton lower bounds; no fitted data.",
    }
    destination = Path(__file__).with_suffix(".json")
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Limit tests for the Heston-G2++ pricer (heston_hull_white_2f.py).

    sigma_x = sigma_y = 0      -> plain Heston on the same curve (ql.AnalyticHestonEngine)
    sigma_y = 0, rho_sy = 0    -> one-factor Heston-Hull-White (QuantLib's FdHestonHullWhiteVanillaEngine)
    full model                 -> 4-D FD agrees with the independent numpy MC

    cd quantlib_Heston_Hull_White && python -m pytest -q tests/test_heston_g2_limits.py      (~1-2 min)
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import heston_hull_white as hhw1  # noqa: E402
from heston_hull_white_2f import HG2Params, _g2_cov, _hhw1_params, price_strip  # noqa: E402
from heston_hull_white import CurveData  # noqa: E402

ASOF = "2026-11-30"
LEGS = [(85.0, "P"), (100.0, "C"), (115.0, "C")]
FD = dict(fd_grid=(50, 80, 25, 10, 10))
MC = dict(paths=200_000, steps_per_year=365, seed=11, antithetic=True, cv=True)


def flat():
    return CurveData.flat(0.04, ASOF)


def sloped():
    t = np.linspace(0.0, 60.0, 2881)
    z = 0.03 + 0.02 * (1.0 - np.exp(-t / 3.0))
    return CurveData(t, -z * t, ASOF, "sloped 3-5%")


def run(p, curve, engine, legs=LEGS, T=1.0, workers=2, opts=None, exercise="european"):
    rows, _ = price_strip(p, curve, T, legs, engine, workers, exercise, opts)
    assert not any(r["error"] for r in rows), [r["error"] for r in rows if r["error"]]
    return {(r["K"], r["cp"]): r for r in rows}


def test_step_covariance_matches_closed_form():
    p = HG2Params()
    for h in (1e-3, 0.1, 2.0):
        C = _g2_cov(p, h)
        a, s = p.a, p.sigma_x
        e = math.exp(-a * h)
        assert C[2, 2] == pytest.approx(s * s / (2 * a) * (1 - e * e), rel=1e-10)
        assert C[3, 3] == pytest.approx(s * s / a ** 2 * (h - 2 * (1 - e) / a + (1 - e * e) / (2 * a)), rel=1e-8)
        assert C[2, 3] == pytest.approx(s * s / (2 * a * a) * (1 - e) ** 2, rel=1e-10)
        b, eta = p.b, p.sigma_y
        assert C[2, 4] == pytest.approx(p.rho_xy * s * eta * (1 - math.exp(-(a + b) * h)) / (a + b), rel=1e-10)
        assert np.allclose(C, C.T) and np.linalg.eigvalsh(C).min() > -1e-15


@pytest.mark.parametrize("curve_fn", [flat, sloped])
def test_fd_heston_limit(curve_fn):
    p, c = HG2Params(sigma_x=0.0, sigma_y=0.0), curve_fn()
    ref, got = run(p, c, "heston"), run(p, c, "fd", opts=FD)
    for k in ref:
        assert got[k]["price"] == pytest.approx(ref[k]["price"], abs=2.5e-2), k


@pytest.mark.parametrize("curve_fn", [flat, sloped])
def test_mc_heston_limit(curve_fn):
    p, c = HG2Params(sigma_x=0.0, sigma_y=0.0), curve_fn()
    ref, got = run(p, c, "heston"), run(p, c, "mc", opts=MC)
    for k in ref:
        assert abs(got[k]["price"] - ref[k]["price"]) < 4 * got[k]["se"] + 1e-2, (k, got[k], ref[k])


def test_fd_one_factor_limit_matches_quantlib_hhw_fd():
    """Second factor off: the 4-D solver must agree with QuantLib's own 3-D Heston-Hull-White FD engine."""
    p, c = HG2Params(sigma_y=0.0, rho_sy=0.0, rho_sx=0.3), flat()
    ql_fd, _ = hhw1.price_strip(_hhw1_params(p), c, 1.0, LEGS, "fd", 1, "european",
                                dict(fd_grid=(50, 100, 40, 20)))
    got = run(p, c, "fd", opts=FD)
    for r in ql_fd:
        assert got[(r["K"], r["cp"])]["price"] == pytest.approx(r["price"], abs=2e-2), r


def test_mc_one_factor_limit_matches_quantlib_h1hw():
    p, c = HG2Params(sigma_y=0.0, rho_sy=0.0, rho_sx=0.3), flat()
    ref, got = run(p, c, "hhw1"), run(p, c, "mc", opts=MC)
    for k in ref:   # H1HW is itself an approximation (~0.01), hence the extra cent
        assert abs(got[k]["price"] - ref[k]["price"]) < 4 * got[k]["se"] + 2e-2, (k, got[k], ref[k])


def test_full_model_fd_vs_mc():
    p, c = HG2Params(), sloped()
    fd, mc = run(p, c, "fd", opts=FD), run(p, c, "mc", opts=MC)
    for k in fd:    # default FD grid error is ~0.02 (finer grids converge onto the MC, see README)
        assert abs(fd[k]["price"] - mc[k]["price"]) < 4 * mc[k]["se"] + 3e-2, (k, fd[k], mc[k])


def test_second_factor_matters():
    """Not vacuous: switching the y factor on moves the price by more than the FD grid noise."""
    c = flat()
    legs = [(100.0, "C")]
    one = run(HG2Params(sigma_y=0.0, rho_sy=0.0), c, "mc", legs, T=5.0, opts=MC)[(100.0, "C")]
    two = run(HG2Params(sigma_y=0.02, rho_xy=0.5, rho_sy=0.3), c, "mc", legs, T=5.0, opts=MC)[(100.0, "C")]
    assert two["price"] - one["price"] > 10 * math.hypot(one["se"], two["se"]), (one, two)


def test_american_put_above_european():
    p, c = HG2Params(), flat()
    legs = [(110.0, "P")]
    eu = run(p, c, "fd", legs, opts=FD)[(110.0, "P")]["price"]
    am = run(p, c, "fd", legs, opts=FD, exercise="american")[(110.0, "P")]["price"]
    assert am > eu + 0.05, (am, eu)
    assert am >= 110.0 - p.s0 - 1e-6


def test_parallel_equals_serial():
    p, c = HG2Params(), flat()
    small = dict(fd_grid=(20, 40, 12, 6, 6))
    s = run(p, c, "fd", LEGS[:2], workers=1, opts=small)
    m = run(p, c, "fd", LEGS[:2], workers=2, opts=small)
    for k in s:
        assert m[k]["price"] == pytest.approx(s[k]["price"], abs=1e-12)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))

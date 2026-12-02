"""Heston limit tests: with sigma_r -> 0 the short rate is deterministic (= the curve), so every
Heston-Hull-White engine must reproduce ql.AnalyticHestonEngine on the same curve.

    cd quantlib_Heston_Hull_White && python -m pytest -q tests          # or: python tests/test_heston_limit.py
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from heston_hull_white import CurveData, HHWParams, price_strip  # noqa: E402

ASOF = "2026-11-30"
LEGS = [(k, cp) for cp in ("C", "P") for k in (80.0, 100.0, 125.0)]


def flat():
    return CurveData.flat(0.04, ASOF)


def sloped():
    """Upward-sloping zero curve 3% -> 5%, to check the engines all read the same term structure."""
    t = np.linspace(0.0, 60.0, 2881)
    z = 0.03 + 0.02 * (1.0 - np.exp(-t / 3.0))
    return CurveData(t, -z * t, ASOF, "sloped 3-5%")


def prices(p, curve, T, engine, legs=LEGS, **kw):
    rows, _ = price_strip(p, curve, T, legs, engine, opts=kw.pop("opts", None), **kw)
    assert not any(r["error"] for r in rows), [r["error"] for r in rows if r["error"]]
    return {(r["K"], r["cp"]): r for r in rows}


def heston_ref(p, curve, T, legs=LEGS):
    return prices(p, curve, T, "heston", legs)


@pytest.mark.parametrize("curve_fn", [flat, sloped])
@pytest.mark.parametrize("T", [0.25, 1.0, 3.0])
@pytest.mark.parametrize("rho_sr", [0.0, 0.4, 0.7])
@pytest.mark.parametrize("engine", ["h1hw", "hhw"])
def test_analytic_engines_equal_heston(engine, rho_sr, T, curve_fn):
    p = HHWParams(sigma_r=0.0, rho_sr=rho_sr)
    c = curve_fn()
    ref, got = heston_ref(p, c, T), prices(p, c, T, engine)
    for k in ref:
        assert got[k]["price"] == pytest.approx(ref[k]["price"], abs=1e-6), (engine, k)


@pytest.mark.parametrize("engine", ["h1hw", "hhw"])
def test_analytic_converges_as_sigma_r_shrinks(engine):
    """|HHW - Heston| must shrink monotonically to 0 as sigma_r -> 0 (and be non-trivial at sigma_r = 2%)."""
    c = flat()
    ref = heston_ref(HHWParams(), c, 2.0)
    errs = []
    for sr in (0.02, 0.01, 0.003, 1e-3, 1e-4, 0.0):
        got = prices(HHWParams(sigma_r=sr, rho_sr=0.0 if engine == "hhw" else 0.3), c, 2.0, engine)
        errs.append(max(abs(got[k]["price"] - ref[k]["price"]) for k in ref))
    assert errs[0] > 1e-2, errs                     # the rate vol actually matters at 2%
    assert all(a >= b for a, b in zip(errs, errs[1:])), errs
    assert errs[-1] < 1e-6, errs


@pytest.mark.parametrize("curve_fn", [flat, sloped])
def test_fd_equals_heston(curve_fn):
    """FD error is the PDE grid only: ~0.006 at the default grid, so 2 cents abs / 10 bp of vol."""
    p, c = HHWParams(sigma_r=0.0, rho_sr=0.3), curve_fn()
    legs = [(80.0, "P"), (100.0, "C"), (125.0, "C")]
    ref, got = heston_ref(p, c, 1.0, legs), prices(p, c, 1.0, "fd", legs, workers=3)
    for k in ref:
        assert got[k]["price"] == pytest.approx(ref[k]["price"], abs=2e-2), k


def test_fd_grid_refinement_moves_towards_heston():
    p, c = HHWParams(sigma_r=0.0), flat()
    legs = [(100.0, "C")]
    ref = heston_ref(p, c, 1.0, legs)[(100.0, "C")]["price"]
    coarse = prices(p, c, 1.0, "fd", legs, opts=dict(fd_grid=(25, 50, 20, 10)))[(100.0, "C")]["price"]
    fine = prices(p, c, 1.0, "fd", legs, opts=dict(fd_grid=(100, 200, 60, 15)))[(100.0, "C")]["price"]
    assert abs(fine - ref) < abs(coarse - ref), (coarse, fine, ref)


@pytest.mark.parametrize("curve_fn", [flat, sloped])
@pytest.mark.parametrize("rho_sr", [0.0, 0.5, -0.5])
def test_mc_equals_heston(rho_sr, curve_fn):
    """MC within 4 standard errors (+ 1 cent for the full-truncation time-discretisation bias)."""
    p, c = HHWParams(sigma_r=0.0, rho_sr=rho_sr), curve_fn()
    ref = heston_ref(p, c, 1.0)
    got = prices(p, c, 1.0, "mc", workers=2, opts=dict(paths=200_000, steps_per_year=365, seed=7,
                                                         antithetic=True, cv=True))
    for k in ref:
        se = got[k]["se"]
        assert abs(got[k]["price"] - ref[k]["price"]) < 4 * se + 1e-2, (k, got[k]["price"], ref[k]["price"], se)


def test_fd_negative_rho_sr_equals_heston():
    """QuantLib's H1HW engine refuses rho_sr < 0; FD covers that case."""
    p, c = HHWParams(sigma_r=0.0, rho_sr=-0.5), flat()
    legs = [(100.0, "C")]
    ref = heston_ref(p, c, 1.0, legs)[(100.0, "C")]["price"]
    assert prices(p, c, 1.0, "fd", legs)[(100.0, "C")]["price"] == pytest.approx(ref, abs=2e-2)


def test_h1hw_negative_rho_sr_raises_clearly():
    with pytest.raises(ValueError, match="rho_sr >= 0"):
        price_strip(HHWParams(rho_sr=-0.3), flat(), 1.0, [(100.0, "C")], "h1hw")


def test_parallel_equals_serial():
    p, c = HHWParams(sigma_r=0.0, rho_sr=0.3), flat()
    for eng in ("h1hw", "fd"):
        legs = LEGS if eng == "h1hw" else LEGS[:3]
        s = prices(p, c, 1.0, eng, legs, workers=1)
        m = prices(p, c, 1.0, eng, legs, workers=3)
        for k in s:
            assert m[k]["price"] == pytest.approx(s[k]["price"], abs=1e-12), (eng, k)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))

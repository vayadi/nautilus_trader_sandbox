"""5-factor model: double Heston + G2++ (two-factor Hull-White) option pricer with a 5-D PDE and Monte Carlo.

Model (risk-neutral), factors (S, v1, v2, x, y):
    dS/S = (r_t - q) dt + sqrt(v1) dW1 + sqrt(v2) dW2            (double Heston, Christoffersen-Heston-Jacobs)
    dv1  = kappa1 (theta1 - v1) dt + sigma1 sqrt(v1) dZ1         fast variance factor
    dv2  = kappa2 (theta2 - v2) dt + sigma2 sqrt(v2) dZ2         slow variance factor
    r_t  = x + y + phi(t),  dx = -a x dt + sigma_x dWx,  dy = -b y dt + sigma_y dWy     (G2++, fits the curve)
    corr: (W1,Z1) = rho1, (W2,Z2) = rho2, (Wi,Wx) = rho_sx, (Wi,Wy) = rho_sy (i = 1, 2), (Wx,Wy) = rho_xy,
          all other pairs 0 (W1 _|_ W2, variances independent of each other and of the rates)

Engines (--engine, comma list or "all"):
    fd       5-D PDE in (ln S, v1, v2, x, y): QuantLib derivative operators + ql.FdmG2Op in an
             FdmLinearOpCompositeProxy, solved by ql.Fdm5dimSolver (ADI). European or American; one solve per
             strike, strikes in parallel with --workers.
    mc       numpy Monte Carlo: exact joint Gaussian step for the rate factors and their integrals, the stock and
             variance shocks drawn conditionally on the rate shocks (exact correlation), full-truncation variances,
             antithetic + discounted-stock control variate, all strikes on the same paths, paths split over workers.
    dheston  semi-analytic double Heston with deterministic rates on the same curve (product of two Heston
             characteristic functions, Lewis Fourier integral): the sigma_x = sigma_y = 0 reference.
    hg2      the 4-D Heston-G2++ PDE (heston_hull_white_2f.py) using only the first variance factor:
             the v2 = 0 reference (slow factor switched off).

Examples:
    python double_heston_g2.py --config dhg2_config_example.json --workers 6
    python double_heston_g2.py --engine fd,mc,dheston --strikes 90,100,110 --expiry 2027-06-18 -w 6
    python double_heston_g2.py --engine fd --exercise american --cp put --strikes 100 --curve USD
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import QuantLib as ql

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from heston_hull_white import (CurveData, _otype, add_implied_vols, curve_from_csv,  # noqa: E402
                               curve_from_sandbox, load_config, parse_strikes)
from heston_hull_white import build_market as _hhw_market, HHWParams  # noqa: E402
from heston_hull_white_2f import SCHEMES, _F, _g2_cov, _lin, _qarr, _nparr, _var_int_r  # noqa: E402

_DC = ql.Actual365Fixed()
_CAL = ql.NullCalendar()
ALL_ENGINES = ("fd", "mc", "dheston")


@dataclass
class DHG2Params:
    s0: float = 100.0
    q: float = 0.0
    v10: float = 0.02         # fast variance factor
    kappa1: float = 5.0
    theta1: float = 0.02
    sigma1: float = 0.6
    rho1: float = -0.6
    v20: float = 0.02         # slow variance factor
    kappa2: float = 0.5
    theta2: float = 0.02
    sigma2: float = 0.2
    rho2: float = -0.7
    a: float = 0.05           # G2 x factor
    sigma_x: float = 0.01
    b: float = 0.3            # G2 y factor
    sigma_y: float = 0.008
    rho_xy: float = -0.5
    rho_sx: float = 0.3       # corr(W1, Wx) = corr(W2, Wx)
    rho_sy: float = 0.1       # corr(W1, Wy) = corr(W2, Wy)

    def corr(self) -> np.ndarray:
        """Correlation of (W1, W2, Z1, Z2, Wx, Wy)."""
        c = np.eye(6)
        c[0, 2] = c[2, 0] = self.rho1
        c[1, 3] = c[3, 1] = self.rho2
        for i in (0, 1):
            c[i, 4] = c[4, i] = self.rho_sx
            c[i, 5] = c[5, i] = self.rho_sy
        c[4, 5] = c[5, 4] = self.rho_xy
        return c

    def check(self):
        ev = np.linalg.eigvalsh(self.corr()).min()
        if ev <= 1e-10:
            raise ValueError(f"correlation matrix (W1, W2, Z1, Z2, Wx, Wy) not positive definite (min eig {ev:.3g})")
        for i in (1, 2):
            k, t, s = getattr(self, f"kappa{i}"), getattr(self, f"theta{i}"), getattr(self, f"sigma{i}")
            if 2 * k * t < s * s:
                print(f"  note: Feller condition violated for variance factor {i} (2 kappa theta = {2 * k * t:.4f} "
                      f"< sigma^2 = {s * s:.4f})")
        return self

    def heston1(self) -> HHWParams:
        """First variance factor + x rate factor as a one-factor HHW parameter set (for market building)."""
        return HHWParams(s0=self.s0, q=self.q, v0=self.v10, kappa=self.kappa1, theta=self.theta1,
                         sigma=self.sigma1, rho=self.rho1, a=self.a, sigma_r=max(self.sigma_x, 1e-10),
                         rho_sr=self.rho_sx)


# ------------------------------------------------------------------------------------ 5-D operator
class DoubleHestonG2Op:
    """Callback for ql.FdmLinearOpCompositeProxy. Directions: 0 = ln S, 1 = v1, 2 = v2, 3 = x, 4 = y.

    L u = (x + y + phi(t) - q - (v1 + v2)/2) u_s + (v1 + v2)/2 u_ss                         dir 0
        + kappa_i (theta_i - v_i) u_vi + sigma_i^2 v_i / 2 u_vivi                           dirs 1, 2
        + G2++ part in x, y incl. x-y cross term and -(x + y + phi) u                        ql.FdmG2Op (dirs 3, 4)
        + rho_i sigma_i v_i u_svi + (sqrt v1 + sqrt v2)(rho_sx sigma_x u_sx + rho_sy sigma_y u_sy)
    """

    def __init__(self, mesher, g2model, p: DHG2Params, rts):
        self.p, self.rts = p, rts
        self.g2 = ql.FdmG2Op(mesher, g2model, 3, 4)
        V1, V2 = mesher.locations(1), mesher.locations(2)
        X, Y = mesher.locations(3), mesher.locations(4)
        sq = _qarr(np.sqrt(np.maximum(_nparr(V1), 0.0)) + np.sqrt(np.maximum(_nparr(V2), 0.0)))
        Vs = V1 + V2
        self.d1s = ql.FirstDerivativeOp(0, mesher)
        self.base = X + Y + Vs * (-0.5) + (-p.q)
        self.sdiff = ql.SecondDerivativeOp(0, mesher).mult(Vs * 0.5)
        self.vops = []
        for d, V, k, th, sg in ((1, V1, p.kappa1, p.theta1, p.sigma1), (2, V2, p.kappa2, p.theta2, p.sigma2)):
            self.vops.append(ql.FirstDerivativeOp(d, mesher).mult(V * (-k) + k * th)
                             .add(ql.SecondDerivativeOp(d, mesher).mult(V * (0.5 * sg * sg))))
        self.mixed = [
            (ql.SecondOrderMixedDerivativeOp(0, 1, mesher), V1 * (p.rho1 * p.sigma1)),
            (ql.SecondOrderMixedDerivativeOp(0, 2, mesher), V2 * (p.rho2 * p.sigma2)),
            (ql.SecondOrderMixedDerivativeOp(0, 3, mesher), sq * (p.rho_sx * p.sigma_x)),
            (ql.SecondOrderMixedDerivativeOp(0, 4, mesher), sq * (p.rho_sy * p.sigma_y)),
        ]
        self.sop = None

    def phi(self, t: float) -> float:
        p = self.p
        f = self.rts.forwardRate(t, t + 1e-4, ql.Continuous, ql.NoFrequency, True).rate()
        ea = (1 - math.exp(-p.a * t)) / p.a
        eb = (1 - math.exp(-p.b * t)) / p.b
        return f + 0.5 * (p.sigma_x * ea) ** 2 + 0.5 * (p.sigma_y * eb) ** 2 + p.rho_xy * p.sigma_x * ea * p.sigma_y * eb

    def size(self):
        return 5

    def setTime(self, t1, t2):
        self.g2.setTime(t1, t2)
        self.sop = self.d1s.mult(self.base + 0.5 * (self.phi(t1) + self.phi(t2))).add(self.sdiff)

    def apply(self, u):
        return (self.sop.apply(u) + self.vops[0].apply(u) + self.vops[1].apply(u) + self.g2.apply(u)
                + self.apply_mixed(u))

    def apply_mixed(self, u):
        out = self.g2.apply_mixed(u)
        for op, c in self.mixed:
            out = out + op.apply(u) * c
        return out

    def apply_direction(self, d, u):
        if d == 0:
            return self.sop.apply(u)
        if d in (1, 2):
            return self.vops[d - 1].apply(u)
        return self.g2.apply_direction(d, u)

    def solve_splitting(self, d, u, s):
        if d == 0:
            return self.sop.solve_splitting(u, s, 1.0)
        if d in (1, 2):
            return self.vops[d - 1].solve_splitting(u, s, 1.0)
        return self.g2.solve_splitting(d, u, s)

    def preconditioner(self, u, s):
        return self.solve_splitting(0, u, s)


def fd_price_one(p: DHG2Params, curve: CurveData, days: int, K: float, cp: str, exercise: str, opts: dict) -> float:
    m = _hhw_market(p.heston1(), curve)
    today, rts, qts, spot = m["today"], m["rts"], m["qts"], m["spot"]
    T = days / 365.0
    tg, sg, v1g, v2g, gx, gy = opts.get("fd_grid", (40, 60, 12, 12, 8, 8))
    h1 = ql.HestonProcess(rts, qts, spot, p.v10, p.kappa1, p.theta1, p.sigma1, p.rho1)
    h2 = ql.HestonProcess(rts, qts, spot, p.v20, p.kappa2, p.theta2, p.sigma2, p.rho2)
    vm1 = ql.FdmHestonVarianceMesher(int(v1g), h1, T, 10, 1e-4)
    vm2 = ql.FdmHestonVarianceMesher(int(v2g), h2, T, 10, 1e-4)
    vol = math.sqrt(vm1.volaEstimate() ** 2 + vm2.volaEstimate() ** 2)
    bsp = ql.BlackScholesMertonProcess(spot, qts, rts, ql.BlackVolTermStructureHandle(
        ql.BlackConstantVol(today, _CAL, vol, _DC)))
    sm = ql.FdmBlackScholesMesher(int(sg), bsp, T, K, None, None, 1e-4, 1.5, (K, 0.1))
    xm = ql.FdmSimpleProcess1dMesher(int(gx), ql.OrnsteinUhlenbeckProcess(p.a, max(p.sigma_x, 1e-10)), T, 1, 1e-4)
    ym = ql.FdmSimpleProcess1dMesher(int(gy), ql.OrnsteinUhlenbeckProcess(p.b, max(p.sigma_y, 1e-10)), T, 1, 1e-4)
    mesher = ql.FdmMesherComposite(ql.Fdm1dMesherVector([sm, vm1, vm2, xm, ym]))
    g2 = ql.G2(rts, p.a, max(p.sigma_x, 1e-10), p.b, max(p.sigma_y, 1e-10), p.rho_xy)
    cb = DoubleHestonG2Op(mesher, g2, p, rts)
    op = ql.FdmLinearOpCompositeProxy(cb)
    payoff = ql.PlainVanillaPayoff(_otype(cp), float(K))
    calc = ql.FdmLogInnerValue(payoff, mesher, 0)
    mat = today + int(days)
    ex = ql.AmericanExercise(today, mat) if exercise == "american" else ql.EuropeanExercise(mat)
    cond = ql.FdmStepConditionComposite.vanillaComposite(ql.DividendSchedule(), ex, mesher, calc, today, _DC)
    desc = ql.FdmSolverDesc(mesher, ql.FdmBoundaryConditionSet(), cond, calc, T, int(tg),
                            int(opts.get("fd_damping", 0)))
    solver = ql.Fdm5dimSolver(desc, SCHEMES[opts.get("fd_scheme", "hundsdorfer")](), op)
    return float(solver.interpolateAt([math.log(p.s0), p.v10, p.v20, 0.0, 0.0]))


def _fd_task(job) -> dict:
    p, curve, days, K, cp, exercise, opts = job
    t0 = time.perf_counter()
    try:
        px, err = fd_price_one(p, curve, days, K, cp, exercise, opts), ""
    except RuntimeError as e:
        px, err = float("nan"), str(e).splitlines()[0][:120]
    return dict(engine="fd", K=float(K), cp=cp, price=px, se=float("nan"),
                ms=(time.perf_counter() - t0) * 1e3, error=err)


# ------------------------------------------------------------------------- semi-analytic double Heston
_LG_X, _LG_W = np.polynomial.legendre.leggauss(256)


def _heston_cf(u, T, v0, kappa, theta, sigma, rho):
    """E[exp(i u X_T)] of the variance part of log(F_T/F_0) for one Heston factor ("little trap" form)."""
    iu = 1j * u
    bb = kappa - rho * sigma * iu
    d = np.sqrt(bb * bb + sigma * sigma * (iu + u * u))
    g = (bb - d) / (bb + d)
    e = np.exp(-d * T)
    C = kappa * theta / sigma ** 2 * ((bb - d) * T - 2.0 * np.log((1 - g * e) / (1 - g)))
    D = (bb - d) / sigma ** 2 * (1 - e) / (1 - g * e)
    return np.exp(C + D * v0)


def dheston_price(p: DHG2Params, curve: CurveData, T: float, K: float, cp: str) -> float:
    """Double Heston with deterministic rates on the curve (Lewis 2001 formula, Gauss-Legendre on [0, 400]).
    T is used as given (the driver rounds to whole days like the QuantLib engines). Keep sigma_i >= ~1e-3:
    the characteristic function divides by sigma_i^2."""
    P = float(curve.df(T))
    F = p.s0 * math.exp(-p.q * T) / P
    k = math.log(F / K)
    umax = 400.0
    u = 0.5 * umax * (_LG_X + 1.0)
    w = 0.5 * umax * _LG_W
    z = u - 0.5j
    cf = (_heston_cf(z, T, p.v10, p.kappa1, p.theta1, p.sigma1, p.rho1)
          * _heston_cf(z, T, p.v20, p.kappa2, p.theta2, p.sigma2, p.rho2))
    integral = float(np.sum(w * np.real(np.exp(1j * u * k) * cf) / (u * u + 0.25)))
    call = P * (F - math.sqrt(F * K) / math.pi * integral)
    return call if cp == "C" else call - P * (F - K)


# ------------------------------------------------------------------------------------------ numpy MC
def _mc_chunk(job) -> dict:
    p, curve, T, strikes, cps, n_paths, steps, seed, antithetic, batch = job
    rng = np.random.default_rng(seed)
    n = max(int(steps), 1)
    h = T / n
    sh = math.sqrt(h)
    tg = np.linspace(0.0, T, n + 1)
    V = _var_int_r(p, tg)
    lnP = np.log(curve.df(tg))
    phi = (lnP[:-1] - lnP[1:]) + 0.5 * np.diff(V)
    C = _g2_cov(p, h)
    w, U = np.linalg.eigh(C)
    M = U * np.sqrt(np.clip(w, 0.0, None))
    ex, ey = math.exp(-p.a * h), math.exp(-p.b * h)
    bx, by = _F(p.a, h), _F(p.b, h)
    # (W1, W2, Z1, Z2) | (Wx, Wy): exact conditional Gaussian on the standardised rate shocks
    R = p.corr()
    Syr, Srr, Syy = R[:4, 4:], R[4:, 4:], R[:4, :4]
    A = Syr @ np.linalg.inv(Srr)
    L = np.linalg.cholesky(Syy - A @ Syr.T + 1e-14 * np.eye(4))
    K = np.asarray(strikes, float)[None, :]
    sgn = np.where(np.asarray(cps) == "C", 1.0, -1.0)[None, :]
    y0 = p.s0 * math.exp(-p.q * T)
    acc = {k: np.zeros(K.shape[1]) for k in ("sp", "spp", "spy")}
    acc.update(sy=0.0, syy=0.0, sd=0.0, n=0)
    done = 0
    while done < n_paths:
        m = min(batch, n_paths - done)
        m += m % 2 if antithetic else 0
        half = m // 2 if antithetic else m
        x = np.zeros(m)
        y = np.zeros(m)
        ir = np.zeros(m)
        lns = np.full(m, math.log(p.s0))
        v1 = np.full(m, p.v10)
        v2 = np.full(m, p.v20)
        for k in range(n):
            z = rng.standard_normal((10, half))
            if antithetic:
                z = np.concatenate([z, -z], axis=1)
            G = _lin(M, z[:6])                             # dWx, dWy, eps_x, I_x, eps_y, I_y
            er = [G[0] / sh, G[1] / sh]                    # standardised rate shocks
            Yn = [u + w for u, w in zip(_lin(A, er), _lin(L, z[6:10]))]   # standardised W1, W2, Z1, Z2
            p1, p2 = np.maximum(v1, 0.0), np.maximum(v2, 0.0)
            s1, s2 = np.sqrt(p1), np.sqrt(p2)
            inc = x * bx + G[3] + y * by + G[5]
            x = x * ex + G[2]
            y = y * ey + G[4]
            ir += inc
            lns += inc + phi[k] - p.q * h - 0.5 * (p1 + p2) * h + sh * (s1 * Yn[0] + s2 * Yn[1])
            v1 = v1 + p.kappa1 * (p.theta1 - p1) * h + p.sigma1 * s1 * sh * Yn[2]
            v2 = v2 + p.kappa2 * (p.theta2 - p2) * h + p.sigma2 * s2 * sh * Yn[3]
        D = math.exp(lnP[-1] - 0.5 * V[-1]) * np.exp(-ir)
        S = np.exp(lns)
        pay = D[:, None] * np.maximum(sgn * (S[:, None] - K), 0.0)
        yy = D * S - y0
        dsum = D
        if antithetic:
            pay = 0.5 * (pay[:half] + pay[half:])
            yy = 0.5 * (yy[:half] + yy[half:])
            dsum = 0.5 * (D[:half] + D[half:])
        acc["sp"] += pay.sum(0)
        acc["spp"] += (pay * pay).sum(0)
        acc["spy"] += (pay * yy[:, None]).sum(0)
        acc["sy"] += float(yy.sum())
        acc["syy"] += float((yy * yy).sum())
        acc["sd"] += float(dsum.sum())
        acc["n"] += pay.shape[0]
        done += m
    return acc


def mc_strip(p, curve, T, legs, paths, steps_per_year, seed, antithetic, cv, workers, batch=40_000):
    strikes = [k for k, _ in legs]
    cps = [c for _, c in legs]
    steps = max(int(math.ceil(T * steps_per_year)), 1)
    nj = max(int(workers), 1)
    per = int(math.ceil(paths / nj))
    jobs = [(p, curve, T, strikes, cps, per, steps, s, antithetic, batch)
            for s in np.random.SeedSequence(seed).spawn(nj)]
    t0 = time.perf_counter()
    if nj > 1:
        with ProcessPoolExecutor(max_workers=nj) as ex:
            parts = list(ex.map(_mc_chunk, jobs))
    else:
        parts = [_mc_chunk(j) for j in jobs]
    el = (time.perf_counter() - t0) * 1e3
    tot = {k: sum(pt[k] for pt in parts) for k in parts[0]}
    n = tot["n"]
    mp, my = tot["sp"] / n, tot["sy"] / n
    vp = tot["spp"] / n - mp ** 2
    vy = tot["syy"] / n - my ** 2
    cpy = tot["spy"] / n - mp * my
    if cv and vy > 0:
        price, var = mp - cpy / vy * my, np.maximum(vp - cpy ** 2 / vy, 0.0)
    else:
        price, var = mp, vp
    se = np.sqrt(var / n)
    rows = [dict(engine="mc", K=float(k), cp=c, price=float(pr), se=float(s), ms=el / len(legs), error="")
            for k, c, pr, s in zip(strikes, cps, price, se)]
    return rows, dict(paths=n * (2 if antithetic else 1), steps=steps, workers=nj, ms=el,
                      df_check=tot["sd"] / n / float(curve.df(T)) - 1.0)


# ------------------------------------------------------------------------------------------ driver
def price_strip(p: DHG2Params, curve: CurveData, T: float, legs, engine: str, workers: int = 1,
                exercise: str = "european", opts: dict | None = None):
    opts = opts or {}
    days = max(int(round(T * 365.0)), 1)
    Teff = days / 365.0
    legs = [(float(k), c) for k, c in legs]
    if engine not in ("fd", "hg2") and exercise != "european":
        raise ValueError(f"{engine} is European only (use fd for American)")
    if engine == "mc":
        return mc_strip(p, curve, Teff, legs, opts.get("paths", 200_000), opts.get("steps_per_year") or 365,
                        opts.get("seed", 42), opts.get("antithetic", True), opts.get("cv", True), workers)
    if engine == "dheston":
        t0 = time.perf_counter()
        rows = [dict(engine="dheston", K=k, cp=c, price=dheston_price(p, curve, Teff, k, c), se=float("nan"),
                     ms=0.0, error="") for k, c in legs]
        return rows, dict(workers=1, ms=(time.perf_counter() - t0) * 1e3)
    if engine == "hg2":
        from heston_hull_white_2f import HG2Params, price_strip as ps2
        p2 = HG2Params(s0=p.s0, q=p.q, v0=p.v10, kappa=p.kappa1, theta=p.theta1, sigma=p.sigma1, rho=p.rho1,
                       a=p.a, sigma_x=p.sigma_x, b=p.b, sigma_y=p.sigma_y, rho_xy=p.rho_xy, rho_sx=p.rho_sx,
                       rho_sy=p.rho_sy)
        o2 = dict(opts)
        g = opts.get("fd_grid", (40, 60, 12, 12, 8, 8))
        o2["fd_grid"] = (g[0], g[1], g[2], g[4], g[5])
        rows, info = ps2(p2, curve, Teff, legs, "fd", workers, exercise, o2)
        for r in rows:
            r["engine"] = "hg2"
        return rows, info
    if engine != "fd":
        raise ValueError(f"unknown engine {engine}")
    jobs = [(p, curve, days, k, c, exercise, opts) for k, c in legs]
    nw = max(int(workers), 1)
    t0 = time.perf_counter()
    if nw > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(nw, len(jobs))) as ex:
            rows = list(ex.map(_fd_task, jobs))
    else:
        rows = [_fd_task(j) for j in jobs]
    return rows, dict(workers=nw, ms=(time.perf_counter() - t0) * 1e3)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", default="all", help="comma list of fd,mc,dheston,hg2 or 'all' (= fd,mc,dheston)")
    ap.add_argument("--cp", default="call", choices=["call", "put", "both"])
    ap.add_argument("--exercise", default="european", choices=["european", "american"])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--T", type=float, default=None, help="maturity in years (default 1.0)")
    g.add_argument("--days", type=int, default=None, help="maturity in calendar days")
    g.add_argument("--expiry", default=None, help="expiry date YYYY-MM-DD (from the curve asof date)")
    ap.add_argument("--strikes", default=None, help="comma list of strikes")
    ap.add_argument("--moneyness", default="0.8:1.2:0.05", help="lo:hi:step as fraction of s0 (if no --strikes)")
    ap.add_argument("--params", "--config", dest="params", default=None,
                    help="JSON file: model params and/or run settings; CLI flags override it")
    for f in fields(DHG2Params):
        ap.add_argument(f"--{f.name.replace('_', '-')}", type=float, default=None, dest=f.name)
    cg = ap.add_mutually_exclusive_group()
    cg.add_argument("--rate", type=float, default=None, help="flat continuously-compounded rate (default 0.04)")
    cg.add_argument("--curve", default=None, help="USD|EUR|HUF from model_SV_LMM/data cache (no download)")
    cg.add_argument("--curve-csv", default=None, help="CSV with columns tenor (years), rate (percent)")
    ap.add_argument("--curve-quote", default="zero_cc", choices=["zero_cc", "par_sa", "par_annual"])
    ap.add_argument("--asof", default=None, help="curve date YYYY-MM-DD")
    ap.add_argument("-w", "--workers", type=int, default=1, help="processes; -1 = all cores")
    ap.add_argument("--paths", type=int, default=200_000)
    ap.add_argument("--steps-per-year", type=int, default=365)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-antithetic", action="store_true")
    ap.add_argument("--no-cv", action="store_true")
    ap.add_argument("--fd-grid", default="40,60,12,12,8,8", help="tGrid,sGrid,v1Grid,v2Grid,xGrid,yGrid")
    ap.add_argument("--fd-damping", type=int, default=0)
    ap.add_argument("--fd-scheme", default="hundsdorfer", choices=sorted(SCHEMES))
    ap.add_argument("--bench", action="store_true", help="also time fd / mc serially")
    ap.add_argument("--out", default=None, help="CSV path (default results/dhg2_<timestamp>.csv)")
    ap.add_argument("--plot", action="store_true")

    pre, _ = ap.parse_known_args(argv)
    if pre.params:
        cfg = load_config(pre.params, ap)
        cli = sys.argv[1:] if argv is None else argv
        if any(x.split("=")[0] in ("--T", "--days", "--expiry") for x in cli):
            for k in ("T", "days", "expiry"):
                cfg.pop(k, None)
        if any(x.split("=")[0] in ("--strikes", "--moneyness") for x in cli):
            for k in ("strikes", "moneyness"):
                cfg.pop(k, None)
        ap.set_defaults(**cfg)
    a = ap.parse_args(argv)

    base = asdict(DHG2Params())
    for f in fields(DHG2Params):
        if getattr(a, f.name) is not None:
            base[f.name] = getattr(a, f.name)
    p = DHG2Params(**base).check()

    asof = a.asof or date.today().isoformat()
    if a.curve:
        curve = curve_from_sandbox(a.curve, a.asof)
    elif a.curve_csv:
        curve = curve_from_csv(a.curve_csv, a.curve_quote, asof)
    else:
        curve = CurveData.flat(0.04 if a.rate is None else a.rate, asof)
    if a.expiry:
        days = (date.fromisoformat(a.expiry) - date.fromisoformat(curve.asof)).days
        if days <= 0:
            raise SystemExit(f"--expiry {a.expiry} is not after the curve asof date {curve.asof}")
    else:
        T = a.days / 365.0 if a.days else (a.T if a.T is not None else 1.0)
        days = max(int(round(T * 365.0)), 1)
    Teff = days / 365.0
    strikes = parse_strikes(a, p.s0)
    cps = {"call": ["C"], "put": ["P"], "both": ["C", "P"]}[a.cp]
    legs = [(k, c) for c in cps for k in strikes]
    engines = list(ALL_ENGINES) if a.engine == "all" else [e.strip() for e in a.engine.split(",")]
    if a.exercise == "american":
        engines = [e for e in engines if e in ("fd", "hg2")] or ["fd"]
    workers = os.cpu_count() if a.workers == -1 else max(a.workers, 1)
    fdg = tuple(int(x) for x in str(a.fd_grid).split(","))
    opts = dict(paths=a.paths, steps_per_year=a.steps_per_year, seed=a.seed, antithetic=not a.no_antithetic,
                cv=not a.no_cv, fd_grid=fdg, fd_damping=a.fd_damping, fd_scheme=a.fd_scheme)

    P = float(curve.df(Teff))
    exp_date = (date.fromisoformat(curve.asof) + timedelta(days=days)).isoformat()
    print(f"Double Heston + G2++ | curve: {curve.label} (asof {curve.asof}) | T={Teff:.4f}y ({days}d, expiry "
          f"{exp_date}) P(0,T)={P:.6f}")
    print("  params: " + ", ".join(f"{k}={v:g}" for k, v in asdict(p).items()))
    print(f"  {len(legs)} options x engines {engines} | {a.exercise} | workers={workers} | fd grid {fdg} "
          f"({int(np.prod(fdg[1:])):,} nodes)")

    all_rows = []
    for eng in engines:
        try:
            rows, info = price_strip(p, curve, Teff, legs, eng, workers, a.exercise, opts)
        except ValueError as e:
            print(f"  {eng:8s} skipped: {e}")
            continue
        line = f"  {eng:8s} {info['ms']:9.1f} ms wall (workers={info['workers']})"
        if eng == "mc":
            line += f"  paths={info['paths']:,} steps={info['steps']}  E[D]/P-1={info['df_check']:+.2e}"
        if a.bench and workers > 1 and eng in ("fd", "mc"):
            _, i1 = price_strip(p, curve, Teff, legs, eng, 1, a.exercise, opts)
            line += f"  | serial {i1['ms']:9.1f} ms  speedup x{i1['ms'] / max(info['ms'], 1e-9):.2f}"
        print(line)
        for e in {r["error"] for r in rows if r["error"]}:
            print(f"    {eng} error: {e}")
        all_rows += rows
    engines = [e for e in engines if any(r["engine"] == e for r in all_rows)]
    add_implied_vols(all_rows, p, curve, Teff, a.exercise)

    by = {}
    for r in all_rows:
        by.setdefault((r["cp"], r["K"]), {})[r["engine"]] = r
    hdr = f"\n{'cp':2s} {'K':>9s}" + "".join(f" {e:>11s}" for e in engines)
    hdr += "".join(f" {'iv_' + e:>10s}" for e in engines) + ("  mc_se" if "mc" in engines else "")
    print(hdr)
    for (cp, k), d in sorted(by.items()):
        s = f"{cp:2s} {k:9.3f}" + "".join(f" {d[e]['price']:11.5f}" if e in d else " " * 12 for e in engines)
        s += "".join(f" {d[e]['iv'] * 100:9.3f}%" if e in d and np.isfinite(d[e]['iv']) else " " * 11
                     for e in engines)
        if "mc" in d:
            s += f"  {d['mc']['se']:.5f}"
        print(s)
    if "mc" in engines and "fd" in engines:
        z = [(d["mc"]["price"] - d["fd"]["price"]) / max(d["mc"]["se"], 1e-12) for d in by.values()
             if "mc" in d and "fd" in d and np.isfinite(d["fd"]["price"])]
        if z:
            print(f"\n  mc vs fd: max |z| = {max(abs(x) for x in z):.2f} over {len(z)} options")
    if a.cp == "both" and a.exercise == "european":
        fwd_pv = p.s0 * math.exp(-p.q * Teff)
        for e in engines:
            par = [abs(by[("C", k)][e]["price"] - by[("P", k)][e]["price"] - (fwd_pv - k * P)) for k in strikes
                   if e in by[("C", k)] and e in by[("P", k)]]
            if par:
                print(f"  put-call parity {e:8s} max |err| = {max(par):.2e}")

    out = Path(a.out) if a.out else HERE / "results" / f"dhg2_{datetime.now():%Y%m%d_%H%M%S}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["engine", "cp", "K", "price", "iv", "se", "ms", "error"]
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["asof", "expiry", "T", "exercise"] + cols + list(asdict(p)))
        w.writeheader()
        for r in all_rows:
            w.writerow({"asof": curve.asof, "expiry": exp_date, "T": Teff, "exercise": a.exercise,
                        **{c: r[c] for c in cols}, **asdict(p)})
    print(f"\n  wrote {out}")

    if a.plot and a.exercise == "european":
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 5))
        for e in engines:
            pts = sorted((r["K"], r["iv"]) for r in all_rows if r["engine"] == e and r["cp"] == cps[0]
                         and np.isfinite(r["iv"]))
            if pts:
                ax.plot([x for x, _ in pts], [y * 100 for _, y in pts], marker="o", ms=3, label=e)
        ax.axvline(p.s0, color="grey", lw=0.6, ls=":")
        ax.set_xlabel("strike")
        ax.set_ylabel("Black implied vol (%)")
        ax.set_title(f"Double Heston + G2++ smile, expiry {exp_date} (T={Teff:.2f}y)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        png = out.with_suffix(".png")
        fig.savefig(png, dpi=130)
        print(f"  wrote {png}")
    return all_rows


if __name__ == "__main__":
    main()

"""Heston + two-factor Hull-White (G2++) option pricer: 4-D finite differences on QuantLib's FDM framework.

Model (risk-neutral):
    dS/S = (r_t - q) dt + sqrt(v) dW_S
    dv   = kappa (theta - v) dt + sigma sqrt(v) dW_v
    r_t  = x_t + y_t + phi(t)                     (G2++, phi fits the discount curve exactly)
    dx   = -a x dt + sigma_x dW_x,   dy = -b y dt + sigma_y dW_y
    corr: (S,v) = rho, (S,x) = rho_sx, (S,y) = rho_sy, (x,y) = rho_xy, (v,x) = (v,y) = 0

Engines (--engine, comma list or "all"):
    fd      4-D PDE in (ln S, v, x, y). QuantLib has no Heston-G2 engine, so the operator is assembled from
            QuantLib pieces (FirstDerivativeOp / SecondDerivativeOp / SecondOrderMixedDerivativeOp for the
            Heston part, ql.FdmG2Op for the two rate factors incl. discounting) inside an
            FdmLinearOpCompositeProxy, and solved with ql.Fdm4dimSolver (Hundsdorfer ADI by default).
            European or American. Grid concentrated at each strike, so one PDE solve per strike.
    mc      numpy Monte Carlo cross-check: exact joint Gaussian step for (W_x, W_y, x, int x, y, int y),
            full-truncation Heston, antithetic + discounted-stock control variate, all strikes on the same paths
    heston  ql.AnalyticHestonEngine on the same curve (deterministic rates; the sigma_x = sigma_y = 0 limit)
    hhw1    ql.AnalyticH1HWEngine with only the x factor (a, sigma_x, rho_sx): the one-factor reference

Multiprocessing (-w N, -1 = all cores): fd solves one strike per task in a ProcessPoolExecutor; mc splits paths.
Inputs, curves, JSON config and maturity flags work as in heston_hull_white.py (shared helpers are imported).

Examples:
    python heston_hull_white_2f.py --config hhw2f_config_example.json --workers 6
    python heston_hull_white_2f.py --engine fd,mc --strikes 90,100,110 --expiry 2027-06-18 -w 3
    python heston_hull_white_2f.py --engine fd --exercise american --cp put --strikes 100 --curve EUR
"""
from __future__ import annotations

import argparse
import csv
import json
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
from heston_hull_white import (CurveData, _otype, add_implied_vols, build_market as _hhw_market,  # noqa: E402
                               curve_from_csv, curve_from_sandbox, load_config, parse_strikes)

_DC = ql.Actual365Fixed()
_CAL = ql.NullCalendar()
ALL_ENGINES = ("fd", "mc", "hhw1", "heston")
SCHEMES = {"hundsdorfer": ql.FdmSchemeDesc.Hundsdorfer, "douglas": ql.FdmSchemeDesc.Douglas,
           "craigsneyd": ql.FdmSchemeDesc.CraigSneyd, "modcraigsneyd": ql.FdmSchemeDesc.ModifiedCraigSneyd}


@dataclass
class HG2Params:
    s0: float = 100.0
    q: float = 0.0
    v0: float = 0.04
    kappa: float = 1.5
    theta: float = 0.04
    sigma: float = 0.5        # vol of variance
    rho: float = -0.7         # corr(S, v)
    a: float = 0.05           # G2 x-factor mean reversion
    sigma_x: float = 0.01     # G2 x-factor vol
    b: float = 0.3            # G2 y-factor mean reversion
    sigma_y: float = 0.008    # G2 y-factor vol
    rho_xy: float = -0.5      # corr(x, y)
    rho_sx: float = 0.3       # corr(S, x)
    rho_sy: float = 0.1       # corr(S, y)

    def corr(self) -> np.ndarray:
        """Correlation matrix of (W_S, W_v, W_x, W_y)."""
        return np.array([[1.0, self.rho, self.rho_sx, self.rho_sy],
                         [self.rho, 1.0, 0.0, 0.0],
                         [self.rho_sx, 0.0, 1.0, self.rho_xy],
                         [self.rho_sy, 0.0, self.rho_xy, 1.0]])

    def check(self):
        ev = np.linalg.eigvalsh(self.corr())
        if ev.min() <= 1e-10:
            raise ValueError(f"correlation matrix (S, v, x, y) is not positive definite (min eigenvalue {ev.min():.3g})")
        if 2 * self.kappa * self.theta < self.sigma ** 2:
            print(f"  note: Feller condition violated (2 kappa theta = {2 * self.kappa * self.theta:.4f} "
                  f"< sigma^2 = {self.sigma ** 2:.4f})")
        return self


def _hhw1_params(p: HG2Params):
    """One-factor view (x factor only) for the heston / hhw1 reference engines."""
    from heston_hull_white import HHWParams
    return HHWParams(s0=p.s0, q=p.q, v0=p.v0, kappa=p.kappa, theta=p.theta, sigma=p.sigma, rho=p.rho,
                     a=p.a, sigma_r=p.sigma_x, rho_sr=p.rho_sx)


# --------------------------------------------------------------------------------- 4-D operator
def _qarr(x: np.ndarray) -> ql.Array:
    out = ql.Array(len(x))
    for i, val in enumerate(x.tolist()):
        out[i] = val
    return out


def _nparr(a: ql.Array) -> np.ndarray:
    return np.fromiter(a, float, len(a))


class HestonG2Op:
    """Callback object for ql.FdmLinearOpCompositeProxy. Directions: 0 = ln S, 1 = v, 2 = x, 3 = y.

    L u = (x + y + phi(t) - q - v/2) u_s + v/2 u_ss                      direction 0
        + kappa (theta - v) u_v + sigma^2 v / 2 u_vv                      direction 1
        + G2 part in x, y incl. the x-y cross term and -(x + y + phi) u   ql.FdmG2Op (directions 2, 3)
        + rho sigma v u_sv + rho_sx sigma_x sqrt(v) u_sx + rho_sy sigma_y sqrt(v) u_sy
    """

    def __init__(self, mesher, g2model, p: HG2Params, rts):
        self.p, self.rts = p, rts
        self.n = mesher.layout().size()
        self.g2 = ql.FdmG2Op(mesher, g2model, 2, 3)
        V = mesher.locations(1)
        X, Y = mesher.locations(2), mesher.locations(3)
        sqv = _qarr(np.sqrt(np.maximum(_nparr(V), 0.0)))
        self.d1s = ql.FirstDerivativeOp(0, mesher)
        self.base = X + Y + V * (-0.5) + (-p.q)
        self.sdiff = ql.SecondDerivativeOp(0, mesher).mult(V * 0.5)
        self.vop = (ql.FirstDerivativeOp(1, mesher).mult(V * (-p.kappa) + p.kappa * p.theta)
                    .add(ql.SecondDerivativeOp(1, mesher).mult(V * (0.5 * p.sigma ** 2))))
        self.m_sv, self.c_sv = ql.SecondOrderMixedDerivativeOp(0, 1, mesher), V * (p.rho * p.sigma)
        self.m_sx, self.c_sx = ql.SecondOrderMixedDerivativeOp(0, 2, mesher), sqv * (p.rho_sx * p.sigma_x)
        self.m_sy, self.c_sy = ql.SecondOrderMixedDerivativeOp(0, 3, mesher), sqv * (p.rho_sy * p.sigma_y)
        self.sop = None

    def phi(self, t: float) -> float:
        p = self.p
        f = self.rts.forwardRate(t, t + 1e-4, ql.Continuous, ql.NoFrequency, True).rate()
        ea = (1 - math.exp(-p.a * t)) / p.a
        eb = (1 - math.exp(-p.b * t)) / p.b
        return f + 0.5 * (p.sigma_x * ea) ** 2 + 0.5 * (p.sigma_y * eb) ** 2 + p.rho_xy * p.sigma_x * ea * p.sigma_y * eb

    # --- FdmLinearOpComposite interface
    def size(self):
        return 4

    def setTime(self, t1, t2):
        self.g2.setTime(t1, t2)
        ph = 0.5 * (self.phi(t1) + self.phi(t2))
        self.sop = self.d1s.mult(self.base + ph).add(self.sdiff)

    def apply(self, u):
        return self.sop.apply(u) + self.vop.apply(u) + self.g2.apply(u) + self.apply_mixed(u)

    def apply_mixed(self, u):
        return (self.m_sv.apply(u) * self.c_sv + self.m_sx.apply(u) * self.c_sx + self.m_sy.apply(u) * self.c_sy
                + self.g2.apply_mixed(u))

    def apply_direction(self, d, u):
        if d == 0:
            return self.sop.apply(u)
        if d == 1:
            return self.vop.apply(u)
        return self.g2.apply_direction(d, u)

    def solve_splitting(self, d, u, s):
        if d == 0:
            return self.sop.solve_splitting(u, s, 1.0)
        if d == 1:
            return self.vop.solve_splitting(u, s, 1.0)
        return self.g2.solve_splitting(d, u, s)

    def preconditioner(self, u, s):
        return self.solve_splitting(0, u, s)


def fd_price_one(p: HG2Params, curve: CurveData, days: int, K: float, cp: str, exercise: str, opts: dict) -> float:
    m = _hhw_market(_hhw1_params(p), curve)        # QL curve, Heston process (same conventions as the 1F pricer)
    today, rts, qts, spot, hproc = m["today"], m["rts"], m["qts"], m["spot"], m["hproc"]
    T = days / 365.0
    tg, xg, vg, gx, gy = opts.get("fd_grid", (50, 80, 25, 10, 10))
    vm = ql.FdmHestonVarianceMesher(int(vg), hproc, T, 10, 1e-4)
    bsp = ql.BlackScholesMertonProcess(spot, qts, rts, ql.BlackVolTermStructureHandle(
        ql.BlackConstantVol(today, _CAL, vm.volaEstimate(), _DC)))
    sm = ql.FdmBlackScholesMesher(int(xg), bsp, T, K, None, None, 1e-4, 1.5, (K, 0.1))
    xm = ql.FdmSimpleProcess1dMesher(int(gx), ql.OrnsteinUhlenbeckProcess(p.a, max(p.sigma_x, 1e-10)), T, 1, 1e-4)
    ym = ql.FdmSimpleProcess1dMesher(int(gy), ql.OrnsteinUhlenbeckProcess(p.b, max(p.sigma_y, 1e-10)), T, 1, 1e-4)
    mesher = ql.FdmMesherComposite(sm, vm, xm, ym)
    g2 = ql.G2(rts, p.a, max(p.sigma_x, 1e-10), p.b, max(p.sigma_y, 1e-10), p.rho_xy)
    cb = HestonG2Op(mesher, g2, p, rts)
    op = ql.FdmLinearOpCompositeProxy(cb)
    payoff = ql.PlainVanillaPayoff(_otype(cp), float(K))
    calc = ql.FdmLogInnerValue(payoff, mesher, 0)
    mat = today + int(days)
    ex = ql.AmericanExercise(today, mat) if exercise == "american" else ql.EuropeanExercise(mat)
    cond = ql.FdmStepConditionComposite.vanillaComposite(ql.DividendSchedule(), ex, mesher, calc, today, _DC)
    desc = ql.FdmSolverDesc(mesher, ql.FdmBoundaryConditionSet(), cond, calc, T, int(tg),
                            int(opts.get("fd_damping", 0)))
    scheme = SCHEMES[opts.get("fd_scheme", "hundsdorfer")]()
    solver = ql.Fdm4dimSolver(desc, scheme, op)
    return float(solver.interpolateAt([math.log(p.s0), p.v0, 0.0, 0.0]))


def _fd_task(job) -> dict:
    p, curve, days, K, cp, exercise, opts = job
    t0 = time.perf_counter()
    try:
        px, err = fd_price_one(p, curve, days, K, cp, exercise, opts), ""
    except RuntimeError as e:
        px, err = float("nan"), str(e).splitlines()[0][:120]
    return dict(engine="fd", K=float(K), cp=cp, price=px, se=float("nan"),
                ms=(time.perf_counter() - t0) * 1e3, error=err)


# ------------------------------------------------------------------------------------ numpy G2 MC
def _F(c: float, h: float) -> float:
    return h if abs(c * h) < 1e-10 else (1.0 - math.exp(-c * h)) / c


_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)


def _g2_cov(p: HG2Params, h: float) -> np.ndarray:
    """Covariance of (dW_x, dW_y, eps_x, I_x, eps_y, I_y) over a step of length h.

    Each entry is a Wiener integral with kernel k(u), u = time to the step end:
        dW: 1,   eps (x increment): s e^{-a u},   I (integral of x): s (1 - e^{-a u}) / a
    so Cov = rho_ij * int_0^h k_i(u) k_j(u) du, done with 64-point Gauss-Legendre (smooth kernels -> exact
    to machine precision for any step).
    """
    u = 0.5 * h * (_GL_X + 1.0)
    wq = 0.5 * h * _GL_W
    facs = [(p.a, p.sigma_x), (p.b, p.sigma_y)]
    ker, owner = [], []
    for f, (a, s) in enumerate(facs):
        ker.append(np.ones_like(u)); owner.append(f)
    for f, (a, s) in enumerate(facs):
        ker.append(s * np.exp(-a * u)); owner.append(f)
        ker.append(s * (u if a < 1e-12 else (1 - np.exp(-a * u)) / a)); owner.append(f)
    rho = np.array([[1.0, p.rho_xy], [p.rho_xy, 1.0]])
    K = np.array(ker)
    C = (K * wq) @ K.T
    return C * rho[np.ix_(owner, owner)]


def _lin(M: np.ndarray, Z) -> list:
    """M @ Z for a tiny matrix M and long rows Z, as plain elementwise ops. numpy's BLAS matmul would start
    several threads per call, which oversubscribes the cores when paths run in parallel worker processes."""
    return [sum(M[i, j] * Z[j] for j in range(M.shape[1]) if M[i, j] != 0.0) + 0.0 * Z[0]
            for i in range(M.shape[0])]


def _var_int_r(p: HG2Params, t: np.ndarray) -> np.ndarray:
    """Var(int_0^t (x + y) du)."""
    out = []
    for tt in np.atleast_1d(t):
        if tt <= 0:
            out.append(0.0)
            continue
        C = _g2_cov(p, float(tt))
        out.append(C[3, 3] + C[5, 5] + 2 * C[3, 5])
    return np.asarray(out)


def _mc_chunk(job) -> dict:
    p, curve, T, strikes, cps, n_paths, steps, seed, antithetic, batch = job
    rng = np.random.default_rng(seed)
    n = max(int(steps), 1)
    h = T / n
    tg = np.linspace(0.0, T, n + 1)
    V = _var_int_r(p, tg)
    lnP = np.log(curve.df(tg))
    phi = (lnP[:-1] - lnP[1:]) + 0.5 * np.diff(V)
    C = _g2_cov(p, h)
    w, U = np.linalg.eigh(C)
    M = U * np.sqrt(np.clip(w, 0.0, None))                 # G = M z, robust for near-singular C
    ex, ey = math.exp(-p.a * h), math.exp(-p.b * h)
    bx, by = _F(p.a, h), _F(p.b, h)
    R = np.array([[1.0, p.rho_xy], [p.rho_xy, 1.0]])
    al, be = np.linalg.solve(R, [p.rho_sx, p.rho_sy])      # dW_S = rho dW_v + al dW_x + be dW_y + g dW_perp
    g = math.sqrt(max(1.0 - p.rho ** 2 - (al * p.rho_sx + be * p.rho_sy), 0.0))
    K = np.asarray(strikes, float)[None, :]
    sgn = np.where(np.asarray(cps) == "C", 1.0, -1.0)[None, :]
    y0 = p.s0 * math.exp(-p.q * T)
    acc = {k: np.zeros(K.shape[1]) for k in ("sp", "spp", "spy")}
    acc.update(sy=0.0, syy=0.0, sd=0.0, n=0)
    sh = math.sqrt(h)
    done = 0
    while done < n_paths:
        m = min(batch, n_paths - done)
        m += m % 2 if antithetic else 0
        half = m // 2 if antithetic else m
        x = np.zeros(m)
        y = np.zeros(m)
        ir = np.zeros(m)
        lns = np.full(m, math.log(p.s0))
        v = np.full(m, p.v0)
        for k in range(n):
            z = rng.standard_normal((8, half))
            if antithetic:
                z = np.concatenate([z, -z], axis=1)
            G = _lin(M, z[:6])                               # dWx, dWy, eps_x, I_x, eps_y, I_y
            zv, zp = z[6], z[7]
            vp = np.maximum(v, 0.0)
            sv = np.sqrt(vp)
            inc = x * bx + G[3] + y * by + G[5]              # int (x + y) over the step
            x = x * ex + G[2]
            y = y * ey + G[4]
            ir += inc
            dws = p.rho * zv * sh + al * G[0] + be * G[1] + g * zp * sh
            lns += inc + phi[k] - p.q * h - 0.5 * vp * h + sv * dws
            v = v + p.kappa * (p.theta - vp) * h + p.sigma * sv * sh * zv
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


def mc_strip(p, curve, T, legs, paths, steps_per_year, seed, antithetic, cv, workers, batch=50_000):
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


# ---------------------------------------------------------------------------------------- driver
def price_strip(p: HG2Params, curve: CurveData, T: float, legs, engine: str, workers: int = 1,
                exercise: str = "european", opts: dict | None = None):
    opts = opts or {}
    days = max(int(round(T * 365.0)), 1)
    Teff = days / 365.0
    legs = [(float(k), c) for k, c in legs]
    if engine == "mc":
        if exercise != "european":
            raise ValueError("mc engine is European only (use fd for American)")
        return mc_strip(p, curve, Teff, legs, opts.get("paths", 200_000), opts.get("steps_per_year", 365),
                        opts.get("seed", 42), opts.get("antithetic", True), opts.get("cv", True), workers)
    if engine in ("heston", "hhw1"):
        if exercise != "european":
            raise ValueError(f"{engine} is European only (use fd for American)")
        from heston_hull_white import price_strip as ps1
        p1 = _hhw1_params(p)
        if engine == "hhw1" and p1.rho_sr < 0:
            raise ValueError("hhw1 (QuantLib H1HW) needs rho_sx >= 0")
        rows, info = ps1(p1, curve, Teff, legs, "h1hw" if engine == "hhw1" else "heston", 1, exercise, opts)
        for r in rows:
            r["engine"] = engine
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
    ap.add_argument("--engine", default="all", help="comma list of fd,mc,hhw1,heston or 'all'")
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
    for f in fields(HG2Params):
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
    ap.add_argument("--fd-grid", default="50,80,25,10,10", help="tGrid,sGrid,vGrid,xGrid,yGrid")
    ap.add_argument("--fd-damping", type=int, default=0)
    ap.add_argument("--fd-scheme", default="hundsdorfer", choices=sorted(SCHEMES))
    ap.add_argument("--integration-order", type=int, default=144)
    ap.add_argument("--bench", action="store_true", help="also time each engine serially")
    ap.add_argument("--out", default=None, help="CSV path (default results/hhw2f_<timestamp>.csv)")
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

    base = asdict(HG2Params())
    for f in fields(HG2Params):
        if getattr(a, f.name) is not None:
            base[f.name] = getattr(a, f.name)
    p = HG2Params(**base).check()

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
        engines = ["fd"]
    workers = os.cpu_count() if a.workers == -1 else max(a.workers, 1)
    fdg = tuple(int(x) for x in str(a.fd_grid).split(","))
    opts = dict(paths=a.paths, steps_per_year=a.steps_per_year, seed=a.seed, antithetic=not a.no_antithetic,
                cv=not a.no_cv, fd_grid=fdg, fd_damping=a.fd_damping, fd_scheme=a.fd_scheme,
                integration_order=a.integration_order)

    P = float(curve.df(Teff))
    exp_date = (date.fromisoformat(curve.asof) + timedelta(days=days)).isoformat()
    print(f"Heston-G2++ | curve: {curve.label} (asof {curve.asof}) | T={Teff:.4f}y ({days}d, expiry {exp_date}) "
          f"P(0,T)={P:.6f}")
    print("  params: " + ", ".join(f"{k}={v:g}" for k, v in asdict(p).items()))
    print(f"  {len(legs)} options x engines {engines} | {a.exercise} | workers={workers} | fd grid {fdg} "
          f"({int(np.prod(fdg[1:])):,} nodes)")

    all_rows = []
    for eng in engines:
        try:
            rows, info = price_strip(p, curve, Teff, legs, eng, workers, a.exercise, opts)
        except ValueError as e:
            print(f"  {eng:7s} skipped: {e}")
            continue
        line = f"  {eng:7s} {info['ms']:9.1f} ms wall (workers={info['workers']})"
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
    hdr += "".join(f" {'iv_' + e:>9s}" for e in engines) + ("  mc_se" if "mc" in engines else "")
    print(hdr)
    for (cp, k), d in sorted(by.items()):
        s = f"{cp:2s} {k:9.3f}" + "".join(f" {d[e]['price']:11.5f}" if e in d else " " * 12 for e in engines)
        s += "".join(f" {d[e]['iv'] * 100:8.3f}%" if e in d and np.isfinite(d[e]['iv']) else " " * 10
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
                print(f"  put-call parity {e:7s} max |err| = {max(par):.2e}")

    out = Path(a.out) if a.out else HERE / "results" / f"hhw2f_{datetime.now():%Y%m%d_%H%M%S}.csv"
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
        ax.set_title(f"Heston-G2++ smile, expiry {exp_date} (T={Teff:.2f}y)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        png = out.with_suffix(".png")
        fig.savefig(png, dpi=130)
        print(f"  wrote {png}")
    return all_rows


if __name__ == "__main__":
    main()

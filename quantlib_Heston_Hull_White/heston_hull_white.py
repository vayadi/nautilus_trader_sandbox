"""Option pricing under the Heston-Hull-White hybrid model with QuantLib, with a parallel strike strip.

Model (risk-neutral):
    dS/S = (r_t - q) dt + sqrt(v) dW_S
    dv   = kappa (theta - v) dt + sigma sqrt(v) dW_v            corr(W_S, W_v) = rho
    dr   = (theta_HW(t) - a r) dt + sigma_r dW_r               corr(W_S, W_r) = rho_sr,  corr(W_v, W_r) = 0
Hull-White is fitted to the discount curve (flat rate, a CSV of nodes, or the curves cached by
model_SV_LMM/sv_lmm_data.py for USD / EUR / HUF).

Engines (--engine, comma list or "all"):
    h1hw    ql.AnalyticH1HWEngine             semi-analytic H1-HW (Grzelak-Oosterlee), rho_sr >= 0    fast
    hhw     ql.AnalyticHestonHullWhiteEngine  exact characteristic function, rho_sr forced to 0     fast
    fd      ql.FdHestonHullWhiteVanillaEngine 3-D PDE (x, v, r), any rho_sr, European or American    slow
    mc      QuantLib Monte Carlo: ql HybridHestonHullWhiteProcess paths from ql MultiPathGenerator
            (Mersenne-Twister + antithetic, or Sobol + Brownian bridge with --rng sobol), each path valued for
            every strike as payoff / numeraire (what MCHestonHullWhiteEngine does), discounted-stock control
            variate. Needs the small C++ add-on: bash build_hhw_mc_ext.sh (see README).
    mc_engine  QuantLib's packaged MCHestonHullWhiteEngine, one run per strike (slower; same add-on)
    mc_np   numpy Monte Carlo (exact OU short rate + integral, full-truncation Heston, antithetic,
            control variate); no add-on needed
    heston  ql.AnalyticHestonEngine on the same curve with deterministic rates (reference: rate-vol off)
(The pip QuantLib wheel does not export HybridHestonHullWhiteProcess / MCHestonHullWhiteEngine, hence the add-on.)

Multiprocessing (--workers N, -1 = all cores):
    QuantLib engines: the strike strip is split across a ProcessPoolExecutor (one strike per task for fd,
    one block per worker for the analytic engines; each worker builds its own QuantLib objects).
    mc / mc_np: paths are split across workers (independent seeds, or disjoint Sobol blocks), sums merged.
    mc_engine: one strike per task.

Examples:
    python heston_hull_white.py                                         # demo strip, all engines
    python heston_hull_white.py --engine fd --moneyness 0.7:1.3:0.05 --workers -1 --bench
    python heston_hull_white.py --engine h1hw,mc --curve USD --T 2 --rho-sr 0.4 --plot
    python heston_hull_white.py --engine fd --exercise american --cp put --strikes 90,100,110 -w 3
    python heston_hull_white.py --expiry 2027-06-18 --curve USD --engine h1hw,fd -w 6
    python heston_hull_white.py --config hhw_config_example.json                 # params + run settings
    python heston_hull_white.py --params hhw_params_example.json --curve-csv zeros.csv --curve-quote zero_cc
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
SANDBOX = HERE.parent
_DC = ql.Actual365Fixed()
_CAL = ql.NullCalendar()
QL_ENGINES = ("h1hw", "hhw", "fd", "heston")
ALL_ENGINES = ("h1hw", "hhw", "fd", "mc", "heston")
MC_ENGINES = ("mc", "mc_engine", "mc_np")
DEFAULT_STEPS = {"mc": 100, "mc_engine": 100, "mc_np": 365}   # per year; QuantLib's QE/BSM-HW scheme needs fewer
EXT_HINT = "QuantLib HHW Monte Carlo add-on not built: run  bash build_hhw_mc_ext.sh  (or use --engine mc_np)"


def _ext():
    """The compiled QuantLib add-on (ql_ext/hhw_mc_ext.cpp), or None if it has not been built."""
    try:
        import hhw_mc_ext
        return hhw_mc_ext
    except ImportError:
        return None


def _curve_nodes(curve: "CurveData"):
    days, dfs, seen = [], [], set()
    for t, ld in zip(curve.t, curve.logdf):
        d = int(round(float(t) * 365.0))
        if d in seen:
            continue
        seen.add(d)
        days.append(d)
        dfs.append(float(curve.df(d / 365.0)))
    dfs[0] = 1.0
    return days, dfs


# ------------------------------------------------------------------------------------------ inputs
@dataclass
class HHWParams:
    s0: float = 100.0
    q: float = 0.0            # continuous dividend / carry yield
    v0: float = 0.04          # Heston initial variance
    kappa: float = 1.5
    theta: float = 0.04
    sigma: float = 0.5        # vol of variance
    rho: float = -0.7         # corr(S, v)
    a: float = 0.05           # Hull-White mean reversion
    sigma_r: float = 0.01     # Hull-White short-rate vol (absolute)
    rho_sr: float = 0.3       # corr(S, r)

    def check(self):
        if self.rho ** 2 + self.rho_sr ** 2 >= 1.0:
            raise ValueError("need rho^2 + rho_sr^2 < 1 (correlation matrix with corr(v, r) = 0)")
        if 2 * self.kappa * self.theta < self.sigma ** 2:
            print(f"  note: Feller condition violated (2 kappa theta = {2 * self.kappa * self.theta:.4f} "
                  f"< sigma^2 = {self.sigma ** 2:.4f}); fine for QuantLib, MC needs more steps")
        return self


@dataclass
class CurveData:
    """Discount curve as a picklable log-DF grid (Act/365F year fractions from asof)."""
    t: np.ndarray
    logdf: np.ndarray
    asof: str
    label: str

    def df(self, t):
        return np.exp(np.interp(np.asarray(t, float), self.t, self.logdf))

    @classmethod
    def flat(cls, rate: float, asof: str, tmax: float = 60.0) -> "CurveData":
        t = np.linspace(0.0, tmax, int(tmax * 48) + 1)
        return cls(t, -rate * t, asof, f"flat {rate:.4%}")

    @classmethod
    def from_nodes(cls, asof: str, tenors, rates_pct, quote: str, label: str) -> "CurveData":
        sys.path.insert(0, str(SANDBOX / "model_SV_LMM"))
        from sv_lmm import build_curve                       # QuantLib bootstrap (par_sa / par_annual / zero_cc)
        c = build_curve(date.fromisoformat(asof), tenors, rates_pct, quote, label=label)
        return cls(np.asarray(c.t, float), np.asarray(c.logdf, float), asof, label)


def curve_from_sandbox(ccy: str, asof: str | None) -> CurveData:
    """Last (or --asof) curve from model_SV_LMM/data/<CCY>/curve_history.csv (no download)."""
    d = SANDBOX / "model_SV_LMM" / "data" / ccy.upper()
    meta = json.loads((d / "curve_meta.json").read_text())
    with open(d / "curve_history.csv", newline="") as fh:
        rows = list(csv.reader(fh))
    head, body = rows[0], rows[1:]
    if asof:
        body = [r for r in body if r[0] <= asof]
    if not body:
        raise SystemExit(f"no {ccy} curve on/before {asof} in {d}")
    row = body[-1]
    ten, val = [], []
    for h, x in zip(head[1:], row[1:]):
        if x not in ("", "nan"):
            ten.append(float(h))
            val.append(float(x))
    return CurveData.from_nodes(row[0], ten, val, meta["quote"], f"{ccy.upper()} {meta['source']} {row[0]}")


def curve_from_csv(path: str, quote: str, asof: str) -> CurveData:
    """CSV with columns tenor (years) and rate (percent)."""
    with open(path, newline="") as fh:
        rd = csv.DictReader(fh)
        rows = [(float(r["tenor"]), float(r["rate"])) for r in rd if r.get("rate") not in (None, "")]
    if quote == "zero_cc" and len(rows) < 3:      # allow tiny zero curves without the bootstrapper
        t = np.linspace(0, 60, 2881)
        z = np.interp(t, [x[0] for x in rows], [x[1] / 100 for x in rows])
        return CurveData(t, -z * t, asof, Path(path).name)
    return CurveData.from_nodes(asof, [r[0] for r in rows], [r[1] for r in rows], quote, Path(path).name)


# ------------------------------------------------------------------------------- QuantLib market
def _qdate(s: str) -> ql.Date:
    d = date.fromisoformat(s)
    return ql.Date(d.day, d.month, d.year)


def build_market(p: HHWParams, curve: CurveData) -> dict:
    today = _qdate(curve.asof)
    ql.Settings.instance().evaluationDate = today
    dates, dfs, seen = [], [], set()
    for t, ld in zip(curve.t, curve.logdf):
        d = today + int(round(t * 365.0))
        if d.serialNumber() in seen:
            continue
        seen.add(d.serialNumber())
        dates.append(d)
        dfs.append(float(curve.df(int(round(t * 365.0)) / 365.0)))   # DF at the node's whole-day time
    dfs[0] = 1.0
    ts = ql.DiscountCurve(dates, dfs, _DC, _CAL)
    ts.enableExtrapolation()
    rts = ql.YieldTermStructureHandle(ts)
    qts = ql.YieldTermStructureHandle(ql.FlatForward(today, p.q, _DC))
    spot = ql.QuoteHandle(ql.SimpleQuote(p.s0))
    hproc = ql.HestonProcess(rts, qts, spot, p.v0, p.kappa, p.theta, p.sigma, p.rho)
    heston = ql.HestonModel(hproc)
    sr = max(p.sigma_r, 1e-10)                 # QuantLib rejects sigma = 0; 1e-10 is the Heston limit
    hw = ql.HullWhite(rts, p.a, sr)
    hwproc = ql.HullWhiteProcess(rts, p.a, sr)
    return dict(today=today, ts=ts, rts=rts, qts=qts, spot=spot, hproc=hproc, heston=heston, hw=hw,
                hwproc=hwproc)


def make_engine(name: str, m: dict, p: HHWParams, opts: dict):
    order = int(opts.get("integration_order", 144))
    if name == "h1hw":
        return ql.AnalyticH1HWEngine(m["heston"], m["hw"], p.rho_sr, order)
    if name == "hhw":
        return ql.AnalyticHestonHullWhiteEngine(m["heston"], m["hw"], order)
    if name == "heston":
        return ql.AnalyticHestonEngine(m["heston"], order)
    if name == "fd":
        tg, xg, vg, rg = opts.get("fd_grid", (50, 100, 40, 20))
        return ql.FdHestonHullWhiteVanillaEngine(m["heston"], m["hwproc"], p.rho_sr, int(tg), int(xg), int(vg),
                                                 int(rg), int(opts.get("fd_damping", 0)), True)
    raise ValueError(name)


def _otype(cp: str):
    return ql.Option.Call if cp == "C" else ql.Option.Put


def _ql_block(job) -> list[dict]:
    """Worker: price a block of (K, cp) with one QuantLib engine. Builds its own objects (not picklable)."""
    p, curve, days, legs, engine, exercise, opts = job
    m = build_market(p, curve)
    eng = make_engine(engine, m, p, opts)
    mat = m["today"] + int(days)
    ex = ql.AmericanExercise(m["today"], mat) if exercise == "american" else ql.EuropeanExercise(mat)
    out = []
    for K, cp in legs:
        opt = ql.VanillaOption(ql.PlainVanillaPayoff(_otype(cp), float(K)), ex)
        opt.setPricingEngine(eng)
        t0 = time.perf_counter()
        try:
            px, err = float(opt.NPV()), ""
        except RuntimeError as e:  # noqa: PERF203
            px, err = float("nan"), str(e).splitlines()[0][:120]
        out.append(dict(engine=engine, K=float(K), cp=cp, price=px, se=float("nan"),
                        ms=(time.perf_counter() - t0) * 1e3, error=err))
    return out


# ------------------------------------------------------------------------------------ numpy Monte Carlo
def _ou_step(a: float, s: float, h: float):
    """Exact moments over one step of x (dx = -a x dt + s dW, x the HW deviation) and I = int x dt."""
    if a * h < 1e-6:
        e, b1 = 1.0 - a * h, h
        vx, vi, cov = s * s * h, s * s * h ** 3 / 3.0, s * s * h * h / 2.0
    else:
        e = math.exp(-a * h)
        b1 = (1.0 - e) / a
        vx = s * s / (2 * a) * (1 - e * e)
        vi = s * s / (a * a) * (h - 2 * (1 - e) / a + (1 - e * e) / (2 * a))
        cov = s * s / (2 * a * a) * (1 - e) ** 2
    sx = math.sqrt(max(vx, 0.0))
    ir = cov / sx if sx > 0 else 0.0
    i4 = math.sqrt(max(vi - ir * ir, 0.0))
    return e, b1, sx, ir, i4


def _var_int_x(a: float, s: float, t):
    """Var(int_0^t x du) for x(0) = 0."""
    t = np.asarray(t, float)
    if a < 1e-8:
        return s * s * t ** 3 / 3.0
    return s * s / (a * a) * (t - 2 * (1 - np.exp(-a * t)) / a + (1 - np.exp(-2 * a * t)) / (2 * a))


def _mc_chunk(job) -> dict:
    """Worker: simulate n paths, return per-strike sums for payoff P, control Y = D*S_T, and P*Y."""
    p, curve, T, strikes, cps, n_paths, steps, seed, antithetic, batch = job
    rng = np.random.default_rng(seed)
    n = max(int(steps), 1)
    h = T / n
    tg = np.linspace(0.0, T, n + 1)
    V = _var_int_x(p.a, p.sigma_r, tg)
    lnP = np.log(curve.df(tg))
    phi = (lnP[:-1] - lnP[1:]) + 0.5 * np.diff(V)          # int phi(t) dt per step (HW deterministic part)
    e, b1, sx, ir, i4 = _ou_step(p.a, p.sigma_r, h)
    c3 = math.sqrt(max(1.0 - p.rho ** 2 - p.rho_sr ** 2, 0.0))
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
        ix = np.zeros(m)
        lns = np.full(m, math.log(p.s0))
        v = np.full(m, p.v0)
        for k in range(n):
            z = rng.standard_normal((4, half))
            if antithetic:
                z = np.concatenate([z, -z], axis=1)
            zv, zr, z3, z4 = z
            vp = np.maximum(v, 0.0)
            sv = np.sqrt(vp * h)
            inc = x * b1 + ir * zr + i4 * z4                 # int x over the step (exact, given x_t)
            x = x * e + sx * zr
            ix += inc
            zs = p.rho * zv + p.rho_sr * zr + c3 * z3
            lns += inc + phi[k] - p.q * h - 0.5 * vp * h + sv * zs
            v = v + p.kappa * (p.theta - vp) * h + p.sigma * sv * zv   # full truncation
        D = math.exp(lnP[-1] - 0.5 * V[-1]) * np.exp(-ix)   # = exp(-int r dt), E[D] = P(0,T)
        S = np.exp(lns)
        pay = D[:, None] * np.maximum(sgn * (S[:, None] - K), 0.0)
        y = D * S - y0                                         # E[y] = 0 exactly (discounted forward)
        dsum = D
        if antithetic:
            pay = 0.5 * (pay[:half] + pay[half:])
            y = 0.5 * (y[:half] + y[half:])
            dsum = 0.5 * (D[:half] + D[half:])
        acc["sp"] += pay.sum(0)
        acc["spp"] += (pay * pay).sum(0)
        acc["spy"] += (pay * y[:, None]).sum(0)
        acc["sy"] += float(y.sum())
        acc["syy"] += float((y * y).sum())
        acc["sd"] += float(dsum.sum())
        acc["n"] += pay.shape[0]
        done += m
    return acc


def _ql_mc_chunk(job) -> dict:
    """Worker: QuantLib hybrid-process paths via the C++ add-on; returns the same sums as _mc_chunk."""
    p, curve, days, strikes, cps, samples, steps, seed, antithetic, rng, offset, disc = job
    ext = _ext()
    d = date.fromisoformat(curve.asof)
    cd, dfs = _curve_nodes(curve)
    r = ext.simulate_strip(d.year, d.month, d.day, cd, dfs, p.s0, p.q, p.v0, p.kappa, p.theta, p.sigma, p.rho,
                           p.a, p.sigma_r, p.rho_sr, int(days), [float(k) for k in strikes], list(cps), int(steps),
                           int(samples), bool(antithetic), int(seed), rng, int(offset), disc)
    return {k: (np.asarray(v, float) if isinstance(v, list) else v) for k, v in r.items()}


def mc_strip(p, curve, T, legs, paths, steps_per_year, seed, antithetic, cv, workers, batch=50_000,
             kind="mc_np", rng="pseudo", disc="bsm_hw"):
    strikes = [k for k, _ in legs]
    cps = [c for _, c in legs]
    steps = max(int(math.ceil(T * steps_per_year)), 1)
    nj = max(int(workers), 1)
    per = int(math.ceil(paths / nj))
    seeds = np.random.SeedSequence(seed).spawn(nj)
    if kind == "mc":
        if _ext() is None:
            raise ValueError(EXT_HINT)
        days = max(int(round(T * 365.0)), 1)
        anti = antithetic and rng == "pseudo"
        samples = per // 2 if anti else per
        jobs = [(p, curve, days, strikes, cps, samples, steps, int(s.generate_state(1)[0]), anti, rng,
                 i * samples if rng == "sobol" else 0, disc) for i, s in enumerate(seeds)]
        fn = _ql_mc_chunk
    else:
        anti = antithetic
        jobs = [(p, curve, T, strikes, cps, per, steps, s, antithetic, batch) for s in seeds]
        fn = _mc_chunk
    t0 = time.perf_counter()
    if nj > 1:
        with ProcessPoolExecutor(max_workers=nj) as ex:
            parts = list(ex.map(fn, jobs))
    else:
        parts = [fn(j) for j in jobs]
    el = (time.perf_counter() - t0) * 1e3
    tot = {k: sum(pt[k] for pt in parts) for k in parts[0]}
    n = tot["n"]
    mp, my = tot["sp"] / n, tot["sy"] / n
    vp = tot["spp"] / n - mp ** 2
    vy = tot["syy"] / n - my ** 2
    cpy = tot["spy"] / n - mp * my
    if cv and vy > 0:
        beta = cpy / vy
        price = mp - beta * my
        var = np.maximum(vp - cpy ** 2 / vy, 0.0)
    else:
        price, var = mp, vp
    se = np.sqrt(var / n)
    if kind == "mc" and rng == "sobol":
        se = np.full_like(se, np.nan)          # quasi-MC: the iid standard error does not apply
    df_err = tot["sd"] / n / float(curve.df(T)) - 1.0
    rows = [dict(engine=kind, K=float(k), cp=c, price=float(pr), se=float(s), ms=el / len(legs), error="")
            for k, c, pr, s in zip(strikes, cps, price, se)]
    info = dict(paths=n * (2 if anti else 1), steps=steps, workers=nj, ms=el, df_check=df_err)
    return rows, info


def _ql_engine_task(job) -> list[dict]:
    """Worker: QuantLib MCHestonHullWhiteEngine for a block of strikes (one engine run per strike)."""
    p, curve, days, legs, opts = job
    ext = _ext()
    d = date.fromisoformat(curve.asof)
    cd, dfs = _curve_nodes(curve)
    anti = opts.get("antithetic", True)
    samples = int(opts.get("paths", 200_000)) // (2 if anti else 1)
    out = []
    for K, cp in legs:
        t0 = time.perf_counter()
        try:
            (px, err), = ext.price_strip(d.year, d.month, d.day, cd, dfs, p.s0, p.q, p.v0, p.kappa, p.theta,
                                         p.sigma, p.rho, p.a, p.sigma_r, p.rho_sr, int(days), [float(K)], [cp],
                                         int(opts.get("steps_per_year") or DEFAULT_STEPS["mc_engine"]), samples,
                                         bool(anti), bool(opts.get("cv", True)), int(opts.get("seed", 42)),
                                         opts.get("rng", "pseudo"), opts.get("mc_discretization", "bsm_hw"))
            e = ""
        except RuntimeError as ex_:
            px, err, e = float("nan"), float("nan"), str(ex_).splitlines()[0][:120]
        out.append(dict(engine="mc_engine", K=float(K), cp=cp, price=float(px), se=float(err),
                        ms=(time.perf_counter() - t0) * 1e3, error=e))
    return out


# ---------------------------------------------------------------------------------------- driver
def price_strip(p: HHWParams, curve: CurveData, T: float, legs, engine: str, workers: int = 1,
                exercise: str = "european", opts: dict | None = None):
    """Price [(K, 'C'|'P'), ...] with one engine. Returns (rows, info). T in years (rounded to whole days)."""
    opts = opts or {}
    days = max(int(round(T * 365.0)), 1)
    Teff = days / 365.0
    if engine in MC_ENGINES and exercise != "european":
        raise ValueError(f"{engine} is European only (use fd for American)")
    if engine in ("mc", "mc_np"):
        return mc_strip(p, curve, Teff, legs, opts.get("paths", 200_000),
                        opts.get("steps_per_year") or DEFAULT_STEPS[engine], opts.get("seed", 42),
                        opts.get("antithetic", True), opts.get("cv", True), workers, kind=engine,
                        rng=opts.get("rng", "pseudo"), disc=opts.get("mc_discretization", "bsm_hw"))
    if engine == "mc_engine":
        if _ext() is None:
            raise ValueError(EXT_HINT)
        legs = [(float(k), c) for k, c in legs]
        nw = min(max(int(workers), 1), len(legs))
        jobs = [(p, curve, days, [lg], opts) for lg in legs]
        t0 = time.perf_counter()
        if nw > 1:
            with ProcessPoolExecutor(max_workers=nw) as ex:
                rows = [r for blk in ex.map(_ql_engine_task, jobs) for r in blk]
        else:
            rows = [r for j in jobs for r in _ql_engine_task(j)]
        return rows, dict(workers=nw, ms=(time.perf_counter() - t0) * 1e3)
    if exercise == "american" and engine != "fd":
        raise ValueError(f"{engine} is European only (use fd for American)")
    if engine == "h1hw" and p.rho_sr < 0.0:
        raise ValueError(f"h1hw needs rho_sr >= 0 (QuantLib: Fourier integration unstable for rho_sr={p.rho_sr}); "
                         "use fd or mc")
    if engine == "hhw" and p.rho_sr != 0.0:
        print(f"  note: hhw engine ignores rho_sr={p.rho_sr} (exact only for corr(S, r) = 0)")
    legs = list(legs)
    nw = max(int(workers), 1)
    if nw > 1 and len(legs) > 1:
        nblk = len(legs) if engine == "fd" else min(nw, len(legs))
        blocks = [list(b) for b in np.array_split(np.array(legs, dtype=object), nblk) if len(b)]
        jobs = [(p, curve, days, [(float(k), c) for k, c in b], engine, exercise, opts) for b in blocks]
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=min(nw, len(jobs))) as ex:
            rows = [r for blk in ex.map(_ql_block, jobs) for r in blk]
    else:
        t0 = time.perf_counter()
        rows = _ql_block((p, curve, days, legs, engine, exercise, opts))
    return rows, dict(workers=nw, ms=(time.perf_counter() - t0) * 1e3)


def add_implied_vols(rows, p: HHWParams, curve: CurveData, T: float, exercise: str):
    days = max(int(round(T * 365.0)), 1)
    Teff = days / 365.0
    P = float(curve.df(Teff))
    F = p.s0 * math.exp(-p.q * Teff) / P
    for r in rows:
        r["iv"] = float("nan")
        if exercise != "european" or not np.isfinite(r["price"]):
            continue
        try:
            sd = ql.blackFormulaImpliedStdDev(_otype(r["cp"]), r["K"], F, r["price"], P)
            r["iv"] = sd / math.sqrt(Teff)
        except RuntimeError:
            pass
    return rows


def load_config(path: str, ap: argparse.ArgumentParser) -> dict:
    """Read a JSON config and turn it into argparse defaults (so explicit CLI flags still win).

    Accepts a flat object or {"model": {...HHWParams fields...}, "run": {...CLI options...}}.
    Keys are option names with "-" or "_" (e.g. "rho_sr", "fd-grid"); lists are allowed for strikes
    and fd_grid; booleans for antithetic / cv / bench / plot.
    """
    raw = json.loads(Path(path).read_text())
    flat = {}
    for k, v in raw.items():
        if k in ("model", "run") and isinstance(v, dict):
            flat.update(v)
        elif not k.startswith("_"):                        # "_comment" etc. ignored
            flat[k] = v
    dests = {act.dest for act in ap._actions}
    out = {}
    for k, v in flat.items():
        d = k.replace("-", "_")
        if d == "antithetic":
            d, v = "no_antithetic", not v
        elif d == "cv":
            d, v = "no_cv", not v
        if d in ("strikes", "fd_grid") and isinstance(v, (list, tuple)):
            v = ",".join(str(x) for x in v)
        if d not in dests or d in ("help", "params"):
            raise SystemExit(f"{path}: unknown key '{k}'")
        out[d] = v
    return out


def parse_strikes(args, s0: float) -> list[float]:
    if args.strikes:
        return [float(x) for x in args.strikes.split(",") if x.strip()]
    lo, hi, st = (float(x) for x in args.moneyness.split(":"))
    return [round(s0 * m, 6) for m in np.arange(lo, hi + st / 2, st)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", default="all", help="comma list of h1hw,hhw,fd,mc,heston or 'all'")
    ap.add_argument("--cp", default="call", choices=["call", "put", "both"])
    ap.add_argument("--exercise", default="european", choices=["european", "american"])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--T", type=float, default=None, help="maturity in years (default 1.0)")
    g.add_argument("--days", type=int, default=None, help="maturity in calendar days")
    g.add_argument("--expiry", default=None,
                   help="expiry date YYYY-MM-DD (days counted from the curve asof date, Act/365F)")
    ap.add_argument("--strikes", default=None, help="comma list of strikes")
    ap.add_argument("--moneyness", default="0.8:1.2:0.05", help="lo:hi:step as fraction of s0 (if no --strikes)")
    ap.add_argument("--params", "--config", dest="params", default=None,
                    help="JSON file: model params and/or run settings (see README); CLI flags override it")
    for f in fields(HHWParams):
        ap.add_argument(f"--{f.name.replace('_', '-')}", type=float, default=None, dest=f.name)
    cg = ap.add_mutually_exclusive_group()
    cg.add_argument("--rate", type=float, default=None, help="flat continuously-compounded rate (default 0.04)")
    cg.add_argument("--curve", default=None, help="USD|EUR|HUF from model_SV_LMM/data cache (no download)")
    cg.add_argument("--curve-csv", default=None, help="CSV with columns tenor (years), rate (percent)")
    ap.add_argument("--curve-quote", default="zero_cc", choices=["zero_cc", "par_sa", "par_annual"])
    ap.add_argument("--asof", default=None, help="curve date YYYY-MM-DD (default: last in cache / today)")
    ap.add_argument("-w", "--workers", type=int, default=1, help="processes; -1 = all cores")
    ap.add_argument("--paths", type=int, default=200_000)
    ap.add_argument("--steps-per-year", type=int, default=None,
                    help="MC time steps per year (default 100 for mc / mc_engine, 365 for mc_np)")
    ap.add_argument("--rng", default="pseudo", choices=["pseudo", "sobol"],
                    help="mc / mc_engine: Mersenne-Twister (+antithetic) or Sobol (+Brownian bridge for mc)")
    ap.add_argument("--mc-discretization", default="bsm_hw", choices=["bsm_hw", "euler"],
                    help="QuantLib HybridHestonHullWhiteProcess discretization")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-antithetic", action="store_true")
    ap.add_argument("--no-cv", action="store_true", help="disable discounted-stock control variate")
    ap.add_argument("--fd-grid", default="50,100,40,20", help="tGrid,xGrid,vGrid,rGrid")
    ap.add_argument("--fd-damping", type=int, default=0)
    ap.add_argument("--integration-order", type=int, default=144)
    ap.add_argument("--bench", action="store_true", help="also time each engine serially (workers=1)")
    ap.add_argument("--out", default=None, help="CSV path (default results/hhw_<timestamp>.csv)")
    ap.add_argument("--plot", action="store_true", help="save implied-vol smile PNG next to the CSV")
    pre, _ = ap.parse_known_args(argv)
    if pre.params:
        cfg = load_config(pre.params, ap)
        cli = sys.argv[1:] if argv is None else argv
        if any(x.split("=")[0] in ("--T", "--days", "--expiry") for x in cli):
            for k in ("T", "days", "expiry"):                  # a maturity flag on the CLI replaces the file's
                cfg.pop(k, None)
        if any(x.split("=")[0] in ("--strikes", "--moneyness") for x in cli):
            for k in ("strikes", "moneyness"):                 # same for the strike grid
                cfg.pop(k, None)
        ap.set_defaults(**cfg)
    a = ap.parse_args(argv)

    base = asdict(HHWParams())
    for f in fields(HHWParams):
        if getattr(a, f.name) is not None:
            base[f.name] = getattr(a, f.name)
    p = HHWParams(**base).check()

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
        T = days / 365.0
    else:
        T = a.days / 365.0 if a.days else (a.T if a.T is not None else 1.0)
    days = max(int(round(T * 365.0)), 1)
    Teff = days / 365.0
    strikes = parse_strikes(a, p.s0)
    cps = {"call": ["C"], "put": ["P"], "both": ["C", "P"]}[a.cp]
    legs = [(k, c) for c in cps for k in strikes]
    engines = list(ALL_ENGINES) if a.engine == "all" else [e.strip() for e in a.engine.split(",")]
    if a.engine == "all" and p.rho_sr < 0:
        engines.remove("h1hw")
    if a.exercise == "american":
        engines = [e for e in engines if e == "fd"] or ["fd"]
    workers = os.cpu_count() if a.workers == -1 else max(a.workers, 1)
    opts = dict(paths=a.paths, steps_per_year=a.steps_per_year, seed=a.seed, antithetic=not a.no_antithetic,
                rng=a.rng, mc_discretization=a.mc_discretization,
                cv=not a.no_cv, fd_grid=tuple(int(x) for x in a.fd_grid.split(",")), fd_damping=a.fd_damping,
                integration_order=a.integration_order)

    P = float(curve.df(Teff))
    print(f"Heston-Hull-White | curve: {curve.label} (asof {curve.asof}) | T={Teff:.4f}y ({days}d"
          f"{', expiry ' + a.expiry if a.expiry else ''}) "
          f"P(0,T)={P:.6f} zero={-math.log(P) / Teff:.4%}")
    print("  params: " + ", ".join(f"{k}={v:g}" for k, v in asdict(p).items()))
    print(f"  {len(legs)} options x engines {engines} | {a.exercise} | workers={workers}")

    all_rows, timing = [], []
    for eng in engines:
        try:
            rows, info = price_strip(p, curve, Teff, legs, eng, workers, a.exercise, opts)
        except ValueError as e:
            print(f"  {eng:7s} skipped: {e}")
            continue
        line = f"  {eng:9s} {info['ms']:9.1f} ms wall (workers={info['workers']})"
        if eng in ("mc", "mc_np"):
            line += f"  paths={info['paths']:,} steps={info['steps']}  E[D]/P-1={info['df_check']:+.2e}"
        if a.bench and workers > 1:
            _, i1 = price_strip(p, curve, Teff, legs, eng, 1, a.exercise, opts)
            line += f"  | serial {i1['ms']:9.1f} ms  speedup x{i1['ms'] / max(info['ms'], 1e-9):.2f}"
            timing.append((eng, i1["ms"], info["ms"]))
        print(line)
        errs = {r["error"] for r in rows if r["error"]}
        for e in errs:
            print(f"    {eng} error: {e}")
        all_rows += rows
    engines = [e for e in engines if any(r["engine"] == e for r in all_rows)]
    add_implied_vols(all_rows, p, curve, Teff, a.exercise)

    # pivot: one line per (cp, K), price and IV per engine
    by = {}
    for r in all_rows:
        by.setdefault((r["cp"], r["K"]), {})[r["engine"]] = r
    hdr = f"\n{'cp':2s} {'K':>9s}" + "".join(f" {e:>11s}" for e in engines)
    mcs = [e for e in MC_ENGINES if e in engines]
    hdr += "".join(f" {'iv_' + e:>9s}" for e in engines) + "".join(f"  {'se_' + e:>11s}" for e in mcs)
    print(hdr)
    for (cp, k), d in sorted(by.items()):
        s = f"{cp:2s} {k:9.3f}" + "".join(f" {d[e]['price']:11.5f}" if e in d else " " * 12 for e in engines)
        s += "".join(f" {d[e]['iv'] * 100:8.3f}%" if e in d and np.isfinite(d[e]['iv']) else " " * 10
                     for e in engines)
        s += "".join(f"  {d[e]['se']:11.5f}" if e in d else " " * 13 for e in mcs)
        print(s)
    ref = next((e for e in ("fd", "h1hw", "hhw") if e in engines), None)
    for e in mcs:
        if ref is None:
            break
        pairs = [(d[e]["price"] - d[ref]["price"], d[e]["se"]) for d in by.values()
                 if e in d and ref in d and np.isfinite(d[ref]["price"])]
        if pairs and all(np.isfinite(se) and se > 1e-14 for _, se in pairs):
            z = max(abs(x) / max(se, 1e-12) for x, se in pairs)
            print(f"\n  {e} vs {ref}: max |z| = {z:.2f} over {len(pairs)} options")
        elif pairs:
            why = "Sobol: no iid std error" if opts.get("rng") == "sobol" else "zero std error: QuantLib's control variate is exact here"
            print(f"\n  {e} vs {ref}: max |diff| = {max(abs(x) for x, _ in pairs):.4f} ({why})")
    if a.cp == "both" and a.exercise == "european":
        fwd_pv = p.s0 * math.exp(-p.q * Teff)
        for e in engines:
            par = [abs(by[("C", k)][e]["price"] - by[("P", k)][e]["price"] - (fwd_pv - k * P)) for k in strikes
                   if e in by[("C", k)] and e in by[("P", k)]]
            if par:
                print(f"  put-call parity {e:7s} max |err| = {max(par):.2e}")

    out = Path(a.out) if a.out else HERE / "results" / f"hhw_{datetime.now():%Y%m%d_%H%M%S}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["engine", "cp", "K", "price", "iv", "se", "ms", "error"]
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["asof", "expiry", "T", "exercise"] + cols + list(asdict(p)))
        w.writeheader()
        for r in all_rows:
            exp = (date.fromisoformat(curve.asof) + timedelta(days=days)).isoformat()
            w.writerow({"asof": curve.asof, "expiry": exp, "T": Teff, "exercise": a.exercise, **{c: r[c] for c in cols}, **asdict(p)})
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
        ax.set_title(f"Heston-Hull-White smile, T={Teff:.2f}y, rho_sr={p.rho_sr:g}, sigma_r={p.sigma_r:g}")
        ax.legend()
        ax.grid(alpha=0.3)
        png = out.with_suffix(".png")
        fig.tight_layout()
        fig.savefig(png, dpi=130)
        print(f"  wrote {png}")
    return all_rows


if __name__ == "__main__":
    main()

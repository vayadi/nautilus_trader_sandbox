// Python binding for QuantLib's C++ Heston-Hull-White Monte Carlo engine
// (HybridHestonHullWhiteProcess + MCHestonHullWhiteEngine), which the pip QuantLib wheel does not export.
// Build with build_hhw_mc_ext.sh; used by heston_hull_white.py --engine mc.
#include <ql/quantlib.hpp>
#include <ql/pricingengines/vanilla/mchestonhullwhiteengine.hpp>
#include <ql/processes/hybridhestonhullwhiteprocess.hpp>
#include <ql/math/randomnumbers/sobolbrownianbridgersg.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cmath>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

namespace py = pybind11;
using namespace QuantLib;

namespace {

template <class RNG>
ext::shared_ptr<PricingEngine> make_engine(const ext::shared_ptr<HybridHestonHullWhiteProcess>& proc,
                                           Size stepsPerYear, Size samples, bool antithetic, bool cv,
                                           BigNatural seed) {
    return MakeMCHestonHullWhiteEngine<RNG>(proc)
        .withStepsPerYear(stepsPerYear)
        .withSamples(samples)
        .withAntitheticVariate(antithetic)
        .withControlVariate(cv)
        .withSeed(seed);
}

// Shared market setup: QuantLib curve + HybridHestonHullWhiteProcess under the T-forward measure.
struct Market {
    Date today, maturity;
    Time T;
    ext::shared_ptr<HybridHestonHullWhiteProcess> proc;
};

Market make_market(int y, int m, int d, const std::vector<int>& curveDays, const std::vector<double>& curveDfs,
                   double s0, double q, double v0, double kappa, double theta, double sigma, double rho,
                   double a, double sigmaR, double rhoSr, int days, const std::string& discretization) {
    Market mk;
    mk.today = Date(d, Month(m), y);
    Settings::instance().evaluationDate() = mk.today;
    DayCounter dc = Actual365Fixed();
    std::vector<Date> dates;
    for (int k : curveDays) dates.push_back(mk.today + k);
    Handle<YieldTermStructure> rts(ext::make_shared<DiscountCurve>(dates, curveDfs, dc, NullCalendar()));
    rts->enableExtrapolation();
    Handle<YieldTermStructure> qts(ext::make_shared<FlatForward>(mk.today, q, dc));
    Handle<Quote> spot(ext::make_shared<SimpleQuote>(s0));
    auto heston = ext::make_shared<HestonProcess>(rts, qts, spot, v0, kappa, theta, sigma, rho);
    auto hw = ext::make_shared<HullWhiteForwardProcess>(rts, a, std::max(sigmaR, 1e-10));
    mk.maturity = mk.today + days;
    mk.T = dc.yearFraction(mk.today, mk.maturity);
    hw->setForwardMeasureTime(mk.T);
    auto disc = discretization == "euler" ? HybridHestonHullWhiteProcess::Euler
                                          : HybridHestonHullWhiteProcess::BSMHullWhite;
    mk.proc = ext::make_shared<HybridHestonHullWhiteProcess>(heston, hw, rhoSr, disc);
    return mk;
}

}  // namespace


// One simulation for the whole strip with QuantLib's own MC machinery: HybridHestonHullWhiteProcess paths from
// ql::MultiPathGenerator (Mersenne-Twister or Sobol + Brownian bridge), each path valued for every strike with
// payoff * 1/numeraire (exactly what HestonHullWhitePathPricer does inside MCHestonHullWhiteEngine).
// Returns sums so Python can merge workers and apply the control variate Y = S_T/numeraire - S0 e^{-qT}:
// dict(sp, spp, spy, sy, syy, sd, n)
template <class GSG>
py::dict simulate(const Market& mk, GSG gen, std::size_t steps, std::size_t samples, bool antithetic,
                  bool brownianBridge, const std::vector<double>& strikes, const std::vector<double>& sgn,
                  double y0) {
    TimeGrid grid(mk.T, steps);
    MultiPathGenerator<GSG> pg(mk.proc, grid, gen, brownianBridge);
    const std::size_t nk = strikes.size(), last = grid.size() - 1;
    std::vector<double> sp(nk, 0.0), spp(nk, 0.0), spy(nk, 0.0), pay(nk);
    double sy = 0, syy = 0, sd = 0;
    Array x(mk.proc->size());
    auto value = [&](const MultiPath& path, std::vector<double>& out, double& yv, double& dv) {
        for (std::size_t j = 0; j < x.size(); ++j) x[j] = path[j][last];
        const double df = 1.0 / mk.proc->numeraire(mk.T, x);
        for (std::size_t k = 0; k < nk; ++k) out[k] = df * std::max(sgn[k] * (x[0] - strikes[k]), 0.0);
        yv = df * x[0] - y0;
        dv = df;
    };
    std::vector<double> pay2(nk);
    {
        py::gil_scoped_release release;
        for (std::size_t i = 0; i < samples; ++i) {
            double yv, dv;
            value(pg.next().value, pay, yv, dv);
            if (antithetic) {
                double y2, d2;
                value(pg.antithetic().value, pay2, y2, d2);
                for (std::size_t k = 0; k < nk; ++k) pay[k] = 0.5 * (pay[k] + pay2[k]);
                yv = 0.5 * (yv + y2);
                dv = 0.5 * (dv + d2);
            }
            for (std::size_t k = 0; k < nk; ++k) {
                sp[k] += pay[k];
                spp[k] += pay[k] * pay[k];
                spy[k] += pay[k] * yv;
            }
            sy += yv;
            syy += yv * yv;
            sd += dv;
        }
    }
    py::dict r;
    r["sp"] = sp; r["spp"] = spp; r["spy"] = spy;
    r["sy"] = sy; r["syy"] = syy; r["sd"] = sd; r["n"] = samples;
    return r;
}

py::dict simulate_strip(
        int y, int m, int d, const std::vector<int>& curveDays, const std::vector<double>& curveDfs,
        double s0, double q, double v0, double kappa, double theta, double sigma, double rho,
        double a, double sigmaR, double rhoSr, int days,
        const std::vector<double>& strikes, const std::vector<std::string>& cps,
        std::size_t steps, std::size_t samples, bool antithetic, unsigned long seed,
        const std::string& rng, unsigned long sobolOffset, const std::string& discretization) {
    Market mk = make_market(y, m, d, curveDays, curveDfs, s0, q, v0, kappa, theta, sigma, rho, a, sigmaR,
                            rhoSr, days, discretization);
    std::vector<double> sgn;
    for (const auto& c : cps) sgn.push_back(c == "P" ? -1.0 : 1.0);
    const double y0 = s0 * std::exp(-q * mk.T);
    const Size dim = mk.proc->factors() * steps;
    if (rng == "sobol") {   // Sobol + Brownian bridge (QuantLib SobolBrownianBridgeRsg); workers take disjoint blocks
        SobolBrownianBridgeRsg gen(mk.proc->factors(), steps);
        {
            py::gil_scoped_release release;
            for (unsigned long i = 0; i < sobolOffset; ++i) gen.nextSequence();
        }
        return simulate(mk, gen, steps, samples, false, false, strikes, sgn, y0);
    }
    PseudoRandom::rsg_type gen = PseudoRandom::make_sequence_generator(dim, seed);
    return simulate(mk, gen, steps, samples, antithetic, false, strikes, sgn, y0);
}

// QuantLib's packaged engine, one MCHestonHullWhiteEngine run per strike.
// Prices a strip of European options. Curve = (day offsets from asof, discount factors), log-linear.
// Returns [(price, error_estimate)] per strike (error estimate NaN for the Sobol generator).
std::vector<std::tuple<double, double>> price_strip(
        int y, int m, int d,
        const std::vector<int>& curveDays, const std::vector<double>& curveDfs,
        double s0, double q, double v0, double kappa, double theta, double sigma, double rho,
        double a, double sigmaR, double rhoSr, int days,
        const std::vector<double>& strikes, const std::vector<std::string>& cps,
        std::size_t stepsPerYear, std::size_t samples, bool antithetic, bool cv, unsigned long seed,
        const std::string& rng, const std::string& discretization) {
    Market mk = make_market(y, m, d, curveDays, curveDfs, s0, q, v0, kappa, theta, sigma, rho, a, sigmaR,
                            rhoSr, days, discretization);
    auto proc = mk.proc;
    ext::shared_ptr<PricingEngine> engine =
        rng == "sobol" ? make_engine<LowDiscrepancy>(proc, stepsPerYear, samples, false, cv, seed)
                       : make_engine<PseudoRandom>(proc, stepsPerYear, samples, antithetic, cv, seed);
    auto exercise = ext::make_shared<EuropeanExercise>(mk.maturity);

    std::vector<std::tuple<double, double>> out;
    py::gil_scoped_release release;  // pure C++ from here
    for (std::size_t i = 0; i < strikes.size(); ++i) {
        Option::Type t = (cps.at(i) == "P") ? Option::Put : Option::Call;
        VanillaOption opt(ext::make_shared<PlainVanillaPayoff>(t, strikes[i]), exercise);
        opt.setPricingEngine(engine);
        double px = opt.NPV();
        double err = std::numeric_limits<double>::quiet_NaN();
        if (rng != "sobol") {
            try { err = opt.errorEstimate(); } catch (...) {}
        }
        out.emplace_back(px, err);
    }
    return out;
}

PYBIND11_MODULE(hhw_mc_ext, mod) {
    mod.doc() = "QuantLib MCHestonHullWhiteEngine (HybridHestonHullWhiteProcess) for Python";
    mod.def("price_strip", &price_strip, "QuantLib MCHestonHullWhiteEngine, one run per strike");
    mod.def("simulate_strip", &simulate_strip, "QuantLib hybrid process + MultiPathGenerator, all strikes per path");
    mod.attr("QL_VERSION") = QL_VERSION;
}

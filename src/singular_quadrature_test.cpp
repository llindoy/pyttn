/**
 * Standalone probe of the adaptive quadrature used to build the non-classical
 * orthogonal polynomials for a bath discretisation.
 *
 * Motivation: OrthopolDiscretisation throws
 *     Adaptive_integrate failed. -> orthopol.hpp:463 -> Failed to discretise bath
 * for a finite-temperature sub-ohmic bath with NO low-frequency cutoff, i.e.
 * for the thermofield weight
 *
 *     S(w) = J(w) (coth(beta w / 2) + 1) / 2,   J(w) ~ sgn(w) |w|^s,
 *
 * which behaves as |w|^(s-1)/beta near the origin.  The divergence is
 * integrable for s > 0, so the moments exist; the question is purely whether
 * the integrator can find them.
 *
 * Hypothesis under test: the problem is not the singularity per se but its
 * POSITION.  At zero temperature S ~ |w|^s is bounded and the range is
 * [0, wmax], so there is nothing to resolve.  At finite temperature the range
 * becomes [wmin, wmax] with wmin < 0 < wmax, putting the pole strictly INSIDE
 * the interval.  adaptive_integrate subdivides at the midpoint, so its split
 * points are dyadic fractions of the range and never land on the pole: the
 * subinterval straddling w=0 can never converge, and the recursion runs to
 * max_iterations and throws.
 *
 * If that is right, then simply splitting the range at the pole -- integrating
 * [wmin, 0] and [0, wmax] separately, which is exactly what scipy's
 * points=[0] does on the python side -- should fix it with no change to the
 * quadrature itself.  This file tests that, and also a graded subdivision that
 * clusters toward the singular endpoint.
 *
 * Deliberately standalone: it only needs the quadrature headers, so it can be
 * compiled and run without rebuilding the python bindings.
 */
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include <utils/orthopol.hpp>
#include <utils/quadrature/adaptive_integrate.hpp>
#include <utils/quadrature/gaussian_quadrature/gauss_legendre_quadrature.hpp>

using real = double;

// thermofield spectral function of the sub-ohmic spin-boson bath
struct Sw
{
    real s, beta, wc, alpha;
    real operator()(real w) const
    {
        if (w == 0.0)
        {
            return 0.0; // never sampled by gauss-legendre (open rule)
        }
        const real aw = std::abs(w);
        const real J = 2.0 * M_PI * alpha * wc * std::pow(aw / wc, s) * std::exp(-aw / wc)
                       * (w > 0 ? 1.0 : -1.0);
        return J * 0.5 * (1.0 + 1.0 / std::tanh(beta * w / 2.0));
    }
};

// reference value by heavily refined composite gauss-legendre on a mesh graded
// geometrically toward the pole from both sides -- independent of the routine
// under test
template <typename F>
real reference_integral(F &&f, real wmin, real wmax, size_t per_decade = 2000,
                        real decades = 60.0)
{
    utils::quad::gauss::legendre<real> gl(200);
    real acc = 0.0;
    auto graded = [&](real lo, real hi, bool pole_at_lo)
    {
        // geometric mesh spanning `decades` decades toward the pole.  This must go
    // MUCH deeper than looks necessary: for w^(s-1) with small s the integral
    // over [0,h] is h^s/s, which converges so slowly that a 16-decade mesh
    // still truncates a contribution of order 1e-3 relative at s=0.1.
        const size_t n = per_decade;
        std::vector<real> edges;
        const real span = hi - lo;
        for (size_t i = 0; i <= n; ++i)
        {
            const real u = static_cast<real>(i) / static_cast<real>(n);
            const real g = std::pow(10.0, -decades * (1.0 - u));
            edges.push_back(pole_at_lo ? lo + span * g : hi - span * g);
        }
        if (!pole_at_lo)
        {
            std::reverse(edges.begin(), edges.end());
        }
        edges.front() = lo;
        edges.back() = hi;
        for (size_t i = 0; i + 1 < edges.size(); ++i)
        {
            if (edges[i + 1] > edges[i])
            {
                acc += gl(f, edges[i], edges[i + 1]);
            }
        }
    };
    if (wmin < 0.0)
    {
        graded(wmin, 0.0, false);
    }
    graded(std::max(wmin, 0.0), wmax, true);
    return acc;
}

struct Result
{
    bool ok;
    real value;
    std::string err;
};

template <typename F>
Result try_plain(F &&f, real wmin, real wmax, size_t nquad, real rtol, size_t maxit)
{
    utils::quad::gauss::legendre<real> gl(nquad);
    try
    {
        real v = utils::quad::adaptive_integrate<real>(f, gl, wmin, wmax, false, 0.0,
                                                       true, rtol, 0.0, maxit, false);
        return {true, v, ""};
    }
    catch (const std::exception &ex)
    {
        return {false, 0.0, ex.what()};
    }
}

// THE CANDIDATE FIX: split the range at the pole so it becomes an endpoint of
// each piece rather than an interior point of one
template <typename F>
Result try_split_at_pole(F &&f, real wmin, real wmax, size_t nquad, real rtol, size_t maxit)
{
    utils::quad::gauss::legendre<real> gl(nquad);
    try
    {
        real v = 0.0;
        if (wmin < 0.0)
        {
            v += utils::quad::adaptive_integrate<real>(f, gl, wmin, 0.0, false, 0.0,
                                                       true, rtol, 0.0, maxit, false);
            v += utils::quad::adaptive_integrate<real>(f, gl, 0.0, wmax, false, 0.0,
                                                       true, rtol, 0.0, maxit, false);
        }
        else
        {
            v = utils::quad::adaptive_integrate<real>(f, gl, wmin, wmax, false, 0.0,
                                                      true, rtol, 0.0, maxit, false);
        }
        return {true, v, ""};
    }
    catch (const std::exception &ex)
    {
        return {false, 0.0, ex.what()};
    }
}

// split at the pole AND grade the subdivision toward it, so the mesh closes on
// the singular endpoint geometrically instead of by bisection
template <typename F>
Result try_split_graded(F &&f, real wmin, real wmax, size_t nquad, real rtol,
                        size_t maxit, real theta)
{
    utils::quad::gauss::legendre<real> gl(nquad);
    auto lo_graded = [theta](real a, real b) { return a + (b - a) * theta; };
    auto hi_graded = [theta](real a, real b) { return b - (b - a) * theta; };
    try
    {
        real v = 0.0;
        if (wmin < 0.0)
        {
            // pole at the RIGHT end of [wmin,0] -> cluster toward b
            v += utils::quad::adaptive_integrate_subdivision<real>(
                f, gl, wmin, 0.0, hi_graded, false, 0.0, true, rtol, 0.0, maxit, false);
            v += utils::quad::adaptive_integrate_subdivision<real>(
                f, gl, 0.0, wmax, lo_graded, false, 0.0, true, rtol, 0.0, maxit, false);
        }
        else
        {
            v = utils::quad::adaptive_integrate_subdivision<real>(
                f, gl, wmin, wmax, lo_graded, false, 0.0, true, rtol, 0.0, maxit, false);
        }
        return {true, v, ""};
    }
    catch (const std::exception &ex)
    {
        return {false, 0.0, ex.what()};
    }
}

// THE PROPOSED DESIGN: caller supplies the singular points and the power law
// there.  Near a pole at x0 with integrand ~ |x-x0|^p (p in (-1,0)), the
// substitution x = x0 +- h u^q with q = 1/(1+p) gives
//     dx = h q u^(q-1) du,   |x-x0|^p = h^p u^(qp),
// so the transformed integrand carries u^(qp+q-1) = u^0: the singularity is
// removed EXACTLY and plain gauss-legendre recovers spectral convergence.
// Only (x0, p) is needed -- the caller never has to factor the integrand.
template <typename F>
Result try_substitution(F &&f, real wmin, real wmax, real x0, real p,
                        size_t nquad, real rtol, size_t maxit)
{
    utils::quad::gauss::legendre<real> gl(nquad);
    const real q = 1.0 / (1.0 + p);
    try
    {
        real v = 0.0;
        // right of the pole: x = x0 + h u^q, u in [0,1]
        if (wmax > x0)
        {
            const real h = wmax - x0;
            auto g = [&](real u) { return f(x0 + h * std::pow(u, q)) * h * q * std::pow(u, q - 1.0); };
            v += utils::quad::adaptive_integrate<real>(g, gl, 0.0, 1.0, false, 0.0,
                                                       true, rtol, 0.0, maxit, false);
        }
        // left of the pole: x = x0 - h u^q
        if (wmin < x0)
        {
            const real h = x0 - wmin;
            auto g = [&](real u) { return f(x0 - h * std::pow(u, q)) * h * q * std::pow(u, q - 1.0); };
            v += utils::quad::adaptive_integrate<real>(g, gl, 0.0, 1.0, false, 0.0,
                                                       true, rtol, 0.0, maxit, false);
        }
        return {true, v, ""};
    }
    catch (const std::exception &ex)
    {
        return {false, 0.0, ex.what()};
    }
}

// AUTOMATIC DETECTION: the caller passes only the location x0.  The local
// power law is read off a geometric ladder of probe points approaching x0:
// if |f| ~ h^p then successive log-log slopes converge to p.  Each side is
// estimated separately (they need not match), and a side whose exponent comes
// out non-singular is left on the plain path.
//
// Auto-detection is not merely a convenience here: the moments integrate
// monic(x,i)*f(x), and whenever the monic polynomial happens to have a root at
// x0 the effective exponent for that moment is p+1, not p.  A single
// user-specified exponent would be wrong for precisely those i.
template <typename F>
real estimate_exponent(F &&f, real x0, real dir, real hmax, size_t nsamp = 14)
{
    std::vector<real> lh, lf;
    for (size_t i = 0; i < nsamp; ++i)
    {
        const real h = hmax * std::pow(10.0, -static_cast<real>(i));
        const real v = std::abs(f(x0 + dir * h));
        if (!std::isfinite(v) || v <= 0.0)
        {
            break;
        }
        lh.push_back(std::log(h));
        lf.push_back(std::log(v));
    }
    if (lh.size() < 4)
    {
        return 0.0;
    }
    std::vector<real> slopes;
    for (size_t i = 0; i + 1 < lh.size(); ++i)
    {
        slopes.push_back((lf[i + 1] - lf[i]) / (lh[i + 1] - lh[i]));
    }
    // the deepest slopes are the converged ones; median of the last few is
    // robust to a single noisy sample
    const size_t k = std::min<size_t>(3, slopes.size());
    std::vector<real> tail(slopes.end() - k, slopes.end());
    std::sort(tail.begin(), tail.end());
    return tail[tail.size() / 2];
}

// caller supplies only x0; exponents are detected per side
template <typename F>
Result try_auto(F &&f, real wmin, real wmax, real x0, size_t nquad, real rtol,
                size_t maxit, real *pr = nullptr, real *pl = nullptr)
{
    utils::quad::gauss::legendre<real> gl(nquad);
    auto run_side = [&](real lo, real hi, real dir, real *store) -> real
    {
        const real h = (dir > 0) ? (hi - x0) : (x0 - lo);
        real p = estimate_exponent(f, x0, dir, h * 1e-2);
        if (store)
        {
            *store = p;
        }
        if (p >= -0.05)
        {
            // not singular on this side: existing path
            return utils::quad::adaptive_integrate<real>(f, gl, lo, hi, false, 0.0,
                                                          true, rtol, 0.0, maxit, false);
        }
        p = std::max(p, -0.999);
        const real q = 1.0 / (1.0 + p);
        auto g = [&](real u)
        { return f(x0 + dir * h * std::pow(u, q)) * h * q * std::pow(u, q - 1.0); };
        return utils::quad::adaptive_integrate<real>(g, gl, 0.0, 1.0, false, 0.0,
                                                      true, rtol, 0.0, maxit, false);
    };
    try
    {
        real v = 0.0;
        if (wmax > x0)
        {
            v += run_side(x0, wmax, 1.0, pr);
        }
        if (wmin < x0)
        {
            v += run_side(wmin, x0, -1.0, pl);
        }
        return {true, v, ""};
    }
    catch (const std::exception &ex)
    {
        return {false, 0.0, ex.what()};
    }
}

void report(const std::string &label, const Result &r, real ref)
{
    std::cout << "    " << std::left << std::setw(26) << label << std::right;
    if (!r.ok)
    {
        std::cout << "  THREW   " << r.err << "\n";
        return;
    }
    const real rel = std::abs(ref) > 0 ? std::abs(r.value - ref) / std::abs(ref)
                                       : std::abs(r.value);
    std::cout << "  ok  value=" << std::setw(14) << std::scientific << std::setprecision(6)
              << r.value << "   rel.err=" << rel << "\n";
}

int main()
{
    const real wc = 10.0, wmax = 75.0, alpha = 1.0;
    const size_t nquad = 100, maxit = 100;
    const real rtol = 1e-10;

    std::cout << "Adaptive quadrature of the thermofield weight S(w) with NO cutoff\n"
              << "nquad=" << nquad << " rtol=" << rtol << " max_iterations=" << maxit
              << "\n\n";

    struct Case
    {
        real s, beta, wmin;
    };
    // wmin values are what BosonicBath.find_wmin returns for these cases
    const std::vector<Case> cases = {
        {0.1, -1.0, 0.0},   // T=0: no pole at all, weight ~ w^s -> control
        {1.0, 10.0, -0.225},// finite T, ohmic: J*coth -> 2/beta, still bounded
        {0.5, 10.0, -0.525},
        {0.5, 1.0, -5.700},
        {0.3, 10.0, -0.600},
        {0.1, 10.0, -0.750},
        {0.1, 1.0, -6.600},
    };

    for (const auto &c : cases)
    {
        const bool zeroT = (c.beta < 0);
        Sw f{c.s, zeroT ? 1.0 : c.beta, wc, alpha};
        auto g = [&](real w) { return zeroT ? (w > 0 ? f(w) * 0.0 + 2.0 * M_PI * alpha * wc * std::pow(w / wc, c.s) * std::exp(-w / wc) : 0.0) : f(w); };

        const real ref = reference_integral(g, c.wmin, wmax);
        std::cout << "s=" << c.s << "  beta=" << (zeroT ? std::string("inf") : std::to_string(c.beta))
                  << "  range=[" << c.wmin << ", " << wmax << "]"
                  << (c.wmin < 0 ? "   <-- pole at w=0 is INTERIOR" : "   <-- no interior pole")
                  << "\n      reference (graded composite) = " << std::scientific
                  << std::setprecision(8) << ref << "\n";

        report("plain (midpoint bisect)", try_plain(g, c.wmin, wmax, nquad, rtol, maxit), ref);
        report("split at pole", try_split_at_pole(g, c.wmin, wmax, nquad, rtol, maxit), ref);
        report("split + graded 0.25", try_split_graded(g, c.wmin, wmax, nquad, rtol, maxit, 0.25), ref);
        report("split + graded 0.1", try_split_graded(g, c.wmin, wmax, nquad, rtol, maxit, 0.1), ref);
        if (!zeroT)
        {
            report("substitution (p=s-1)",
                   try_substitution(g, c.wmin, wmax, 0.0, c.s - 1.0, nquad, rtol, maxit), ref);
        }
        {
            real pr = 0.0, pl = 0.0;
            auto r = try_auto(g, c.wmin, wmax, 0.0, nquad, rtol, maxit, &pr, &pl);
            report("AUTO (x0 only)", r, ref);
            std::cout << "        detected p: right=" << std::fixed << std::setprecision(4)
                      << pr << "  left=" << pl << "   (true = "
                      << (zeroT ? c.s : c.s - 1.0) << ")\n" << std::scientific;
        }
        std::cout << "\n";
    }
    // How accurately must the caller know the exponent?  The weight is only
    // ASYMPTOTICALLY |w|^(s-1) (the coth expansion carries corrections), so the
    // API is only practical if a mis-specified p still tames the singularity.
    std::cout << "\nRobustness of the substitution to a mis-specified exponent\n"
              << "(s=0.1, beta=1: true p = s-1 = -0.9)\n";
    {
        Sw f{0.1, 1.0, wc, alpha};
        const real wmin = -6.6;
        const real ref = reference_integral(f, wmin, wmax);
        std::cout << "    reference = " << std::scientific << std::setprecision(8) << ref << "\n";
        for (real p : {-0.99, -0.95, -0.9, -0.85, -0.8, -0.7, -0.5, -0.3, 0.0})
        {
            auto r = try_substitution(f, wmin, wmax, 0.0, p, nquad, rtol, maxit);
            std::cout << "    p=" << std::fixed << std::setprecision(2) << std::setw(6) << p << "  ";
            if (!r.ok) { std::cout << "THREW\n"; }
            else { std::cout << "rel.err=" << std::scientific << std::setprecision(2)
                             << std::abs(r.value - ref) / std::abs(ref) << "\n"; }
        }
    }
    // The case that makes auto-detection more than a convenience: the moment
    // integrands are monic(x,i)*f(x), and when the monic polynomial has a root
    // at the pole the effective exponent is p+1 -- bounded, needing no
    // transformation at all.  A single user-supplied p would over-correct here.
    std::cout << "\nEffective exponent varies with the moment index\n"
              << "(s=0.1, beta=1: weight alone is p=-0.9; times a factor with a root at 0 it is +0.1)\n";
    {
        Sw f{0.1, 1.0, wc, alpha};
        const real wmin = -6.6;
        for (int k = 0; k <= 2; ++k)
        {
            auto fk = [&](real w) { return std::pow(w, k) * f(w); };
            const real ref = reference_integral(fk, wmin, wmax);
            real pr = 0.0, pl = 0.0;
            auto r = try_auto(fk, wmin, wmax, 0.0, nquad, rtol, maxit, &pr, &pl);
            std::cout << "    w^" << k << " * S(w):  detected p=" << std::fixed
                      << std::setprecision(3) << pr << "  ";
            if (!r.ok) { std::cout << "THREW\n"; }
            else { std::cout << "rel.err=" << std::scientific << std::setprecision(2)
                             << std::abs(r.value - ref) / std::abs(ref) << "\n"; }
        }
    }
    return 0;
}

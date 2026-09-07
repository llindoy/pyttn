/**
 * This files is part of the pyTTN package.
 * (C) Copyright 2026 NPL Management Limited
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *     http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License
 */

// Opt-in pybind11 module exposing the two Phase G2 primitives to Python, as
// `pyttn._kron_selftest`:
//
//   linalg::gemm_ptr_batch          (ttnpp/linalg/backends/gemm_ptr_batch.hpp
//                                    and .cuh) - the pointer array batched gemm,
//                                    checked against a loop of plain gemm calls;
//   kronecker_product_operator_mel::kron_prod_batched
//                                   (ttnpp/ttns_lib/core/
//                                    kronecker_product_operator_helper.hpp) -
//                                    the batched Kronecker product over a chunk
//                                    of one pattern group's terms, checked
//                                    against the per term kron_prod chain it
//                                    replaces.
//
// Both are TEST HOOKS, not public API: this module is only built when
// PYTTN_BUILD_SELFTEST is enabled (see python/CMakeLists.txt) and is only ever
// imported from tests/pyttn/linalg/test_kron_batched.py.
//
// The property both checks are really after is BIT IDENTITY on the blas
// backend.  A batch element is an independent gemm, and on the serial blas path
// gemm_ptr_batch issues literally the same gemm calls the per term loop does,
// so a batched result that differs from the reference in the last bit is a bug
// (a wrong pointer, a wrong leading dimension, a wrong ping pong step), not
// floating point noise.  On cuda the batched kernels are free to differ from
// the single gemm kernels, so there the same checks are made to 1e-14.
//
// In a cuda build this translation unit is compiled by nvcc and both backends
// are exercised; in a host only build PYTTN_BUILD_CUDA is not defined, nothing
// here names cuda_backend, and backend="cuda" reports that it was not built.

#ifdef PYTTN_BUILD_CUDA
#include <linalg/linalg.cuh>
#endif

#include <linalg/linalg.hpp>

#include <ttns_lib/core/kronecker_product_operator_helper.hpp>

#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace pyttn_kron_selftest
{

    using size_type = std::size_t;

    ///////////////////////////////////////////////////////////////////////////
    //  small shared helpers                                                  //
    ///////////////////////////////////////////////////////////////////////////

    /// The backend's spelling of a transform, from the BLAS character.
    template <typename backend>
    static typename backend::transform_type transform_of(const std::string &s)
    {
        if (s == "N" || s == "n")
        {
            return backend::op_n;
        }
        if (s == "T" || s == "t")
        {
            return backend::op_t;
        }
        if (s == "C" || s == "c")
        {
            return backend::op_h;
        }
        throw std::invalid_argument("unknown transform '" + s + "' (expected 'N', 'T' or 'C')");
    }

    template <typename T>
    static T random_value(std::mt19937_64 &rng, std::uniform_real_distribution<double> &dist);

    template <>
    double random_value<double>(std::mt19937_64 &rng, std::uniform_real_distribution<double> &dist)
    {
        return dist(rng);
    }

    template <>
    std::complex<double> random_value<std::complex<double>>(std::mt19937_64 &rng, std::uniform_real_distribution<double> &dist)
    {
        return std::complex<double>(dist(rng), dist(rng));
    }

    /// A host matrix of the requested shape filled from rng.
    template <typename T>
    static linalg::matrix<T, linalg::blas_backend> random_host(size_type r, size_type c, std::mt19937_64 &rng)
    {
        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        linalg::matrix<T, linalg::blas_backend> m(r, c);
        for (size_type i = 0; i < m.size(); ++i)
        {
            m(i) = random_value<T>(rng, dist);
        }
        return m;
    }

    /// Every element of a (possibly device resident) matrix, on the host.
    template <typename T, typename backend>
    static std::vector<T> to_host(const linalg::matrix<T, backend> &m)
    {
        // an untouched buffer (an empty chunk leaves the result stack at its
        // default constructed state) has nothing to transfer and no pointer to
        // transfer it from
        if (m.size() == 0)
        {
            return std::vector<T>();
        }
        linalg::matrix<T, linalg::blas_backend> h(m);
        std::vector<T> v(h.size());
        for (size_type i = 0; i < h.size(); ++i)
        {
            v[i] = h(i);
        }
        return v;
    }

    /// Wait for the backend's outstanding work, so that a timing measures it.
    template <typename backend>
    static void sync_device()
    {
#ifdef PYTTN_BUILD_CUDA
        if constexpr (std::is_same<backend, linalg::cuda_backend>::value)
        {
            cuda_safe_call(cudaStreamSynchronize(linalg::hCuda()));
        }
#endif
    }

    static double magnitude(double v) { return std::abs(v); }
    static double magnitude(const std::complex<double> &v) { return std::abs(v); }

    /// {max |a - b|, max |a|, whether every element compares equal}.
    template <typename T>
    static py::dict compare(const std::vector<T> &a, const std::vector<T> &b)
    {
        if (a.size() != b.size())
        {
            throw std::runtime_error("selftest comparison of differently sized results");
        }
        double max_diff = 0.0;
        double scale = 0.0;
        bool identical = true;
        for (size_type i = 0; i < a.size(); ++i)
        {
            const double d = magnitude(a[i] - b[i]);
            if (d > max_diff)
            {
                max_diff = d;
            }
            const double s = magnitude(b[i]);
            if (s > scale)
            {
                scale = s;
            }
            if (!(a[i] == b[i]))
            {
                identical = false;
            }
        }
        py::dict out;
        out["max_diff"] = max_diff;
        out["scale"] = scale;
        out["bit_identical"] = identical;
        out["nelements"] = a.size();
        return out;
    }

    ///////////////////////////////////////////////////////////////////////////
    //  gemm_ptr_batch: the batch against a loop of gemm calls                //
    ///////////////////////////////////////////////////////////////////////////
    /*
     * One batch of `count` independent gemms of identical shape, run once
     * through linalg::gemm_ptr_batch and once through a loop of
     * backend_algebra<backend>::gemm over the same operands, in the same order,
     * with the same alpha/beta - so on the blas backend the two are the same
     * calls and any difference at all is a defect.
     *
     * The operands are three contiguous stacks (one slot per batch element), so
     * the pointer arrays this hands the primitive are exactly the kind
     * kron_prod_batched builds, and C is pre-filled and beta is nonzero on the
     * second pass so that the accumulating form is covered too.
     */
    template <typename T, typename backend>
    static py::dict gemm_ptr_batch_typed(size_type m, size_type n, size_type k, size_type count,
                                         const std::string &opa, const std::string &opb, std::uint64_t seed)
    {
        using mat = linalg::matrix<T, backend>;
        using dvt = typename linalg::traits<mat>::device_value_type;
        using int_type = typename linalg::traits<backend>::int_type;

        if (m == 0 || n == 0 || k == 0)
        {
            throw std::invalid_argument("gemm_ptr_batch_check: the extents must all be positive");
        }

        const auto ta = transform_of<backend>(opa);
        const auto tb = transform_of<backend>(opb);
        const bool trans_a = (ta != backend::op_n);
        const bool trans_b = (tb != backend::op_n);

        // column major: op(A) is m x k, op(B) is k x n, C is m x n
        const size_type lda = trans_a ? k : m;
        const size_type ldb = trans_b ? n : k;
        const size_type ldc = m;
        const size_type asz = m * k;
        const size_type bsz = k * n;
        const size_type csz = m * n;

        // a batch of none still has to be accepted (and do nothing); the stacks
        // keep one slot so that there is something to compare afterwards
        const size_type slots = (count == 0 ? 1 : count);

        std::mt19937_64 rng(seed);
        auto hA = random_host<T>(slots, asz, rng);
        auto hB = random_host<T>(slots, bsz, rng);
        auto hC = random_host<T>(slots, csz, rng);

        mat A(hA);
        mat B(hB);

        std::vector<const dvt *> pa(count);
        std::vector<const dvt *> pb(count);
        std::vector<dvt *> pc(count);

        py::dict worst;
        double worst_diff = -1.0;

        const std::array<std::array<double, 2>, 2> ab{{{{1.0, 0.0}}, {{-0.5, 0.25}}}};
        for (const auto &s : ab)
        {
            const dvt alpha(s[0]);
            const dvt beta(s[1]);

            mat Cbatch(hC);
            mat Cref(hC);

            for (size_type i = 0; i < count; ++i)
            {
                pa[i] = A.buffer() + i * asz;
                pb[i] = B.buffer() + i * bsz;
                pc[i] = Cbatch.buffer() + i * csz;
            }

            linalg::gemm_ptr_batch_extents extents;
            extents.A = static_cast<const void *>(A.buffer());
            extents.A_bytes = slots * asz * sizeof(dvt);
            extents.B = static_cast<const void *>(B.buffer());
            extents.B_bytes = slots * bsz * sizeof(dvt);
            extents.C = static_cast<void *>(Cbatch.buffer());
            extents.C_bytes = slots * csz * sizeof(dvt);

            linalg::gemm_ptr_batch<backend, dvt>(ta, tb, static_cast<int_type>(m), static_cast<int_type>(n), static_cast<int_type>(k),
                                                 alpha, pa.data(), static_cast<int_type>(lda), pb.data(), static_cast<int_type>(ldb),
                                                 beta, pc.data(), static_cast<int_type>(ldc), count, extents);

            for (size_type i = 0; i < count; ++i)
            {
                linalg::backend_algebra<backend>::gemm(ta, tb, m, n, k, alpha, A.buffer() + i * asz, lda, B.buffer() + i * bsz, ldb,
                                                       beta, Cref.buffer() + i * csz, ldc);
            }

            py::dict r = compare(to_host(Cbatch), to_host(Cref));
            const double d = r["max_diff"].cast<double>();
            if (d > worst_diff)
            {
                worst_diff = d;
                worst = r;
            }
            else if (!r["bit_identical"].cast<bool>() && worst["bit_identical"].cast<bool>())
            {
                worst = r;
            }
        }
        return worst;
    }

    ///////////////////////////////////////////////////////////////////////////
    //  kron_prod_batched against the per term kron_prod chain                //
    ///////////////////////////////////////////////////////////////////////////
    /*
     * Builds a standalone node tensor of the requested mode shape, a random
     * square operator for every (mode, cri) the members ask for, and a
     * pattern_group holding those members; then runs
     *
     *   - kron_prod once per member of [begin, end), the per term chain, and
     *   - kron_prod_batched once over the whole chunk,
     *
     * and compares the two member by member.  Per member bit identity on blas
     * is the property that says the batched form issues each term's gemm
     * SEQUENCE unchanged; only the cross term accumulation (which happens in
     * the caller, not here) is allowed to move.
     */
    template <typename T, typename backend>
    static py::dict kron_prod_batched_typed(const std::vector<size_type> &pattern,
                                            const std::vector<std::vector<size_type>> &members,
                                            const std::vector<size_type> &shape,
                                            size_type begin, size_type end, std::uint64_t seed,
                                            size_type min_batch)
    {
        using kpo = ttns::kronecker_product_operator_mel<T, backend>;
        using mat = linalg::matrix<T, backend>;
        using node_data = ttns::ttn_node_data<T, backend>;

        if (shape.size() < 2)
        {
            throw std::invalid_argument("kron_prod_batched_check: shape must be [d0, ..., d_{n-1}, hrank]");
        }
        const size_type nmodes = shape.size() - 1;
        const size_type hrank = shape.back();
        std::vector<size_type> dims(shape.begin(), shape.end() - 1);

        for (size_type k = 0; k < pattern.size(); ++k)
        {
            if (pattern[k] >= nmodes)
            {
                throw std::invalid_argument("kron_prod_batched_check: a pattern mode is out of range");
            }
            if (k > 0 && pattern[k] <= pattern[k - 1])
            {
                throw std::invalid_argument("kron_prod_batched_check: the pattern must be strictly ascending");
            }
        }
        for (const auto &mem : members)
        {
            if (mem.size() != pattern.size())
            {
                throw std::invalid_argument("kron_prod_batched_check: every member needs one operator index per pattern mode");
            }
        }
        if (end > members.size() || begin > end)
        {
            throw std::invalid_argument("kron_prod_batched_check: the member range is not a range of the group");
        }

        std::mt19937_64 rng(seed);

        // the node tensor
        size_type dimen = 1;
        for (auto d : dims)
        {
            dimen *= d;
        }
        auto hA = random_host<T>(dimen, hrank, rng);
        node_data A;
        A.reallocate(hrank, dims);
        A.resize(hrank, dims);
        A.set_buffer(hA.buffer(), hA.size());

        // one random square operator per (mode, cri) any member names
        std::vector<std::vector<mat>> ops(nmodes);
        for (size_type k = 0; k < pattern.size(); ++k)
        {
            const size_type nu = pattern[k];
            size_type ncri = 0;
            for (const auto &mem : members)
            {
                ncri = std::max(ncri, mem[k] + 1);
            }
            if (ops[nu].size() < ncri)
            {
                const size_type d = dims[nu];
                for (size_type c = ops[nu].size(); c < ncri; ++c)
                {
                    ops[nu].push_back(mat(random_host<T>(d, d, rng)));
                }
            }
        }
        auto op = [&ops](size_type nu, size_type cri) -> const mat &
        { return ops[nu][cri]; };

        // the group
        ttns::pattern_group group;
        group.modes = pattern;
        for (size_type m = 0; m < members.size(); ++m)
        {
            group.members.push_back({{m, 0}});
            for (size_type k = 0; k < pattern.size(); ++k)
            {
                group.operand_index.push_back(members[m][k]);
            }
        }

        // reference: the per term chain, member by member
        const size_type asize = A.shape(0) * A.shape(1);
        std::vector<T> reference;
        reference.reserve((end - begin) * asize);
        {
            mat temp, res;
            for (size_type m = begin; m < end; ++m)
            {
                std::vector<std::array<size_type, 2>> spinds;
                for (size_type k = 0; k < pattern.size(); ++k)
                {
                    spinds.push_back({{pattern[k], members[m][k]}});
                }
                kpo::kron_prod(op, spinds, A, temp, res);
                auto h = to_host(res);
                reference.insert(reference.end(), h.begin(), h.end());
            }
        }

        // the batched form over the whole chunk at once
        mat term_results, term_scratch, operand_stack;
        kpo::kron_prod_batched(op, group, begin, end, A, term_results, term_scratch, operand_stack, min_batch);
        auto batched = to_host(term_results);
        batched.resize(reference.size());

        return compare(batched, reference);
    }

    ///////////////////////////////////////////////////////////////////////////
    //  timing sanity: the batched call against the per term chain            //
    ///////////////////////////////////////////////////////////////////////////
    /*
     * NOT a performance gate - a guard against the batching machinery making
     * SMALL chunks slower, which is the one regression it could plausibly
     * cause (the gather, the pointer array fill and, on cuda, the staging copy
     * are all fixed costs a two term node would otherwise never pay).
     *
     * Both sides do the same arithmetic on the same operands; the per term side
     * is the kron_prod chain every current call site runs, the batched side is
     * kron_prod_batched at the requested min_batch.  Each is repeated and
     * synchronised once at the end, so the reported seconds are per call.
     */
    template <typename T, typename backend>
    static py::dict kron_prod_batched_timing_typed(const std::vector<size_type> &pattern,
                                                   const std::vector<std::vector<size_type>> &members,
                                                   const std::vector<size_type> &shape,
                                                   size_type min_batch, size_type repeats, std::uint64_t seed)
    {
        using kpo = ttns::kronecker_product_operator_mel<T, backend>;
        using mat = linalg::matrix<T, backend>;
        using node_data = ttns::ttn_node_data<T, backend>;
        using clock = std::chrono::steady_clock;

        const size_type nmodes = shape.size() - 1;
        const size_type hrank = shape.back();
        std::vector<size_type> dims(shape.begin(), shape.end() - 1);
        std::mt19937_64 rng(seed);

        size_type dimen = 1;
        for (auto d : dims)
        {
            dimen *= d;
        }
        auto hA = random_host<T>(dimen, hrank, rng);
        node_data A;
        A.reallocate(hrank, dims);
        A.resize(hrank, dims);
        A.set_buffer(hA.buffer(), hA.size());

        std::vector<std::vector<mat>> ops(nmodes);
        for (size_type k = 0; k < pattern.size(); ++k)
        {
            const size_type nu = pattern[k];
            size_type ncri = 0;
            for (const auto &mem : members)
            {
                ncri = std::max(ncri, mem[k] + 1);
            }
            const size_type d = dims[nu];
            for (size_type c = ops[nu].size(); c < ncri; ++c)
            {
                ops[nu].push_back(mat(random_host<T>(d, d, rng)));
            }
        }
        auto op = [&ops](size_type nu, size_type cri) -> const mat &
        { return ops[nu][cri]; };

        ttns::pattern_group group;
        group.modes = pattern;
        for (size_type m = 0; m < members.size(); ++m)
        {
            group.members.push_back({{m, 0}});
            for (size_type k = 0; k < pattern.size(); ++k)
            {
                group.operand_index.push_back(members[m][k]);
            }
        }

        std::vector<std::vector<std::array<size_type, 2>>> spinds(members.size());
        for (size_type m = 0; m < members.size(); ++m)
        {
            for (size_type k = 0; k < pattern.size(); ++k)
            {
                spinds[m].push_back({{pattern[k], members[m][k]}});
            }
        }

        mat temp, res, term_results, term_scratch, operand_stack;

        // warm up both routes (first touch allocates the buffers)
        for (size_type m = 0; m < members.size(); ++m)
        {
            kpo::kron_prod(op, spinds[m], A, temp, res);
        }
        kpo::kron_prod_batched(op, group, 0, members.size(), A, term_results, term_scratch, operand_stack, min_batch);
        sync_device<backend>();

        auto t0 = clock::now();
        for (size_type r = 0; r < repeats; ++r)
        {
            for (size_type m = 0; m < members.size(); ++m)
            {
                kpo::kron_prod(op, spinds[m], A, temp, res);
            }
        }
        sync_device<backend>();
        auto t1 = clock::now();
        for (size_type r = 0; r < repeats; ++r)
        {
            kpo::kron_prod_batched(op, group, 0, members.size(), A, term_results, term_scratch, operand_stack, min_batch);
        }
        sync_device<backend>();
        auto t2 = clock::now();

        const double per_term = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(repeats);
        const double batched = std::chrono::duration<double>(t2 - t1).count() / static_cast<double>(repeats);

        py::dict out;
        out["per_term_seconds"] = per_term;
        out["batched_seconds"] = batched;
        out["ratio"] = (per_term > 0.0 ? batched / per_term : 0.0);
        out["nmembers"] = members.size();
        out["repeats"] = repeats;
        return out;
    }

#ifdef PYTTN_BUILD_CUDA
    static void require_cuda_device()
    {
        try
        {
            linalg::cuda_backend::environment();
        }
        catch (const std::exception &ex)
        {
            throw std::runtime_error(std::string("no usable cuda device: ") + ex.what());
        }
        catch (...)
        {
            throw std::runtime_error("no usable cuda device");
        }
    }
#endif

} // namespace pyttn_kron_selftest

///////////////////////////////////////////////////////////////////////////////
//  module level entry points
///////////////////////////////////////////////////////////////////////////////

static bool cuda_built()
{
#ifdef PYTTN_BUILD_CUDA
    return true;
#else
    return false;
#endif
}

static bool cuda_device_available()
{
#ifdef PYTTN_BUILD_CUDA
    try
    {
        pyttn_kron_selftest::require_cuda_device();
        return true;
    }
    catch (...)
    {
        return false;
    }
#else
    return false;
#endif
}

static py::dict gemm_ptr_batch_check(std::size_t m, std::size_t n, std::size_t k, std::size_t count,
                                     const std::string &dtype, const std::string &backend,
                                     const std::string &opa, const std::string &opb, std::uint64_t seed)
{
    if (backend == "blas")
    {
        if (dtype == "float64")
        {
            return pyttn_kron_selftest::gemm_ptr_batch_typed<double, linalg::blas_backend>(m, n, k, count, opa, opb, seed);
        }
        if (dtype == "complex128")
        {
            return pyttn_kron_selftest::gemm_ptr_batch_typed<std::complex<double>, linalg::blas_backend>(m, n, k, count, opa, opb, seed);
        }
        throw std::invalid_argument("gemm_ptr_batch_check: unsupported dtype (expected float64 or complex128)");
    }
    if (backend == "cuda")
    {
#ifdef PYTTN_BUILD_CUDA
        pyttn_kron_selftest::require_cuda_device();
        if (dtype == "float64")
        {
            return pyttn_kron_selftest::gemm_ptr_batch_typed<double, linalg::cuda_backend>(m, n, k, count, opa, opb, seed);
        }
        if (dtype == "complex128")
        {
            return pyttn_kron_selftest::gemm_ptr_batch_typed<std::complex<double>, linalg::cuda_backend>(m, n, k, count, opa, opb, seed);
        }
        throw std::invalid_argument("gemm_ptr_batch_check: unsupported dtype (expected float64 or complex128)");
#else
        throw std::runtime_error("cuda backend not built");
#endif
    }
    throw std::invalid_argument("gemm_ptr_batch_check: unknown backend '" + backend + "' (expected 'blas' or 'cuda')");
}

static py::dict kron_prod_batched_check(const std::vector<std::size_t> &pattern,
                                        const std::vector<std::vector<std::size_t>> &members,
                                        const std::vector<std::size_t> &shape,
                                        const std::string &dtype, const std::string &backend,
                                        std::size_t begin, std::size_t end, std::size_t min_batch, std::uint64_t seed)
{
    const std::size_t e = (end == 0 ? members.size() : end);
    if (backend == "blas")
    {
        if (dtype == "float64")
        {
            return pyttn_kron_selftest::kron_prod_batched_typed<double, linalg::blas_backend>(pattern, members, shape, begin, e, seed, min_batch);
        }
        if (dtype == "complex128")
        {
            return pyttn_kron_selftest::kron_prod_batched_typed<std::complex<double>, linalg::blas_backend>(pattern, members, shape, begin, e, seed, min_batch);
        }
        throw std::invalid_argument("kron_prod_batched_check: unsupported dtype (expected float64 or complex128)");
    }
    if (backend == "cuda")
    {
#ifdef PYTTN_BUILD_CUDA
        pyttn_kron_selftest::require_cuda_device();
        if (dtype == "float64")
        {
            return pyttn_kron_selftest::kron_prod_batched_typed<double, linalg::cuda_backend>(pattern, members, shape, begin, e, seed, min_batch);
        }
        if (dtype == "complex128")
        {
            return pyttn_kron_selftest::kron_prod_batched_typed<std::complex<double>, linalg::cuda_backend>(pattern, members, shape, begin, e, seed, min_batch);
        }
        throw std::invalid_argument("kron_prod_batched_check: unsupported dtype (expected float64 or complex128)");
#else
        throw std::runtime_error("cuda backend not built");
#endif
    }
    throw std::invalid_argument("kron_prod_batched_check: unknown backend '" + backend + "' (expected 'blas' or 'cuda')");
}

static py::dict kron_prod_batched_timing(const std::vector<std::size_t> &pattern,
                                         const std::vector<std::vector<std::size_t>> &members,
                                         const std::vector<std::size_t> &shape,
                                         const std::string &dtype, const std::string &backend,
                                         std::size_t min_batch, std::size_t repeats, std::uint64_t seed)
{
    if (backend == "blas")
    {
        if (dtype == "float64")
        {
            return pyttn_kron_selftest::kron_prod_batched_timing_typed<double, linalg::blas_backend>(pattern, members, shape, min_batch, repeats, seed);
        }
        return pyttn_kron_selftest::kron_prod_batched_timing_typed<std::complex<double>, linalg::blas_backend>(pattern, members, shape, min_batch, repeats, seed);
    }
    if (backend == "cuda")
    {
#ifdef PYTTN_BUILD_CUDA
        pyttn_kron_selftest::require_cuda_device();
        if (dtype == "float64")
        {
            return pyttn_kron_selftest::kron_prod_batched_timing_typed<double, linalg::cuda_backend>(pattern, members, shape, min_batch, repeats, seed);
        }
        return pyttn_kron_selftest::kron_prod_batched_timing_typed<std::complex<double>, linalg::cuda_backend>(pattern, members, shape, min_batch, repeats, seed);
#else
        throw std::runtime_error("cuda backend not built");
#endif
    }
    throw std::invalid_argument("kron_prod_batched_timing: unknown backend '" + backend + "' (expected 'blas' or 'cuda')");
}

PYBIND11_MODULE(_kron_selftest, m)
{
    m.doc() = R"mydelim(
        Opt-in C++ selftest hooks for pyttn's pointer array batched gemm and its
        batched Kronecker product (Phase G2).

        This module is a test hook, not part of the public pyTTN API.  It is only built
        when pyttn is configured with PYTTN_BUILD_SELFTEST=1 (see python/CMakeLists.txt),
        and is only ever imported from tests/pyttn/linalg/test_kron_batched.py.
        )mydelim";

    m.attr("cuda_built") = py::bool_(cuda_built());

    m.def("cuda_device_available", &cuda_device_available,
          R"mydelim(
        Whether a usable cuda device is present for this module to run on.

        False on a build without cuda support, and false on a cuda build running
        somewhere with no GPU attached (a login node, say).  Allocates nothing and
        never raises, so it is safe to call at collection time.

        :return: Whether ``backend="cuda"`` can be asked to do any work.
        :rtype: bool
        )mydelim");

    m.def("gemm_ptr_batch_check", &gemm_ptr_batch_check, py::arg("m"), py::arg("n"), py::arg("k"), py::arg("count"),
          py::arg("dtype") = "complex128", py::arg("backend") = "blas", py::arg("opa") = "N", py::arg("opb") = "N",
          py::arg("seed") = 12345,
          R"mydelim(
        Run one batch of gemms through linalg::gemm_ptr_batch and through a loop of
        plain gemm calls over the same operands, and report how far apart the two are.

        The batch is run twice, once with (alpha, beta) = (1, 0) and once with
        (-0.5, 0.25) so that the accumulating form is covered, and the worst of the
        two comparisons is returned.

        :param m: Rows of one element's result (and of op(A)).
        :type m: int
        :param n: Columns of one element's result (and of op(B)).
        :type n: int
        :param k: The contracted extent.
        :type k: int
        :param count: Number of gemms in the batch.
        :type count: int
        :param dtype: Either ``"float64"`` or ``"complex128"``.
        :type dtype: str
        :param backend: Either ``"blas"`` or ``"cuda"``.
        :type backend: str
        :param opa: Transform applied to A - ``"N"``, ``"T"`` or ``"C"``.
        :type opa: str
        :param opb: Transform applied to B - ``"N"``, ``"T"`` or ``"C"``.
        :type opb: str
        :param seed: Seed of the operand generator.
        :type seed: int
        :return: ``max_diff``, ``scale`` (the largest reference magnitude),
                 ``bit_identical`` and ``nelements``.
        :rtype: dict
        )mydelim");

    m.def("kron_prod_batched_check", &kron_prod_batched_check, py::arg("pattern"), py::arg("members"), py::arg("shape"),
          py::arg("dtype") = "complex128", py::arg("backend") = "blas", py::arg("begin") = 0, py::arg("end") = 0,
          py::arg("min_batch") = 1, py::arg("seed") = 12345,
          R"mydelim(
        Run one chunk of a pattern group through kron_prod_batched and through the per
        term kron_prod chain, and report how far apart the two are.

        :param pattern: The group's mode list, strictly ascending.
        :type pattern: list[int]
        :param members: One list of operator indices (cri) per member, in the same
                        order as ``pattern``.
        :type members: list[list[int]]
        :param shape: The node's mode dimensions followed by its hierarchical rank,
                      ``[d0, ..., d_{n-1}, hrank]``.
        :type shape: list[int]
        :param dtype: Either ``"float64"`` or ``"complex128"``.
        :type dtype: str
        :param backend: Either ``"blas"`` or ``"cuda"``.
        :type backend: str
        :param begin: First member of the chunk.
        :type begin: int
        :param end: One past its last member; 0 means "all of them".
        :type end: int
        :param min_batch: Chunks smaller than this take the per term route; 1 (the
                          default here, unlike the library's own 4) forces the
                          batched route at every chunk size.
        :type min_batch: int
        :param seed: Seed of the operand generator.
        :type seed: int
        :return: ``max_diff``, ``scale``, ``bit_identical`` and ``nelements``, over
                 the chunk's members compared one by one.
        :rtype: dict
        )mydelim");

    m.def("kron_prod_batched_timing", &kron_prod_batched_timing, py::arg("pattern"), py::arg("members"), py::arg("shape"),
          py::arg("dtype") = "complex128", py::arg("backend") = "blas", py::arg("min_batch") = 1, py::arg("repeats") = 200,
          py::arg("seed") = 12345,
          R"mydelim(
        Time one chunk through kron_prod_batched and through the per term kron_prod
        chain, and report the seconds per call of each.

        A sanity check rather than a benchmark: what it is there to catch is the
        batched path making SMALL chunks slower than the code it replaces, which is
        the one regression the gather / pointer array / staging machinery could
        plausibly cause.

        :param pattern: The group's mode list, strictly ascending.
        :type pattern: list[int]
        :param members: One list of operator indices per member.
        :type members: list[list[int]]
        :param shape: ``[d0, ..., d_{n-1}, hrank]``.
        :type shape: list[int]
        :param dtype: Either ``"float64"`` or ``"complex128"``.
        :type dtype: str
        :param backend: Either ``"blas"`` or ``"cuda"``.
        :type backend: str
        :param min_batch: The threshold handed to kron_prod_batched; 1 forces the
                          batched route, the library's default of 4 lets small
                          chunks take the per term one.
        :type min_batch: int
        :param repeats: How many times each route is run; the reported seconds are
                        per call.
        :type repeats: int
        :param seed: Seed of the operand generator.
        :type seed: int
        :return: ``per_term_seconds``, ``batched_seconds``, ``ratio``,
                 ``nmembers`` and ``repeats``.
        :rtype: dict
        )mydelim");
}

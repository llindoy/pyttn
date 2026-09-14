/**
 * This files is part of the pyTTN package.
 * (C) Copyright 2025 NPL Management Limited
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

#include <linalg/linalg.cuh>

#include "../../pyttn_typedef.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/complex.h>
#include <pybind11/stl.h>

#include <map>
#include <memory>
#include <string>

namespace py = pybind11;

namespace
{
    linalg::residency::preference parse_preference(const std::string &p)
    {
        if (p == "host"){return linalg::residency::preference::host;}
        if (p == "device"){return linalg::residency::preference::device;}
        if (p == "none"){return linalg::residency::preference::none;}
        RAISE_EXCEPTION("Invalid residency side.  Expected one of \"host\", \"device\", \"none\".");
    }

    //A python context manager wrapping a node update scope, so that the side every
    //operation inside the with block runs on can be driven from python exactly as the
    //sweeping algorithm drives it from C++.
    class residency_side_scope
    {
    public:
        explicit residency_side_scope(const std::string &p) : m_preference(parse_preference(p)) {}

        void enter()
        {
            ASSERT(m_scope == nullptr, "Failed to enter a residency side scope.  It has already been entered.");
            CALL_AND_HANDLE(m_scope = std::make_unique<scope_type>(m_preference), "Failed to enter a residency side scope.");
        }

        void exit() { m_scope.reset(); }

    private:
        using scope_type = linalg::residency::current_side_scope<linalg::cuda_backend>;
        linalg::residency::preference m_preference;
        std::unique_ptr<scope_type> m_scope;
    };

    template <typename ttype>
    void bind_for(py::module &m)
    {
        m.def(
            "residency_is_host_valid", [](const ttype &t)
            { return linalg::residency::registry::is_valid_on(static_cast<const void *>(t.buffer()), linalg::residency::side::host); },
            py::arg("tensor"), R"mydelim(
            :returns: Whether this tensor's allocation currently holds valid data on the host.
            :rtype: bool
            )mydelim");

        m.def(
            "residency_is_device_valid", [](const ttype &t)
            { return linalg::residency::registry::is_valid_on(static_cast<const void *>(t.buffer()), linalg::residency::side::device); },
            py::arg("tensor"), R"mydelim(
            :returns: Whether this tensor's allocation currently holds valid data on the device.
            :rtype: bool
            )mydelim");
    }

    template <typename T>
    void bind_hooks(py::module &m, const std::string &suffix)
    {
        using namespace linalg;
        using backend = cuda_backend;
        using dT = typename device_type<T, backend>::type;
        using real_type = typename get_real_type<T>::type;
        using mat = tensor<T, 2, backend>;
        using vec = tensor<T, 1, backend>;
        using ten3 = tensor<T, 3, backend>;
        using alg = backend_algebra<backend>;

        auto dv = [](const T &v)
        { return linalg::heterogeneous::dval(v); };

        m.def(
            ("linalg_transpose" + suffix).c_str(), [dv](const mat &in, mat &out, bool conj, T alpha, T beta)
            { CALL_AND_RETHROW(alg::transpose(conj, in.shape(0), in.shape(1), dv(alpha), in.buffer(), dv(beta), out.buffer())); },
            py::arg("input"), py::arg("output"), py::arg("conj") = false, py::arg("alpha") = T(1), py::arg("beta") = T(0));

        m.def(
            ("linalg_batched_transpose" + suffix).c_str(), [dv](const ten3 &in, ten3 &out, bool conj, T alpha, T beta)
            { CALL_AND_RETHROW(alg::batched_transpose(conj, in.shape(1), in.shape(2), dv(alpha), in.buffer(), dv(beta), out.buffer(), in.shape(0))); },
            py::arg("input"), py::arg("output"), py::arg("conj") = false, py::arg("alpha") = T(1), py::arg("beta") = T(0));


        m.def(
            ("linalg_assign_tensor" + suffix).c_str(), [](const mat &src, mat &dest)
            { CALL_AND_HANDLE(dest = src, "Failed to assign one cuda matrix to another."); },
            py::arg("src"), py::arg("dest"));

        m.def(
            ("linalg_trace" + suffix).c_str(), [](const vec &x, int incx)
            {
                dT r;
                CALL_AND_RETHROW(r = alg::trace(static_cast<int>(x.size()) / (incx > 0 ? incx : 1), x.buffer(), incx));
                return *reinterpret_cast<T *>(&r); },
            py::arg("x"), py::arg("incx") = 1);

        m.def(
            ("linalg_csrmv" + suffix).c_str(), [dv](const csr_matrix<T, backend> &A, const vec &x, vec &y, const std::string &op, T alpha, T beta)
            {
                cuda_transform_type opA = cuda_transform_type::n;
                if (op == "t") { opA = cuda_transform_type::t; }
                else if (op == "h") { opA = cuda_transform_type::h; }
                else if (op == "c") { opA = cuda_transform_type::c; }
                else { ASSERT(op == "n", "Invalid csrmv operator.  Expected one of \"n\", \"t\", \"h\", \"c\"."); }
                CALL_AND_RETHROW(alg::csrmv(opA, false, static_cast<int>(A.nrows()), static_cast<int>(A.ncols()), A.nnz(), dv(alpha), A.buffer(), A.rowptr(), A.colind(), x.buffer(), 1, dv(beta), y.buffer(), 1)); },
            py::arg("A"), py::arg("x"), py::arg("y"), py::arg("op") = "n", py::arg("alpha") = T(1), py::arg("beta") = T(0));

        if constexpr (linalg::is_complex<T>::value)
        {
            using rvec = tensor<real_type, 1, backend>;
            m.def(
                ("linalg_addition_assign_real_to_complex" + suffix).c_str(), [](const rvec &src, vec &dest)
                { CALL_AND_RETHROW(alg::addition_assign_real_to_complex(src.buffer(), src.size(), dest.buffer())); },
                py::arg("src"), py::arg("dest"));
            m.def(
                ("linalg_subtraction_assign_real_to_complex" + suffix).c_str(), [](const rvec &src, vec &dest)
                { CALL_AND_RETHROW(alg::subtraction_assign_real_to_complex(src.buffer(), src.size(), dest.buffer())); },
                py::arg("src"), py::arg("dest"));
        }

        m.def(
            ("linalg_gesvdj" + suffix).c_str(), [](mat &A, tensor<real_type, 1, backend> &S, mat &U, mat &V, int econ, bool vectors)
            {
                const int m = static_cast<int>(A.shape(1));
                const int n = static_cast<int>(A.shape(0));
                const eig_mode jobz = (vectors ? eig_mode::vectors : eig_mode::no_vectors);
                tensor<int, 1, backend> info(1);
                gesvdjInfo_t jparams = nullptr;
                CALL_AND_HANDLE(cusolver_safe_call(cusolverDnCreateGesvdjInfo(&jparams)), "Failed to create the gesvdj parameter object.");
                void *params = static_cast<void *>(jparams);
                int lwork = 0;
                CALL_AND_RETHROW(alg::gesvdj_buffersize(jobz, econ, m, n, A.buffer(), m, S.buffer(), U.buffer(), m, V.buffer(), n, lwork, params));
                tensor<T, 1, backend> work(lwork > 0 ? static_cast<size_t>(lwork) : size_t(1));
                CALL_AND_RETHROW(alg::gesvdj(jobz, econ, m, n, A.buffer(), m, S.buffer(), U.buffer(), m, V.buffer(), n, work.buffer(), lwork, info.buffer(), params));
                CALL_AND_HANDLE(cusolver_safe_call(cusolverDnDestroyGesvdjInfo(jparams)), "Failed to destroy the gesvdj parameter object."); },
            py::arg("A"), py::arg("S"), py::arg("U"), py::arg("V"), py::arg("econ") = 1, py::arg("vectors") = true);
    }
} // namespace

void initialise_residency_cuda(py::module &m)
{
    using complex_type = std::complex<pyttn_real_type>;
    using linalg::cuda_backend;

    bind_for<linalg::tensor<pyttn_real_type, 1, cuda_backend>>(m);
    bind_for<linalg::tensor<pyttn_real_type, 2, cuda_backend>>(m);
    bind_for<linalg::tensor<pyttn_real_type, 3, cuda_backend>>(m);
    bind_for<linalg::tensor<pyttn_real_type, 4, cuda_backend>>(m);
    bind_for<linalg::tensor<complex_type, 1, cuda_backend>>(m);
    bind_for<linalg::tensor<complex_type, 2, cuda_backend>>(m);
    bind_for<linalg::tensor<complex_type, 3, cuda_backend>>(m);
    bind_for<linalg::tensor<complex_type, 4, cuda_backend>>(m);

    bind_hooks<pyttn_real_type>(m, "_real");
    bind_hooks<complex_type>(m, "_complex");

    py::class_<residency_side_scope>(m, "residency_side_scope", R"mydelim(
        A context manager that fixes the side every operation inside the with block runs
        on, exactly as a node update of the sweeping algorithm does.

        :param side: One of "host", "device" or "none" (no scope at all, so operations run
            on the device)
        :type side: str
        )mydelim")
        .def(py::init<const std::string &>(), py::arg("side"))
        .def("__enter__", [](residency_side_scope &s)
             { s.enter(); return &s; }, py::return_value_policy::reference)
        .def("__exit__", [](residency_side_scope &s, const py::object &, const py::object &, const py::object &)
             { s.exit(); return false; });

    m.def(
        "residency_stats", []()
        {
            auto s = linalg::residency::registry::stats();
            std::map<std::string, std::uint64_t> r;
            r["bytes_host_to_device"] = s.bytes_host_to_device;
            r["bytes_device_to_host"] = s.bytes_device_to_host;
            r["n_syncs"] = s.n_syncs;
            r["scratch_crossings"] = s.scratch_crossings;
            r["slow_resolutions"] = s.slow_resolutions;
            r["cache_hits"] = s.cache_hits;
            return r; },
        R"mydelim(
        :returns: The cumulative transfer and lookup counters of the residency registry, as a dict
            with the keys "bytes_host_to_device", "bytes_device_to_host", "n_syncs" (the number of
            host <-> device transfers, each of which synchronises the device), "scratch_crossings"
            (cross side reads of scratch buffers), "slow_resolutions" (lookups that took the
            registry lock) and "cache_hits" (lookups answered from the thread local cache).
        :rtype: dict
        )mydelim");

    m.def(
        "residency_reset_stats", []()
        { linalg::residency::registry::reset_stats(); }, R"mydelim(
        Zero the residency registry's transfer counters.
        )mydelim");

    m.def(
        "residency_host_state_count", []()
        { return linalg::residency::registry::host_state_count(); }, R"mydelim(
        :returns: The number of allocations that currently own a host mirror.  Zero means every
            backend operation takes its device fast path.
        :rtype: int
        )mydelim");

    m.def(
        "residency_size", []()
        { return linalg::residency::registry::size(); }, R"mydelim(
        :returns: The number of device allocations the registry is currently tracking.
        :rtype: int
        )mydelim");

    m.def(
        "plan_cache_stats", []()
        {
            auto s = linalg::cuda_backend::environment().plan_cache_statistics();
            std::map<std::string, std::uint64_t> r;
            r["hits"] = s.hits;
            r["misses"] = s.misses;
            r["evictions"] = s.evictions;
            r["size"] = s.size;
            r["bytes_workspace_limit"] = s.bytes_workspace_limit;
            return r; },
        R"mydelim(
        :returns: The cumulative counters of the cuTENSOR plan cache, as a dict with the
            keys "hits", "misses", "evictions", "size" (live cached plans) and
            "bytes_workspace_limit" (the workspaceSizeLimit new plans are currently built
            under).
        :rtype: dict
        )mydelim");

    m.def(
        "reset_plan_cache_stats", []()
        { linalg::cuda_backend::environment().reset_plan_cache_statistics(); }, R"mydelim(
        Zero the plan cache's hit/miss/eviction counters, leaving the cached plans
        themselves alone.
        )mydelim");

    m.def(
        "set_plan_cache_capacity", [](std::size_t entries)
        { linalg::cuda_backend::environment().set_plan_cache_capacity(entries); },
        py::arg("entries"), R"mydelim(
        Set the plan cache's LRU capacity, evicting the least recently used plans if it
        now holds more than requested.

        :param entries: The maximum number of distinct plans to keep cached.  Clamped to
            at least 1.  The process default is 4096.
        :type entries: int
        )mydelim");

    m.def(
        "set_plan_workspace_limit", [](std::size_t bytes)
        { linalg::cuda_backend::environment().set_plan_workspace_limit(bytes); },
        py::arg("bytes"), R"mydelim(
        Set the workspaceSizeLimit that subsequently built plans are created under.

        This limit is part of the plan cache key, so raising or lowering it does not hand
        back plans built under the old limit: existing entries stay cached and reachable,
        and the new limit only takes effect for shapes not already resident in the cache.

        :param bytes: The workspace limit, in bytes.  0 (the process default) reproduces
            the historical behaviour, under which the permutation path hard coded 0.
        :type bytes: int
        )mydelim");

    m.def(
        "clear_plan_cache", []()
        { linalg::cuda_backend::environment().clear_plans(); }, R"mydelim(
        Destroy every cached cuTENSOR plan, and the descriptors each one owns.  Does not
        touch the hit/miss/eviction counters - see :func:`reset_plan_cache_stats` for
        those.
        )mydelim");
}

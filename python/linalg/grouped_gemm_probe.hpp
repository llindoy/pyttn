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

#ifndef PYTHON_BINDING_LINALG_GROUPED_GEMM_PROBE_HPP
#define PYTHON_BINDING_LINALG_GROUPED_GEMM_PROBE_HPP

// A test hook for linalg::ptr_batch_table::grouped: runs a grouped gemm described from Python over complex double buffers on
// one backend.  Included by the blas bindings (backend.cpp) and the cuda bindings (cuda/linalg/backend.cu), each of which
// includes its backend's linalg header first.

#include <complex>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/complex.h>

#include <linalg/backends/dispatch.hpp>

namespace pyttn_grouped_gemm_probe
{
    namespace py = pybind11;

    template <typename backend>
    typename backend::transform_type op_of(const py::handle &h)
    {
        const std::string s = h.cast<std::string>();
        if (s == "N"){return backend::op_n;}
        if (s == "T"){return backend::op_t;}
        if (s == "C"){return backend::op_h;}
        throw std::invalid_argument("_grouped_gemm: a transform must be 'N', 'T' or 'C' (conjugate transpose).");
    }

    // the column major rows x cols matrix with leading dimension ld fits in a buffer of len elements
    inline void check_extent(std::size_t len, long long rows, long long cols, long long ld, const char *what)
    {
        if (rows < 0 || cols < 0 || ld < 1){throw std::invalid_argument(std::string("_grouped_gemm: negative extent or leading dimension of ") + what + ".");}
        if (rows == 0 || cols == 0){return;}
        if (ld < rows || static_cast<std::size_t>((cols - 1) * ld + rows) > len){throw std::invalid_argument(std::string("_grouped_gemm: ") + what + " does not fit its buffer.");}
    }

    template <typename backend>
    py::tuple run(const py::list &groups, const py::list &buffers)
    {
        using T = std::complex<double>;
        using hmat = linalg::matrix<T, linalg::blas_backend>;
        using mat = linalg::matrix<T, backend>;
        using dvt = typename linalg::traits<mat>::device_value_type;
        using int_type = typename linalg::traits<backend>::int_type;
        using array = py::array_t<T, py::array::c_style | py::array::forcecast>;

        std::vector<mat> bufs;
        std::vector<std::size_t> lens;
        bufs.reserve(buffers.size());
        for (const auto &b : buffers)
        {
            array a = b.cast<array>();
            if (a.ndim() != 1 || a.shape(0) == 0){throw std::invalid_argument("_grouped_gemm: every buffer must be a non-empty vector.");}
            const std::size_t len = static_cast<std::size_t>(a.shape(0));
            hmat h(1, len);
            for (std::size_t i = 0; i < len; ++i){h(0, i) = a.at(i);}
            bufs.emplace_back(h);
            lens.push_back(len);
        }

        auto buffer = [&](const py::handle &h)
        {
            const std::size_t i = h.cast<std::size_t>();
            if (i >= bufs.size()){throw std::invalid_argument("_grouped_gemm: a buffer index is out of range.");}
            return i;
        };
        auto scalar = [](const py::handle &h){const T v = h.cast<T>(); return dvt(v.real(), v.imag());};

        // the plan, and the buffer behind each entry of its pointer table
        linalg::grouped_gemm_plan<dvt, backend> plan;
        std::vector<std::size_t> entry;
        std::vector<bool> written(bufs.size(), false);
        auto push = [&](std::size_t b){entry.push_back(b); return entry.size() - 1;};
        for (const auto &g : groups)
        {
            for (const auto &item : g.cast<py::list>())
            {
                const py::tuple t = item.cast<py::tuple>();
                const std::string kind = t[0].cast<std::string>();
                if (kind == "output")
                {
                    // ("output", c, m, n, ldc, alpha, beta, [(a, b, k, lda, ldb, opA, opB), ...])
                    if (t.size() != 8){throw std::invalid_argument("_grouped_gemm: an output is (\"output\", c, m, n, ldc, alpha, beta, products).");}
                    const std::size_t c = buffer(t[1]);
                    const long long m = t[2].cast<long long>(), n = t[3].cast<long long>(), ldc = t[4].cast<long long>();
                    check_extent(lens[c], m, n, ldc, "an output");
                    written[c] = true;
                    plan.add_output(push(c), int_type(m), int_type(n), int_type(ldc), scalar(t[5]), scalar(t[6]));
                    for (const auto &pp : t[7].cast<py::list>())
                    {
                        const py::tuple q = pp.cast<py::tuple>();
                        if (q.size() != 7){throw std::invalid_argument("_grouped_gemm: a product is (a, b, k, lda, ldb, opA, opB).");}
                        const std::size_t a = buffer(q[0]), b = buffer(q[1]);
                        const long long k = q[2].cast<long long>(), lda = q[3].cast<long long>(), ldb = q[4].cast<long long>();
                        const auto opA = op_of<backend>(q[5]), opB = op_of<backend>(q[6]);
                        if (opA == backend::op_n){check_extent(lens[a], m, k, lda, "an A operand");}
                        else{check_extent(lens[a], k, m, lda, "an A operand");}
                        if (opB == backend::op_n){check_extent(lens[b], k, n, ldb, "a B operand");}
                        else{check_extent(lens[b], n, k, ldb, "a B operand");}
                        const std::size_t ia = push(a);
                        const std::size_t ib = push(b);
                        plan.add_product(ia, ib, int_type(k), int_type(lda), int_type(ldb), opA, opB);
                    }
                }
                else if (kind == "batch")
                {
                    // ("batch", opA, opB, m, n, k, lda, ldb, ldc, alpha, beta, [(a, b, c), ...])
                    if (t.size() != 12){throw std::invalid_argument("_grouped_gemm: a batch is (\"batch\", opA, opB, m, n, k, lda, ldb, ldc, alpha, beta, members).");}
                    const auto opA = op_of<backend>(t[1]), opB = op_of<backend>(t[2]);
                    const long long m = t[3].cast<long long>(), n = t[4].cast<long long>(), k = t[5].cast<long long>();
                    const long long lda = t[6].cast<long long>(), ldb = t[7].cast<long long>(), ldc = t[8].cast<long long>();
                    const py::list members = t[11].cast<py::list>();
                    const std::size_t count = members.size(), offset = entry.size();
                    entry.resize(offset + 3 * count);
                    for (std::size_t e = 0; e < count; ++e)
                    {
                        const py::tuple mb = members[e].cast<py::tuple>();
                        if (mb.size() != 3){throw std::invalid_argument("_grouped_gemm: a batch member is (a, b, c).");}
                        const std::size_t a = buffer(mb[0]), b = buffer(mb[1]), c = buffer(mb[2]);
                        if (opA == backend::op_n){check_extent(lens[a], m, k, lda, "an A operand");}
                        else{check_extent(lens[a], k, m, lda, "an A operand");}
                        if (opB == backend::op_n){check_extent(lens[b], k, n, ldb, "a B operand");}
                        else{check_extent(lens[b], n, k, ldb, "a B operand");}
                        check_extent(lens[c], m, n, ldc, "an output");
                        written[c] = true;
                        entry[offset + e] = a;
                        entry[offset + count + e] = b;
                        entry[offset + 2 * count + e] = c;
                    }
                    plan.add_batch(opA, opB, int_type(m), int_type(n), int_type(k), int_type(lda), int_type(ldb), int_type(ldc), scalar(t[9]), scalar(t[10]), offset, count);
                }
                else
                {
                    throw std::invalid_argument("_grouped_gemm: an item is an \"output\" or a \"batch\".");
                }
            }
            plan.end_group();
        }
        plan.finalise(entry.size(), linalg::grouped_gemm_small_limits());

        linalg::ptr_batch_table<backend> table;
        linalg::dispatch<backend>([&](auto)
        {
            void **p = table.host(plan.table_words());
            for (std::size_t i = 0; i < entry.size(); ++i)
            {
                mat &b = bufs[entry[i]];
                p[i] = written[entry[i]] ? static_cast<void *>(b.read_write()) : const_cast<void *>(static_cast<const void *>(b.read()));
            }
            table.stage(entry.size(), plan);
            for (std::size_t g = 0; g < plan.ngroups(); ++g){table.grouped(plan, g);}
            table.finish();
        });

        py::list out;
        for (std::size_t i = 0; i < bufs.size(); ++i)
        {
            hmat h(bufs[i]);
            py::array_t<T> a(static_cast<py::ssize_t>(lens[i]));
            for (std::size_t j = 0; j < lens[i]; ++j){a.mutable_at(j) = h(0, j);}
            out.append(a);
        }
        py::dict info;
        info["nsmall"] = plan.nsmall();
        info["nlarge"] = plan.nlarge();
        info["ngroups"] = plan.ngroups();
        info["nkernel_groups"] = plan.nkernel_groups();
        return py::make_tuple(out, info);
    }

    template <typename backend>
    void bind(py::module &m)
    {
        m.def("_grouped_gemm", [](const py::list &groups, const py::list &buffers){return run<backend>(groups, buffers);}, py::arg("groups"), py::arg("buffers"), R"mydelim(
            Test hook: run a grouped gemm over complex double buffers, through the pointer table of this backend.

            Each group is a list of items run after the previous group.  An item is ("output", c, m, n, ldc, alpha, beta, products),
            where C = buffers[c] (m x n, column major, leading dimension ldc) becomes alpha sum_p op(A_p) op(B_p) + beta C over the
            products (a, b, k, lda, ldb, opA, opB) with A_p = buffers[a] and B_p = buffers[b]; or ("batch", opA, opB, m, n, k, lda, ldb,
            ldc, alpha, beta, members), equal-shaped gemms over the members (a, b, c).  A transform is "N", "T" or "C" (conjugate
            transpose).  Small items go to the small-problem kernel on cuda, under the limits of grouped_gemm_limits.

            :returns: The buffers after the call, and a dict of how the plan was routed (nsmall, nlarge, ngroups, nkernel_groups).
            :rtype: tuple
            )mydelim");
    }
} // namespace pyttn_grouped_gemm_probe

#endif // PYTHON_BINDING_LINALG_GROUPED_GEMM_PROBE_HPP

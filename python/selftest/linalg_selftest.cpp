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

// Opt-in pybind11 module exposing pyttn's internal C++ selftest battery for the
// dynamic-rank tensor (linalg::dynTensor) to Python, as `pyttn._linalg_selftest`.
//
// This is a test hook, not part of the public pyTTN API: it is only built when
// PYTTN_BUILD_SELFTEST is enabled (see python/CMakeLists.txt) and it is only ever
// imported by pytest (see tests/pyttn/linalg/test_dyntensor.py).  A default build of
// pyttn never builds or ships this module.
//
// The checks ported here mirror the standalone scratch harness that validated the
// dynTensor implementation directly against the C++ library (construction, storage
// management, copy/move, arithmetic, fills, element access, views, set_shape/swap,
// expression assignment, static<->dynamic and real<->complex interop, and cereal
// round trips).  Rather than printing PASS/FAIL to stdout and returning a process
// exit code, each check appends a human readable string to a shared failure list
// when it fails, so the whole battery can be driven and asserted on from Python in
// a single call.
//
// dynTensor has a blas_backend specialisation (ttnpp/linalg/tensor/dense/dynamic/
// blas/dyntensor.hpp) and a cuda_backend one (ttnpp/linalg/tensor/dense/dynamic/cuda/
// dyntensor.cuh).  In a cuda build this translation unit is compiled by nvcc (see
// python/CMakeLists.txt) and `backend="cuda"` runs the second battery below; in a host
// only build PYTTN_BUILD_CUDA is not defined, nothing here names cuda_backend, and
// `backend="cuda"` reports "cuda backend not built" exactly as before.
//
// The cuda battery is the subset of the blas one that is legal on a device resident
// buffer.  The cuda dynTensor exposes CONST ONLY element access (served from a host
// mirror) and no fill_random, so every value assertion here is made by copying the
// device tensor back into a blas dynTensor and inspecting that, and every value is
// written by copying a host tensor in, by a fill, or by evaluating an expression.  On
// top of the blas checks it exercises the two things that only exist on this backend:
// cross backend copies in both directions, and the residency preference that the
// shared storage base carries across a reallocation.

#ifdef PYTTN_BUILD_CUDA
#include <linalg/linalg.cuh>
#endif

#include <linalg/linalg.hpp>

#ifdef CEREAL_LIBRARY_FOUND
#include <cereal/archives/binary.hpp>
#include <cereal/archives/json.hpp>
#include <sstream>
#endif

#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <cmath>
#include <complex>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace pyttn_selftest
{

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  Small helper collecting human readable failure strings in place of the scratch        //
    //  harness's PASS/FAIL stdout lines and process exit code.                               //
    ///////////////////////////////////////////////////////////////////////////////////////////
    class check_list
    {
    public:
        std::vector<std::string> failures;

        void check(bool ok, const std::string &name)
        {
            if (!ok)
            {
                failures.push_back(name);
            }
        }

        void fail(const std::string &name, const std::string &detail)
        {
            failures.push_back(name + ": " + detail);
        }
    };

    // run a named check group, converting any exception it throws into a single
    // failure entry rather than letting it propagate and abort the whole battery.
    template <typename Fn>
    static void guarded(check_list &cl, const std::string &label, Fn &&fn)
    {
        try
        {
            fn();
        }
        catch (const std::exception &ex)
        {
            cl.fail(label, std::string("threw an exception - ") + ex.what());
        }
        catch (...)
        {
            cl.fail(label, "threw an unrecognised exception");
        }
    }

    using size_type = std::size_t;
    using shape_t = std::vector<size_type>;

    template <typename T>
    using dyn = linalg::dynTensor<T, linalg::blas_backend>;

    template <typename T>
    static double diff(const T &a, const T &b)
    {
        using std::abs;
        return abs(a - b);
    }

    template <typename T>
    static T val(size_type i)
    {
        return static_cast<T>(0.5) * static_cast<T>(static_cast<double>(i) + 1.0);
    }

    // a conjugation that preserves the value type (std::conj promotes a real to a complex)
    static double value_conj(const double &x) { return x; }
    static std::complex<double> value_conj(const std::complex<double> &x) { return std::conj(x); }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  construction at ranks 1-5
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename T>
    static void test_construction(check_list &cl, const std::string &tag)
    {
        {
            dyn<T> a;
            cl.check(a.tensor_rank() == 0 && a.size() == 0 && a.capacity() == 0 && a.buffer() == nullptr,
                      tag + " default construction");
        }

        bool ok = true;
        for (size_type r = 1; r <= 5; ++r)
        {
            shape_t s(r);
            size_type tot = 1;
            for (size_type i = 0; i < r; ++i)
            {
                s[i] = i + 2;
                tot *= s[i];
            }
            dyn<T> a(s);
            ok = ok && (a.tensor_rank() == r) && (a.size() == tot) && (a.capacity() == tot) && (a.shape() == s);
            // strides are row major
            size_type expected = 1;
            for (size_type i = 0; i < r; ++i)
            {
                size_type d = r - i - 1;
                ok = ok && (a.stride(d) == expected);
                expected *= s[d];
            }
            ok = ok && (a.is_vector() == (r == 1)) && (a.is_matrix() == (r == 2)) && (a.incx() == 1);
            ok = ok && (a.max_size() == tot) && (a.nelems() == tot) && (a.same_shape(s));
            ok = ok && (a.data() == a.buffer());
        }
        cl.check(ok, tag + " construction at ranks 1-5 (shape/stride/size)");

        {
            std::array<size_type, 3> s{2, 3, 4};
            dyn<T> a(s);
            cl.check(a.tensor_rank() == 3 && a.size() == 24 && a.shape(1) == 3 && a.dims(2) == 4 && a.size(0) == 2,
                      tag + " std::array shape construction");
        }

        {
            shape_t s{2, 3};
            dyn<T> a(s, T(2.5));
            bool okf = (a.size() == 6);
            for (size_type i = 0; i < a.size(); ++i)
            {
                okf = okf && (diff(a(i), T(2.5)) < 1e-14);
            }
            cl.check(okf, tag + " (shape, fill) construction");
        }

        {
            std::array<size_type, 2> s{2, 3};
            dyn<T> a(s, T(-1.25));
            bool okf = (a.size() == 6);
            for (size_type i = 0; i < a.size(); ++i)
            {
                okf = okf && (diff(a(i), T(-1.25)) < 1e-14);
            }
            cl.check(okf, tag + " (std::array shape, fill) construction");
        }
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  resize / reserve / shrink_to_fit / reallocate / clear
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename T>
    static void test_storage(check_list &cl, const std::string &tag)
    {
        {
            dyn<T> a(shape_t{4, 5});
            size_type cap = a.capacity();
            a.resize(shape_t{2, 3});
            cl.check(a.size() == 6 && a.capacity() == cap && a.tensor_rank() == 2, tag + " resize smaller keeps capacity");
            a.resize(shape_t{6, 7});
            cl.check(a.size() == 42 && a.capacity() == 42, tag + " resize larger grows capacity");
            a.resize(static_cast<size_type>(9));
            cl.check(a.size() == 9 && a.tensor_rank() == 1 && a.shape(0) == 9 && a.capacity() == 42, tag + " resize(length) to rank 1");
            std::array<size_type, 3> s{2, 2, 2};
            a.resize(s);
            cl.check(a.size() == 8 && a.tensor_rank() == 3 && a.capacity() == 42, tag + " resize(std::array)");
        }

        // reserve must PRESERVE the values already stored
        {
            dyn<T> a(shape_t{3, 4});
            for (size_type i = 0; i < a.size(); ++i)
            {
                a(i) = val<T>(i);
            }
            const T *old = a.buffer();
            a.reserve(500);
            bool ok = (a.capacity() >= 500) && (a.size() == 12) && (a.shape() == shape_t{3, 4}) && (a.buffer() != old);
            for (size_type i = 0; i < a.size(); ++i)
            {
                ok = ok && (diff(a(i), val<T>(i)) < 1e-14);
            }
            cl.check(ok, tag + " reserve preserves existing values");

            // reserve on a smaller capacity is a no-op
            const T *cur = a.buffer();
            a.reserve(10);
            cl.check(a.buffer() == cur && a.capacity() >= 500, tag + " reserve smaller is a no-op");
        }

        // reserve from an empty tensor
        {
            dyn<T> a;
            a.reserve(16);
            cl.check(a.capacity() == 16 && a.size() == 0 && a.buffer() != nullptr, tag + " reserve from empty tensor");
        }

        {
            dyn<T> a(shape_t{3, 4});
            for (size_type i = 0; i < a.size(); ++i)
            {
                a(i) = val<T>(i);
            }
            a.resize(shape_t{2, 2});
            a.shrink_to_fit();
            bool ok = (a.capacity() == 4) && (a.size() == 4);
            for (size_type i = 0; i < a.size(); ++i)
            {
                ok = ok && (diff(a(i), val<T>(i)) < 1e-14);
            }
            cl.check(ok, tag + " shrink_to_fit trims capacity and keeps values");
            a.shrink_to_fit();
            cl.check(a.capacity() == 4 && a.size() == 4, tag + " shrink_to_fit is idempotent");
        }

        {
            dyn<T> a(shape_t{3, 4});
            a.reallocate(100);
            cl.check(a.capacity() == 100 && a.size() == 0 && a.tensor_rank() == 0, tag + " reallocate resets shape and sets capacity");
        }

        {
            dyn<T> a(shape_t{3, 4});
            a.clear();
            cl.check(a.size() == 0 && a.capacity() == 0 && a.tensor_rank() == 0 && a.buffer() == nullptr, tag + " clear");
        }
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  copy / move construction and assignment
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename T>
    static void test_copy_move(check_list &cl, const std::string &tag)
    {
        dyn<T> a(shape_t{2, 3});
        for (size_type i = 0; i < a.size(); ++i)
        {
            a(i) = val<T>(i);
        }

        {
            dyn<T> b(a);
            bool ok = (b.shape() == a.shape()) && (b.buffer() != a.buffer());
            for (size_type i = 0; i < a.size(); ++i)
            {
                ok = ok && (diff(b(i), a(i)) < 1e-14);
            }
            cl.check(ok, tag + " copy construction");
        }

        {
            dyn<T> b;
            b = a;
            bool ok = (b.shape() == a.shape());
            for (size_type i = 0; i < a.size(); ++i)
            {
                ok = ok && (diff(b(i), a(i)) < 1e-14);
            }
            cl.check(ok, tag + " copy assignment");
        }

        {
            dyn<T> c(a);
            const T *buf = c.buffer();
            dyn<T> d(std::move(c));
            bool ok = (d.buffer() == buf) && (c.buffer() == nullptr) && (c.size() == 0) && (c.tensor_rank() == 0) && (d.shape() == a.shape());
            for (size_type i = 0; i < a.size(); ++i)
            {
                ok = ok && (diff(d(i), a(i)) < 1e-14);
            }
            cl.check(ok, tag + " move construction");
        }

        {
            dyn<T> c(a);
            const T *buf = c.buffer();
            dyn<T> d(shape_t{7});
            d = std::move(c);
            bool ok = (d.buffer() == buf) && (c.buffer() == nullptr) && (d.shape() == a.shape());
            for (size_type i = 0; i < a.size(); ++i)
            {
                ok = ok && (diff(d(i), a(i)) < 1e-14);
            }
            cl.check(ok, tag + " move assignment");
        }

        {
            dyn<T> b(shape_t{2, 3});
            b = T(3.0);
            bool ok = true;
            for (size_type i = 0; i < b.size(); ++i)
            {
                ok = ok && (diff(b(i), T(3.0)) < 1e-14);
            }
            cl.check(ok, tag + " scalar fill assignment");
        }
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  in place arithmetic
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename T>
    static void test_arithmetic(check_list &cl, const std::string &tag)
    {
        dyn<T> a(shape_t{2, 3});
        dyn<T> b(shape_t{2, 3});
        for (size_type i = 0; i < a.size(); ++i)
        {
            a(i) = val<T>(i);
            b(i) = val<T>(2 * i + 1);
        }

        {
            dyn<T> c(a);
            c += b;
            bool ok = true;
            for (size_type i = 0; i < c.size(); ++i)
            {
                ok = ok && (diff(c(i), T(a(i) + b(i))) < 1e-13);
            }
            cl.check(ok, tag + " operator+= (tensor)");
        }

        {
            dyn<T> c(a);
            c -= b;
            bool ok = true;
            for (size_type i = 0; i < c.size(); ++i)
            {
                ok = ok && (diff(c(i), T(a(i) - b(i))) < 1e-13);
            }
            cl.check(ok, tag + " operator-= (tensor)");
        }

        {
            dyn<T> c(a);
            c *= T(2.0);
            bool ok = true;
            for (size_type i = 0; i < c.size(); ++i)
            {
                ok = ok && (diff(c(i), T(a(i) * T(2.0))) < 1e-13);
            }
            cl.check(ok, tag + " operator*=");
        }

        {
            dyn<T> c(a);
            c /= T(4.0);
            bool ok = true;
            for (size_type i = 0; i < c.size(); ++i)
            {
                ok = ok && (diff(c(i), T(a(i) / T(4.0))) < 1e-13);
            }
            cl.check(ok, tag + " operator/=");
        }

        {
            dyn<T> c(a);
            c += T(2.0) * b;
            bool ok = true;
            for (size_type i = 0; i < c.size(); ++i)
            {
                ok = ok && (diff(c(i), T(a(i) + T(2.0) * b(i))) < 1e-13);
            }
            cl.check(ok, tag + " operator+= (expression)");
        }

        {
            dyn<T> c(a);
            c -= T(2.0) * b;
            bool ok = true;
            for (size_type i = 0; i < c.size(); ++i)
            {
                ok = ok && (diff(c(i), T(a(i) - T(2.0) * b(i))) < 1e-13);
            }
            cl.check(ok, tag + " operator-= (expression)");
        }
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  fills (blas only - fill_random requires host side element access)
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename T>
    static void test_fills(check_list &cl, const std::string &tag)
    {
        dyn<T> a(shape_t{3, 3});
        a.fill_zeros();
        bool ok = true;
        for (size_type i = 0; i < a.size(); ++i)
        {
            ok = ok && (diff(a(i), T(0.0)) < 1e-15);
        }
        cl.check(ok, tag + " fill_zeros");

        a.fill_ones();
        ok = true;
        for (size_type i = 0; i < a.size(); ++i)
        {
            ok = ok && (diff(a(i), T(1.0)) < 1e-15);
        }
        cl.check(ok, tag + " fill_ones");

        a.fill_value(T(-3.5));
        ok = true;
        for (size_type i = 0; i < a.size(); ++i)
        {
            ok = ok && (diff(a(i), T(-3.5)) < 1e-15);
        }
        cl.check(ok, tag + " fill_value");

        a.fill_zeros();
        std::mt19937 rng(12345);
        std::normal_distribution<double> dist(0.0, 1.0);
        a.fill_random(rng, dist);
        size_type nonzero = 0;
        for (size_type i = 0; i < a.size(); ++i)
        {
            if (diff(a(i), T(0.0)) > 1e-12)
            {
                ++nonzero;
            }
        }
        cl.check(nonzero == a.size(), tag + " fill_random writes every element");
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  element access (blas only - direct mutable element access)
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename T>
    static void test_access(check_list &cl, const std::string &tag)
    {
        dyn<T> a(shape_t{2, 3, 4});
        for (size_type i = 0; i < a.size(); ++i)
        {
            a(i) = val<T>(i);
        }
        const dyn<T> &ca = a;

        bool ok = true;
        for (size_type i = 0; i < 2; ++i)
        {
            for (size_type j = 0; j < 3; ++j)
            {
                for (size_type k = 0; k < 4; ++k)
                {
                    size_type flat = (i * 3 + j) * 4 + k;
                    shape_t ind{i, j, k};
                    ok = ok && (diff(a(ind), val<T>(flat)) < 1e-14);
                    ok = ok && (diff(a[ind], val<T>(flat)) < 1e-14);
                    ok = ok && (diff(a.at(ind), val<T>(flat)) < 1e-14);
                    ok = ok && (diff(ca(ind), val<T>(flat)) < 1e-14);
                    ok = ok && (diff(ca.at(flat), val<T>(flat)) < 1e-14);
                    ok = ok && (diff(a[flat], val<T>(flat)) < 1e-14);
                }
            }
        }
        cl.check(ok, tag + " multi index element access");

        a.from_host();
        a.clear_host();
        cl.check(true, tag + " from_host/clear_host are callable no-ops");
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  views (reinterpret_shape / reinterpret_capacity)
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename T>
    static void test_views(check_list &cl, const std::string &tag)
    {
        dyn<T> a(shape_t{2, 6});
        a.reserve(24);
        a.fill_zeros();

        // variadic non const reinterpret_shape - write through the view
        {
            auto v = a.reinterpret_shape(3, 4);
            for (size_type i = 0; i < 3; ++i)
            {
                for (size_type j = 0; j < 4; ++j)
                {
                    v(i, j) = val<T>(i * 4 + j);
                }
            }
            bool ok = (v.shape(0) == 3) && (v.shape(1) == 4) && (a.shape() == shape_t{2, 6});
            for (size_type i = 0; i < 12; ++i)
            {
                ok = ok && (diff(a(i), val<T>(i)) < 1e-14);
            }
            cl.check(ok, tag + " reinterpret_shape(variadic) non const view writes through");
        }

        // variadic const reinterpret_shape
        {
            const dyn<T> &ca = a;
            auto v = ca.reinterpret_shape(2, 6);
            bool ok = (v.shape(0) == 2) && (v.shape(1) == 6);
            for (size_type i = 0; i < 12; ++i)
            {
                ok = ok && (diff(v(i / 6, i % 6), val<T>(i)) < 1e-14);
            }
            cl.check(ok, tag + " reinterpret_shape(variadic) const view reads back");
        }

        // std::array non const reinterpret_shape
        {
            std::array<size_type, 3> s{2, 3, 2};
            auto v = a.reinterpret_shape(s);
            v(1, 2, 1) = val<T>(100);
            bool ok = (v.shape(2) == 2) && (diff(a(11), val<T>(100)) < 1e-14);
            cl.check(ok, tag + " reinterpret_shape(std::array) non const view writes through");
            a(11) = val<T>(11);
        }

        // std::array const reinterpret_shape
        {
            const dyn<T> &ca = a;
            std::array<size_type, 2> s{4, 3};
            auto v = ca.reinterpret_shape(s);
            bool ok = (v.shape(0) == 4) && (v.shape(1) == 3);
            for (size_type i = 0; i < 12; ++i)
            {
                ok = ok && (diff(v(i / 3, i % 3), val<T>(i)) < 1e-14);
            }
            cl.check(ok, tag + " reinterpret_shape(std::array) const view reads back");
        }

        // capacity views - the buffer here has capacity 24 but only 12 live elements
        {
            auto v = a.reinterpret_capacity(4, 6);
            for (size_type i = 12; i < 24; ++i)
            {
                v(i / 6, i % 6) = val<T>(i);
            }
            bool ok = (v.shape(0) == 4) && (v.shape(1) == 6) && (v.size() == 24);
            cl.check(ok, tag + " reinterpret_capacity(variadic) non const view spans the capacity");
        }

        {
            const dyn<T> &ca = a;
            auto v = ca.reinterpret_capacity(24);
            bool ok = (v.size() == 24);
            for (size_type i = 0; i < 24; ++i)
            {
                ok = ok && (diff(v(i), val<T>(i)) < 1e-14);
            }
            cl.check(ok, tag + " reinterpret_capacity(variadic) const view reads the capacity");
        }

        {
            std::array<size_type, 2> s{6, 4};
            auto v = a.reinterpret_capacity(s);
            bool ok = (v.shape(0) == 6) && (v.shape(1) == 4) && (v.size() == 24);
            v(5, 3) = val<T>(23);
            cl.check(ok, tag + " reinterpret_capacity(std::array) non const view");
        }

        {
            const dyn<T> &ca = a;
            std::array<size_type, 3> s{2, 3, 4};
            auto v = ca.reinterpret_capacity(s);
            bool ok = (v.size() == 24) && (v.shape(0) == 2) && (v.shape(2) == 4);
            for (size_type i = 0; i < 24; ++i)
            {
                ok = ok && (diff(v(i / 12, (i / 4) % 3, i % 4), val<T>(i)) < 1e-14);
            }
            cl.check(ok, tag + " reinterpret_capacity(std::array) const view");
        }
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  set_shape and swap_buffer
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename T>
    static void test_set_shape_and_swap(check_list &cl, const std::string &tag)
    {
        {
            dyn<T> a(shape_t{2, 6});
            for (size_type i = 0; i < a.size(); ++i)
            {
                a(i) = val<T>(i);
            }
            const T *buf = a.buffer();
            a.set_shape(shape_t{3, 2, 2});
            bool ok = (a.tensor_rank() == 3) && (a.size() == 12) && (a.buffer() == buf) && (a.stride(0) == 4) && (a.stride(1) == 2) && (a.stride(2) == 1);
            for (size_type i = 0; i < a.size(); ++i)
            {
                ok = ok && (diff(a(i), val<T>(i)) < 1e-14);
            }
            std::array<size_type, 2> s{2, 6};
            a.set_shape(s);
            ok = ok && (a.tensor_rank() == 2) && (a.shape() == shape_t{2, 6}) && (a.buffer() == buf);
            for (size_type i = 0; i < a.size(); ++i)
            {
                ok = ok && (diff(a(i), val<T>(i)) < 1e-14);
            }
            cl.check(ok, tag + " set_shape round trip (metadata only)");
        }

        {
            dyn<T> a(shape_t{4});
            dyn<T> b(shape_t{4});
            for (size_type i = 0; i < 4; ++i)
            {
                a(i) = val<T>(i);
                b(i) = val<T>(i + 100);
            }
            const T *pa = a.buffer();
            const T *pb = b.buffer();
            a.swap_buffer(b);
            bool ok = (a.buffer() == pb) && (b.buffer() == pa);
            for (size_type i = 0; i < 4; ++i)
            {
                ok = ok && (diff(a(i), val<T>(i + 100)) < 1e-14);
                ok = ok && (diff(b(i), val<T>(i)) < 1e-14);
            }
            cl.check(ok, tag + " swap_buffer exchanges the storage buffers");
        }
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  expression assignment
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename T>
    static void test_expressions(check_list &cl, const std::string &tag)
    {
        dyn<T> a(shape_t{2, 3});
        dyn<T> b(shape_t{2, 3});
        for (size_type i = 0; i < a.size(); ++i)
        {
            a(i) = val<T>(i);
            b(i) = val<T>(3 * i + 2);
        }

        dyn<T> c;
        c = linalg::conj(a) + b;
        bool ok = (c.shape() == shape_t{2, 3});
        for (size_type i = 0; i < c.size(); ++i)
        {
            T expect = value_conj(a(i)) + b(i);
            ok = ok && (diff(c(i), expect) < 1e-13);
        }
        cl.check(ok, tag + " expression assignment c = conj(a) + b");

        // NOTE: e = conj(a) + T(2.0)*b does NOT compile, for the dynamic rank tensor and for
        // the static rank tensor alike: addition_op<blas_backend>::apply has no overload
        // taking a unary_expression on the left and a binary_expression on the right (only
        // unary/unary, binary/binary and the mixed pointer forms). That is a pre-existing gap
        // in the blas applicative unrelated to the dynamic rank tensor - the binary/binary form
        // below exercises exactly the same code paths.
        dyn<T> e;
        e = T(2.0) * a + T(3.0) * linalg::conj(b);
        ok = (e.shape() == shape_t{2, 3});
        for (size_type i = 0; i < e.size(); ++i)
        {
            T expect = T(2.0) * a(i) + T(3.0) * value_conj(b(i));
            ok = ok && (diff(e(i), expect) < 1e-13);
        }
        cl.check(ok, tag + " expression assignment e = 2*a + 3*conj(b)");

        // assigning into a tensor whose shape is already correct must not reallocate
        const T *buf = c.buffer();
        c = a - b;
        ok = (c.buffer() == buf);
        for (size_type i = 0; i < c.size(); ++i)
        {
            ok = ok && (diff(c(i), T(a(i) - b(i))) < 1e-13);
        }
        cl.check(ok, tag + " expression assignment c = a - b in place");

        // an expression assigned into a differently shaped tensor resizes it
        dyn<T> d(shape_t{9});
        d = a + b;
        ok = (d.shape() == shape_t{2, 3});
        for (size_type i = 0; i < d.size(); ++i)
        {
            ok = ok && (diff(d(i), T(a(i) + b(i))) < 1e-13);
        }
        cl.check(ok, tag + " expression assignment resizes the destination");
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  cereal round trips
    ///////////////////////////////////////////////////////////////////////////////////////////
#ifdef CEREAL_LIBRARY_FOUND
    template <typename T, typename oarchive, typename iarchive>
    static void test_cereal(check_list &cl, const std::string &tag, const std::string &archive_name)
    {
        dyn<T> a(shape_t{2, 6});
        a.reserve(50);
        for (size_type i = 0; i < a.size(); ++i)
        {
            a(i) = val<T>(i);
        }

        std::stringstream ss;
        {
            oarchive oar(ss);
            oar(cereal::make_nvp("tensor", a));
        }

        dyn<T> b;
        {
            iarchive iar(ss);
            iar(cereal::make_nvp("tensor", b));
        }

        bool ok = (b.shape() == a.shape()) && (b.size() == a.size()) && (b.capacity() == a.capacity());
        for (size_type i = 0; i < a.size(); ++i)
        {
            ok = ok && (diff(b(i), a(i)) < 1e-14);
        }
        cl.check(ok, tag + " cereal " + archive_name + " round trip (values, shape, capacity)");

        // the capacity read back must be usable without a reallocation
        const T *buf = b.buffer();
        b.resize(shape_t{5, 10});
        cl.check(b.buffer() == buf && b.size() == 50 && b.capacity() == 50,
                  tag + " cereal " + archive_name + " post load resize reuses the restored capacity");
    }
#endif

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  static rank -> dynamic rank copy
    ///////////////////////////////////////////////////////////////////////////////////////////
    static void test_static_to_dynamic(check_list &cl)
    {
        linalg::tensor<double, 3, linalg::blas_backend> s(2, 3, 4);
        for (size_t i = 0; i < s.size(); ++i)
        {
            s(i) = val<double>(i);
        }

        dyn<double> d = s;
        bool ok = (d.tensor_rank() == 3) && (d.shape() == shape_t{2, 3, 4}) && (d.size() == 24);
        for (size_type i = 0; i < d.size(); ++i)
        {
            ok = ok && (diff(d(i), val<double>(i)) < 1e-14);
        }
        cl.check(ok, "static -> dynamic copy construction (tensor<double,3> -> dynTensor<double>)");

        dyn<double> e;
        e = s;
        ok = (e.shape() == shape_t{2, 3, 4});
        for (size_type i = 0; i < e.size(); ++i)
        {
            ok = ok && (diff(e(i), val<double>(i)) < 1e-14);
        }
        cl.check(ok, "static -> dynamic copy assignment");
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  real -> complex copy
    ///////////////////////////////////////////////////////////////////////////////////////////
    static void test_real_to_complex(check_list &cl)
    {
        dyn<double> a(shape_t{2, 3});
        for (size_type i = 0; i < a.size(); ++i)
        {
            a(i) = val<double>(i);
        }

        dyn<std::complex<double>> b(a);
        bool ok = (b.shape() == a.shape());
        for (size_type i = 0; i < a.size(); ++i)
        {
            ok = ok && (std::abs(b(i) - std::complex<double>(a(i), 0.0)) < 1e-14);
        }
        cl.check(ok, "real -> complex copy construction");

        dyn<std::complex<double>> c;
        c = a;
        ok = (c.shape() == a.shape());
        for (size_type i = 0; i < a.size(); ++i)
        {
            ok = ok && (std::abs(c(i) - std::complex<double>(a(i), 0.0)) < 1e-14);
        }
        cl.check(ok, "real -> complex copy assignment");

        dyn<std::complex<double>> d(shape_t{2, 3});
        d.fill_value(std::complex<double>(1.0, 1.0));
        d += a;
        ok = true;
        for (size_type i = 0; i < d.size(); ++i)
        {
            ok = ok && (std::abs(d(i) - std::complex<double>(1.0 + a(i), 1.0)) < 1e-14);
        }
        cl.check(ok, "real -> complex operator+=");

        dyn<std::complex<double>> e(shape_t{2, 3});
        e.fill_value(std::complex<double>(1.0, 1.0));
        e -= a;
        ok = true;
        for (size_type i = 0; i < e.size(); ++i)
        {
            ok = ok && (std::abs(e(i) - std::complex<double>(1.0 - a(i), 1.0)) < 1e-14);
        }
        cl.check(ok, "real -> complex operator-=");
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  compile time behaviour of the traits.  These are static_asserts - if any of them
    //  fail the module itself fails to compile, so the runtime check simply records that
    //  the group ran.
    ///////////////////////////////////////////////////////////////////////////////////////////
    static void test_traits(check_list &cl)
    {
        using dd = dyn<double>;
        using td = linalg::tensor<double, 2, linalg::blas_backend>;

        static_assert(linalg::is_dynamic_rank<dd>::value, "dynTensor must be tagged dynamic rank");
        static_assert(!linalg::is_dynamic_rank<td>::value, "tensor must not be tagged dynamic rank");
        static_assert(linalg::is_dense_tensor<dd>::value, "dynTensor must be a dense tensor");
        static_assert(!linalg::is_matrix<dd>::value, "dynTensor must not satisfy any fixed rank predicate");
        static_assert(!linalg::is_vector<dd>::value, "dynTensor must not satisfy any fixed rank predicate");
        static_assert(linalg::traits<dd>::rank == 0, "dynTensor has a static rank of 0");
        static_assert(linalg::expression_templates::result_type<dd>::rank == 0, "result_type rank");
        static_assert(std::is_same<typename linalg::expression_templates::result_type<dd>::type, linalg::dynamic_dense_tensor_type>::value, "result_type tag");
        static_assert(std::is_same<typename linalg::expression_templates::result_type<dd>::shape_type, shape_t>::value, "result_type shape_type");

        // a dyn + dyn expression resolves
        using dyn_sum = linalg::expression_templates::result_type<dd, dd, linalg::expression_templates::addition_op<linalg::blas_backend>>;
        static_assert(dyn_sum::rank == 0, "dyn + dyn result rank");
        static_assert(std::is_same<typename dyn_sum::shape_type, shape_t>::value, "dyn + dyn result shape type");

        // NOTE: a dyn + static expression does NOT resolve (result_type<dd, td, ...> fails to
        // compile with a static_assert of its own - "Invalid rank", "Invalid result type" and
        // "Invalid shape type", since result_type<dd>::rank == 0 differs from
        // result_type<td>::rank == 2). That is verified by inspection rather than exercised
        // here, since deliberately triggering it would fail the whole module's build.

        cl.check(true, "compile time traits checks");
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  the full blas battery, mirroring the scratch harness's main()
    ///////////////////////////////////////////////////////////////////////////////////////////
    static std::vector<std::string> run_blas_battery()
    {
        check_list cl;

        guarded(cl, "traits", [&]
                { test_traits(cl); });

        guarded(cl, "construction<double>", [&]
                { test_construction<double>(cl, "double"); });
        guarded(cl, "storage<double>", [&]
                { test_storage<double>(cl, "double"); });
        guarded(cl, "copy_move<double>", [&]
                { test_copy_move<double>(cl, "double"); });
        guarded(cl, "arithmetic<double>", [&]
                { test_arithmetic<double>(cl, "double"); });
        guarded(cl, "fills<double>", [&]
                { test_fills<double>(cl, "double"); });
        guarded(cl, "access<double>", [&]
                { test_access<double>(cl, "double"); });
        guarded(cl, "views<double>", [&]
                { test_views<double>(cl, "double"); });
        guarded(cl, "set_shape_and_swap<double>", [&]
                { test_set_shape_and_swap<double>(cl, "double"); });
        guarded(cl, "expressions<double>", [&]
                { test_expressions<double>(cl, "double"); });

        guarded(cl, "construction<complex>", [&]
                { test_construction<std::complex<double>>(cl, "complex"); });
        guarded(cl, "storage<complex>", [&]
                { test_storage<std::complex<double>>(cl, "complex"); });
        guarded(cl, "copy_move<complex>", [&]
                { test_copy_move<std::complex<double>>(cl, "complex"); });
        guarded(cl, "arithmetic<complex>", [&]
                { test_arithmetic<std::complex<double>>(cl, "complex"); });
        guarded(cl, "fills<complex>", [&]
                { test_fills<std::complex<double>>(cl, "complex"); });
        guarded(cl, "access<complex>", [&]
                { test_access<std::complex<double>>(cl, "complex"); });
        guarded(cl, "views<complex>", [&]
                { test_views<std::complex<double>>(cl, "complex"); });
        guarded(cl, "set_shape_and_swap<complex>", [&]
                { test_set_shape_and_swap<std::complex<double>>(cl, "complex"); });
        guarded(cl, "expressions<complex>", [&]
                { test_expressions<std::complex<double>>(cl, "complex"); });

        guarded(cl, "static_to_dynamic", [&]
                { test_static_to_dynamic(cl); });
        guarded(cl, "real_to_complex", [&]
                { test_real_to_complex(cl); });

#ifdef CEREAL_LIBRARY_FOUND
        guarded(cl, "cereal<double,binary>", [&]
                { test_cereal<double, cereal::BinaryOutputArchive, cereal::BinaryInputArchive>(cl, "double", "binary"); });
        guarded(cl, "cereal<double,json>", [&]
                { test_cereal<double, cereal::JSONOutputArchive, cereal::JSONInputArchive>(cl, "double", "json"); });
        guarded(cl, "cereal<complex,binary>", [&]
                { test_cereal<std::complex<double>, cereal::BinaryOutputArchive, cereal::BinaryInputArchive>(cl, "complex", "binary"); });
        guarded(cl, "cereal<complex,json>", [&]
                { test_cereal<std::complex<double>, cereal::JSONOutputArchive, cereal::JSONInputArchive>(cl, "complex", "json"); });
#endif

        return cl.failures;
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  transpose_check helpers
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename T>
    static py::array transpose_check_typed(const py::array &a, const std::vector<int> &order)
    {
        // force a C-contiguous buffer of the requested scalar type - this is a test hook
        // rather than a hot path, so a plain forcecast + explicit element copy is fine (see
        // python/utils.hpp's pybuffer_converter for the pattern this mirrors).
        py::array_t<T, py::array::c_style | py::array::forcecast> arr(a);
        py::buffer_info info = arr.request();

        shape_t shape(info.ndim);
        for (py::ssize_t i = 0; i < info.ndim; ++i)
        {
            shape[static_cast<size_type>(i)] = static_cast<size_type>(info.shape[static_cast<size_type>(i)]);
        }

        dyn<T> t(shape);
        const T *src = static_cast<const T *>(info.ptr);
        for (size_type i = 0; i < t.size(); ++i)
        {
            t(i) = src[i];
        }

        dyn<T> r;
        r = linalg::transpose(t, order);

        std::vector<py::ssize_t> out_shape(r.tensor_rank());
        for (size_type i = 0; i < r.tensor_rank(); ++i)
        {
            out_shape[i] = static_cast<py::ssize_t>(r.shape(i));
        }
        py::array_t<T> result(out_shape);
        py::buffer_info out_info = result.request();
        T *dst = static_cast<T *>(out_info.ptr);
        for (size_type i = 0; i < r.size(); ++i)
        {
            dst[i] = r(i);
        }
        return result;
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  tensordot_check helpers
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename T>
    static py::array tensordot_check_typed(const py::array &a, const py::array &b, const std::vector<int> &ia,
                                            const std::vector<int> &ib, bool conj_a, bool conj_b)
    {
        // force C-contiguous buffers of the requested scalar type - see transpose_check_typed.
        py::array_t<T, py::array::c_style | py::array::forcecast> arr_a(a);
        py::array_t<T, py::array::c_style | py::array::forcecast> arr_b(b);
        py::buffer_info info_a = arr_a.request();
        py::buffer_info info_b = arr_b.request();

        shape_t shape_a(info_a.ndim);
        for (py::ssize_t i = 0; i < info_a.ndim; ++i)
        {
            shape_a[static_cast<size_type>(i)] = static_cast<size_type>(info_a.shape[static_cast<size_type>(i)]);
        }
        shape_t shape_b(info_b.ndim);
        for (py::ssize_t i = 0; i < info_b.ndim; ++i)
        {
            shape_b[static_cast<size_type>(i)] = static_cast<size_type>(info_b.shape[static_cast<size_type>(i)]);
        }

        dyn<T> A(shape_a);
        const T *src_a = static_cast<const T *>(info_a.ptr);
        for (size_type i = 0; i < A.size(); ++i)
        {
            A(i) = src_a[i];
        }

        dyn<T> B(shape_b);
        const T *src_b = static_cast<const T *>(info_b.ptr);
        for (size_type i = 0; i < B.size(); ++i)
        {
            B(i) = src_b[i];
        }

        // dispatch to the four conj(...)-wrapped operand overloads of the runtime
        // std::vector<int> index form of linalg::tensordot (see
        // overloads/tensor_contractions.hpp) - result rank is only known at runtime so it
        // may only be assigned into a dynTensor.
        dyn<T> r;
        if (conj_a && conj_b)
        {
            r = linalg::tensordot(linalg::conj(A), linalg::conj(B), ia, ib);
        }
        else if (conj_a)
        {
            r = linalg::tensordot(linalg::conj(A), B, ia, ib);
        }
        else if (conj_b)
        {
            r = linalg::tensordot(A, linalg::conj(B), ia, ib);
        }
        else
        {
            r = linalg::tensordot(A, B, ia, ib);
        }

        std::vector<py::ssize_t> out_shape(r.tensor_rank());
        for (size_type i = 0; i < r.tensor_rank(); ++i)
        {
            out_shape[i] = static_cast<py::ssize_t>(r.shape(i));
        }
        py::array_t<T> result(out_shape);
        py::buffer_info out_info = result.request();
        T *dst = static_cast<T *>(out_info.ptr);
        for (size_type i = 0; i < r.size(); ++i)
        {
            dst[i] = r(i);
        }
        return result;
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  numpy <-> host dynTensor plumbing shared by the tensordot entry points below.
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename T>
    static dyn<T> numpy_to_dyn(const py::array &a)
    {
        py::array_t<T, py::array::c_style | py::array::forcecast> arr(a);
        py::buffer_info info = arr.request();
        shape_t shape(info.ndim);
        for (py::ssize_t i = 0; i < info.ndim; ++i)
        {
            shape[static_cast<size_type>(i)] = static_cast<size_type>(info.shape[static_cast<size_type>(i)]);
        }
        dyn<T> A(shape);
        const T *src = static_cast<const T *>(info.ptr);
        for (size_type i = 0; i < A.size(); ++i)
        {
            A(i) = src[i];
        }
        return A;
    }

    template <typename T>
    static py::array dyn_to_numpy(const dyn<T> &r)
    {
        std::vector<py::ssize_t> out_shape(r.tensor_rank());
        for (size_type i = 0; i < r.tensor_rank(); ++i)
        {
            out_shape[i] = static_cast<py::ssize_t>(r.shape(i));
        }
        py::array_t<T> result(out_shape);
        py::buffer_info out_info = result.request();
        T *dst = static_cast<T *>(out_info.ptr);
        for (size_type i = 0; i < r.size(); ++i)
        {
            dst[i] = r(i);
        }
        return result;
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  numpy <-> fixed rank tensor plumbing for the subtraction checks below.  The
    //  contraction expression templates below are matrix/vector/rank 3 expressions rather
    //  than dynTensor ones, so they need their own conversion rather than the dyn<T> pair
    //  above.  Host tensors are contiguous, so the buffer can be copied straight across.
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename T, size_t D>
    static linalg::tensor<T, D, linalg::blas_backend> numpy_to_host(const py::array &a)
    {
        py::array_t<T, py::array::c_style | py::array::forcecast> arr(a);
        py::buffer_info info = arr.request();
        if (static_cast<size_t>(info.ndim) != D)
        {
            throw std::invalid_argument("subtraction_check: an operand has the wrong number of dimensions");
        }
        using tensor_type = linalg::tensor<T, D, linalg::blas_backend>;
        typename tensor_type::shape_type shape;
        for (size_t i = 0; i < D; ++i)
        {
            shape[i] = static_cast<typename tensor_type::size_type>(info.shape[static_cast<py::ssize_t>(i)]);
        }
        tensor_type A;
        A.resize(shape);
        const T *src = static_cast<const T *>(info.ptr);
        T *dst = A.buffer();
        for (size_t i = 0; i < A.size(); ++i)
        {
            dst[i] = src[i];
        }
        return A;
    }

    template <typename T, size_t D>
    static py::array host_to_numpy(const linalg::tensor<T, D, linalg::blas_backend> &r)
    {
        std::vector<py::ssize_t> out_shape(D);
        for (size_t i = 0; i < D; ++i)
        {
            out_shape[i] = static_cast<py::ssize_t>(r.shape(i));
        }
        py::array_t<T> result(out_shape);
        py::buffer_info out_info = result.request();
        T *dst = static_cast<T *>(out_info.ptr);
        const T *src = r.buffer();
        for (size_t i = 0; i < r.size(); ++i)
        {
            dst[i] = src[i];
        }
        return result;
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  res -= expr for the contraction expression templates.
    //
    //  The backends form res = coeff*op(A)op(B) + beta*res, so a subtraction has to be a
    //  single evaluation with beta = +1 and the expression's prefactor negated.  Forwarding
    //  beta = -1 with an unnegated prefactor instead evaluates expr - res, which is what
    //  the four contraction bases used to do.  Every family below routes its subtraction
    //  through one of those bases:
    //
    //      gemm           matrix_matrix_product_base
    //      gemv           matrix_vector_product_base
    //      contract332    tensor_contraction_332       (axis picks the uncontracted index,
    //                                                   axis == 1 is the batched m_outer case)
    //      contract_mode  tensor_contraction_1_mt      (axis is the contracted mode of X)
    //
    //  mode selects assign / add / sub so the python side can confirm that only the
    //  subtraction changed.  c0 seeds the destination and fixes its shape.
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename T, typename backend>
    static py::array subtraction_impl(const std::string &family, const py::array &a, const py::array &b,
                                      const py::array &c0, const std::string &mode, int axis)
    {
        auto apply = [&mode](auto &res, auto &expr)
        {
            if (mode == "assign") { res = expr; }
            else if (mode == "add") { res += expr; }
            else if (mode == "sub") { res -= expr; }
            else { throw std::invalid_argument("subtraction_check: unknown mode '" + mode + "' (expected 'assign', 'add' or 'sub')"); }
        };

        if (family == "gemm")
        {
            auto hA = numpy_to_host<T, 2>(a);
            auto hB = numpy_to_host<T, 2>(b);
            auto hC = numpy_to_host<T, 2>(c0);
            linalg::tensor<T, 2, backend> dA, dB, dC;
            dA = hA;
            dB = hB;
            dC = hC;
            auto e = dA * dB;
            apply(dC, e);
            linalg::tensor<T, 2, linalg::blas_backend> r;
            r = dC;
            return host_to_numpy<T, 2>(r);
        }
        if (family == "gemv")
        {
            auto hA = numpy_to_host<T, 2>(a);
            auto hx = numpy_to_host<T, 1>(b);
            auto hy = numpy_to_host<T, 1>(c0);
            linalg::tensor<T, 2, backend> dA;
            linalg::tensor<T, 1, backend> dx, dy;
            dA = hA;
            dx = hx;
            dy = hy;
            auto e = dA * dx;
            apply(dy, e);
            linalg::tensor<T, 1, linalg::blas_backend> r;
            r = dy;
            return host_to_numpy<T, 1>(r);
        }
        if (family == "contract332")
        {
            auto hA = numpy_to_host<T, 3>(a);
            auto hB = numpy_to_host<T, 3>(b);
            auto hC = numpy_to_host<T, 2>(c0);
            linalg::tensor<T, 3, backend> dA, dB;
            linalg::tensor<T, 2, backend> dC;
            dA = hA;
            dB = hB;
            dC = hC;

            int i0 = 0, i1 = 1;
            if (axis == 0) { i0 = 1; i1 = 2; }
            else if (axis == 1) { i0 = 0; i1 = 2; }
            else if (axis == 2) { i0 = 0; i1 = 1; }
            else { throw std::invalid_argument("subtraction_check: contract332 axis must be 0, 1 or 2"); }

            auto e = linalg::contract(dA, i0, i1, dB, i0, i1);
            // the batched (m_outer) case needs a working buffer on cuda, bound the way
            // the library binds it in two_site_energy_variations
            linalg::tensor<T, 2, backend> ws;
            if (e.requires_workspace())
            {
                ws.resize(1, e.working_size());
                e.bind_workspace(ws);
            }
            apply(dC, e);
            linalg::tensor<T, 2, linalg::blas_backend> r;
            r = dC;
            return host_to_numpy<T, 2>(r);
        }
        if (family == "contract_mode")
        {
            auto hM = numpy_to_host<T, 2>(a);
            auto hX = numpy_to_host<T, 3>(b);
            auto hR = numpy_to_host<T, 3>(c0);
            linalg::tensor<T, 2, backend> dM;
            linalg::tensor<T, 3, backend> dX, dR;
            dM = hM;
            dX = hX;
            dR = hR;
            using size_type = typename linalg::tensor<T, 3, backend>::size_type;
            auto e = linalg::contract_mode(dM, dX, static_cast<size_type>(axis));
            apply(dR, e);
            linalg::tensor<T, 3, linalg::blas_backend> r;
            r = dR;
            return host_to_numpy<T, 3>(r);
        }
        // The dense matrix transpose_expression (permutations/transpose_expression.hpp)
        // shares the same "beta multiplies the destination" backend contract as the four
        // contraction bases above, and had the same subtraction defect: subtraction_applicative
        // forwarded a bare beta = -1 with the expression's own coefficient left unnegated,
        // evaluating expr - res instead of res - expr.  `b` is unused here; the family only
        // has one operand.  axis selects trans (0, conjugate = false) or adjoint (1,
        // conjugate = true) - both routes go through the one applicative/subtraction_applicative
        // pair, so covering both exercises the fix regardless of the compile time conjugate flag.
        if (family == "transpose")
        {
            auto hA = numpy_to_host<T, 2>(a);
            auto hC = numpy_to_host<T, 2>(c0);
            linalg::tensor<T, 2, backend> dA, dC;
            dA = hA;
            dC = hC;
            if (axis == 0)
            {
                auto e = linalg::trans(dA);
                apply(dC, e);
            }
            else if (axis == 1)
            {
                auto e = linalg::adjoint(dA);
                apply(dC, e);
            }
            else
            {
                throw std::invalid_argument("subtraction_check: transpose axis must be 0 (trans) or 1 (adjoint)");
            }
            linalg::tensor<T, 2, linalg::blas_backend> r;
            r = dC;
            return host_to_numpy<T, 2>(r);
        }
        throw std::invalid_argument("subtraction_check: unknown family '" + family +
                                    "' (expected 'gemm', 'gemv', 'contract332', 'contract_mode' or 'transpose')");
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  Construction time conjugate-workspace binding for dense matrix-vector products
    //  (matrix_vector_multiplication_base.hpp).
    //
    //  matrix_vector_product_base and matrix_matrix_product_base each have a second
    //  constructor that takes a working buffer and binds it immediately, for callers that
    //  know up front that the conjugating (op_c) gemv/gemm path will need one:
    //
    //      matrix_vector_product(coeff, A, X, working_buffer, transA, conjA, conjX)
    //
    //  Its body called bind_conjugate_working(working), which does not exist - only
    //  bind_conjugate_workspace() is declared - so instantiating this constructor was a
    //  hard compile error.  It is reached by matmul(l, r, working) with the extra working
    //  argument (see matmul's Args&&...args forwarding in matrix_vector_product.hpp),
    //  which is how conj(A)*x / adjoint(A)*x / trans(A)*x are meant to be evaluated with the
    //  workspace pre-bound rather than attached after construction.  Only the plain
    //  conjugate (op_c, "conj") branch actually reads the workspace at evaluation time for a
    //  complex value_type; trans (op_t) and adjoint (op_h) are exercised here purely to
    //  confirm the constructor itself compiles and behaves identically with or without the
    //  (unused, for them) working buffer argument.
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename T, typename backend>
    static py::array conj_gemv_impl(const std::string &kind, const py::array &a, const py::array &x,
                                    const py::array &y0, const std::string &mode)
    {
        auto apply = [&mode](auto &res, auto &expr)
        {
            if (mode == "assign") { res = expr; }
            else if (mode == "add") { res += expr; }
            else if (mode == "sub") { res -= expr; }
            else { throw std::invalid_argument("conj_gemv_check: unknown mode '" + mode + "' (expected 'assign', 'add' or 'sub')"); }
        };

        auto hA = numpy_to_host<T, 2>(a);
        auto hx = numpy_to_host<T, 1>(x);
        auto hy = numpy_to_host<T, 1>(y0);
        linalg::tensor<T, 2, backend> dA;
        linalg::tensor<T, 1, backend> dx, dy;
        dA = hA;
        dx = hx;
        dy = hy;

        // Generously sized: the conjugating branch only ever needs room for one operand's
        // worth of explicit conjugation.
        linalg::tensor<T, 1, backend> ws(4 * (dA.size() + dx.size()));

        if (kind == "trans")
        {
            auto e = linalg::matmul(linalg::trans(dA), dx, ws);
            apply(dy, e);
        }
        else if (kind == "conj")
        {
            auto e = linalg::matmul(linalg::conj(dA), dx, ws);
            apply(dy, e);
        }
        else if (kind == "adjoint")
        {
            auto e = linalg::matmul(linalg::adjoint(dA), dx, ws);
            apply(dy, e);
        }
        else
        {
            throw std::invalid_argument("conj_gemv_check: unknown kind '" + kind + "' (expected 'trans', 'conj' or 'adjoint')");
        }

        linalg::tensor<T, 1, linalg::blas_backend> r;
        r = dy;
        return host_to_numpy<T, 1>(r);
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  contract_mode(M, X, axis) with every operand form, for the degenerate extent folds
    //  in backend_algebra<cuda_backend>::batched_gemm (unit G-dot2).
    //
    //  contract(M, il, X, ir) is the n mode product that every kron_prod in the sweep is
    //  built from.  With ir == 1 it lowers to ONE batched_gemm whose batch runs over X's
    //  leading mode, whose m is X's trailing mode and whose operator operand is SHARED
    //  across the batch (strideB == 0), and the cuda backend folds the whole batch into a
    //  single gemm whenever an extent degenerates and the per batch blocks are contiguous
    //  in the folded direction.  Which fold - and whether one is legal at all - depends on
    //  the transform flags the operand form produces, so all five are exercised here:
    //
    //      kind      expression                       operator op   oracle
    //      "n"       contract(M, 1, X, axis)          op_n          sum_d M[q,d] X[..d..]
    //      "t"       contract(M, 0, X, axis)          op_t          sum_d M[d,q] X[..d..]
    //      "h"       contract(conj(M), 0, X, axis)    op_h          sum_d conj(M[d,q]) X
    //      "c"       contract(conj(M), 1, X, axis)    op_c          sum_d conj(M[q,d]) X
    //      "xc"      contract(M, 1, conj(X), axis)    tensor op_c   sum_d M[q,d] conj(X)
    //
    //  op_c is not a cublas operation, so the expression conjugates that operand into a
    //  workspace first and issues op_n; the last two therefore need one bound, which is
    //  what the ctor taking `working` does in the library and what is done explicitly here.
    //  axis selects the mode of X: 1 is the batched route, 0 and 2 are the single gemm
    //  routes and are covered as controls.
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename T, typename backend>
    static py::array contract_mode_impl(const std::string &kind, const py::array &mmat, const py::array &x,
                                        const py::array &r0, const std::string &mode, int axis)
    {
        auto apply = [&mode](auto &res, auto &expr)
        {
            if (mode == "assign") { res = expr; }
            else if (mode == "add") { res += expr; }
            else if (mode == "sub") { res -= expr; }
            else { throw std::invalid_argument("contract_mode_check: unknown mode '" + mode + "' (expected 'assign', 'add' or 'sub')"); }
        };

        auto hM = numpy_to_host<T, 2>(mmat);
        auto hX = numpy_to_host<T, 3>(x);
        auto hR = numpy_to_host<T, 3>(r0);
        linalg::tensor<T, 2, backend> dM;
        linalg::tensor<T, 3, backend> dX, dR;
        dM = hM;
        dX = hX;
        dR = hR;

        using size_type = typename linalg::tensor<T, 3, backend>::size_type;
        const size_type ax = static_cast<size_type>(axis);

        // Generously sized, and bound on every route: op_c is not a cublas operation, so
        // the expression conjugates that operand into the workspace and issues op_n, and
        // WHICH operand form produces an op_c depends on the mode as well as the kind -
        // contract(conj(M), 0, X, 2), for one, reaches it while contract(conj(M), 0, X, 1)
        // does not.  Binding unconditionally keeps the harness from having to know.
        linalg::tensor<T, 1, backend> ws(dX.size() + dM.size() + 1);

        if (kind == "n")
        {
            auto e = linalg::contract(dM, 1, dX, ax);
            e.bind_conjugate_workspace(ws);
            apply(dR, e);
        }
        else if (kind == "t")
        {
            auto e = linalg::contract(dM, 0, dX, ax);
            e.bind_conjugate_workspace(ws);
            apply(dR, e);
        }
        else if (kind == "h")
        {
            auto e = linalg::contract(linalg::conj(dM), 0, dX, ax);
            e.bind_conjugate_workspace(ws);
            apply(dR, e);
        }
        else if (kind == "c")
        {
            auto e = linalg::contract(linalg::conj(dM), 1, dX, ax);
            e.bind_conjugate_workspace(ws);
            apply(dR, e);
        }
        else if (kind == "xc")
        {
            auto e = linalg::contract(dM, 1, linalg::conj(dX), ax);
            e.bind_conjugate_workspace(ws);
            apply(dR, e);
        }
        else
        {
            throw std::invalid_argument("contract_mode_check: unknown kind '" + kind + "' (expected 'n', 't', 'h', 'c' or 'xc')");
        }

        linalg::tensor<T, 3, linalg::blas_backend> r;
        r = dR;
        return host_to_numpy<T, 3>(r);
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  Accumulation and scalar scaling (units C4 / D3).
    //
    //  res = s*td, res += s*td and res -= s*td are each ONE evaluation of the expression -
    //  a single gemm on blas, a single cutensorContract on cuda - rather than a contraction
    //  into a temporary followed by a second pass, so they need checking against an oracle
    //  in their own right and not just via the plain assignment above.  c0 seeds the
    //  destination (and fixes its shape) for the two accumulating modes.
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename T, typename dev_tensor>
    static py::array tensordot_accumulate_impl(const py::array &a, const py::array &b, const std::vector<int> &ia,
                                               const std::vector<int> &ib, const py::array &c0,
                                               const std::string &mode, double scale)
    {
        dyn<T> A = numpy_to_dyn<T>(a);
        dyn<T> B = numpy_to_dyn<T>(b);
        dyn<T> C = numpy_to_dyn<T>(c0);

        dev_tensor dA;
        dA = A;
        dev_tensor dB;
        dB = B;
        dev_tensor dr;
        dr = C;

        const T s = static_cast<T>(scale);
        if (mode == "assign")
        {
            dr = s * linalg::tensordot(dA, dB, ia, ib);
        }
        else if (mode == "add")
        {
            dr += s * linalg::tensordot(dA, dB, ia, ib);
        }
        else if (mode == "sub")
        {
            dr -= s * linalg::tensordot(dA, dB, ia, ib);
        }
        else
        {
            throw std::invalid_argument("tensordot_accumulate_check: unknown mode '" + mode + "' (expected 'assign', 'add' or 'sub')");
        }

        dyn<T> r;
        r = dr;
        return dyn_to_numpy<T>(r);
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  The same contraction, evaluated with a workspace bound to the expression.
    //
    //  Reports what the expression asked for as well as the result, so the python side can
    //  assert that the advertised size is the one that was actually enough.  On cuda the
    //  advertised size is the cuTENSOR plan's own requirement, which is usually zero - a
    //  workspace of one element is still bound in that case, and must simply be ignored.
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename T, typename dev_tensor>
    static py::tuple tensordot_workspace_impl(const py::array &a, const py::array &b, const std::vector<int> &ia,
                                              const std::vector<int> &ib)
    {
        using backend = typename linalg::traits<dev_tensor>::backend_type;

        dyn<T> A = numpy_to_dyn<T>(a);
        dyn<T> B = numpy_to_dyn<T>(b);

        dev_tensor dA;
        dA = A;
        dev_tensor dB;
        dB = B;

        auto expr = linalg::tensordot(dA, dB, ia, ib);
        const bool requires_ws = expr.requires_workspace();
        const size_type ws = expr.working_size();

        linalg::tensor<T, 1, backend> wsbuf(ws == 0 ? size_type(1) : ws);
        expr.bind_workspace(wsbuf);

        dev_tensor dr;
        dr.resize(expr.shape());
        expr.applicative(dr);

        dyn<T> r;
        r = dr;
        return py::make_tuple(dyn_to_numpy<T>(r), py::int_(ws), py::bool_(requires_ws));
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  The contraction plan a tensordot settles on, read out without evaluating anything.
    //
    //  Everything reported here is fixed by the operand shapes and the contraction indices
    //  alone, so the expression is built and immediately interrogated.  This exists so that
    //  the python side can assert WHICH route a given contraction pattern takes - the
    //  general one that materialises a permuted copy of an operand, or the batched one that
    //  copies nothing - rather than only that the answer came out right.
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename expr_type>
    static py::dict tensordot_plan_dict(expr_type &expr)
    {
        const auto &plan = expr.plan();
        py::dict d;
        d["strategy"] = (plan.strategy == linalg::expression_templates::tensordot_strategy::batched_gemm)
                            ? std::string("batched_gemm")
                            : std::string("materialise_gemm");
        d["needs_transpose_a"] = plan.needs_transpose_a;
        d["needs_transpose_b"] = plan.needs_transpose_b;
        d["m"] = static_cast<std::size_t>(plan.m);
        d["n"] = static_cast<std::size_t>(plan.n);
        d["k"] = static_cast<std::size_t>(plan.k);
        d["batch"] = static_cast<std::size_t>(plan.batch);
        d["kbatch"] = static_cast<std::size_t>(plan.kbatch);
        d["conj_workspace"] = plan.conj_workspace;
        d["conj_workspace_on_a"] = plan.conj_workspace_on_a;
        d["working_size"] = static_cast<std::size_t>(expr.working_size());
        d["transposition_working_size"] = static_cast<std::size_t>(expr.transposition_working_size());
        d["conjugation_working_size"] = static_cast<std::size_t>(expr.conjugation_working_size());
        d["bound_workspace_size"] = static_cast<std::size_t>(expr.bound_workspace_size());
        d["gemm_transposition_working_size"] = static_cast<std::size_t>(expr.gemm_transposition_working_size());
        d["requires_workspace"] = expr.requires_workspace();
        return d;
    }

    template <typename T, typename dev_tensor>
    static py::dict tensordot_plan_impl(const py::array &a, const py::array &b, const std::vector<int> &ia,
                                        const std::vector<int> &ib, bool conj_a, bool conj_b)
    {
        dyn<T> A = numpy_to_dyn<T>(a);
        dyn<T> B = numpy_to_dyn<T>(b);

        dev_tensor dA;
        dA = A;
        dev_tensor dB;
        dB = B;

        // the four conj(...)-wrapped operand overloads do not all return the same expression
        // type, so each one is interrogated in its own branch.
        if (conj_a && conj_b)
        {
            auto expr = linalg::tensordot(linalg::conj(dA), linalg::conj(dB), ia, ib);
            return tensordot_plan_dict(expr);
        }
        if (conj_a)
        {
            auto expr = linalg::tensordot(linalg::conj(dA), dB, ia, ib);
            return tensordot_plan_dict(expr);
        }
        if (conj_b)
        {
            auto expr = linalg::tensordot(dA, linalg::conj(dB), ia, ib);
            return tensordot_plan_dict(expr);
        }
        auto expr = linalg::tensordot(dA, dB, ia, ib);
        return tensordot_plan_dict(expr);
    }

#ifdef PYTTN_BUILD_CUDA
    ///////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////////////////////////////////////////////////////////////////
    //                                                                                       //
    //                              THE CUDA BATTERY                                         //
    //                                                                                       //
    ///////////////////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////////////////////////////////////////////////////////////////

    template <typename T>
    using dync = linalg::dynTensor<T, linalg::cuda_backend>;

    using cuda_policy = linalg::residency::policy<linalg::cuda_backend>;
    using preference = linalg::residency::preference;

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  helpers.  A cuda dynTensor has no mutable element access at all, so values go in by   //
    //  copying a host tensor into it and come out by copying it back into a host one.        //
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename T>
    static dyn<T> host_seq(const shape_t &s, size_type off = 0)
    {
        dyn<T> h(s);
        for (size_type i = 0; i < h.size(); ++i)
        {
            h(i) = val<T>(i + off);
        }
        return h;
    }

    template <typename T>
    static void to_host(const dync<T> &d, dyn<T> &h)
    {
        h = d;
    }

    // every element of the device tensor equals f(i)
    template <typename T, typename Fn>
    static bool device_matches(const dync<T> &d, Fn &&f, double tol = 1e-13)
    {
        dyn<T> h;
        to_host(d, h);
        if (h.size() != d.size() || h.shape() != d.shape())
        {
            return false;
        }
        for (size_type i = 0; i < h.size(); ++i)
        {
            if (!(diff(h(i), static_cast<T>(f(i))) < tol))
            {
                return false;
            }
        }
        return true;
    }

    // every element of the device tensor equals val<T>(i + off)
    template <typename T>
    static bool device_is_seq(const dync<T> &d, size_type off = 0, double tol = 1e-13)
    {
        return device_matches(d, [off](size_type i)
                              { return val<T>(i + off); }, tol);
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  construction at ranks 1-5
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename T>
    static void test_construction_cuda(check_list &cl, const std::string &tag)
    {
        {
            dync<T> a;
            cl.check(a.tensor_rank() == 0 && a.size() == 0 && a.capacity() == 0 && a.buffer() == nullptr,
                     tag + " cuda default construction");
        }

        bool ok = true;
        for (size_type r = 1; r <= 5; ++r)
        {
            shape_t s(r);
            size_type tot = 1;
            for (size_type i = 0; i < r; ++i)
            {
                s[i] = i + 2;
                tot *= s[i];
            }
            dync<T> a(s);
            ok = ok && (a.tensor_rank() == r) && (a.size() == tot) && (a.capacity() == tot) && (a.shape() == s);
            size_type expected = 1;
            for (size_type i = 0; i < r; ++i)
            {
                size_type d = r - i - 1;
                ok = ok && (a.stride(d) == expected);
                expected *= s[d];
            }
            ok = ok && (a.is_vector() == (r == 1)) && (a.is_matrix() == (r == 2)) && (a.incx() == 1);
            ok = ok && (a.max_size() == tot) && (a.nelems() == tot) && (a.same_shape(s));
            ok = ok && (a.data() == a.buffer()) && (a.buffer() != nullptr);
        }
        cl.check(ok, tag + " cuda construction at ranks 1-5 (shape/stride/size)");

        {
            std::array<size_type, 3> s{2, 3, 4};
            dync<T> a(s);
            cl.check(a.tensor_rank() == 3 && a.size() == 24 && a.shape(1) == 3 && a.dims(2) == 4 && a.size(0) == 2,
                     tag + " cuda std::array shape construction");
        }

        {
            shape_t s{2, 3};
            dync<T> a(s, T(2.5));
            cl.check(a.size() == 6 && device_matches(a, [](size_type)
                                                     { return T(2.5); }),
                     tag + " cuda (shape, fill) construction");
        }

        {
            std::array<size_type, 2> s{2, 3};
            dync<T> a(s, T(-1.25));
            cl.check(a.size() == 6 && device_matches(a, [](size_type)
                                                     { return T(-1.25); }),
                     tag + " cuda (std::array shape, fill) construction");
        }
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  resize / reserve / shrink_to_fit / reallocate / clear
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename T>
    static void test_storage_cuda(check_list &cl, const std::string &tag)
    {
        {
            dync<T> a(shape_t{4, 5});
            size_type cap = a.capacity();
            a.resize(shape_t{2, 3});
            cl.check(a.size() == 6 && a.capacity() == cap && a.tensor_rank() == 2, tag + " cuda resize smaller keeps capacity");
            a.resize(shape_t{6, 7});
            cl.check(a.size() == 42 && a.capacity() == 42, tag + " cuda resize larger grows capacity");
            a.resize(static_cast<size_type>(9));
            cl.check(a.size() == 9 && a.tensor_rank() == 1 && a.shape(0) == 9 && a.capacity() == 42, tag + " cuda resize(length) to rank 1");
            std::array<size_type, 3> s{2, 2, 2};
            a.resize(s);
            cl.check(a.size() == 8 && a.tensor_rank() == 3 && a.capacity() == 42, tag + " cuda resize(std::array)");
        }

        // reserve must PRESERVE the values already stored.  The base copies the live
        // elements into the new allocation with memtransfer<cuda_backend>, that is
        // device to device - never a host loop.
        {
            dyn<T> h = host_seq<T>(shape_t{3, 4});
            dync<T> a;
            a = h;
            const auto *old = a.buffer();
            a.reserve(500);
            bool ok = (a.capacity() >= 500) && (a.size() == 12) && (a.shape() == shape_t{3, 4}) && (a.buffer() != old);
            ok = ok && device_is_seq(a);
            cl.check(ok, tag + " cuda reserve preserves existing values");

            const auto *cur = a.buffer();
            a.reserve(10);
            cl.check(a.buffer() == cur && a.capacity() >= 500, tag + " cuda reserve smaller is a no-op");
        }

        {
            dync<T> a;
            a.reserve(16);
            cl.check(a.capacity() == 16 && a.size() == 0 && a.buffer() != nullptr, tag + " cuda reserve from empty tensor");
        }

        {
            dyn<T> h = host_seq<T>(shape_t{3, 4});
            dync<T> a;
            a = h;
            a.resize(shape_t{2, 2});
            a.shrink_to_fit();
            bool ok = (a.capacity() == 4) && (a.size() == 4) && device_is_seq(a);
            cl.check(ok, tag + " cuda shrink_to_fit trims capacity and keeps values");
            a.shrink_to_fit();
            cl.check(a.capacity() == 4 && a.size() == 4, tag + " cuda shrink_to_fit is idempotent");
        }

        {
            dync<T> a(shape_t{3, 4});
            a.reallocate(100);
            cl.check(a.capacity() == 100 && a.size() == 0 && a.tensor_rank() == 0 && a.buffer() != nullptr,
                     tag + " cuda reallocate resets shape and sets capacity");
        }

        {
            dync<T> a(shape_t{3, 4});
            a.clear();
            cl.check(a.size() == 0 && a.capacity() == 0 && a.tensor_rank() == 0 && a.buffer() == nullptr, tag + " cuda clear");
        }
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  copy / move construction and assignment
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename T>
    static void test_copy_move_cuda(check_list &cl, const std::string &tag)
    {
        dyn<T> h = host_seq<T>(shape_t{2, 3});
        dync<T> a;
        a = h;

        {
            dync<T> b(a);
            cl.check((b.shape() == a.shape()) && (b.buffer() != a.buffer()) && device_is_seq(b), tag + " cuda copy construction");
        }

        {
            dync<T> b;
            b = a;
            cl.check((b.shape() == a.shape()) && device_is_seq(b), tag + " cuda copy assignment");
        }

        {
            dync<T> c(a);
            const auto *buf = c.buffer();
            dync<T> d(std::move(c));
            bool ok = (d.buffer() == buf) && (c.buffer() == nullptr) && (c.size() == 0) && (c.tensor_rank() == 0) && (d.shape() == a.shape());
            ok = ok && device_is_seq(d);
            cl.check(ok, tag + " cuda move construction");
        }

        {
            dync<T> c(a);
            const auto *buf = c.buffer();
            dync<T> d(shape_t{7});
            d = std::move(c);
            bool ok = (d.buffer() == buf) && (c.buffer() == nullptr) && (d.shape() == a.shape());
            ok = ok && device_is_seq(d);
            cl.check(ok, tag + " cuda move assignment");
        }

        {
            dync<T> b(shape_t{2, 3});
            b = T(3.0);
            cl.check(device_matches(b, [](size_type)
                                    { return T(3.0); }),
                     tag + " cuda scalar fill assignment");
        }
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  cross backend copies - the whole point of having both specialisations
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename T>
    static void test_cross_backend_cuda(check_list &cl, const std::string &tag)
    {
        // blas -> cuda -> blas, by assignment
        {
            dyn<T> h = host_seq<T>(shape_t{3, 4, 2});
            dync<T> d;
            d = h;
            bool ok = (d.shape() == h.shape()) && (d.size() == h.size()) && (d.tensor_rank() == 3);
            dyn<T> back;
            back = d;
            ok = ok && (back.shape() == h.shape());
            for (size_type i = 0; i < h.size(); ++i)
            {
                ok = ok && (diff(back(i), h(i)) < 1e-14);
            }
            cl.check(ok, tag + " blas -> cuda -> blas round trip (assignment)");
        }

        // and by construction
        {
            dyn<T> h = host_seq<T>(shape_t{2, 5}, 7);
            dync<T> d(h);
            dyn<T> back(d);
            bool ok = (d.shape() == h.shape()) && (back.shape() == h.shape());
            for (size_type i = 0; i < h.size(); ++i)
            {
                ok = ok && (diff(back(i), h(i)) < 1e-14);
            }
            cl.check(ok, tag + " blas -> cuda -> blas round trip (construction)");
        }

        // a static rank host tensor copied into a dynamic rank device one
        {
            linalg::tensor<T, 3, linalg::blas_backend> s(2, 3, 4);
            for (size_type i = 0; i < s.size(); ++i)
            {
                s(i) = val<T>(i);
            }
            dync<T> d;
            d = s;
            cl.check((d.tensor_rank() == 3) && (d.shape() == shape_t{2, 3, 4}) && device_is_seq(d),
                     tag + " static rank blas tensor -> dynamic rank cuda tensor");
        }

        // the const only element accessors, served from the host mirror
        {
            dyn<T> h = host_seq<T>(shape_t{2, 3, 4});
            dync<T> d;
            d = h;
            const dync<T> &cd = d;
            bool ok = true;
            for (size_type i = 0; i < 2; ++i)
            {
                for (size_type j = 0; j < 3; ++j)
                {
                    for (size_type k = 0; k < 4; ++k)
                    {
                        size_type flat = (i * 3 + j) * 4 + k;
                        shape_t ind{i, j, k};
                        ok = ok && (diff(cd(ind), val<T>(flat)) < 1e-14);
                        ok = ok && (diff(cd[ind], val<T>(flat)) < 1e-14);
                        ok = ok && (diff(cd.at(ind), val<T>(flat)) < 1e-14);
                        ok = ok && (diff(cd(flat), val<T>(flat)) < 1e-14);
                        ok = ok && (diff(cd[flat], val<T>(flat)) < 1e-14);
                        ok = ok && (diff(cd.at(flat), val<T>(flat)) < 1e-14);
                    }
                }
            }
            cl.check(ok, tag + " cuda const element access through the host mirror");

            // The mirror must follow the device buffer, not a stale snapshot of it.
            //
            // mark_device_dirty() rather than clear_host() here on purpose: the mirror
            // belongs to the ALLOCATION and its validity is the registry's, so dropping
            // this object's view of it is not by itself a statement that the device
            // bytes changed.  fill_value goes through memory::filler, which writes the
            // device buffer without telling the registry, and mark_device_dirty is
            // exactly the "a device side writer should call this" entry point
            // host_access documents for that case.  Asserting on the documented
            // protocol keeps this a check of the dynTensor rather than of an
            // undocumented auto-invalidation.
            d.fill_value(T(-7.5));
            d.mark_device_dirty();
            ok = true;
            for (size_type i = 0; i < d.size(); ++i)
            {
                ok = ok && (diff(cd(i), T(-7.5)) < 1e-14);
            }
            cl.check(ok, tag + " cuda element access refills the host mirror after a device write");

            // and clear_host(), which drops this object's view of the mirror, must
            // leave the next read correct too - it rebinds against the registry
            d.clear_host();
            ok = true;
            for (size_type i = 0; i < d.size(); ++i)
            {
                ok = ok && (diff(cd(i), T(-7.5)) < 1e-14);
            }
            cl.check(ok, tag + " cuda element access rebinds the host mirror after clear_host");
        }
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  in place arithmetic
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename T>
    static void test_arithmetic_cuda(check_list &cl, const std::string &tag)
    {
        dyn<T> ha = host_seq<T>(shape_t{2, 3});
        dyn<T> hb(shape_t{2, 3});
        for (size_type i = 0; i < hb.size(); ++i)
        {
            hb(i) = val<T>(2 * i + 1);
        }
        dync<T> a;
        a = ha;
        dync<T> b;
        b = hb;

        {
            dync<T> c(a);
            c += b;
            cl.check(device_matches(c, [&](size_type i)
                                    { return T(ha(i) + hb(i)); }),
                     tag + " cuda operator+= (tensor)");
        }

        {
            dync<T> c(a);
            c -= b;
            cl.check(device_matches(c, [&](size_type i)
                                    { return T(ha(i) - hb(i)); }),
                     tag + " cuda operator-= (tensor)");
        }

        {
            dync<T> c(a);
            c *= T(2.0);
            cl.check(device_matches(c, [&](size_type i)
                                    { return T(ha(i) * T(2.0)); }),
                     tag + " cuda operator*=");
        }

        {
            dync<T> c(a);
            c /= T(4.0);
            cl.check(device_matches(c, [&](size_type i)
                                    { return T(ha(i) / T(4.0)); }),
                     tag + " cuda operator/=");
        }

        {
            dync<T> c(a);
            c += T(2.0) * b;
            cl.check(device_matches(c, [&](size_type i)
                                    { return T(ha(i) + T(2.0) * hb(i)); }),
                     tag + " cuda operator+= (expression)");
        }

        {
            dync<T> c(a);
            c -= T(2.0) * b;
            cl.check(device_matches(c, [&](size_type i)
                                    { return T(ha(i) - T(2.0) * hb(i)); }),
                     tag + " cuda operator-= (expression)");
        }
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  fills.  fill_random is deliberately absent from the cuda type - see the comment at
    //  the top of tensor/dense/dynamic/cuda/dyntensor.cuh.
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename T>
    static void test_fills_cuda(check_list &cl, const std::string &tag)
    {
        dync<T> a(shape_t{3, 3});
        a.fill_zeros();
        cl.check(device_matches(a, [](size_type)
                                { return T(0.0); }),
                 tag + " cuda fill_zeros");

        a.fill_ones();
        cl.check(device_matches(a, [](size_type)
                                { return T(1.0); }),
                 tag + " cuda fill_ones");

        a.fill_value(T(-3.5));
        cl.check(device_matches(a, [](size_type)
                                { return T(-3.5); }),
                 tag + " cuda fill_value");
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  views (reinterpret_shape / reinterpret_capacity) - all eight overloads.
    //  The non const overloads are written through by copy assigning a host resident static
    //  rank tensor into them; the const ones are read by copying them back OUT into a host
    //  resident static rank tensor.
    //
    //  NOTE: the const overloads return a reinterpreted_tensor over `const T`, and
    //  host_access<const T>::from_host() - which is what a const cuda view's element
    //  accessors are served from - does not compile: its fallback mirror allocation is
    //  memory::allocator<const T, blas_backend>::allocate, which is `new (const T)[n]`
    //  (utils/memory_helper.hpp:71), and its device to host transfer copies into a
    //  `const T *const` (utils/memory_helper.cuh:463).  That is a pre-existing gap in
    //  host_access shared with the static rank cuda tensor's const slices, not something
    //  this unit introduced, so these checks read through a copy rather than through the
    //  view's own mirror.
    ///////////////////////////////////////////////////////////////////////////////////////////
    // pull a (possibly const) cuda view back into a host resident static rank tensor
    template <typename T, size_t D, typename view_type>
    static linalg::tensor<T, D, linalg::blas_backend> view_to_host(const view_type &v)
    {
        linalg::tensor<T, D, linalg::blas_backend> h(v);
        return h;
    }

    template <typename T>
    static void test_views_cuda(check_list &cl, const std::string &tag)
    {
        dync<T> a(shape_t{2, 6});
        a.reserve(24);
        a.fill_zeros();

        // 1. variadic non const reinterpret_shape - written through from the host
        {
            linalg::tensor<T, 2, linalg::blas_backend> h(3, 4);
            for (size_type i = 0; i < h.size(); ++i)
            {
                h(i) = val<T>(i);
            }
            auto v = a.reinterpret_shape(3, 4);
            v = h;
            bool ok = (v.shape(0) == 3) && (v.shape(1) == 4) && (a.shape() == shape_t{2, 6}) && device_is_seq(a);
            cl.check(ok, tag + " cuda reinterpret_shape(variadic) non const view writes through");
        }

        // 2. variadic const reinterpret_shape
        {
            const dync<T> &ca = a;
            auto v = ca.reinterpret_shape(2, 6);
            bool ok = (v.shape(0) == 2) && (v.shape(1) == 6) && (v.size() == 12);
            auto h = view_to_host<T, 2>(v);
            for (size_type i = 0; i < 12; ++i)
            {
                ok = ok && (diff(h(i / 6, i % 6), val<T>(i)) < 1e-14);
            }
            cl.check(ok, tag + " cuda reinterpret_shape(variadic) const view reads back");
        }

        // 3. std::array non const reinterpret_shape
        {
            linalg::tensor<T, 3, linalg::blas_backend> h(2, 3, 2);
            for (size_type i = 0; i < h.size(); ++i)
            {
                h(i) = val<T>(i + 50);
            }
            std::array<size_type, 3> s{2, 3, 2};
            auto v = a.reinterpret_shape(s);
            v = h;
            bool ok = (v.shape(2) == 2) && device_is_seq(a, 50);
            cl.check(ok, tag + " cuda reinterpret_shape(std::array) non const view writes through");

            // put the plain sequence back for the checks below
            linalg::tensor<T, 2, linalg::blas_backend> h2(3, 4);
            for (size_type i = 0; i < h2.size(); ++i)
            {
                h2(i) = val<T>(i);
            }
            auto v2 = a.reinterpret_shape(3, 4);
            v2 = h2;
        }

        // 4. std::array const reinterpret_shape
        {
            const dync<T> &ca = a;
            std::array<size_type, 2> s{4, 3};
            auto v = ca.reinterpret_shape(s);
            bool ok = (v.shape(0) == 4) && (v.shape(1) == 3) && (v.size() == 12);
            auto h = view_to_host<T, 2>(v);
            for (size_type i = 0; i < 12; ++i)
            {
                ok = ok && (diff(h(i / 3, i % 3), val<T>(i)) < 1e-14);
            }
            cl.check(ok, tag + " cuda reinterpret_shape(std::array) const view reads back");
        }

        // 5. capacity views - the buffer has capacity 24 but only 12 live elements
        {
            linalg::tensor<T, 2, linalg::blas_backend> h(4, 6);
            for (size_type i = 0; i < h.size(); ++i)
            {
                h(i) = val<T>(i);
            }
            auto v = a.reinterpret_capacity(4, 6);
            v = h;
            cl.check((v.shape(0) == 4) && (v.shape(1) == 6) && (v.size() == 24),
                     tag + " cuda reinterpret_capacity(variadic) non const view spans the capacity");
        }

        // 6. variadic const reinterpret_capacity
        {
            const dync<T> &ca = a;
            auto v = ca.reinterpret_capacity(24);
            bool ok = (v.size() == 24);
            auto h = view_to_host<T, 1>(v);
            for (size_type i = 0; i < 24; ++i)
            {
                ok = ok && (diff(h(i), val<T>(i)) < 1e-14);
            }
            cl.check(ok, tag + " cuda reinterpret_capacity(variadic) const view reads the capacity");
        }

        // 7. std::array non const reinterpret_capacity
        {
            linalg::tensor<T, 2, linalg::blas_backend> h(6, 4);
            for (size_type i = 0; i < h.size(); ++i)
            {
                h(i) = val<T>(i);
            }
            std::array<size_type, 2> s{6, 4};
            auto v = a.reinterpret_capacity(s);
            v = h;
            cl.check((v.shape(0) == 6) && (v.shape(1) == 4) && (v.size() == 24),
                     tag + " cuda reinterpret_capacity(std::array) non const view");
        }

        // 8. std::array const reinterpret_capacity
        {
            const dync<T> &ca = a;
            std::array<size_type, 3> s{2, 3, 4};
            auto v = ca.reinterpret_capacity(s);
            bool ok = (v.size() == 24) && (v.shape(0) == 2) && (v.shape(2) == 4);
            auto h = view_to_host<T, 3>(v);
            for (size_type i = 0; i < 24; ++i)
            {
                ok = ok && (diff(h(i / 12, (i / 4) % 3, i % 4), val<T>(i)) < 1e-14);
            }
            cl.check(ok, tag + " cuda reinterpret_capacity(std::array) const view");
        }
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  set_shape and swap_buffer
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename T>
    static void test_set_shape_and_swap_cuda(check_list &cl, const std::string &tag)
    {
        {
            dyn<T> h = host_seq<T>(shape_t{2, 6});
            dync<T> a;
            a = h;
            const auto *buf = a.buffer();
            a.set_shape(shape_t{3, 2, 2});
            bool ok = (a.tensor_rank() == 3) && (a.size() == 12) && (a.buffer() == buf) && (a.stride(0) == 4) && (a.stride(1) == 2) && (a.stride(2) == 1);
            ok = ok && device_is_seq(a);
            std::array<size_type, 2> s{2, 6};
            a.set_shape(s);
            ok = ok && (a.tensor_rank() == 2) && (a.shape() == shape_t{2, 6}) && (a.buffer() == buf) && device_is_seq(a);
            cl.check(ok, tag + " cuda set_shape round trip (metadata only)");
        }

        {
            dyn<T> ha = host_seq<T>(shape_t{4});
            dyn<T> hb = host_seq<T>(shape_t{4}, 100);
            dync<T> a;
            a = ha;
            dync<T> b;
            b = hb;
            const auto *pa = a.buffer();
            const auto *pb = b.buffer();
            a.swap_buffer(b);
            bool ok = (a.buffer() == pb) && (b.buffer() == pa);
            // the buffers - and therefore the host mirrors resolved from them - have
            // changed under both objects
            a.clear_host();
            b.clear_host();
            ok = ok && device_is_seq(a, 100) && device_is_seq(b, 0);
            cl.check(ok, tag + " cuda swap_buffer exchanges the storage buffers");
        }
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  expression assignment
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename T>
    static void test_expressions_cuda(check_list &cl, const std::string &tag)
    {
        dyn<T> ha = host_seq<T>(shape_t{2, 3});
        dyn<T> hb(shape_t{2, 3});
        for (size_type i = 0; i < hb.size(); ++i)
        {
            hb(i) = val<T>(3 * i + 2);
        }
        dync<T> a;
        a = ha;
        dync<T> b;
        b = hb;

        dync<T> c;
        c = linalg::conj(a) + b;
        cl.check((c.shape() == shape_t{2, 3}) && device_matches(c, [&](size_type i)
                                                               { return T(value_conj(ha(i)) + hb(i)); }),
                 tag + " cuda expression assignment c = conj(a) + b");

        dync<T> e;
        e = T(2.0) * a + T(3.0) * linalg::conj(b);
        cl.check((e.shape() == shape_t{2, 3}) && device_matches(e, [&](size_type i)
                                                               { return T(T(2.0) * ha(i) + T(3.0) * value_conj(hb(i))); }),
                 tag + " cuda expression assignment e = 2*a + 3*conj(b)");

        // assigning into a tensor whose shape is already correct must not reallocate
        const auto *buf = c.buffer();
        c = a - b;
        cl.check((c.buffer() == buf) && device_matches(c, [&](size_type i)
                                                       { return T(ha(i) - hb(i)); }),
                 tag + " cuda expression assignment c = a - b in place");

        // an expression assigned into a differently shaped tensor resizes it
        dync<T> d(shape_t{9});
        d = a + b;
        cl.check((d.shape() == shape_t{2, 3}) && device_matches(d, [&](size_type i)
                                                               { return T(ha(i) + hb(i)); }),
                 tag + " cuda expression assignment resizes the destination");
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  real -> complex on the device
    ///////////////////////////////////////////////////////////////////////////////////////////
    static void test_real_to_complex_cuda(check_list &cl)
    {
        using cplx = std::complex<double>;
        dyn<double> h = host_seq<double>(shape_t{2, 3});
        dync<double> a;
        a = h;

        {
            dync<cplx> b(a);
            cl.check((b.shape() == a.shape()) && device_matches(b, [&](size_type i)
                                                                { return cplx(h(i), 0.0); }),
                     "cuda real -> complex copy construction");
        }

        {
            dync<cplx> c;
            c = a;
            cl.check((c.shape() == a.shape()) && device_matches(c, [&](size_type i)
                                                                { return cplx(h(i), 0.0); }),
                     "cuda real -> complex copy assignment");
        }

        {
            dync<cplx> d(shape_t{2, 3});
            d.fill_value(cplx(1.0, 1.0));
            d += a;
            cl.check(device_matches(d, [&](size_type i)
                                    { return cplx(1.0 + h(i), 1.0); }),
                     "cuda real -> complex operator+=");
        }

        {
            dync<cplx> e(shape_t{2, 3});
            e.fill_value(cplx(1.0, 1.0));
            e -= a;
            cl.check(device_matches(e, [&](size_type i)
                                    { return cplx(1.0 - h(i), 1.0); }),
                     "cuda real -> complex operator-=");
        }
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  cereal round trip
    ///////////////////////////////////////////////////////////////////////////////////////////
#ifdef CEREAL_LIBRARY_FOUND
    template <typename T, typename oarchive, typename iarchive>
    static void test_cereal_cuda(check_list &cl, const std::string &tag, const std::string &archive_name)
    {
        // NOTE: capacity == size here, deliberately.  The blas battery reserves spare
        // capacity before serialising; doing the same on the cuda backend trips a
        // pre-existing defect in the SHARED serialisation helper -
        // internal::buffer_writer_wrapper<T, cuda_backend>::save
        // (ttnpp/linalg/utils/serialisation.cuh:81-83) sizes its staging vector by the
        // tensor's SIZE and then copies its CAPACITY elements into it, so any buffer with
        // spare capacity overruns the staging allocation.  That is not something this
        // unit introduced or may fix (the same helper serves the static rank cuda tensor),
        // and it is reported rather than exercised.
        dyn<T> h = host_seq<T>(shape_t{2, 6});
        dync<T> a;
        a = h;

        std::stringstream ss;
        {
            oarchive oar(ss);
            oar(cereal::make_nvp("tensor", a));
        }

        dync<T> b;
        {
            iarchive iar(ss);
            iar(cereal::make_nvp("tensor", b));
        }

        bool ok = (b.shape() == a.shape()) && (b.size() == a.size()) && (b.capacity() == a.capacity());
        ok = ok && device_is_seq(b);
        cl.check(ok, tag + " cuda cereal " + archive_name + " round trip (values, shape, capacity)");
    }
#endif

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  residency
    //
    //  Two separate claims:
    //
    //    - every buffer a cuda dynTensor allocates is REGISTERED with the residency
    //      registry.  That is only true because the storage base allocates exclusively
    //      through memory::allocator<device_value_type, cuda_backend>, which registers
    //      what it hands out (utils/memory_helper.cuh); a bare cudaMalloc anywhere on
    //      these paths would produce an unregistered buffer and this check would fail.
    //
    //    - a dispatch PREFERENCE set on the buffer survives every path that replaces the
    //      allocation underneath the tensor.  The registry keys its state on the
    //      allocation, so without the base's capture/apply (resize, reallocate) and
    //      inherit (reserve, shrink_to_fit) a node a residency policy had placed on the
    //      host would silently move back to the device the first time it grew.
    ///////////////////////////////////////////////////////////////////////////////////////////
    static bool buffer_registered(const void *p)
    {
        return linalg::residency::registry::find(p) != nullptr;
    }

    static preference pref_of(const void *p)
    {
        return cuda_policy::get_preference(p);
    }

    static void test_residency_cuda(check_list &cl)
    {
        // a freshly allocated buffer is known to the registry
        {
            dync<double> a(shape_t{4, 4});
            cl.check(buffer_registered(static_cast<const void *>(a.buffer())),
                     "cuda residency: a freshly allocated dynTensor buffer is registered");
            a.reserve(64);
            cl.check(buffer_registered(static_cast<const void *>(a.buffer())),
                     "cuda residency: the buffer a reserve allocates is registered");
            a.reallocate(128);
            cl.check(buffer_registered(static_cast<const void *>(a.buffer())),
                     "cuda residency: the buffer a reallocate allocates is registered");
        }

        // and the record goes away with the allocation
        {
            const void *p = nullptr;
            {
                dync<double> a(shape_t{4, 4});
                p = static_cast<const void *>(a.buffer());
            }
            cl.check(!buffer_registered(p), "cuda residency: destroying a dynTensor unregisters its buffer");
        }

        // resize PAST the capacity frees and reallocates - capture_preference/apply_preference
        {
            dyn<double> h = host_seq<double>(shape_t{4, 4});
            dync<double> a;
            a = h;
            cuda_policy::set_preference(static_cast<const void *>(a.buffer()), preference::host);
            cl.check(pref_of(static_cast<const void *>(a.buffer())) == preference::host,
                     "cuda residency: set_preference(host) takes effect");

            // NOTE: deliberately NOT asserting that the buffer ADDRESS changed.  Unlike
            // reserve/shrink_to_fit - which allocate the replacement while the original
            // is still live, so the two addresses must differ - resize frees first and
            // allocates second, and the cuda allocator serves from a stream ordered
            // memory pool (cudaMallocFromPoolAsync, utils/memory_helper.cuh) that
            // retains freed blocks.  The larger allocation that follows the free is
            // therefore free to be handed the same base address, and on an A100 it
            // routinely is.  The observable contract is the capacity.
            //
            // That the address may be REUSED is precisely why the preference check
            // below is not vacuous: registry::remove erases the record on the free and
            // registry::add creates a fresh one (preference::none) on the allocation,
            // so a preference read back at the same address can only have got there
            // through the base's capture_preference/apply_preference pair.
            a.resize(shape_t{16, 16});
            cl.check(a.capacity() == 256, "cuda residency: resize past capacity grows the capacity");
            cl.check(pref_of(static_cast<const void *>(a.buffer())) == preference::host,
                     "cuda residency: resize past capacity carries the host preference to the new buffer");
            cuda_policy::set_preference(static_cast<const void *>(a.buffer()), preference::none);
        }

        // a resize WITHIN the capacity keeps the same allocation, so the preference is
        // untouched rather than carried
        {
            dync<double> a(shape_t{16, 16});
            cuda_policy::set_preference(static_cast<const void *>(a.buffer()), preference::host);
            const auto *old = a.buffer();
            a.resize(shape_t{2, 2});
            cl.check((a.buffer() == old) && pref_of(static_cast<const void *>(a.buffer())) == preference::host,
                     "cuda residency: resize within capacity keeps the allocation and its preference");
            cuda_policy::set_preference(static_cast<const void *>(a.buffer()), preference::none);
        }

        // reserve - inherit_preference, with both allocations live
        {
            dyn<double> h = host_seq<double>(shape_t{4, 4});
            dync<double> a;
            a = h;
            cuda_policy::set_preference(static_cast<const void *>(a.buffer()), preference::host);
            a.reserve(1024);
            bool ok = (a.capacity() == 1024) && (pref_of(static_cast<const void *>(a.buffer())) == preference::host);
            // and the values it was meant to preserve are still there
            ok = ok && device_is_seq(a);
            cl.check(ok, "cuda residency: reserve carries the host preference (inherit_preference) and preserves values");
            cuda_policy::set_preference(static_cast<const void *>(a.buffer()), preference::none);
        }

        // shrink_to_fit - inherit_preference
        {
            dyn<double> h = host_seq<double>(shape_t{4, 4});
            dync<double> a;
            a = h;
            a.resize(shape_t{2, 2});
            cuda_policy::set_preference(static_cast<const void *>(a.buffer()), preference::host);
            a.shrink_to_fit();
            bool ok = (a.capacity() == 4) && (pref_of(static_cast<const void *>(a.buffer())) == preference::host);
            ok = ok && device_is_seq(a);
            cl.check(ok, "cuda residency: shrink_to_fit carries the host preference (inherit_preference) and preserves values");
            cuda_policy::set_preference(static_cast<const void *>(a.buffer()), preference::none);
        }

        // reallocate - capture_preference/apply_preference, contents discarded
        {
            dync<double> a(shape_t{4, 4});
            cuda_policy::set_preference(static_cast<const void *>(a.buffer()), preference::device);
            a.reallocate(1024);
            cl.check((a.capacity() == 1024) && (pref_of(static_cast<const void *>(a.buffer())) == preference::device),
                     "cuda residency: reallocate carries the device preference to the new buffer");
            cuda_policy::set_preference(static_cast<const void *>(a.buffer()), preference::none);
        }

        // an unpreferenced tensor stays unpreferenced across a growing resize
        {
            dync<double> a(shape_t{4, 4});
            a.resize(shape_t{16, 16});
            cl.check(pref_of(static_cast<const void *>(a.buffer())) == preference::none,
                     "cuda residency: a growing resize introduces no preference of its own");
        }

        // a host preference does not disturb the arithmetic performed on the buffer
        {
            dyn<double> h = host_seq<double>(shape_t{3, 4});
            dync<double> a;
            a = h;
            cuda_policy::set_preference(static_cast<const void *>(a.buffer()), preference::host);
            a *= 2.0;
            bool ok = device_matches(a, [&](size_type i)
                                     { return 2.0 * h(i); });
            cuda_policy::set_preference(static_cast<const void *>(a.buffer()), preference::none);
            cl.check(ok, "cuda residency: a host preference leaves the device arithmetic intact");
        }
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  compile time behaviour of the traits for the cuda specialisation
    ///////////////////////////////////////////////////////////////////////////////////////////
    static void test_traits_cuda(check_list &cl)
    {
        using dd = dync<double>;

        static_assert(linalg::is_dynamic_rank<dd>::value, "cuda dynTensor must be tagged dynamic rank");
        static_assert(linalg::is_dense_tensor<dd>::value, "cuda dynTensor must be a dense tensor");
        static_assert(!linalg::is_matrix<dd>::value, "cuda dynTensor must not satisfy any fixed rank predicate");
        static_assert(!linalg::is_vector<dd>::value, "cuda dynTensor must not satisfy any fixed rank predicate");
        static_assert(linalg::traits<dd>::rank == 0, "cuda dynTensor has a static rank of 0");
        static_assert(std::is_same<typename linalg::traits<dd>::backend_type, linalg::cuda_backend>::value, "cuda dynTensor backend_type");
        static_assert(std::is_same<typename linalg::expression_templates::result_type<dd>::type, linalg::dynamic_dense_tensor_type>::value, "cuda result_type tag");
        static_assert(std::is_same<typename linalg::expression_templates::result_type<dd>::shape_type, shape_t>::value, "cuda result_type shape_type");

        cl.check(true, "cuda compile time traits checks");
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  the full cuda battery
    ///////////////////////////////////////////////////////////////////////////////////////////
    static std::vector<std::string> run_cuda_battery()
    {
        check_list cl;

        guarded(cl, "cuda traits", [&]
                { test_traits_cuda(cl); });

        guarded(cl, "cuda construction<double>", [&]
                { test_construction_cuda<double>(cl, "double"); });
        guarded(cl, "cuda storage<double>", [&]
                { test_storage_cuda<double>(cl, "double"); });
        guarded(cl, "cuda copy_move<double>", [&]
                { test_copy_move_cuda<double>(cl, "double"); });
        guarded(cl, "cuda cross_backend<double>", [&]
                { test_cross_backend_cuda<double>(cl, "double"); });
        guarded(cl, "cuda arithmetic<double>", [&]
                { test_arithmetic_cuda<double>(cl, "double"); });
        guarded(cl, "cuda fills<double>", [&]
                { test_fills_cuda<double>(cl, "double"); });
        guarded(cl, "cuda views<double>", [&]
                { test_views_cuda<double>(cl, "double"); });
        guarded(cl, "cuda set_shape_and_swap<double>", [&]
                { test_set_shape_and_swap_cuda<double>(cl, "double"); });
        guarded(cl, "cuda expressions<double>", [&]
                { test_expressions_cuda<double>(cl, "double"); });

        guarded(cl, "cuda construction<complex>", [&]
                { test_construction_cuda<std::complex<double>>(cl, "complex"); });
        guarded(cl, "cuda storage<complex>", [&]
                { test_storage_cuda<std::complex<double>>(cl, "complex"); });
        guarded(cl, "cuda copy_move<complex>", [&]
                { test_copy_move_cuda<std::complex<double>>(cl, "complex"); });
        guarded(cl, "cuda cross_backend<complex>", [&]
                { test_cross_backend_cuda<std::complex<double>>(cl, "complex"); });
        guarded(cl, "cuda arithmetic<complex>", [&]
                { test_arithmetic_cuda<std::complex<double>>(cl, "complex"); });
        guarded(cl, "cuda fills<complex>", [&]
                { test_fills_cuda<std::complex<double>>(cl, "complex"); });
        guarded(cl, "cuda views<complex>", [&]
                { test_views_cuda<std::complex<double>>(cl, "complex"); });
        guarded(cl, "cuda set_shape_and_swap<complex>", [&]
                { test_set_shape_and_swap_cuda<std::complex<double>>(cl, "complex"); });
        guarded(cl, "cuda expressions<complex>", [&]
                { test_expressions_cuda<std::complex<double>>(cl, "complex"); });

        guarded(cl, "cuda real_to_complex", [&]
                { test_real_to_complex_cuda(cl); });

#ifdef CEREAL_LIBRARY_FOUND
        guarded(cl, "cuda cereal<double,binary>", [&]
                { test_cereal_cuda<double, cereal::BinaryOutputArchive, cereal::BinaryInputArchive>(cl, "double", "binary"); });
        guarded(cl, "cuda cereal<complex,binary>", [&]
                { test_cereal_cuda<std::complex<double>, cereal::BinaryOutputArchive, cereal::BinaryInputArchive>(cl, "complex", "binary"); });
#endif

        guarded(cl, "cuda residency", [&]
                { test_residency_cuda(cl); });

        return cl.failures;
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  transpose_check on the cuda backend: numpy -> blas dynTensor -> cuda dynTensor,
    //  transpose on the device, and back out the same way.
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename T>
    static py::array transpose_check_cuda_typed(const py::array &a, const std::vector<int> &order)
    {
        py::array_t<T, py::array::c_style | py::array::forcecast> arr(a);
        py::buffer_info info = arr.request();

        shape_t shape(info.ndim);
        for (py::ssize_t i = 0; i < info.ndim; ++i)
        {
            shape[static_cast<size_type>(i)] = static_cast<size_type>(info.shape[static_cast<size_type>(i)]);
        }

        dyn<T> t(shape);
        const T *src = static_cast<const T *>(info.ptr);
        for (size_type i = 0; i < t.size(); ++i)
        {
            t(i) = src[i];
        }

        dync<T> dt;
        dt = t;
        dync<T> dr;
        dr = linalg::transpose(dt, order);

        dyn<T> r;
        r = dr;

        std::vector<py::ssize_t> out_shape(r.tensor_rank());
        for (size_type i = 0; i < r.tensor_rank(); ++i)
        {
            out_shape[i] = static_cast<py::ssize_t>(r.shape(i));
        }
        py::array_t<T> result(out_shape);
        py::buffer_info out_info = result.request();
        T *dst = static_cast<T *>(out_info.ptr);
        for (size_type i = 0; i < r.size(); ++i)
        {
            dst[i] = r(i);
        }
        return result;
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  tensordot_check on the cuda backend: numpy -> blas dynTensor -> cuda dynTensor,
    //  tensordot on the device, and back out the same way - see transpose_check_cuda_typed.
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename T>
    static py::array tensordot_check_cuda_typed(const py::array &a, const py::array &b, const std::vector<int> &ia,
                                                 const std::vector<int> &ib, bool conj_a, bool conj_b)
    {
        py::array_t<T, py::array::c_style | py::array::forcecast> arr_a(a);
        py::array_t<T, py::array::c_style | py::array::forcecast> arr_b(b);
        py::buffer_info info_a = arr_a.request();
        py::buffer_info info_b = arr_b.request();

        shape_t shape_a(info_a.ndim);
        for (py::ssize_t i = 0; i < info_a.ndim; ++i)
        {
            shape_a[static_cast<size_type>(i)] = static_cast<size_type>(info_a.shape[static_cast<size_type>(i)]);
        }
        shape_t shape_b(info_b.ndim);
        for (py::ssize_t i = 0; i < info_b.ndim; ++i)
        {
            shape_b[static_cast<size_type>(i)] = static_cast<size_type>(info_b.shape[static_cast<size_type>(i)]);
        }

        dyn<T> A(shape_a);
        const T *src_a = static_cast<const T *>(info_a.ptr);
        for (size_type i = 0; i < A.size(); ++i)
        {
            A(i) = src_a[i];
        }

        dyn<T> B(shape_b);
        const T *src_b = static_cast<const T *>(info_b.ptr);
        for (size_type i = 0; i < B.size(); ++i)
        {
            B(i) = src_b[i];
        }

        dync<T> dA;
        dA = A;
        dync<T> dB;
        dB = B;

        dync<T> dr;
        if (conj_a && conj_b)
        {
            dr = linalg::tensordot(linalg::conj(dA), linalg::conj(dB), ia, ib);
        }
        else if (conj_a)
        {
            dr = linalg::tensordot(linalg::conj(dA), dB, ia, ib);
        }
        else if (conj_b)
        {
            dr = linalg::tensordot(dA, linalg::conj(dB), ia, ib);
        }
        else
        {
            dr = linalg::tensordot(dA, dB, ia, ib);
        }

        dyn<T> r;
        r = dr;

        std::vector<py::ssize_t> out_shape(r.tensor_rank());
        for (size_type i = 0; i < r.tensor_rank(); ++i)
        {
            out_shape[i] = static_cast<py::ssize_t>(r.shape(i));
        }
        py::array_t<T> result(out_shape);
        py::buffer_info out_info = result.request();
        T *dst = static_cast<T *>(out_info.ptr);
        for (size_type i = 0; i < r.size(); ++i)
        {
            dst[i] = r(i);
        }
        return result;
    }

    ///////////////////////////////////////////////////////////////////////////////////////////
    //  Rank 2 operands read out of OFFSET sub-buffers (unit D3).
    //
    //  Every base device allocation is 256 byte aligned, but this library routinely hands
    //  the backend an offset pointer, and cuTENSOR bakes an alignment guarantee into each
    //  tensor descriptor - so an offset operand has to be described by its REAL alignment or
    //  the contraction is entitled to fault or to read wrong.  Here the operands are views
    //  into a longer buffer starting `off` elements in, which for a complex128 buffer and an
    //  odd offset is a 16 byte aligned pointer, not a 256 byte aligned one.
    ///////////////////////////////////////////////////////////////////////////////////////////
    template <typename T>
    static py::array tensordot_offset_check_cuda_typed(const py::array &a, const py::array &b, const std::vector<int> &ia,
                                                       const std::vector<int> &ib, int offa, int offb)
    {
        dyn<T> A = numpy_to_dyn<T>(a);
        dyn<T> B = numpy_to_dyn<T>(b);
        if (A.tensor_rank() != 2 || B.tensor_rank() != 2)
        {
            throw std::invalid_argument("tensordot_offset_check: both operands must be rank 2");
        }

        const size_type na = A.size();
        const size_type nb = B.size();
        const size_type oa = static_cast<size_type>(offa < 0 ? 0 : offa);
        const size_type ob = static_cast<size_type>(offb < 0 ? 0 : offb);

        // flat host buffers with the operands' data placed at the requested offset
        linalg::tensor<T, 1, linalg::blas_backend> ha(oa + na, T(0.0));
        for (size_type i = 0; i < na; ++i)
        {
            ha(oa + i) = A(i);
        }
        linalg::tensor<T, 1, linalg::blas_backend> hb(ob + nb, T(0.0));
        for (size_type i = 0; i < nb; ++i)
        {
            hb(ob + i) = B(i);
        }

        linalg::tensor<T, 1, linalg::cuda_backend> da;
        da = ha;
        linalg::tensor<T, 1, linalg::cuda_backend> db;
        db = hb;

        // views onto the offset sub-buffers.  The runtime (std::vector<int>) index form is
        // used so that the result rank is still only known at runtime and the contraction
        // goes through the same dynamic format the other entry points exercise.
        linalg::reinterpreted_tensor<T, 2, linalg::cuda_backend> va(na, true, da.buffer() + oa, A.shape(0), A.shape(1));
        linalg::reinterpreted_tensor<T, 2, linalg::cuda_backend> vb(nb, true, db.buffer() + ob, B.shape(0), B.shape(1));

        dync<T> dr;
        dr = linalg::tensordot(va, vb, ia, ib);

        dyn<T> r;
        r = dr;
        return dyn_to_numpy<T>(r);
    }

    // Initialise the cuda backend, and fail loudly if there is no usable device.  The
    // environment's initialiser is what every cuda entry point in pyttn goes through
    // first, and it throws when the requested device does not exist - which is exactly
    // the signal the python side turns into a skip on a machine with no GPU.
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
#endif // PYTTN_BUILD_CUDA

} // namespace pyttn_selftest

///////////////////////////////////////////////////////////////////////////////////////////////
//  module level entry points
///////////////////////////////////////////////////////////////////////////////////////////////
static std::vector<std::string> run_dyntensor_selftests(const std::string &backend)
{
    if (backend == "blas")
    {
        return pyttn_selftest::run_blas_battery();
    }
    if (backend == "cuda")
    {
#ifdef PYTTN_BUILD_CUDA
        // Raises rather than reporting a failure when there is no usable device: a
        // machine with no GPU is not a failing check, and the python side turns the
        // exception into a skip.
        pyttn_selftest::require_cuda_device();
        return pyttn_selftest::run_cuda_battery();
#else
        // This module was compiled without cuda support, so it contains no cuda code
        // path at all - a recognised request that has nothing to run, rather than a
        // build misconfiguration.
        return {"cuda backend not built"};
#endif
    }
    throw std::invalid_argument("run_dyntensor_selftests: unknown backend '" + backend + "' (expected 'blas' or 'cuda')");
}

static py::array transpose_check(const py::array &a, const std::vector<int> &order, const std::string &backend)
{
    if (backend == "blas")
    {
        py::dtype dt = a.dtype();
        if (dt.is(py::dtype::of<double>()))
        {
            return pyttn_selftest::transpose_check_typed<double>(a, order);
        }
        if (dt.is(py::dtype::of<std::complex<double>>()))
        {
            return pyttn_selftest::transpose_check_typed<std::complex<double>>(a, order);
        }
        throw std::invalid_argument("transpose_check: unsupported dtype (expected float64 or complex128)");
    }
    if (backend == "cuda")
    {
#ifdef PYTTN_BUILD_CUDA
        pyttn_selftest::require_cuda_device();
        py::dtype dt = a.dtype();
        if (dt.is(py::dtype::of<double>()))
        {
            return pyttn_selftest::transpose_check_cuda_typed<double>(a, order);
        }
        if (dt.is(py::dtype::of<std::complex<double>>()))
        {
            return pyttn_selftest::transpose_check_cuda_typed<std::complex<double>>(a, order);
        }
        throw std::invalid_argument("transpose_check: unsupported dtype (expected float64 or complex128)");
#else
        // this module was compiled without cuda support - see run_dyntensor_selftests
        throw std::runtime_error("cuda backend not built for dynTensor");
#endif
    }
    throw std::invalid_argument("transpose_check: unknown backend '" + backend + "' (expected 'blas' or 'cuda')");
}

static py::array tensordot_check(const py::array &a, const py::array &b, const std::vector<int> &ia,
                                  const std::vector<int> &ib, bool conj_a, bool conj_b, const std::string &backend)
{
    if (backend == "blas")
    {
        py::dtype dt = a.dtype();
        if (dt.is(py::dtype::of<double>()))
        {
            return pyttn_selftest::tensordot_check_typed<double>(a, b, ia, ib, conj_a, conj_b);
        }
        if (dt.is(py::dtype::of<std::complex<double>>()))
        {
            return pyttn_selftest::tensordot_check_typed<std::complex<double>>(a, b, ia, ib, conj_a, conj_b);
        }
        throw std::invalid_argument("tensordot_check: unsupported dtype (expected float64 or complex128)");
    }
    if (backend == "cuda")
    {
#ifdef PYTTN_BUILD_CUDA
        pyttn_selftest::require_cuda_device();
        py::dtype dt = a.dtype();
        if (dt.is(py::dtype::of<double>()))
        {
            return pyttn_selftest::tensordot_check_cuda_typed<double>(a, b, ia, ib, conj_a, conj_b);
        }
        if (dt.is(py::dtype::of<std::complex<double>>()))
        {
            return pyttn_selftest::tensordot_check_cuda_typed<std::complex<double>>(a, b, ia, ib, conj_a, conj_b);
        }
        throw std::invalid_argument("tensordot_check: unsupported dtype (expected float64 or complex128)");
#else
        // this module was compiled without cuda support - see run_dyntensor_selftests
        throw std::runtime_error("cuda backend not built for dynTensor");
#endif
    }
    throw std::invalid_argument("tensordot_check: unknown backend '" + backend + "' (expected 'blas' or 'cuda')");
}

static py::array tensordot_accumulate_check(const py::array &a, const py::array &b, const std::vector<int> &ia,
                                            const std::vector<int> &ib, const py::array &c0, const std::string &mode,
                                            double scale, const std::string &backend)
{
    py::dtype dt = a.dtype();
    if (backend == "blas")
    {
        if (dt.is(py::dtype::of<double>()))
        {
            return pyttn_selftest::tensordot_accumulate_impl<double, pyttn_selftest::dyn<double>>(a, b, ia, ib, c0, mode, scale);
        }
        if (dt.is(py::dtype::of<std::complex<double>>()))
        {
            return pyttn_selftest::tensordot_accumulate_impl<std::complex<double>, pyttn_selftest::dyn<std::complex<double>>>(a, b, ia, ib, c0, mode, scale);
        }
        throw std::invalid_argument("tensordot_accumulate_check: unsupported dtype (expected float64 or complex128)");
    }
    if (backend == "cuda")
    {
#ifdef PYTTN_BUILD_CUDA
        pyttn_selftest::require_cuda_device();
        if (dt.is(py::dtype::of<double>()))
        {
            return pyttn_selftest::tensordot_accumulate_impl<double, pyttn_selftest::dync<double>>(a, b, ia, ib, c0, mode, scale);
        }
        if (dt.is(py::dtype::of<std::complex<double>>()))
        {
            return pyttn_selftest::tensordot_accumulate_impl<std::complex<double>, pyttn_selftest::dync<std::complex<double>>>(a, b, ia, ib, c0, mode, scale);
        }
        throw std::invalid_argument("tensordot_accumulate_check: unsupported dtype (expected float64 or complex128)");
#else
        throw std::runtime_error("cuda backend not built for dynTensor");
#endif
    }
    throw std::invalid_argument("tensordot_accumulate_check: unknown backend '" + backend + "' (expected 'blas' or 'cuda')");
}

static py::array subtraction_check(const std::string &family, const py::array &a, const py::array &b,
                                   const py::array &c0, const std::string &mode, int axis,
                                   const std::string &backend)
{
    py::dtype dt = a.dtype();
    if (backend == "blas")
    {
        if (dt.is(py::dtype::of<double>()))
        {
            return pyttn_selftest::subtraction_impl<double, linalg::blas_backend>(family, a, b, c0, mode, axis);
        }
        if (dt.is(py::dtype::of<std::complex<double>>()))
        {
            return pyttn_selftest::subtraction_impl<std::complex<double>, linalg::blas_backend>(family, a, b, c0, mode, axis);
        }
        throw std::invalid_argument("subtraction_check: unsupported dtype (expected float64 or complex128)");
    }
    if (backend == "cuda")
    {
#ifdef PYTTN_BUILD_CUDA
        pyttn_selftest::require_cuda_device();
        if (dt.is(py::dtype::of<double>()))
        {
            return pyttn_selftest::subtraction_impl<double, linalg::cuda_backend>(family, a, b, c0, mode, axis);
        }
        if (dt.is(py::dtype::of<std::complex<double>>()))
        {
            return pyttn_selftest::subtraction_impl<std::complex<double>, linalg::cuda_backend>(family, a, b, c0, mode, axis);
        }
        throw std::invalid_argument("subtraction_check: unsupported dtype (expected float64 or complex128)");
#else
        throw std::runtime_error("cuda backend not built for dynTensor");
#endif
    }
    throw std::invalid_argument("subtraction_check: unknown backend '" + backend + "' (expected 'blas' or 'cuda')");
}

static py::array conj_gemv_check(const std::string &kind, const py::array &a, const py::array &x,
                                 const py::array &y0, const std::string &mode, const std::string &backend)
{
    py::dtype dt = a.dtype();
    if (backend == "blas")
    {
        if (dt.is(py::dtype::of<double>()))
        {
            return pyttn_selftest::conj_gemv_impl<double, linalg::blas_backend>(kind, a, x, y0, mode);
        }
        if (dt.is(py::dtype::of<std::complex<double>>()))
        {
            return pyttn_selftest::conj_gemv_impl<std::complex<double>, linalg::blas_backend>(kind, a, x, y0, mode);
        }
        throw std::invalid_argument("conj_gemv_check: unsupported dtype (expected float64 or complex128)");
    }
    if (backend == "cuda")
    {
#ifdef PYTTN_BUILD_CUDA
        pyttn_selftest::require_cuda_device();
        if (dt.is(py::dtype::of<double>()))
        {
            return pyttn_selftest::conj_gemv_impl<double, linalg::cuda_backend>(kind, a, x, y0, mode);
        }
        if (dt.is(py::dtype::of<std::complex<double>>()))
        {
            return pyttn_selftest::conj_gemv_impl<std::complex<double>, linalg::cuda_backend>(kind, a, x, y0, mode);
        }
        throw std::invalid_argument("conj_gemv_check: unsupported dtype (expected float64 or complex128)");
#else
        throw std::runtime_error("cuda backend not built for dynTensor");
#endif
    }
    throw std::invalid_argument("conj_gemv_check: unknown backend '" + backend + "' (expected 'blas' or 'cuda')");
}

static py::array contract_mode_check(const std::string &kind, const py::array &m, const py::array &x,
                                     const py::array &r0, const std::string &mode, int axis,
                                     const std::string &backend)
{
    py::dtype dt = x.dtype();
    if (backend == "blas")
    {
        if (dt.is(py::dtype::of<double>()))
        {
            return pyttn_selftest::contract_mode_impl<double, linalg::blas_backend>(kind, m, x, r0, mode, axis);
        }
        if (dt.is(py::dtype::of<std::complex<double>>()))
        {
            return pyttn_selftest::contract_mode_impl<std::complex<double>, linalg::blas_backend>(kind, m, x, r0, mode, axis);
        }
        throw std::invalid_argument("contract_mode_check: unsupported dtype (expected float64 or complex128)");
    }
    if (backend == "cuda")
    {
#ifdef PYTTN_BUILD_CUDA
        pyttn_selftest::require_cuda_device();
        if (dt.is(py::dtype::of<double>()))
        {
            return pyttn_selftest::contract_mode_impl<double, linalg::cuda_backend>(kind, m, x, r0, mode, axis);
        }
        if (dt.is(py::dtype::of<std::complex<double>>()))
        {
            return pyttn_selftest::contract_mode_impl<std::complex<double>, linalg::cuda_backend>(kind, m, x, r0, mode, axis);
        }
        throw std::invalid_argument("contract_mode_check: unsupported dtype (expected float64 or complex128)");
#else
        throw std::runtime_error("cuda backend not built for dynTensor");
#endif
    }
    throw std::invalid_argument("contract_mode_check: unknown backend '" + backend + "' (expected 'blas' or 'cuda')");
}

static py::tuple tensordot_workspace_check(const py::array &a, const py::array &b, const std::vector<int> &ia,
                                           const std::vector<int> &ib, const std::string &backend)
{
    py::dtype dt = a.dtype();
    if (backend == "blas")
    {
        if (dt.is(py::dtype::of<double>()))
        {
            return pyttn_selftest::tensordot_workspace_impl<double, pyttn_selftest::dyn<double>>(a, b, ia, ib);
        }
        if (dt.is(py::dtype::of<std::complex<double>>()))
        {
            return pyttn_selftest::tensordot_workspace_impl<std::complex<double>, pyttn_selftest::dyn<std::complex<double>>>(a, b, ia, ib);
        }
        throw std::invalid_argument("tensordot_workspace_check: unsupported dtype (expected float64 or complex128)");
    }
    if (backend == "cuda")
    {
#ifdef PYTTN_BUILD_CUDA
        pyttn_selftest::require_cuda_device();
        if (dt.is(py::dtype::of<double>()))
        {
            return pyttn_selftest::tensordot_workspace_impl<double, pyttn_selftest::dync<double>>(a, b, ia, ib);
        }
        if (dt.is(py::dtype::of<std::complex<double>>()))
        {
            return pyttn_selftest::tensordot_workspace_impl<std::complex<double>, pyttn_selftest::dync<std::complex<double>>>(a, b, ia, ib);
        }
        throw std::invalid_argument("tensordot_workspace_check: unsupported dtype (expected float64 or complex128)");
#else
        throw std::runtime_error("cuda backend not built for dynTensor");
#endif
    }
    throw std::invalid_argument("tensordot_workspace_check: unknown backend '" + backend + "' (expected 'blas' or 'cuda')");
}

static py::dict tensordot_plan_check(const py::array &a, const py::array &b, const std::vector<int> &ia,
                                     const std::vector<int> &ib, bool conj_a, bool conj_b, const std::string &backend)
{
    py::dtype dt = a.dtype();
    if (backend == "blas")
    {
        if (dt.is(py::dtype::of<double>()))
        {
            return pyttn_selftest::tensordot_plan_impl<double, pyttn_selftest::dyn<double>>(a, b, ia, ib, conj_a, conj_b);
        }
        if (dt.is(py::dtype::of<std::complex<double>>()))
        {
            return pyttn_selftest::tensordot_plan_impl<std::complex<double>, pyttn_selftest::dyn<std::complex<double>>>(a, b, ia, ib, conj_a, conj_b);
        }
        throw std::invalid_argument("tensordot_plan_check: unsupported dtype (expected float64 or complex128)");
    }
    if (backend == "cuda")
    {
#ifdef PYTTN_BUILD_CUDA
        pyttn_selftest::require_cuda_device();
        if (dt.is(py::dtype::of<double>()))
        {
            return pyttn_selftest::tensordot_plan_impl<double, pyttn_selftest::dync<double>>(a, b, ia, ib, conj_a, conj_b);
        }
        if (dt.is(py::dtype::of<std::complex<double>>()))
        {
            return pyttn_selftest::tensordot_plan_impl<std::complex<double>, pyttn_selftest::dync<std::complex<double>>>(a, b, ia, ib, conj_a, conj_b);
        }
        throw std::invalid_argument("tensordot_plan_check: unsupported dtype (expected float64 or complex128)");
#else
        throw std::runtime_error("cuda backend not built for dynTensor");
#endif
    }
    throw std::invalid_argument("tensordot_plan_check: unknown backend '" + backend + "' (expected 'blas' or 'cuda')");
}

static py::array tensordot_offset_check(const py::array &a, const py::array &b, const std::vector<int> &ia,
                                        const std::vector<int> &ib, int offset_a, int offset_b, const std::string &backend)
{
    if (backend != "cuda")
    {
        throw std::invalid_argument("tensordot_offset_check: only the cuda backend is supported (the check is about cuTENSOR descriptor alignment)");
    }
#ifdef PYTTN_BUILD_CUDA
    pyttn_selftest::require_cuda_device();
    py::dtype dt = a.dtype();
    if (dt.is(py::dtype::of<double>()))
    {
        return pyttn_selftest::tensordot_offset_check_cuda_typed<double>(a, b, ia, ib, offset_a, offset_b);
    }
    if (dt.is(py::dtype::of<std::complex<double>>()))
    {
        return pyttn_selftest::tensordot_offset_check_cuda_typed<std::complex<double>>(a, b, ia, ib, offset_a, offset_b);
    }
    throw std::invalid_argument("tensordot_offset_check: unsupported dtype (expected float64 or complex128)");
#else
    throw std::runtime_error("cuda backend not built for dynTensor");
#endif
}

// Whether this module was compiled with the cuda arm of the battery in it.  Build time
// information only - it says nothing about whether a device is actually present.
static bool cuda_built()
{
#ifdef PYTTN_BUILD_CUDA
    return true;
#else
    return false;
#endif
}

// Whether a cuda device this module can use is actually present.  Cheap (it initialises
// the cuda environment and allocates nothing) and never throws, so it is safe to call at
// pytest collection time on a login node with no GPU attached.
static bool cuda_device_available()
{
#ifdef PYTTN_BUILD_CUDA
    try
    {
        pyttn_selftest::require_cuda_device();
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

// ---------------------------------------------------------------------------------------
//  cuTENSOR plan cache read-out (unit D1)
// ---------------------------------------------------------------------------------------
// The cache lives on linalg::cuda_environment and is exercised by every cuda tensor
// transpose (linalg::cutensor::transpose acquires its plan from it instead of building
// one per call).  Exposing the counters here lets the python side assert reuse directly
// rather than inferring it from a timing.
static py::dict cutensor_plan_cache_stats()
{
    py::dict out;
#ifdef PYTTN_BUILD_CUDA
    pyttn_selftest::require_cuda_device();
    const auto s = linalg::cuda_backend::environment().plan_cache_statistics();
    out["hits"] = py::int_(s.hits);
    out["misses"] = py::int_(s.misses);
    out["evictions"] = py::int_(s.evictions);
    out["size"] = py::int_(s.size);
    out["bytes_workspace_limit"] = py::int_(s.bytes_workspace_limit);
#else
    throw std::runtime_error("cuda backend not built for dynTensor");
#endif
    return out;
}

static void reset_cutensor_plan_cache_stats()
{
#ifdef PYTTN_BUILD_CUDA
    pyttn_selftest::require_cuda_device();
    linalg::cuda_backend::environment().reset_plan_cache_statistics();
#else
    throw std::runtime_error("cuda backend not built for dynTensor");
#endif
}

// Empty the cache itself, so a test can start from a known number of entries rather than
// from whatever earlier tests in the same process left behind.
static void clear_cutensor_plan_cache()
{
#ifdef PYTTN_BUILD_CUDA
    pyttn_selftest::require_cuda_device();
    linalg::cuda_backend::environment().clear_plans();
#else
    throw std::runtime_error("cuda backend not built for dynTensor");
#endif
}

PYBIND11_MODULE(_linalg_selftest, m)
{
    m.doc() = R"mydelim(
        Opt-in C++ selftest battery for pyttn's dynamic-rank tensor (linalg::dynTensor).

        This module is a test hook, not part of the public pyTTN API.  It is only built
        when pyttn is configured with PYTTN_BUILD_SELFTEST=1 (see python/CMakeLists.txt),
        and is only ever imported from tests/pyttn/linalg/test_dyntensor.py.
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

    m.def("run_dyntensor_selftests", &run_dyntensor_selftests, py::arg("backend"),
          R"mydelim(
        Run the C++ selftest battery for the dynamic-rank tensor on the requested backend.

        Exercises construction at ranks 1-5, storage management (resize/reserve/
        shrink_to_fit/reallocate/clear), copy/move construction and assignment, in place
        arithmetic, buffer fills, element access, reinterpret_shape/reinterpret_capacity
        views, set_shape/swap_buffer, expression assignment, static-rank <-> dynamic-rank
        and real <-> complex interop, and (when cereal is available) Binary/JSON
        serialisation round trips.

        The cuda battery additionally covers cross backend (blas <-> cuda) copies and
        the residency preference the shared storage base carries across a reallocation,
        and omits the checks that are not legal on a device resident buffer (mutable
        element access and fill_random).

        :param backend: Either ``"blas"`` or ``"cuda"``.
        :type backend: str
        :return: One human readable string per failed check.  An empty list means every
            check in the battery passed.  If ``backend="cuda"`` is requested and this
            module was compiled without cuda support, returns
            ``["cuda backend not built"]``; if it was compiled with cuda support but no
            device is present, raises.
        :rtype: list[str]
        )mydelim");

    m.def("transpose_check", &transpose_check, py::arg("a"), py::arg("order"), py::arg("backend"),
          R"mydelim(
        Round trip a numpy array through a dynTensor and back via linalg::transpose.

        Copies ``a`` into a dynTensor of the requested backend, applies
        ``linalg::transpose(t, order)`` into a second dynTensor, and copies the result
        back out to a numpy array.

        :param a: The input array.  Any rank from 1 to 6, dtype float64 or complex128.
        :type a: numpy.ndarray
        :param order: The permutation of axes to apply, of the same length as ``a.ndim``.
        :type order: list[int]
        :param backend: Either ``"blas"`` or ``"cuda"``.
        :type backend: str
        :return: The transposed array.
        :rtype: numpy.ndarray
        )mydelim");

    m.def("tensordot_check", &tensordot_check, py::arg("a"), py::arg("b"), py::arg("ia"), py::arg("ib"),
          py::arg("conj_a"), py::arg("conj_b"), py::arg("backend"),
          R"mydelim(
        Round trip two numpy arrays through a pair of dynTensors and back via
        linalg::tensordot.

        Copies ``a`` and ``b`` into dynTensors of the requested backend, evaluates
        ``linalg::tensordot(A, B, ia, ib)`` - using the ``conj(...)``-wrapped operand
        overloads when ``conj_a``/``conj_b`` are set - into a fresh dynTensor, and
        copies the result back out to a numpy array.  ``ia``/``ib`` are the runtime
        ``std::vector<int>`` contraction indices, so the result rank is only known at
        runtime; its layout matches ``numpy.tensordot``: the uncontracted modes of
        ``a`` followed by the uncontracted modes of ``b``.

        :param a: The first input array.  Any rank from 1 to 5, dtype float64 or
            complex128.
        :type a: numpy.ndarray
        :param b: The second input array.  Any rank from 1 to 5, dtype float64 or
            complex128.
        :type b: numpy.ndarray
        :param ia: The modes of ``a`` to contract.
        :type ia: list[int]
        :param ib: The modes of ``b`` to contract, paired index for index with ``ia``.
        :type ib: list[int]
        :param conj_a: Whether to contract against the conjugate of ``a``.
        :type conj_a: bool
        :param conj_b: Whether to contract against the conjugate of ``b``.
        :type conj_b: bool
        :param backend: Either ``"blas"`` or ``"cuda"``.
        :type backend: str
        :return: The contracted array.
        :rtype: numpy.ndarray
        )mydelim");

    m.def("tensordot_accumulate_check", &tensordot_accumulate_check, py::arg("a"), py::arg("b"), py::arg("ia"),
          py::arg("ib"), py::arg("c0"), py::arg("mode"), py::arg("scale"), py::arg("backend"),
          R"mydelim(
        Evaluate ``c0``, ``c0 + scale*tensordot(a, b)`` or ``c0 - scale*tensordot(a, b)``.

        Each of the three is a SINGLE evaluation of the tensordot expression - one gemm on
        the blas backend, one cuTENSOR contraction on cuda - with the scalar folded into
        the prefactor and the accumulation into the destination scaling, rather than a
        contraction into a temporary followed by a second pass.  ``c0`` seeds the
        destination and fixes its shape, so it must already have the shape the contraction
        produces.

        :param a: The first input array, dtype float64 or complex128.
        :type a: numpy.ndarray
        :param b: The second input array, same dtype as ``a``.
        :type b: numpy.ndarray
        :param ia: The modes of ``a`` to contract.
        :type ia: list[int]
        :param ib: The modes of ``b`` to contract, paired index for index with ``ia``.
        :type ib: list[int]
        :param c0: The initial contents of the destination.
        :type c0: numpy.ndarray
        :param mode: ``"assign"``, ``"add"`` or ``"sub"``.
        :type mode: str
        :param scale: The scalar prefactor applied to the contraction.
        :type scale: float
        :param backend: Either ``"blas"`` or ``"cuda"``.
        :type backend: str
        :return: The contents of the destination afterwards.
        :rtype: numpy.ndarray
        )mydelim");

    m.def("subtraction_check", &subtraction_check, py::arg("family"), py::arg("a"), py::arg("b"),
          py::arg("c0"), py::arg("mode"), py::arg("axis") = 1, py::arg("backend") = "blas",
          R"pbdoc(
Evaluate one of the contraction expression families into a seeded destination.

`res = expr`, `res += expr` and `res -= expr` are each a single evaluation of the
expression rather than a contraction into a temporary followed by a second pass: the
backends form ``coeff*op(A)op(B) + beta*res``.  A subtraction therefore has to be
``beta = +1`` with the expression's prefactor negated - forwarding ``beta = -1``
instead evaluates ``expr - res``.  This drives the four families that route their
subtraction through the shared contraction bases so each can be checked against a
numpy oracle.

family    : "gemm", "gemv", "contract332", "contract_mode" or "transpose".
a, b      : the two operands.  gemm takes two matrices, gemv a matrix and a vector,
            contract332 two rank 3 tensors, contract_mode a matrix and a rank 3 tensor,
            transpose a single matrix (b is ignored).
c0        : seeds the destination and fixes its shape.
mode      : "assign", "add" or "sub".
axis      : the uncontracted index for contract332 (1 is the batched m_outer case), the
            contracted mode of the rank 3 operand for contract_mode, or for transpose
            0 (trans) / 1 (adjoint).  Ignored by gemm and gemv.
backend   : "blas" or "cuda".

Returns the destination after the assignment.
)pbdoc");

    m.def("conj_gemv_check", &conj_gemv_check, py::arg("kind"), py::arg("a"), py::arg("x"),
          py::arg("y0"), py::arg("mode"), py::arg("backend") = "blas",
          R"pbdoc(
Evaluate a dense matrix-vector product built with a construction time working buffer.

matrix_vector_product_base has a second constructor that binds a conjugate working
buffer immediately, for callers that know up front the conjugating (op_c) branch will
need one - reached via ``matmul(l, r, working)``.  This drives exactly that
constructor for trans(A)*x, conj(A)*x and adjoint(A)*x, checked against a numpy
oracle; only the plain conjugate ("conj") branch actually reads the workspace for a
complex value_type; trans and adjoint are included as controls that the constructor
itself behaves identically with an (unused, for them) working buffer bound.

kind      : "trans", "conj" or "adjoint" - which of A^T, conj(A), A^H multiplies x.
a         : the matrix operand.
x         : the vector operand.
y0        : seeds the destination and fixes its shape.
mode      : "assign", "add" or "sub".
backend   : "blas" or "cuda".

Returns the destination after the assignment.
)pbdoc");

    m.def("contract_mode_check", &contract_mode_check, py::arg("kind"), py::arg("m"), py::arg("x"),
          py::arg("r0"), py::arg("mode"), py::arg("axis") = 1, py::arg("backend") = "blas",
          R"pbdoc(
Evaluate the n-mode product contract(M, il, X, axis) into a seeded destination.

This is the expression every kron_prod in the sweep is built from.  With ``axis == 1``
it lowers to ONE strided batched gemm whose batch runs over X's leading mode, whose m
is X's trailing mode and whose operator operand is shared across the batch; the cuda
backend folds that whole batch into a single gemm whenever an extent degenerates and
the per batch blocks are contiguous in the folded direction (m == 1 at an hrank 1
node, or a batch of one).  Which fold is legal depends on the transform flags the
operand form produces, so all five forms are selectable.

kind      : "n"  = contract(M, 1, X, axis)         - operator op_n
            "t"  = contract(M, 0, X, axis)         - operator op_t
            "h"  = contract(conj(M), 0, X, axis)   - operator op_h
            "c"  = contract(conj(M), 1, X, axis)   - operator op_c (conjugated to a workspace)
            "xc" = contract(M, 1, conj(X), axis)   - tensor op_c   (conjugated to a workspace)
m         : the rank 2 operator.
x         : the rank 3 tensor.
r0        : seeds the destination and fixes its shape.
mode      : "assign", "add" or "sub".
axis      : the mode of ``x`` contracted - 1 is the batched route, 0 and 2 single gemms.
backend   : "blas" or "cuda".

Returns the destination after the assignment.
)pbdoc");

    m.def("tensordot_workspace_check", &tensordot_workspace_check, py::arg("a"), py::arg("b"), py::arg("ia"),
          py::arg("ib"), py::arg("backend"),
          R"mydelim(
        Evaluate a tensordot with a workspace bound to the expression.

        The expression is asked what it needs (``requires_workspace`` / ``working_size``,
        in elements of the value type), a buffer of exactly that size is bound to it, and
        the contraction is then evaluated into a fresh destination.  On the blas backend
        the size is that of the permuted operand copies; on cuda it is the cuTENSOR plan's
        own workspace requirement, which is usually zero.

        :param a: The first input array, dtype float64 or complex128.
        :type a: numpy.ndarray
        :param b: The second input array, same dtype as ``a``.
        :type b: numpy.ndarray
        :param ia: The modes of ``a`` to contract.
        :type ia: list[int]
        :param ib: The modes of ``b`` to contract, paired index for index with ``ia``.
        :type ib: list[int]
        :param backend: Either ``"blas"`` or ``"cuda"``.
        :type backend: str
        :return: ``(result, working_size, requires_workspace)``.
        :rtype: tuple[numpy.ndarray, int, bool]
        )mydelim");

    m.def("tensordot_plan_check", &tensordot_plan_check, py::arg("a"), py::arg("b"), py::arg("ia"),
          py::arg("ib"), py::arg("conj_a") = false, py::arg("conj_b") = false, py::arg("backend") = "blas",
          R"mydelim(
        Read out the contraction plan a tensordot settles on, without evaluating it.

        The plan depends on nothing but the operand shapes, the contraction indices and the
        conjugation flags, so the expression is built and immediately interrogated.  Use it
        to assert which route a contraction pattern takes: ``"materialise_gemm"`` copies
        whichever operands cannot be handed to a single gemm as they lie, ``"batched_gemm"``
        copies nothing and issues one gemm per batch element.  The batched route is a host
        route only - on cuda the strategy is always ``"materialise_gemm"``, since the
        contraction is a single cutensorContract over the operands as they lie.

        :param a: The first input array, dtype float64 or complex128.
        :type a: numpy.ndarray
        :param b: The second input array, same dtype as ``a``.
        :type b: numpy.ndarray
        :param ia: The modes of ``a`` to contract.
        :type ia: list[int]
        :param ib: The modes of ``b`` to contract, paired index for index with ``ia``.
        :type ib: list[int]
        :param conj_a: Whether the left operand enters conjugated.
        :type conj_a: bool
        :param conj_b: Whether the right operand enters conjugated.
        :type conj_b: bool
        :param backend: Either ``"blas"`` or ``"cuda"``.
        :type backend: str
        :return: The plan fields - ``strategy``, ``needs_transpose_a``, ``needs_transpose_b``,
                 ``m``, ``n``, ``k``, ``batch``, ``kbatch``, ``conj_workspace``,
                 ``conj_workspace_on_a`` and the workspace sizes.
        :rtype: dict
        )mydelim");

    m.def("tensordot_offset_check", &tensordot_offset_check, py::arg("a"), py::arg("b"), py::arg("ia"),
          py::arg("ib"), py::arg("offset_a"), py::arg("offset_b"), py::arg("backend"),
          R"mydelim(
        Contract two rank 2 operands held in OFFSET sub-buffers, on the cuda backend.

        Each operand is copied into a longer device buffer starting ``offset`` elements in
        and contracted through a view of that sub-buffer, so the pointer cuTENSOR is handed
        is not the 256 byte aligned base of an allocation.  A descriptor built on an
        assumed alignment rather than the real one is entitled to emit vectorised accesses
        that such a pointer cannot serve, so this is a correctness check, not a corner case.

        :param a: The first input array, rank 2, dtype float64 or complex128.
        :type a: numpy.ndarray
        :param b: The second input array, rank 2, same dtype as ``a``.
        :type b: numpy.ndarray
        :param ia: The modes of ``a`` to contract.
        :type ia: list[int]
        :param ib: The modes of ``b`` to contract, paired index for index with ``ia``.
        :type ib: list[int]
        :param offset_a: Elements to offset ``a``'s buffer by.
        :type offset_a: int
        :param offset_b: Elements to offset ``b``'s buffer by.
        :type offset_b: int
        :param backend: Must be ``"cuda"``.
        :type backend: str
        :return: The contracted array.
        :rtype: numpy.ndarray
        )mydelim");

    m.def("cutensor_plan_cache_stats", &cutensor_plan_cache_stats,
          R"mydelim(
        Counters for the cuda_environment's cuTENSOR plan cache.

        Every cuda tensor transpose acquires its plan from this cache instead of
        building (and destroying) a fresh set of descriptors, a plan preference and a
        plan on every call, so ``misses`` counts distinct permutation shapes and
        ``hits`` counts reuse.

        :return: ``hits``, ``misses``, ``evictions``, ``size`` (live entries) and
            ``bytes_workspace_limit`` (the ``workspaceSizeLimit`` plans are built with).
        :rtype: dict[str, int]
        )mydelim");

    m.def("reset_cutensor_plan_cache_stats", &reset_cutensor_plan_cache_stats,
          R"mydelim(
        Zero the plan cache's hit/miss/eviction counters, leaving the cached plans alone.

        :return: None
        )mydelim");

    m.def("clear_cutensor_plan_cache", &clear_cutensor_plan_cache,
          R"mydelim(
        Destroy every cached cuTENSOR plan (and the descriptors each one owns).

        Lets a test start from an empty cache rather than from whatever earlier tests in
        the same process left in it.  Does not touch the counters.

        :return: None
        )mydelim");
}

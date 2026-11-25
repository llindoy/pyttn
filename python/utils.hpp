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

#ifndef PYTHON_BINDING_UTILS_HPP_
#define PYTHON_BINDING_UTILS_HPP_

#include <linalg/linalg.hpp>

#include <pybind11/pybind11.h>

#include <pybind11/operators.h>
#include <pybind11/stl.h>
#include <pybind11/cast.h>
#include <pybind11/stl_bind.h>
#include <pybind11/pytypes.h>
#include <pybind11/complex.h>
#include <pybind11/functional.h>

#ifdef CEREAL_LIBRARY_FOUND
#include <cereal/archives/binary.hpp>
#include <cereal/archives/json.hpp>
#include <fstream>
#include <sstream>
#endif

namespace py = pybind11;

namespace linalg
{

    template <typename T>
    class numpy_converter
    {
    public:
        using type = T;
    };

    template <>
    class numpy_converter<std::complex<float>>
    {
    public:
        using type = std::complex<float>;
    };

    template <>
    class numpy_converter<std::complex<double>>
    {
    public:
        using type = std::complex<double>;
    };

    template <typename real_type, typename complex_type>
    inline complex_type extract_scalar(py::object obj)
    {
        using numpy_complex_type = typename linalg::numpy_converter<complex_type>::type;

        // unwrap numpy scalar
        if (py::hasattr(obj, "item"))
        {
            obj = obj.attr("item")();
        }

        try
        {
            return complex_type(obj.cast<numpy_complex_type>());
        }
        catch (const py::cast_error &)
        {
        }

        try
        {
            return complex_type(obj.cast<real_type>());
        }
        catch (const py::cast_error &)
        {
        }

        throw std::runtime_error("Unsupported scalar type in multiplication.");
    }

    // as extract_scalar, but reports an unsupported type rather than raising it, so a binary operator can return NotImplemented
    template <typename real_type, typename complex_type>
    inline bool try_extract_scalar(py::object obj, complex_type &value)
    {
        try
        {
            value = extract_scalar<real_type, complex_type>(obj);
            return true;
        }
        catch (const std::runtime_error &)
        {
            return false;
        }
    }

    template <typename real_type>
    inline real_type extract_real_scalar(py::object obj)
    {
        if (py::hasattr(obj, "item")){obj = obj.attr("item")();}
        return obj.cast<real_type>();
    }

    template <typename T>
    void pybuffer_to_vector(const py::buffer &b, std::vector<T> &res)
    {
        using _T = typename numpy_converter<T>::type;
        using real_type = typename get_real_type<T>::type;

        py::buffer_info info = b.request();
        if (info.format == py::format_descriptor<_T>::format())
        {
            T *ptr = static_cast<T *>(info.ptr);
            res = std::vector<T>(ptr, ptr + info.size);
        }
        else if (info.format == py::format_descriptor<real_type>::format())
        {
            res.resize(info.size);
            real_type *ptr = static_cast<real_type *>(info.ptr);

            for (size_t i = 0; i < static_cast<size_t>(info.size); ++i)
            {
                res[i] = ptr[i];
            }
        }
        else
        {
            RAISE_EXCEPTION("Failed to convert pybuffer to vector.")
        }
    }

    template <typename backend>
    class pybuffer_converter
    {
    public:
        template <typename T, size_t D>
        static void convert_to_tensor(const py::buffer &b, linalg::tensor<T, D, backend> &t)
        {
            using _T = typename numpy_converter<T>::type;

            py::buffer_info info = b.request();
            if (info.format != py::format_descriptor<_T>::format())
            {
                RAISE_EXCEPTION("Incompatible format for arrays assignment. Incorrect scalar type.");
            }
            if (info.ndim != D)
            {
                RAISE_EXCEPTION("Incompatible format for arrays assignment. Incorrect dimension.");
            }
            using ttype = linalg::tensor<T, D>;
            using size_type = typename ttype::size_type;

            typename ttype::shape_type shape;
            typename ttype::shape_type stride;

            for (size_type i = 0; i < D; ++i)
            {
                shape[i] = info.shape[i];
                stride[i] = static_cast<size_type>(info.strides[i]) / sizeof(T);
            }
            t.resize(shape);
            t.set_buffer(static_cast<T *>(info.ptr), shape, stride);
        }

        template <typename T, size_t D>
        static void copy_to_tensor(const py::buffer &b, linalg::tensor<T, D, backend> &t)
        {
            py::buffer_info info = b.request();
            using _T = typename numpy_converter<T>::type;

            using real_type = typename get_real_type<T>::type;

            if (info.format == py::format_descriptor<_T>::format())
            {
                convert_to_tensor(b, t);
            }
            else if (info.format == py::format_descriptor<real_type>::format())
            {
                linalg::tensor<real_type, D, backend> temp;
                convert_to_tensor(b, temp);
                t = temp;
            }
            else
            {
                RAISE_EXCEPTION("Incompatible format for arrays assignment. Incorrect scalar type.");
            }
        }

        template <typename T>
        static void convert_to_diagonal_matrix(const py::buffer &b, diagonal_matrix<T, backend> &t)
        {
            py::buffer_info info = b.request();
            if (info.ndim != 1)
            {
                RAISE_EXCEPTION("Incompatible format for arrays assignment. Incorrect dimension.");
            }
            t.resize(info.shape[0], info.shape[0]);
            t.set_buffer(static_cast<T *>(info.ptr), info.shape[0]);
        }

        template <typename T>
        static void copy_to_diagonal_matrix(const py::buffer &b, diagonal_matrix<T, backend> &t)
        {
            py::buffer_info info = b.request();
            using _T = typename numpy_converter<T>::type;

            using real_type = typename get_real_type<T>::type;
            if (info.format == py::format_descriptor<_T>::format())
            {
                convert_to_diagonal_matrix(b, t);
            }
            else if (info.format == py::format_descriptor<real_type>::format())
            {
                diagonal_matrix<real_type, backend> temp;
                convert_to_diagonal_matrix(b, temp);
                t = temp;
            }
            else
            {
                RAISE_EXCEPTION("Incompatible format for arrays assignment. Incorrect dimension.");
            }
        }
    };

}

#ifdef PYTTN_BUILD_CUDA
template <typename backend>
class other_backend;
template <>
class other_backend<linalg::blas_backend>
{
public:
    using type = linalg::cuda_backend;
};

template <>
class other_backend<linalg::cuda_backend>
{
public:
    using type = linalg::blas_backend;
};
#endif

#ifdef CEREAL_LIBRARY_FOUND
namespace serialisation_utilities
{
    template <typename obj>
    static inline void save_obj(const obj &a, const std::string &ofname, bool as_binary)
    {
        if (as_binary)
        {
            std::ofstream os(ofname, std::ios::binary);
            if (!os)
            {
                RAISE_EXCEPTION("Failed to open output file stream");
            }
            cereal::BinaryOutputArchive archive(os);
            archive(a);
        }
        else
        {
            std::ofstream os(ofname);
            if (!os)
            {
                RAISE_EXCEPTION("Failed to open output file stream");
            }
            cereal::JSONOutputArchive archive(os);
            archive(a);
        }
    }

    template <typename obj>
    static inline void load_obj(obj &a, const std::string &ifname, bool as_binary)
    {
        if (as_binary)
        {
            std::ifstream is(ifname, std::ios::binary);
            if (!is)
            {
                RAISE_EXCEPTION("Failed to open input file stream");
            }
            cereal::BinaryInputArchive archive(is);
            archive(a);
        }
        else
        {
            std::ifstream is(ifname);
            if (!is)
            {
                RAISE_EXCEPTION("Failed to open input file stream");
            }
            cereal::JSONInputArchive archive(is);
            archive(a);
        }
    }

    template <typename obj>
    static inline py::tuple __getstate__(obj &a)
    {
        std::ostringstream oss;
        {
            cereal::JSONOutputArchive archive(oss);
            archive(a);
        }
        return py::make_tuple(oss.str());
    }

    template <typename obj>
    static inline obj __setstate__(py::tuple t)
    {
        obj a;
        std::istringstream iss(t[0].cast<std::string>());
        {
            cereal::JSONInputArchive archive(iss);
            archive(a);
        }
        return a;
    }

}
#endif

#endif // PYTHON_BINDING_UTILS_HPP_

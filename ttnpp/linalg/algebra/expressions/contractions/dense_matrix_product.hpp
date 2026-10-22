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

#ifndef PYTTN_LINALG_ALGEBRA_EXPRESSIONS_CONTRACTIONS_DENSE_MATRIX_PRODUCT_HPP_
#define PYTTN_LINALG_ALGEBRA_EXPRESSIONS_CONTRACTIONS_DENSE_MATRIX_PRODUCT_HPP_

#include <complex>

#include "../../../linalg_forward_decl.hpp"
#include "../../../backends/buffer_view.hpp"
#include "../../../backends/dispatch.hpp"

namespace linalg
{
    namespace expression_templates
    {
        // The operands of a dense matrix product, independent of the tensor types they came from.
        template <typename T, typename backend>
        struct dense_product_operands
        {
            using device_value_type = typename device_type<T, backend>::type;
            using size_type = typename traits<backend>::size_type;

            T coeff;
            typename backend::transform_type opA, opB;
            size_type m, n, k;
            buffer_view<const device_value_type, backend> A, B;
            size_type Asize, Bsize, ldA, ldB;
            buffer_view<device_value_type, backend> working;
            size_type working_size;
        };

        // The result of a dense matrix product, accessed through its own write() and read_write() so that its residency is
        // tracked exactly as for the result tensor itself.
        template <typename T, typename backend>
        struct dense_product_result
        {
            using device_value_type = typename device_type<T, backend>::type;
            using size_type = typename traits<backend>::size_type;

            void *object;
            device_value_type *(*write)(void *);
            device_value_type *(*read_write)(void *);
            size_type size, ld;

            template <typename R>
            static dense_product_result of(R &r)
            {
                return {&r, [](void *o){ return static_cast<R *>(o)->write(); }, [](void *o){ return static_cast<R *>(o)->read_write(); }, r.size(), r.shape(1)};
            }

            device_value_type *pointer(const T &beta) const { return beta == T(0.0) ? write(object) : read_write(object); }
        };

        // res = coeff_scale * coeff * op(A) op(B) + beta * res.  Templated only on the value type and backend, so that every
        // matrix_matrix_product of dense operands shares one instantiation.
        template <typename T, typename backend>
        void evaluate_dense_product(dense_product_operands<T, backend> &p, const dense_product_result<T, backend> &res, T beta, T coeff_scale);

        template <typename T, typename backend>
        void evaluate_dense_product(dense_product_operands<T, backend> &p, const dense_product_result<T, backend> &res, T _beta, T coeff_scale)
        {
            using device_value_type = typename device_type<T, backend>::type;
            using value_ptr = const device_value_type *;
            using ttype = typename backend::transform_type;

            T _coeff(p.coeff * coeff_scale);
            if (p.opA == backend::op_c && p.opB == backend::op_c)
            {
                if (is_complex<T>::value)
                {
                    _coeff = conj(_coeff);
                    device_value_type coeff(_coeff);
                    if (_beta != T(0.0))
                    {
                        _beta = conj(_beta);
                        device_value_type beta(_beta);
                        dispatch<backend>([&](auto ops)
                        {
                            CALL_AND_HANDLE(ops.complex_conjugate(res.size, res.read_write(res.object), res.read_write(res.object)), "Failed to compute complex conjugate of result");
                            CALL_AND_HANDLE(ops.gemm(backend::op_n, backend::op_n, p.m, p.n, p.k, coeff, p.B.read(), p.ldB, p.A.read(), p.ldA, beta, res.read_write(res.object), res.ld), "Failed to compute matrix product.  Error when calling gemm.");
                            CALL_AND_HANDLE(ops.complex_conjugate(res.size, res.read_write(res.object), res.read_write(res.object)), "Failed to compute complex conjugate of result");
                        });
                    }
                    else
                    {
                        device_value_type beta(_beta);
                        dispatch<backend>([&](auto ops)
                        {
                            CALL_AND_HANDLE(ops.gemm(backend::op_n, backend::op_n, p.m, p.n, p.k, coeff, p.B.read(), p.ldB, p.A.read(), p.ldA, beta, res.write(res.object), res.ld), "Failed to compute matrix product.  Error when calling gemm.");
                            CALL_AND_HANDLE(ops.complex_conjugate(res.size, res.read_write(res.object), res.read_write(res.object)), "Failed to compute complex conjugate of result");
                        });
                    }
                }
                else
                {
                    device_value_type beta(_beta);
                    device_value_type coeff(_coeff);
                    CALL_AND_HANDLE(dispatch<backend>([&](auto ops){ ops.gemm(backend::op_n, backend::op_n, p.m, p.n, p.k, coeff, p.B.read(), p.ldB, p.A.read(), p.ldA, beta, res.pointer(_beta), res.ld); }), "Failed to compute matrix product.  Error when calling gemm.");
                }
                return;
            }

            ttype opA = p.opA;
            ttype opB = p.opB;
            device_value_type coeff(_coeff);
            bool conj_A = false;
            bool conj_B = false;

            if (p.opA == backend::op_c && p.opB != backend::op_c)
            {
                opA = backend::op_n;
                if (is_complex<T>::value)
                {
                    ASSERT(p.working.is_bound(), "The workspace array has not been bound.");
                    ASSERT(p.working_size >= p.Asize, "The workspace array is not large enough to store temporary objects.");
                    conj_A = true;
                }
            }
            else if (p.opA != backend::op_c && p.opB == backend::op_c)
            {
                opB = backend::op_n;
                if (is_complex<T>::value)
                {
                    ASSERT(p.working.is_bound(), "The workspace array has not been bound.");
                    ASSERT(p.working_size >= p.Bsize, "The workspace array is not large enough to store temporary objects.");
                    conj_B = true;
                }
            }
            device_value_type beta(_beta);

            dispatch<backend>([&](auto ops)
            {
                value_ptr Abuffer = p.A.read();
                value_ptr Bbuffer = p.B.read();
                if (conj_A)
                {
                    device_value_type *working = subview(p.working, 0, p.Asize).write();
                    CALL_AND_HANDLE(ops.complex_conjugate(p.Asize, Abuffer, working), "Failed to compute complex conjugate array value.");
                    Abuffer = static_cast<value_ptr>(working);
                }
                else if (conj_B)
                {
                    device_value_type *working = subview(p.working, 0, p.Bsize).write();
                    CALL_AND_HANDLE(ops.complex_conjugate(p.Bsize, Bbuffer, working), "Failed to compute complex conjugate array value.");
                    Bbuffer = static_cast<value_ptr>(working);
                }
                CALL_AND_HANDLE(ops.gemm(opB, opA, p.m, p.n, p.k, coeff, Bbuffer, p.ldB, Abuffer, p.ldA, beta, res.pointer(_beta), res.ld), "Error when calling gemm.");
            });
        }

#ifdef PYTTN_EXTERN_LINALG
        extern template void evaluate_dense_product<std::complex<double>, blas_backend>(dense_product_operands<std::complex<double>, blas_backend> &,
                                                                                         const dense_product_result<std::complex<double>, blas_backend> &,
                                                                                         std::complex<double>, std::complex<double>);
#ifdef PYTTN_BUILD_CUDA
        extern template void evaluate_dense_product<std::complex<double>, cuda_backend>(dense_product_operands<std::complex<double>, cuda_backend> &,
                                                                                         const dense_product_result<std::complex<double>, cuda_backend> &,
                                                                                         std::complex<double>, std::complex<double>);
#endif
#endif
    } // namespace expression_templates
} // namespace linalg

#endif // PYTTN_LINALG_ALGEBRA_EXPRESSIONS_CONTRACTIONS_DENSE_MATRIX_PRODUCT_HPP_

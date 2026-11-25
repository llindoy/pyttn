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

#ifndef PYTTN_TTNS_LIB_SOP_DVR_DVR_BASIS_HPP_
#define PYTTN_TTNS_LIB_SOP_DVR_DVR_BASIS_HPP_

#include <string>

#include <linalg/linalg.hpp>

#ifdef CEREAL_LIBRARY_FOUND
#include <cereal/types/memory.hpp>
#include <cereal/types/polymorphic.hpp>
#endif

namespace ttns
{

    class basis_info
    {
    public:
        basis_info() {}
        virtual ~basis_info() = default;

#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void save(archive & /* ar */) const {}

        template <typename archive>
        void load(archive & /* ar */) {}
#endif
    };

    namespace dvr
    {

        // A one dimensional discrete variable representation.
        template <typename T>
        class dvr_basis : public basis_info
        {
        public:
            using base_type = basis_info;

        protected:
            linalg::vector<T> m_grid;
            linalg::vector<T> m_weights;
            linalg::matrix<T> m_d1;
            linalg::matrix<T> m_d2;

            // Allocates the grid, weight and derivative bufer
            void allocate(size_t N)
            {
                CALL_AND_HANDLE(m_grid.resize(N), "Failed to allocate dvr grid.");
                CALL_AND_HANDLE(m_weights.resize(N), "Failed to allocate dvr weights.");
                CALL_AND_HANDLE(m_d1.resize(N, N), "Failed to allocate dvr first derivative matrix.");
                CALL_AND_HANDLE(m_d2.resize(N, N), "Failed to allocate dvr second derivative matrix.");
                m_d1.fill_zeros();
                m_d2.fill_zeros();
            }

            static void transpose_multiply(const linalg::matrix<T> &A, const linalg::matrix<T> &B, linalg::matrix<T> &C)
            {
                size_t N = A.shape(0);
                C.resize(N, N);
                C.fill_zeros();
                for (size_t i = 0; i < N; ++i)
                {
                    for (size_t k = 0; k < N; ++k)
                    {
                        T aki = A(k, i);
                        if (aki != T(0))
                        {
                            for (size_t j = 0; j < N; ++j)
                            {
                                C(i, j) += aki * B(k, j);
                            }
                        }
                    }
                }
            }

            static void multiply(const linalg::matrix<T> &A, const linalg::matrix<T> &B, linalg::matrix<T> &C)
            {
                size_t N = A.shape(0);
                C.resize(N, N);
                C.fill_zeros();
                for (size_t i = 0; i < N; ++i)
                {
                    for (size_t k = 0; k < N; ++k)
                    {
                        T aik = A(i, k);
                        if (aik != T(0))
                        {
                            for (size_t j = 0; j < N; ++j)
                            {
                                C(i, j) += aik * B(k, j);
                            }
                        }
                    }
                }
            }

            static void copy_matrix(const linalg::matrix<T> &src, linalg::matrix<T> &dest)
            {
                dest.resize(src.shape(0), src.shape(1));
                for (size_t i = 0; i < src.shape(0); ++i)
                {
                    for (size_t j = 0; j < src.shape(1); ++j)
                    {
                        dest(i, j) = src(i, j);
                    }
                }
            }

            // Forms res = U^T M U, the DVR representation of an operator given by the FBR matrix M.
            void fbr_to_dvr(const linalg::matrix<T> &U, const linalg::matrix<T> &M, linalg::matrix<T> &res) const
            {
                linalg::matrix<T> temp;
                CALL_AND_HANDLE(transpose_multiply(U, M, temp), "Failed to transform an FBR matrix into the DVR.");
                CALL_AND_HANDLE(multiply(temp, U, res), "Failed to transform an FBR matrix into the DVR.");
            }

        public:
            dvr_basis() {}
            dvr_basis(const dvr_basis &o) = default;
            dvr_basis(dvr_basis &&o) = default;

            dvr_basis &operator=(const dvr_basis &o) = default;
            dvr_basis &operator=(dvr_basis &&o) = default;

            virtual ~dvr_basis() {}

            size_t dimen() const { return m_grid.size(); }
            size_t size() const { return m_grid.size(); }

            // The quadrature points of the DVR.
            const linalg::vector<T> &grid() const { return m_grid; }

            // The quadrature weights of the DVR.
            const linalg::vector<T> &weights() const { return m_weights; }

            const T &point(size_t i) const
            {
                ASSERT(i < m_grid.size(), "Index out of bounds.");
                return m_grid(i);
            }

            const T &weight(size_t i) const
            {
                ASSERT(i < m_weights.size(), "Index out of bounds.");
                return m_weights(i);
            }

            // The name of the DVR family. 
            virtual std::string kind() const = 0;

            // The DVR representation of the first derivative operator.
            virtual linalg::matrix<T> &d1q(linalg::matrix<T> &mat) const
            {
                CALL_AND_HANDLE(copy_matrix(m_d1, mat), "Failed to obtain the dvr first derivative matrix.");
                return mat;
            }

            // The DVR representation of the second derivative operator.
            virtual linalg::matrix<T> &d2q(linalg::matrix<T> &mat) const
            {
                CALL_AND_HANDLE(copy_matrix(m_d2, mat), "Failed to obtain the dvr second derivative matrix.");
                return mat;
            }

            const linalg::matrix<T> &d1() const { return m_d1; }
            const linalg::matrix<T> &d2() const { return m_d2; }

        }; // class dvr_basis

    } // namespace dvr
} // namespace ttns

#endif // PYTTN_TTNS_LIB_SOP_DVR_DVR_BASIS_HPP_

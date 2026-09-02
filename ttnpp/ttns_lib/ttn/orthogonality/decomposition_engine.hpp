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

#ifndef PYTTN_TTNS_LIB_TTN_ORTHOGONALITY_DECOMPOSITION_ENGINE_HPP_
#define PYTTN_TTNS_LIB_TTN_ORTHOGONALITY_DECOMPOSITION_ENGINE_HPP_

#include <common/exception_handling.hpp>
#include <common/zip.hpp>
#include <common/logging.hpp>
#include <linalg/decompositions/singular_value_decomposition/singular_value_decomposition.hpp>

namespace ttns
{
    namespace orthogonality
    {

        enum truncation_mode
        {
            weight_truncation = 0,
            singular_values_truncation = 1,
            second_order_truncation = 2
        };

        // TODO: Need to fix the code so that it can handle weird the case of (1(7(7))(1(X))).
        template <typename T, typename backend = linalg::blas_backend, bool use_divide_and_conquer = true>
        class decomposition_engine
        {
        public:
            using real_type = typename linalg::get_real_type<T>::type;
            using size_type = typename linalg::traits<backend>::size_type;
            using matrix_type = linalg::matrix<T, backend>;
            using dmat_type = linalg::diagonal_matrix<real_type, backend>;
            using dmat_host_type = linalg::diagonal_matrix<real_type>;
            using svd_engine = linalg::singular_value_decomposition<matrix_type, use_divide_and_conquer>;

        public:
            decomposition_engine() 
            {
#ifdef TRACE_LOG
                logging::trace("default construct decomposition engine.");
#endif
            }
            decomposition_engine(const decomposition_engine &o) = default;
            decomposition_engine(decomposition_engine &&o) = default;

            decomposition_engine &operator=(const decomposition_engine &o) = default;
            decomposition_engine &operator=(decomposition_engine &&o) = default;


            template <typename mat_type>
            void resize(const mat_type& m)
            {
#ifdef TRACE_LOG
                logging::trace("resized decomposition engine.");
#endif
                try
                {
                    if(m_temp.capacity() < m.capacity())
                    {
                        m_temp.reallocate(m.capacity());
                        m_temp2.reallocate(m.capacity());

                    }
                    m_temp.resize(m.shape(0), m.shape(1));
                    m_temp2.resize(m.shape(0), m.shape(1));

                    if(m_s.capacity() < m.shape(1))
                    {
                        m_s.reallocate(m.shape(1));
                    }

                    //resize the svd object
                    CALL_AND_HANDLE(m_svd.resize(m.shape(0), m.shape(1), false), "Failed to resize svd object");
                    CALL_AND_HANDLE(m_svd.resize_work_space(this->query_work_size(m, m_temp, m_temp2)), "Failed to resize work space for svd object.");
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to resize decomposition engine object.");
                }            
            }

            template <typename decomp_type, typename resize_obj, typename Utype, typename Rtype>
            void resize(const resize_obj &A, Utype &U, Rtype &r, bool use_capacity = false)
            {
#ifdef TRACE_LOG
                logging::trace("resized decomposition engine.");
#endif
                try
                {
                    CALL_AND_HANDLE(resize_buffers<decomp_type>(A, use_capacity), "Failed to resize the buffers.");

                    size_type max_ws = 0;
                    // iterate over all nodes and determine the maximum worksize
                    for (auto &a : A)
                    {
                        size_type ws;
                        CALL_AND_HANDLE(ws = decomp_type::maximum_work_size_node(*this, a(), U, r, a.is_root(), use_capacity), "Failed to when attempting to query maximum work size for node.");
                        if (ws > max_ws)
                        {
                            max_ws = ws;
                        }
                    }
                    CALL_AND_HANDLE(m_svd.resize_work_space(max_ws), "Faile to resize work space for svd object.");
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to resize decomposition engine object.");
                }
            }

            void clear()
            {
#ifdef TRACE_LOG
                logging::trace("cleared decomposition engine.");
#endif
                try
                {
                    CALL_AND_HANDLE(m_s.clear(), "Failed to clear the s matrix.");
                    CALL_AND_HANDLE(m_temp.clear(), "Failed to clear a temporary working matrix.");
                    CALL_AND_HANDLE(m_temp2.clear(), "Failed to clear a temporary working matrix..");
                    CALL_AND_HANDLE(m_svd.clear(), "Failed to clear the svd engine.");
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to clear the decomposition engine object.");
                }
            }

            template <typename Atype, typename Utype, typename Vtype>
            size_type query_work_size(const Atype &A, Utype &U, Vtype &V)
            {
                try
                {
                    CALL_AND_HANDLE(m_s.resize(A.shape()), "Failed to resize m_s matrix.");
                    size_type ws;

                    CALL_AND_HANDLE(ws = m_svd.query_work_space(A, m_s, U, V, false), "Failed when making query work space call for the underlying svd object.");
                    return ws;
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed when querying the work size for the decomposition engine object.");
                }
            }

        protected:
            // TODO: Make this make use of the svd threshold checker.
            template <typename Stype>
            size_type get_truncated_bond_dimension(Stype &S, size_type ashape, real_type tol = real_type(-1), size_type nchi = 0, bool rel_truncate = false, truncation_mode trunc_mode = truncation_mode::singular_values_truncation)
            {
#ifdef TRACE_LOG
                logging::trace("determining truncated bond dimension of tensor.");
#endif
                // determine the bond dimension to retain given the user specified tol and nchi arrays
                size_type bond_dimension = ashape;
                if (nchi > 0)
                {
                    bond_dimension = std::min(nchi, bond_dimension);
                }
                real_type snorm = 0.0;

                if (tol > real_type(0))
                {
                    m_shost = S;
                    size_type nb = 0;
                    size_type sshape = std::min(S.shape(0), S.shape(1));
                    if (rel_truncate)
                    {
                        for (size_type i = 0; i < sshape; ++i)
                        {
                            snorm += m_shost(i, i) * m_shost(i, i);
                        }
                        snorm = std::sqrt(snorm);
                    }
                    else
                    {
                        snorm = 1.0;
                    }
                    if (trunc_mode == truncation_mode::singular_values_truncation)
                    {
                        for (size_type i = 0; i < sshape; ++i)
                        {
                            if (std::abs(m_shost(i, i)) > tol * snorm)
                            {
                                ++nb;
                            }
                        }
                    }
                    else if (trunc_mode == truncation_mode::weight_truncation)
                    {
                        real_type discarded_weight = 0;
                        nb = bond_dimension;
                        for (size_type i = 0; i < sshape; ++i)
                        {
                            size_type ind = sshape - (i + 1);
                            discarded_weight += m_shost(ind, ind) * m_shost(ind, ind);
                            if (discarded_weight > tol * snorm)
                            {
                                nb = ind + 1;
                                break;
                            }
                        }
                    }
                    //now truncate the bond dimension down, noting that we never let it be less than 2
                    bond_dimension = std::min(nb, bond_dimension);
                    bond_dimension = std::max(size_type(2), bond_dimension);
                }
                return bond_dimension;
            }

            template <typename Utype>
            void resizeU(Utype &U, size_t m, size_t n)
            {
                ASSERT(U.shape(0) == m, "Something went horribly wrong if U.shape(0) != m");
                // if U.shape(1) == n then U is the linalg::backend_algebra<backend>:: size and we can simply return
                if (n == U.shape(1))
                {
                    return;
                }

                // if n is greater than U.shape(1) then we need to add new columns filled with zero
                CALL_AND_HANDLE(m_temp2.resize(m, n), "Failed to resize temporary array.");
                if (n > U.shape(1))
                {
                    m_temp2.fill_zeros();
                    linalg::backend_algebra<backend>::copy_matrix_subblock(U.shape(0), U.shape(1), U.buffer(), U.shape(1), m_temp2.buffer(), n);
                }
                else
                {
                    // now copy the linalg::backend_algebra<backend>:: subblock of U into temp2
                    linalg::backend_algebra<backend>::copy_matrix_subblock(U.shape(0), n, U.buffer(), U.shape(1), m_temp2.buffer(), n);
                }

                // and overwrite U with m_temp2
                CALL_AND_HANDLE(U = m_temp2, "Failed to copy U from m_temp2");
            }

            template <typename Stype>
            void resizeS(Stype &S, size_type n)
            {
                if (S.shape(0) == n && S.shape(1) == n)
                {
                    return;
                }
                size_type si = S.shape(0) < S.shape(1) ? S.shape(0) : S.shape(1);
                m_s.resize(n, n);
                if (n > S.shape(0))
                {
                    using memfill = linalg::memory::filler<real_type, backend>;
                    memfill::fill(m_s.buffer(), n, real_type(0.0));
                    linalg::backend_algebra<backend>::copy(S.buffer(), si, m_s.buffer());
                }
                else
                {
                    linalg::backend_algebra<backend>::copy(S.buffer(), n, m_s.buffer());
                }
                S = m_s;
            }

            template <typename Vtype>
            void resizeV(Vtype &V, size_t m, size_t n)
            {
                ASSERT(V.shape(1) == n, "Something went horribly wrong if V.shape(1) != n");

                // if n is greater than U.shape(1) then we need to add new columns filled with zero
                CALL_AND_HANDLE(m_temp2.resize(m, n), "Failed to resize temporary array.");
                if (m > V.shape(0))
                {
                    m_temp2.fill_zeros();
                    linalg::backend_algebra<backend>::copy(V.buffer(), V.shape(0) * V.shape(1), m_temp2.buffer());
                }
                else
                {
                    linalg::backend_algebra<backend>::copy(V.buffer(), m * V.shape(1), m_temp2.buffer());
                }

                // and overwrite U with m_temp2
                CALL_AND_HANDLE(V = m_temp2, "Failed to copy U from m_temp2");
            }

        public:
            // Decompose A (m x n) as A = U V, returning the retained bond dimension.
            //
            // With economy = false (the default) a wide matrix (m < n) is decomposed with a
            // full svd: U comes back m x m and the temporary right singular vector buffer is
            // n x n, and the bond dimension defaults to n with U zero padded out to m x n and
            // the trailing n - m singular values set to zero.  This is what the orthogonality
            // sweeps need, as leaf_to_root/root_to_leaf_decomposition_engine::apply_bond_matrix
            // both assert that the bond matrix they contract is square.
            //
            // With economy = true only the min(m, n) singular triplets that can carry any
            // weight are computed: the temporary buffer is min(m, n) x n rather than n x n
            // (a factor n/m less memory for the wide matrices that dominate the ttnExpression
            // passes) and the bond dimension is capped at min(m, n).  This is exact - the
            // directions it drops are exactly the zero padding the default path would have
            // produced - but it does change the bond dimension a wide matrix decomposes to,
            // so it must only be used by callers that accept a rectangular V.
            template <typename Atype, typename Utype, typename Vtype, typename Stype>
            size_type operator()(const Atype &A, Utype &U, Vtype &V, Stype &S, real_type tol = real_type(-1), size_type nchi = 0, bool rel_truncate = false, truncation_mode trunc_mode = truncation_mode::singular_values_truncation, bool save_shost = false, bool economy = false)
            {
#ifdef TRACE_LOG
                logging::trace("decomposing site tensor.");
#endif
                try
                {
                    const size_type minmn = (A.shape(0) < A.shape(1) ? A.shape(0) : A.shape(1));
                    // the largest bond dimension this decomposition can return
                    const size_type maxchi = (economy ? minmn : A.shape(1));

                    // check that the temporary arrays have the linalg::backend_algebra<backend>:: capacity
                    CALL_AND_HANDLE(S.resize(maxchi, maxchi), "Failed to resize S matrix.");
                    if (economy)
                    {
                        // the economy sized right singular vector buffer.  Both the blas and the
                        // cusolver wrappers honour compute_full = false for either orientation and
                        // leave this at min(m, n) x n, but a backend that could not form an economy
                        // sized decomposition for a given shape is free to resize it back up to
                        // n x n: everything below handles either shape.
                        CALL_AND_HANDLE(m_temp.resize(minmn, A.shape(1)), "Failed to resize temporary V matrix to ensure it has the linalg::backend_algebra<backend>:: shape.");
                        CALL_AND_HANDLE(m_svd(A, S, U, m_temp, false), "Failed when evaluating the decomposition.")
                    }
                    else
                    {
                        CALL_AND_HANDLE(m_temp.resize(V.shape()), "Failed to resize temporary V matrix to ensure it has the linalg::backend_algebra<backend>:: shape.");
                        CALL_AND_HANDLE(m_svd(A, S, U, m_temp, A.shape(0) < A.shape(1)), "Failed when evaluating the decomposition.")
                    }

                    size_type bond_dimension = get_truncated_bond_dimension(S, maxchi, tol, nchi, rel_truncate, trunc_mode);
                    if (A.shape(1) > 1 && A.shape(0) > 1)
                    {
                        if (bond_dimension < 2)
                        {
                            bond_dimension = 2;
                        }
                    }

                    // now we need to ensure that the U matrix and R = S*V matrix are all the linalg::backend_algebra<backend>:: sizes.
                    CALL_AND_HANDLE(resizeU(U, A.shape(0), bond_dimension), "Failed to resize U matrix to make it compatible with expected bond dimension.");
                    CALL_AND_HANDLE(resizeS(S, bond_dimension), "Failed to resize S matrix to make it compatible with expected bond dimension.");
                    CALL_AND_HANDLE(resizeV(m_temp, bond_dimension, A.shape(1)), "Failed to resize V matrix to make it compatible with expected bond dimension.");

                    if (save_shost)
                    {
                        CALL_AND_HANDLE(m_shost = S, "Failed to copy singular values to host.");
                    }

                    CALL_AND_HANDLE(V = S * m_temp, "Failed to compute V");

                    return bond_dimension;
                }
                catch (const common::invalid_value &ex)
                {
                    logging::error(ex.what());
                    RAISE_NUMERIC("applying the decomposition engine.");
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to apply the decomposition engine.");
                }
            }

            // The isometry X minimising ||A - X||_F 
            template <typename Atype, typename Xtype>
            void nearest_isometry(const Atype &A, Xtype &X)
            {
#ifdef TRACE_LOG
                logging::trace("computing nearest isometry to tensor.");
#endif
                try
                {
                    CALL_AND_HANDLE(m_s.resize(A.shape(1), A.shape(1)), "Failed to resize S matrix.");
                    CALL_AND_HANDLE(m_temp2.resize(A.shape(0), A.shape(1)), "Failed to resize U matrix.");
                    CALL_AND_HANDLE(m_temp.resize(A.shape(1), A.shape(1)), "Failed to resize temporary Vh matrix.");
                    CALL_AND_HANDLE(m_svd(A, m_s, m_temp2, m_temp, A.shape(0) < A.shape(1)), "Failed when evaluating the decomposition.");

                    CALL_AND_HANDLE(X.resize(A.shape(0), A.shape(1)), "Failed to resize output isometry matrix.");
                    CALL_AND_HANDLE(X = m_temp2 * m_temp, "Failed to compute nearest isometry as U*Vh.");
                }
                catch (const common::invalid_value &ex)
                {
                    logging::error(ex.what());
                    RAISE_NUMERIC("computing the nearest isometry.");
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to compute the nearest isometry.");
                }
            }

        protected:
            template <typename Atype, typename Utype, typename Stype>
            void pad_buffer(const Atype &A, Utype &U, Stype &S, size_type bond_dimension)
            {
#ifdef TRACE_LOG
                logging::trace("padding tensor buffers to linalg::backend_algebra<backend>:: bond dimension.");
#endif
                CALL_AND_HANDLE(m_temp2.resize(A.shape(0), bond_dimension), "Failed to resize the second temporary matrix so that it has the linalg::backend_algebra<backend>:: shape.");

                using memfill = linalg::memory::filler<real_type, backend>;
                try
                {
                    linalg::backend_algebra<backend>::fill_matrix_block(U.buffer(), U.shape(0), bond_dimension, m_temp2.buffer(), m_temp2.shape(0), bond_dimension);
                }
                catch (const std::exception &ex)
                {
                    RAISE_EXCEPTION("Failed to zero pad the U matrix so that it has the linalg::backend_algebra<backend>:: shape.");
                }

                CALL_AND_HANDLE(U.resize(U.shape(0), bond_dimension), "Failed to resize the U matrix.");

                // we might want to change this for a swap operation
                CALL_AND_HANDLE(U = m_temp2, "Failed to assign the U matrix.");

                CALL_AND_HANDLE(S.resize(bond_dimension, bond_dimension), "Failed to resize the S matrix.");

                try
                {
                    memfill::fill(S.buffer() + A.shape(0), bond_dimension - A.shape(0), real_type(0.0));
                }
                catch (const std::exception &ex)
                {
                    RAISE_EXCEPTION("Failed to zero pad the S matrix so that it has the linalg::backend_algebra<backend>:: shape.");
                }
            }

            template <typename Utype>
            void truncateU(Utype &U, size_type bond_dimension)
            {
#ifdef TRACE_LOG
                logging::trace("truncating U tensor to linalg::backend_algebra<backend>:: bond dimension.");
#endif
                CALL_AND_HANDLE(m_temp2.resize(U.shape(0), bond_dimension), "Failed to resize temp buffer");
                try
                {
                    linalg::backend_algebra<backend>::copy_matrix_subblock(U.shape(0), bond_dimension, U.buffer(), U.shape(1), m_temp2.buffer(), bond_dimension);
                }
                catch (const std::exception &ex)
                {
                    logging::critical(ex.what());
                    RAISE_EXCEPTION("Failed to zero pad the U matrix so that it has the linalg::backend_algebra<backend>:: shape.");
                }
                CALL_AND_HANDLE(U.resize(U.shape(0), bond_dimension), "Failed to resize the U matrix.");
                CALL_AND_HANDLE(U = m_temp2, "Failed to assign the U matrix.");
            }

            template <typename Utype>
            void truncateV(Utype &V, size_type bond_dimension)
            {
#ifdef TRACE_LOG
                logging::trace("truncating V tensor to linalg::backend_algebra<backend>:: bond dimension.");
#endif
                CALL_AND_HANDLE(m_temp2.resize(bond_dimension, V.shape(1)), "Failed to resize temp buffer");
                try
                {
                    linalg::backend_algebra<backend>::copy_matrix_subblock(bond_dimension, V.shape(1), V.buffer(), V.shape(0), m_temp2.buffer(), V.shape(1));
                }
                catch (const std::exception &ex)
                {
                    logging::critical(ex.what());
                    RAISE_EXCEPTION("Failed to zero pad the U matrix so that it has the linalg::backend_algebra<backend>:: shape.");
                }
                CALL_AND_HANDLE(V.resize(bond_dimension, V.shape(1)), "Failed to resize the U matrix.");
                CALL_AND_HANDLE(V = m_temp2, "Failed to assign the U matrix.");
            }

        public:
            template <typename Vtype>
            void transposeV(Vtype &V)
            {
#ifdef TRACE_LOG
                logging::trace("transposing V tensor following operations.");
#endif                
                try
                {
                    if (std::is_same<backend, linalg::blas_backend>::value && V.shape(0) == V.shape(1))
                    {
                        CALL_AND_HANDLE(V = trans(V), "Failed to evaluate inplace transpose of V matrix.");
                    }
                    else
                    {
                        CALL_AND_HANDLE(m_temp = trans(V), "Failed to evaluate transpose of V matrix into temporary buffer.");
                        CALL_AND_HANDLE(V = m_temp, "Failed to store transposed V matrix.");
                    }
                }
                catch (const common::invalid_value &ex)
                {
                    logging::critical(ex.what());
                    RAISE_NUMERIC("applying transposeV.");
                }
                catch (const std::exception &ex)
                {
                    logging::critical(ex.what());
                    RAISE_EXCEPTION("Failed to apply transposeV on result of decomposition engine.");
                }
            }

            const dmat_type &S() const
            {
                return m_s;
            }

            const dmat_host_type &Shost() const
            {
                return m_shost;
            }

            svd_engine &svd() { return m_svd; }

        protected:
            template <typename decomp_type, typename resize_obj>
            void resize_buffers(const resize_obj &A, bool use_capacity = false)
            {
#ifdef TRACE_LOG
                logging::trace("resizing decomposition engine buffers given input tensor.");
#endif
                try
                {
                    std::array<size_type, 2> max_dim{{0, 0}};
                    size_type temp2_cap = 0;
                    // iterate over all nodes and determine the maximum dimension in each
                    for (const auto &a : A)
                    {
                        std::array<size_type, 2> dim = decomp_type::maximum_matrix_dimension_node(a(), use_capacity);
                        for (size_type i = 0; i < 2; ++i)
                        {
                            if (dim[i] > max_dim[i])
                            {
                                max_dim[i] = dim[i];
                            }
                        }

                        size_type node_size = use_capacity ? a().capacity() : a().size();
                        if (node_size > temp2_cap)
                        {
                            temp2_cap = node_size;
                        }
                    }

                    // resize the svd object
                    CALL_AND_HANDLE(m_svd.resize(max_dim[0], max_dim[1], false), "Failed to resize svd object.");

                    // and the temporary buffer we use for constructing the temporary results into
                    CALL_AND_HANDLE(m_temp.resize(max_dim[1], max_dim[1]), "Failed to resize temporary buffer.");
                    CALL_AND_HANDLE(m_temp2.resize(1, temp2_cap), "Failed to resize second temporary buffer.");
                }
                catch (const std::exception &ex)
                {
                    logging::critical(ex.what());
                    RAISE_EXCEPTION("Failed to resize decomposition engine object.");
                }
            }

            dmat_host_type m_shost;
            dmat_type m_s;
            matrix_type m_temp;
            matrix_type m_temp2;
            svd_engine m_svd;
        };
    } // namespace orthogonality
} // namespace ttns

#endif // PYTTN_TTNS_LIB_TTN_ORTHOGONALITY_DECOMPOSITION_ENGINE_HPP_

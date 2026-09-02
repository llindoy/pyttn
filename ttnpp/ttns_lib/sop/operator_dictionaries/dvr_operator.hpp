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

#ifndef PYTTN_TTNS_LIB_SOP_OPERATOR_DICTIONARIES_DVR_OPERATOR_HPP_
#define PYTTN_TTNS_LIB_SOP_OPERATOR_DICTIONARIES_DVR_OPERATOR_HPP_

#include <memory>
#include <regex>
#include <string>

#include <linalg/linalg.hpp>

#include "../dvr/dvr.hpp"
#include "single_site_operator.hpp"

namespace ttns
{
    namespace dvr
    {

        // The operators available on a mode discretised by a discrete variable representation.
        namespace detail
        {

            // Expands a local N x N matrix acting on primitive mode "index" into the full
            // occupation number basis of a (possibly composite) mode.
            template <typename T>
            void expand_dense(const linalg::matrix<T> &M, const std::shared_ptr<utils::occupation_number_basis> &op, size_t index, linalg::matrix<T> &mat)
            {
                try
                {
                    ASSERT(index < op->nmodes(), "Index out of bounds.");
                    ASSERT(op->dim(index) == M.shape(0) && op->dim(index) == M.shape(1), "The dvr operator does not have the same dimension as the mode it acts on.");

                    mat.resize(op->nstates(), op->nstates());
                    mat.fill_zeros();

                    if (op->nmodes() == 1)
                    {
                        for (size_t i = 0; i < op->nstates(); ++i)
                        {
                            for (size_t j = 0; j < op->nstates(); ++j)
                            {
                                mat(i, j) = M(i, j);
                            }
                        }
                        return;
                    }

                    std::vector<size_t> state_i(op->nmodes());
                    std::vector<size_t> state_j(op->nmodes());
                    for (size_t i = 0; i < op->nstates(); ++i)
                    {
                        op->get_state(i, state_i);
                        for (size_t j = 0; j < op->nstates(); ++j)
                        {
                            op->get_state(j, state_j);
                            bool all_same = true;
                            for (size_t k = 0; k < op->nmodes(); ++k)
                            {
                                if (k != index && state_i[k] != state_j[k])
                                {
                                    all_same = false;
                                }
                            }
                            if (all_same)
                            {
                                mat(i, j) = M(state_i[index], state_j[index]);
                            }
                        }
                    }
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to expand a dvr operator into the mode basis.");
                }
            }

        } // namespace detail

        // A diagonal function of the DVR grid, V(q) -> diag(V(x_i)).
        template <typename T>
        class dvr_grid_operator : public single_site_operator<T>
        {
        protected:
            std::shared_ptr<dvr_basis<double>> m_basis;
            std::string m_label;
            size_t m_n;

            // The diagonal of the operator in the primitive DVR basis.
            void local_diagonal(std::vector<T> &v) const
            {
                size_t N = m_basis->dimen();
                v.resize(N);
                for (size_t i = 0; i < N; ++i)
                {
                    double x = m_basis->point(i);
                    double res = 1.0;
                    for (size_t k = 0; k < m_n; ++k)
                    {
                        res *= x;
                    }
                    v[i] = T(res);
                }
            }

        public:
            dvr_grid_operator(std::shared_ptr<dvr_basis<double>> basis, const std::string &label, size_t n) : m_basis(basis), m_label(label), m_n(n)
            {
                ASSERT(m_basis != nullptr, "Failed to construct dvr grid operator.  The dvr basis is null.");
                ASSERT(m_n > 0, "Failed to construct dvr grid operator.  A power of zero is not supported.  Use the identity operator instead.");
            }

            virtual bool is_diagonal() const { return true; }
            virtual bool is_sparse() const { return true; }

            virtual void as_diagonal(const std::shared_ptr<utils::occupation_number_basis> &op, size_t index, linalg::diagonal_matrix<T> &mat) const
            {
                try
                {
                    ASSERT(index < op->nmodes(), "Index out of bounds.");
                    ASSERT(op->dim(index) == m_basis->dimen(), "The dvr operator does not have the same dimension as the mode it acts on.");

                    std::vector<T> v;
                    CALL_AND_RETHROW(local_diagonal(v));

                    mat.resize(op->nstates(), op->nstates());
                    for (size_t i = 0; i < op->nstates(); ++i)
                    {
                        mat(i, i) = v[op->get_occupation(i, index)];
                    }
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to construct dvr grid operator as diagonal.");
                }
            }

            virtual void as_csr(const std::shared_ptr<utils::occupation_number_basis> &op, size_t index, linalg::csr_matrix<T> &mat) const
            {
                try
                {
                    linalg::diagonal_matrix<T> diag;
                    CALL_AND_RETHROW(as_diagonal(op, index, diag));

                    size_t n = op->nstates();
                    mat.resize(n, n, n);
                    auto rowptr = mat.rowptr();
                    auto colind = mat.colind();
                    auto buffer = mat.buffer();
                    rowptr[0] = 0;
                    for (size_t i = 0; i < n; ++i)
                    {
                        buffer[i] = diag(i, i);
                        colind[i] = i;
                        rowptr[i + 1] = i + 1;
                    }
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to construct dvr grid operator as csr.");
                }
            }

            virtual void as_dense(const std::shared_ptr<utils::occupation_number_basis> &op, size_t index, linalg::matrix<T> &mat) const
            {
                try
                {
                    ASSERT(index < op->nmodes(), "Index out of bounds.");
                    ASSERT(op->dim(index) == m_basis->dimen(), "The dvr operator does not have the same dimension as the mode it acts on.");

                    std::vector<T> v;
                    CALL_AND_RETHROW(local_diagonal(v));

                    mat.resize(op->nstates(), op->nstates());
                    mat.fill_zeros();
                    for (size_t i = 0; i < op->nstates(); ++i)
                    {
                        mat(i, i) = v[op->get_occupation(i, index)];
                    }
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to construct dvr grid operator as dense.");
                }
            }

            // A diagonal operator is its own transpose.
            virtual std::pair<T, std::string> transpose() const
            {
                return std::make_pair(T(1), m_label);
            }
        }; // class dvr_grid_operator

        // A derivative operator of the DVR. 
        template <typename T>
        class dvr_derivative_operator : public single_site_operator<T>
        {
        protected:
            std::shared_ptr<dvr_basis<double>> m_basis;
            size_t m_order;
            bool m_transposed;

            // The operator in the primitive DVR basis.
            void local_matrix(linalg::matrix<T> &M) const
            {
                linalg::matrix<double> D;
                if (m_order == 1)
                {
                    CALL_AND_HANDLE(m_basis->d1q(D), "Failed to evaluate the dvr first derivative matrix.");
                }
                else
                {
                    CALL_AND_HANDLE(m_basis->d2q(D), "Failed to evaluate the dvr second derivative matrix.");
                }

                size_t N = m_basis->dimen();
                M.resize(N, N);
                for (size_t i = 0; i < N; ++i)
                {
                    for (size_t j = 0; j < N; ++j)
                    {
                        M(i, j) = m_transposed ? T(D(j, i)) : T(D(i, j));
                    }
                }
            }

        public:
            dvr_derivative_operator(std::shared_ptr<dvr_basis<double>> basis, size_t order, bool transposed) : m_basis(basis), m_order(order), m_transposed(transposed)
            {
                ASSERT(m_basis != nullptr, "Failed to construct dvr derivative operator.  The dvr basis is null.");
                ASSERT(m_order == 1 || m_order == 2, "Failed to construct dvr derivative operator.  Only the first and second derivatives are supported.");
            }

            virtual bool is_diagonal() const { return false; }
            virtual bool is_sparse() const { return false; }

            virtual void as_diagonal(const std::shared_ptr<utils::occupation_number_basis> & /* op */, size_t /* index */, linalg::diagonal_matrix<T> & /* mat */) const
            {
                RAISE_EXCEPTION("Cannot form a dvr derivative operator as a diagonal operator.  It contains off-diagonal terms in the dvr basis.");
            }

            virtual void as_csr(const std::shared_ptr<utils::occupation_number_basis> &op, size_t index, linalg::csr_matrix<T> &mat) const
            {
                try
                {
                    linalg::matrix<T> dense;
                    CALL_AND_RETHROW(as_dense(op, index, dense));
                    CALL_AND_HANDLE(linalg::tosparse<T>::convert(dense, mat), "Failed to convert the dense dvr derivative matrix to csr.");
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to construct dvr derivative operator as csr.");
                }
            }

            virtual void as_dense(const std::shared_ptr<utils::occupation_number_basis> &op, size_t index, linalg::matrix<T> &mat) const
            {
                try
                {
                    linalg::matrix<T> M;
                    CALL_AND_RETHROW(local_matrix(M));
                    CALL_AND_RETHROW(detail::expand_dense(M, op, index, mat));
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to construct dvr derivative operator as dense.");
                }
            }

            virtual std::pair<T, std::string> transpose() const
            {
                std::string label = (m_order == 1 ? std::string("d1") : std::string("d2"));
                if (!m_transposed)
                {
                    label += std::string("T");
                }
                return std::make_pair(T(1), label);
            }
        }; // class dvr_derivative_operator

        // Constructs the operator with the given label acting on a mode discretised by basis.
        template <typename T>
        std::shared_ptr<single_site_operator<T>> query_dvr_operator(std::shared_ptr<dvr_basis<double>> basis, const std::string &label)
        {
            try
            {
                ASSERT(basis != nullptr, "The dvr basis is null.");

                if (label == std::string("d1"))
                {
                    return std::make_shared<dvr_derivative_operator<T>>(basis, 1, false);
                }
                else if (label == std::string("d1T"))
                {
                    return std::make_shared<dvr_derivative_operator<T>>(basis, 1, true);
                }
                else if (label == std::string("d2"))
                {
                    return std::make_shared<dvr_derivative_operator<T>>(basis, 2, false);
                }
                else if (label == std::string("d2T"))
                {
                    return std::make_shared<dvr_derivative_operator<T>>(basis, 2, true);
                }
                else if (label == std::string("q") || label == std::string("x"))
                {
                    return std::make_shared<dvr_grid_operator<T>>(basis, label, 1);
                }
                else if (label.find(std::string("^")) != std::string::npos)
                {
                    std::regex r("([a-zA-Z]+)\\^(\\d+)");
                    std::smatch m;
                    bool match = std::regex_search(label, m, r);
                    ASSERT(match, "Failed to read the power of a dvr grid operator.");

                    std::string oplabel = m[1].str();
                    ASSERT(oplabel == std::string("q") || oplabel == std::string("x"), "Only powers of the dvr grid operators \"q\" and \"x\" are supported.");

                    int n = std::stoi(m[2].str());
                    ASSERT(n > 0, "A dvr grid operator power of zero is not supported.  Use the identity operator instead.");
                    return std::make_shared<dvr_grid_operator<T>>(basis, label, static_cast<size_t>(n));
                }
                else
                {
                    RAISE_EXCEPTION("Operator label not recognised.  The dvr operator dictionary provides \"q\"/\"x\", \"q^n\"/\"x^n\", \"d1\", \"d1T\", \"d2\" and \"d2T\".");
                }
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to query the default dvr operator dictionary.");
            }
        }

    } // namespace dvr
} // namespace ttns

#endif // PYTTN_TTNS_LIB_SOP_OPERATOR_DICTIONARIES_DVR_OPERATOR_HPP_

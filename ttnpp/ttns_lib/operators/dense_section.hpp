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

#ifndef PYTTN_TTNS_LIB_OPERATORS_DENSE_SECTION_HPP_
#define PYTTN_TTNS_LIB_OPERATORS_DENSE_SECTION_HPP_

#include <array>
#include <type_traits>
#include <vector>

#include <common/exception_handling.hpp>
#include <linalg/linalg.hpp>

#include "../sop/coeff_type.hpp"

#ifdef CEREAL_LIBRARY_FOUND
#include <cereal/types/vector.hpp>
#endif

namespace ttns
{

    /**
     * The dense section of a node's sum-of-product operator.
     *
     * Where the sparse section lists terms one at a time, the dense section
     * describes a whole rectangular block of them at once.  Every child mode nu
     * of the node contributes a fixed number of single particle operators,
     * m_child_ranks[nu], and the section spans the FULL grid of child operator
     * choices: one row per element of the cartesian product
     *
     *     (r_0, r_1, ..., r_{n-1}),  0 <= r_nu < m_child_ranks[nu]
     *
     * flattened row-major (last mode fastest - see row_factors).  Each of the
     * width() output indices of the section is then a linear combination of
     * those rows, and m_coefficients holds the (prod m_child_ranks) x width()
     * matrix of the combination weights.  Evaluating the section therefore
     * means: form the Kronecker product operator for every row, stack the
     * results, and multiply the stack by m_coefficients - one gemm instead of
     * (rows x width) separate term evaluations.
     *
     * m_raw_coefficients, when non empty, holds the same block as unevaluated
     * (possibly time dependent) coefficient expressions in the same row major
     * order; update_coefficients re-evaluates them into m_coefficients.
     *
     * m_mf_width is a property of the section as seen from the CHILD side: it
     * is the number of dense mean field indices this node exposes to its
     * parent, and equals the parent's m_child_ranks entry for this node.
     */
    template <typename T, typename backend = linalg::blas_backend>
    class dense_section
    {
    public:
        using real_type = typename linalg::get_real_type<T>::type;
        using size_type = typename linalg::traits<backend>::size_type;
        using matrix_type = linalg::matrix<T, backend>;
        using coefficient_expression = literal::coeff<T>;

        dense_section() {}
        dense_section(const dense_section &o) = default;
        dense_section(dense_section &&o) = default;
        dense_section &operator=(const dense_section &o) = default;
        dense_section &operator=(dense_section &&o) = default;
        ~dense_section() {}

        void clear()
        {
            m_coefficients.clear();
            m_child_ranks.clear();
            m_raw_coefficients.clear();
            m_time_dependent = false;
            m_mf_width = 0;
        }

        /// Number of output indices the section contributes to the node's term list.
        size_t width() const { return m_coefficients.size() == 0 ? 0 : m_coefficients.shape(1); }

        /// Number of rows of the child operator grid, i.e. prod(child_ranks()).
        size_t nrows() const { return m_coefficients.size() == 0 ? 0 : m_coefficients.shape(0); }

        bool empty() const { return width() == 0; }

        /// Number of dense mean field indices this node exposes to its parent.
        size_t mf_width() const { return m_mf_width; }
        void set_mf_width(size_t w) { m_mf_width = w; }

        /// Per child mode, how many single particle operators the grid spans.
        const std::vector<size_t> &child_ranks() const { return m_child_ranks; }

        /// The (prod child_ranks) x width block of combination weights.
        const matrix_type &coefficients() const { return m_coefficients; }
        matrix_type &coefficients() { return m_coefficients; }

        /// The unevaluated coefficient expressions behind coefficients(), if any.
        const std::vector<coefficient_expression> &raw_coefficients() const { return m_raw_coefficients; }

        bool is_time_dependent() const { return m_time_dependent; }

        /// Install an already evaluated coefficient block.
        void set(const matrix_type &coefficients, const std::vector<size_t> &child_ranks)
        {
            size_t expected_rows = grid_size(child_ranks);
            ASSERT(coefficients.shape(0) == expected_rows, "Failed to set dense section.  Row dimension is not the product of child_dense_dims.");
            m_coefficients = coefficients;
            m_child_ranks = child_ranks;
            m_raw_coefficients.clear();
            m_time_dependent = false;
        }

        /// Install a coefficient block held as (possibly time dependent) expressions.
        void set(const std::vector<coefficient_expression> &raw, const std::vector<size_t> &child_ranks, size_t width)
        {
            size_t expected_rows = grid_size(child_ranks);
            ASSERT(raw.size() == expected_rows * width, "Failed to set dense section.  Raw coefficient array size does not match prod(child_dense_dims) * dense_width.");
            m_raw_coefficients = raw;
            m_child_ranks = child_ranks;
            m_coefficients.resize(expected_rows, width);
            m_time_dependent = false;
            for (const auto &c : m_raw_coefficients)
            {
                if (c.is_time_dependent())
                {
                    m_time_dependent = true;
                    break;
                }
            }
            update_coefficients(real_type(0.0), true);
        }

        /// Re-evaluate the coefficient expressions into the coefficient block at time t.
        void update_coefficients(real_type t, bool force_update)
        {
            if (m_raw_coefficients.empty())
            {
                return;
            }
            size_t nrow = m_coefficients.shape(0);
            size_t ncol = m_coefficients.shape(1);

            if constexpr (std::is_same<backend, linalg::blas_backend>::value)
            {
                for (size_t row = 0; row < nrow; ++row)
                {
                    for (size_t col = 0; col < ncol; ++col)
                    {
                        size_t idx = row * ncol + col;
                        if (m_raw_coefficients[idx].is_time_dependent() || force_update)
                        {
                            m_coefficients(row, col) = m_raw_coefficients[idx](t);
                        }
                    }
                }
            }
            else
            {
                // The coefficients are host objects and the target is device-resident, and a
                // device tensor exposes no non-const element accessor - so evaluate the whole
                // block on the host and cross-assign it in one transfer.  A partial update is
                // not expressible here, so every entry is evaluated regardless of
                // force_update; the block is small (width() columns) and this only runs
                // when the node actually carries time-dependent coefficients.
                linalg::matrix<T, linalg::blas_backend> staging(nrow, ncol);
                for (size_t row = 0; row < nrow; ++row)
                {
                    for (size_t col = 0; col < ncol; ++col)
                    {
                        staging(row, col) = m_raw_coefficients[row * ncol + col](t);
                    }
                }
                m_coefficients = staging;
            }
        }

        /**
         * Decode a flattened row of the child operator grid into the
         * {mode, operator index} list the Kronecker product helper consumes.
         *
         * The row index is a mixed radix number whose digits are the per mode
         * operator indices and whose radices are child_ranks, with the LAST
         * mode varying fastest:
         *
         *     row = ((r_0 * d_1 + r_1) * d_2 + r_2) ... * d_{n-1} + r_{n-1}
         *
         * so the digits come out by repeated division from the last mode
         * backwards.  Every mode appears in the output (the dense grid is never
         * identity pruned), already sorted ascending by mode, which is what
         * kron_prod expects.
         */
        static inline void row_factors(size_type row, const std::vector<size_t> &child_ranks, std::vector<std::array<size_type, 2>> &spinds)
        {
            size_type nmodes = child_ranks.size();
            spinds.resize(nmodes);
            size_type rem = row;
            for (size_type ci = nmodes; ci-- > 0;)
            {
                spinds[ci][0] = ci;
                spinds[ci][1] = rem % child_ranks[ci];
                rem /= child_ranks[ci];
            }
        }

        /// row_factors against this section's own child grid.
        inline void row_factors(size_type row, std::vector<std::array<size_type, 2>> &spinds) const
        {
            CALL_AND_RETHROW(row_factors(row, m_child_ranks, spinds));
        }

        /**
         * Decode a PARENT dense grid row into the {mode, operator index} list
         * of the siblings of child mode `mode`, i.e. every mode of the parent
         * grid except `mode` itself.
         *
         * A parent row is split into the part before the skipped mode ("pre",
         * radices child_ranks[0..mode)) and the part after it ("post", radices
         * child_ranks(mode..n)), exactly the pair the mean field loops iterate
         * over.  The output is sorted ascending by mode with `mode` omitted.
         */
        static inline void sibling_factors(size_type pre, size_type post, size_type mode, const std::vector<size_t> &child_ranks,
                                           std::vector<size_type> &digits, std::vector<std::array<size_type, 2>> &sib)
        {
            const size_type nmodes = child_ranks.size();
            sib.clear();
            digits.resize(nmodes);
            size_type rem = pre;
            for (size_type nu = mode; nu-- > 0;)
            {
                digits[nu] = rem % child_ranks[nu];
                rem /= child_ranks[nu];
            }
            rem = post;
            for (size_type nu = nmodes; nu-- > mode + 1;)
            {
                digits[nu] = rem % child_ranks[nu];
                rem /= child_ranks[nu];
            }
            for (size_type nu = 0; nu < nmodes; ++nu)
            {
                if (nu != mode)
                {
                    sib.push_back({{nu, digits[nu]}});
                }
            }
        }

        static inline size_t grid_size(const std::vector<size_t> &child_ranks)
        {
            size_t ret = 1;
            for (auto d : child_ranks)
            {
                ret *= d;
            }
            return ret;
        }

#ifdef CEREAL_LIBRARY_FOUND
    public:
        /*
         * As in sparse_section: a FLAT emission of the section's fields under
         * their historical names, in their historical order, so that
         * sttn_node_data's payload archive is unchanged by this class existing.
         */
        template <typename archive>
        void serialize_fields(archive &ar)
        {
            CALL_AND_HANDLE(ar(cereal::make_nvp("dense", m_coefficients)), "Failed to serialise operator node payload.  Error when serialising the dense section.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("dense_child_dims", m_child_ranks)), "Failed to serialise operator node payload.  Error when serialising the dense section's child dims.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("dense_mf_width", m_mf_width)), "Failed to serialise operator node payload.  Error when serialising the dense section's mean field width.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("dense_raw", m_raw_coefficients)), "Failed to serialise operator node payload.  Error when serialising the dense section's raw coefficients.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("dense_time_dependent", m_time_dependent)), "Failed to serialise operator node payload.  Error when serialising whether the dense section is time dependent.");
        }

        template <typename archive>
        void serialize(archive &ar)
        {
            CALL_AND_RETHROW(serialize_fields(ar));
        }
#endif

    protected:
        // The (prod m_child_ranks) x width block of combination weights.
        matrix_type m_coefficients;
        // Per child mode, the number of single particle operators the grid spans.
        std::vector<size_t> m_child_ranks;
        // The same block as (possibly time dependent) coefficient expressions.
        std::vector<coefficient_expression> m_raw_coefficients;
        bool m_time_dependent = false;
        // Number of dense mean field indices exposed to the parent.
        size_t m_mf_width = 0;
    };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_OPERATORS_DENSE_SECTION_HPP_

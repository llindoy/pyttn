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

#ifndef PYTTN_TTNS_LIB_OPERATORS_MULTISET_SOP_OPERATOR_HPP_
#define PYTTN_TTNS_LIB_OPERATORS_MULTISET_SOP_OPERATOR_HPP_

#include <linalg/linalg.hpp>

#include <memory>
#include <list>
#include <vector>
#include <algorithm>
#include <map>

#include <linalg/linalg.hpp>
#include "site_operators/site_operator.hpp"
#include "../sop/system_information.hpp"
#include "../sop/autoSOP.hpp"
#include "../sop/operator_dictionaries/operator_dictionary.hpp"
#include "../ttn/ttn.hpp"
#include "../sop/coeff_type.hpp"

#include "../sop/multiset_SOP.hpp"
#include "sop_operator.hpp"
#include <common/work_dispatcher.hpp>
#include <common/zip.hpp>

#ifdef CEREAL_LIBRARY_FOUND
#include <cereal/types/vector.hpp>
#endif

namespace ttns
{

    template <typename T, typename backend = linalg::blas_backend>
    using multiset_sttn_node_data = std::vector<std::vector<sttn_node_data<T, backend>>>;

    namespace node_data_traits
    {
        // clear traits for the operator node data object
        template <typename T, typename backend>
        struct clear_traits<multiset_sttn_node_data<T, backend>>
        {
            void operator()(multiset_sttn_node_data<T, backend> &t)
            {
                for (auto &i : t)
                {
                    for (auto &j : i)
                    {
                        j.clear();
                    }
                    i.clear();
                }
                CALL_AND_RETHROW(t.clear());
            }
        };

        // assignment traits for the tensor and matrix objects
        template <typename T, typename backend>
        struct assignment_traits<multiset_sttn_node_data<T, backend>, multiset_sttn_node_data<T, backend>>
        {
            using is_applicable = std::true_type;
            inline void operator()(multiset_sttn_node_data<T, backend> &o, const multiset_sttn_node_data<T, backend> &i) { CALL_AND_RETHROW(o = i); }
        };
    } // namespace node_data_traits

    // a generic sum of product operator object.  This stores all of the operator and indexing required for the evaluation of the sop on a TTN state but
    // doesn't store the buffers needed to perform the required contractions
    template <typename T, typename backend = linalg::blas_backend>
    class multiset_sop_operator
    {
    public:
        using size_type = typename linalg::traits<backend>::size_type;

        using op_type = ops::primitive<T, backend>;
        using element_type = site_operator<T, backend>;

        using tree_type = tree<multiset_sttn_node_data<T, backend>>;
        using node_type = typename tree_type::node_type;

        using mode_terms_type = std::vector<element_type>;
        using real_type = typename linalg::get_real_type<T>::type;

        using ttn_type = ms_ttn<T, backend>;

        using single_set_container = std::vector<mode_terms_type>;

        using container_type = std::vector<std::vector<single_set_container>>;

        using iterator = typename container_type::iterator;
        using const_iterator = typename container_type::const_iterator;
        using reverse_iterator = typename container_type::reverse_iterator;
        using const_reverse_iterator = typename container_type::const_reverse_iterator;

        using site_ops_type = typename autoSOP<T>::site_ops_type;

    protected:
        std::vector<std::vector<literal::coeff<T>>> _m_Eshift;
        std::vector<std::vector<T>> m_Eshift;
        std::vector<std::vector<bool>> m_time_dependent_operators_set;
        std::vector<std::vector<bool>> m_time_dependent_coefficients_set;
        bool m_time_dependent = false;
        tree_type m_contraction_info;
        container_type m_mode_operators;
        std::vector<size_type> m_mode_dimension;
        std::vector<std::vector<size_t>> m_indices;
        size_t m_nset;

        bool m_time_dependent_operators = false;
        bool m_time_dependent_coefficients = false;

    public:
        multiset_sop_operator() {}
        multiset_sop_operator(const multiset_sop_operator &o) = default;
        multiset_sop_operator(multiset_sop_operator &&o) = default;
        multiset_sop_operator(multiset_SOP<T> &sop, const ttn_type &A, const system_modes &sys, bool compress = true, bool exploit_identity = true, bool use_sparse = true, size_type nthreads = 1)
        {
            CALL_AND_HANDLE(initialise(sop, A, sys, compress, exploit_identity, use_sparse, nthreads), "Failed to construct sop operator.");
        }
        multiset_sop_operator(multiset_SOP<T> &sop, const ttn_type &A, const system_modes &sys, const operator_dictionary<T, backend> &opdict, bool compress = true, bool exploit_identity = true, bool use_sparse = true, size_type nthreads = 1)
        {
            CALL_AND_HANDLE(initialise(sop, A, sys, opdict, compress, exploit_identity, use_sparse, nthreads), "Failed to construct sop operator.");
        }
        multiset_sop_operator(size_type nset, const std::vector<std::vector<sop_operator<T, backend>>> &blocks)
        {
            ASSERT(blocks.size() == nset, "Failed to construct multiset sop operator from blocks.  The block matrix does not have nset rows.");
            m_nset = nset;

            CALL_AND_HANDLE(m_contraction_info.construct_topology(blocks[0][0].contraction_info()), "Failed to construct topology of multiset_sop_operator.");
            for (auto &cinf : m_contraction_info)
            {
                cinf().resize(m_nset);
            }

            m_mode_operators.resize(m_nset);
            _m_Eshift.resize(m_nset);
            m_Eshift.resize(m_nset);
            m_indices.resize(m_nset);
            m_time_dependent_coefficients_set.resize(m_nset);
            m_time_dependent_operators_set.resize(m_nset);

            for (size_type i = 0; i < nset; ++i)
            {
                ASSERT(blocks[i].size() == nset, "Failed to construct multiset sop operator from blocks.  The block matrix is not square.");
                for (size_type j = 0; j < nset; ++j)
                {
                    const auto &block = blocks[i][j];
                    m_indices[i].push_back(j);

                    for (auto z : common::zip(m_contraction_info, block.contraction_info()))
                    {
                        auto &cinf = std::get<0>(z);
                        auto &bcinf = std::get<1>(z);
                        ASSERT(cinf.id() == bcinf.id() && cinf.is_leaf() == bcinf.is_leaf() && cinf.size() == bcinf.size(),
                               "Failed to construct multiset sop operator from blocks.  The block operator tree topologies do not match.");

                        sttn_node_data<T, backend> temp;

                        size_type bdw = bcinf().dense_width();
                        if (bdw > 0)
                        {
                            if (bcinf().dense_raw().empty())
                            {
                                temp.set_dense(bcinf().dense_tensor(), bcinf().dense_child_dims());
                            }
                            else
                            {
                                temp.set_dense(bcinf().dense_raw(), bcinf().dense_child_dims(), bdw);
                            }
                        }
                        temp.set_dense_mf_width(bcinf().dense_mf_width());

                        std::vector<operator_contraction_info<T>> terms;
                        terms.reserve(bcinf().nterms() - bdw);
                        for (size_type t = bdw; t < bcinf().nterms(); ++t)
                        {
                            terms.push_back(bcinf().term(t));
                        }
                        temp.set_contraction_info(terms);
                        temp.row() = i;
                        temp.col() = j;
                        cinf()[i].push_back(std::move(temp));
                    }
                    m_mode_operators[i].push_back(block.mode_operators());
                    _m_Eshift[i].push_back(literal::coeff<T>(block.Eshift()));
                    m_Eshift[i].push_back(block.Eshift());
                    m_time_dependent_coefficients_set[i].push_back(false);
                    m_time_dependent_operators_set[i].push_back(false);
                }
            }
            setup_time_dependence();
            update_coefficients(real_type(0.0), true);
        }

        multiset_sop_operator &operator=(const multiset_sop_operator &o) = default;
        multiset_sop_operator &operator=(multiset_sop_operator &&o) = default;

        // resize this objec4 from a tree structure, a SOP object, a system info class and an optional operator dictionary.
        // This implementation does not support composite modes currently.  To do add mode combination
        void initialise(multiset_SOP<T> &sop, const ttn_type &A, const system_modes &sys, bool compress = true, bool exploit_identity = true, bool use_sparse = true, size_type nthreads = 1, SOP<T> *common_diagonal = nullptr)
        {
            multiset_sop_operator result;
            CALL_AND_HANDLE(result.initialise_impl(sop, A, sys, nullptr, compress, exploit_identity, use_sparse, nthreads, common_diagonal), "Failed to initialise sop operator.");
            *this = std::move(result);
        }

        void initialise(multiset_SOP<T> &sop, const ttn_type &A, const system_modes &sys, const operator_dictionary<T, backend> &opdict, bool compress = true, bool exploit_identity = true, bool use_sparse = true, size_type nthreads = 1, SOP<T> *common_diagonal = nullptr)
        {
            multiset_sop_operator result;
            CALL_AND_HANDLE(result.initialise_impl(sop, A, sys, &opdict, compress, exploit_identity, use_sparse, nthreads, common_diagonal), "Failed to initialise sop operator.");
            *this = std::move(result);
        }

        void clear()
        {
            m_contraction_info.clear();
            m_mode_operators.clear();
            m_mode_dimension.clear();
            _m_Eshift.clear();
            m_Eshift.clear();
        }

        const tree_type &contraction_info() const { return m_contraction_info; }

        container_type &mode_operators() { return m_mode_operators; }
        const container_type &mode_operators() const { return m_mode_operators; }

        template <typename RT>
        void update(size_type nu, RT t, RT dt)
        {
            for (auto &m1 : m_mode_operators)
            {
                for (auto &m2 : m1)
                {
                    for (size_t term = 0; term < m2[nu].size(); ++term)
                    {
                        m2[nu][term].update(t, dt);
                    }
                }
            }
            update_coefficients(t, false);
        }

        const single_set_container &mode_operators(size_t i, size_t j) const
        {
            ASSERT(i < m_nset, "Index out of bounds.");
            ASSERT(j < m_indices[i].size(), "Index out of bounds.");
            return m_mode_operators[i][j];
        }

        void update_coefficients(real_type t, bool force_update = true)
        {
            for (size_t i = 0; i < m_nset; ++i)
            {
                for (size_t j = 0; j < _m_Eshift[i].size(); ++j)
                {
                    if (m_time_dependent_coefficients_set[i][j] || force_update)
                    {
                        if (_m_Eshift[i][j].is_time_dependent() || force_update)
                        {
                            m_Eshift[i][j] = _m_Eshift[i][j](t);
                        }

                        for (auto &n : m_contraction_info)
                        {
                            n()[i][j].update_coefficients(t, force_update);
                        }
                    }
                }
            }
        }

        bool is_scalar(size_t i, size_t j) const
        {
            ASSERT(i < m_nset, "Index out of bounds.");
            ASSERT(j < m_indices[i].size(), "Index out of bounds.");
            return m_contraction_info.root()()[i][j].nterms() == 0;
        }

        literal::coeff<T> &Eshift(size_t i, size_t j)
        {
            ASSERT(i < m_nset, "Index out of bounds.");
            ASSERT(j < m_indices[i].size(), "Index out of bounds.");
            return _m_Eshift[i][j];
        }

        const T &Eshift_val(size_t i, size_t j) const
        {
            ASSERT(i < m_nset, "Index out of bounds.");
            ASSERT(j < m_indices[i].size(), "Index out of bounds.");
            return m_Eshift[i][j];
        }

        const T &Eshift(size_t i, size_t j) const
        {
            ASSERT(i < m_nset, "Index out of bounds.");
            ASSERT(j < m_indices[i].size(), "Index out of bounds.");
            return m_Eshift[i][j];
        }

        void set_Eshift(size_t i, size_t j, const T& v)
        { 
            ASSERT(i < m_nset, "Index out of bounds.");
            ASSERT(j < m_indices[i].size(), "Index out of bounds.");
            _m_Eshift[i][j] = literal::coeff<T>(v);
            m_Eshift[i][j] = _m_Eshift[i][j](0.0); 
        }

        void set_Eshift(size_t i, size_t j, const literal::coeff<T>& v)
        { 
            ASSERT(i < m_nset, "Index out of bounds.");
            ASSERT(j < m_indices[i].size(), "Index out of bounds.");
            _m_Eshift[i][j] = v;
            m_Eshift[i][j] = _m_Eshift[i][j](0.0); 
        }

        size_t nrow(size_t i) const
        {
            ASSERT(i < m_nset, "Index out of bounds.");
            return m_indices[i].size();
        }
        size_t column_index(size_t i, size_t j) const
        {
            ASSERT(i < m_nset, "Index out of bounds.");
            ASSERT(j < m_indices[i].size(), "Index out of bounds.");
            return m_indices[i][j];
        }

        std::vector<std::vector<size_t>> set_coupling_adjacency() const
        {
            std::vector<std::vector<size_t>> adjacency(m_nset);
            for (size_t i = 0; i < m_nset; ++i)
            {
                for (size_t ci = 0; ci < m_indices[i].size(); ++ci)
                {
                    const size_t j = m_indices[i][ci];
                    if (j == i)
                    {
                        continue;
                    }
                    if (!is_scalar(i, ci) || m_Eshift[i][ci] != T(0))
                    {
                        adjacency[i].push_back(j);
                    }
                }
            }
            return adjacency;
        }

        sop_operator<T, backend> block(size_type row, size_type ci) const
        {
            ASSERT(row < m_nset, "Index out of bounds.");
            ASSERT(ci < m_indices[row].size(), "Index out of bounds.");
            typename sop_operator<T, backend>::tree_type cinf;
            CALL_AND_HANDLE(cinf.construct_topology(m_contraction_info), "Failed to construct block topology.");
            for (auto z : common::zip(cinf, m_contraction_info))
            {
                std::get<0>(z)() = std::get<1>(z)()[row][ci];
            }
            return sop_operator<T, backend>(std::move(cinf), m_mode_operators[row][ci], m_Eshift[row][ci]);
        }

        void set_block(size_type row, size_type ci, const sop_operator<T, backend> &op)
        {
            ASSERT(row < m_nset, "Index out of bounds.");
            ASSERT(ci < m_indices[row].size(), "Index out of bounds.");
            ASSERT(op.contraction_info().size() == m_contraction_info.size(), "Failed to set multiset sop operator block.  The operator tree topologies do not match.");
            size_type col = m_indices[row][ci];
            for (auto z : common::zip(m_contraction_info, op.contraction_info()))
            {
                auto &cinf = std::get<0>(z);
                const auto &bcinf = std::get<1>(z);
                ASSERT(cinf.id() == bcinf.id() && cinf.is_leaf() == bcinf.is_leaf() && cinf.size() == bcinf.size(),
                       "Failed to set multiset sop operator block.  The operator tree topologies do not match.");
                cinf()[row][ci] = bcinf();
                cinf()[row][ci].row() = row;
                cinf()[row][ci].col() = col;
            }
            m_mode_operators[row][ci] = op.mode_operators();
            _m_Eshift[row][ci] = literal::coeff<T>(op.Eshift());
            m_Eshift[row][ci] = op.Eshift();
            setup_time_dependence();
            update_coefficients(real_type(0.0), true);
        }

        size_type nmodes() const { return m_mode_operators.size(); }

        iterator begin() { return iterator(m_mode_operators.begin()); }
        iterator end() { return iterator(m_mode_operators.end()); }
        const_iterator begin() const { return const_iterator(m_mode_operators.begin()); }
        const_iterator end() const { return const_iterator(m_mode_operators.end()); }

        reverse_iterator rbegin() { return reverse_iterator(m_mode_operators.rbegin()); }
        reverse_iterator rend() { return reverse_iterator(m_mode_operators.rend()); }
        const_reverse_iterator rbegin() const { return const_reverse_iterator(m_mode_operators.rbegin()); }
        const_reverse_iterator rend() const { return const_reverse_iterator(m_mode_operators.rend()); }

        size_type nset() const { return m_nset; }

        bool is_time_dependent(size_t i, size_t j) const
        {
            ASSERT(i < m_nset, "Index out of bounds.");
            ASSERT(j < m_indices[i].size(), "Index out of bounds.");
            return m_time_dependent_coefficients_set[i][j] || m_time_dependent_operators_set[i][j];
        }

        bool has_time_dependent_coefficients(size_t i, size_t j) const
        {
            ASSERT(i < m_nset, "Index out of bounds.");
            ASSERT(j < m_indices[i].size(), "Index out of bounds.");
            return m_time_dependent_coefficients_set[i][j];
        }

        bool has_time_dependent_operators(size_t i, size_t j) const
        {
            ASSERT(i < m_nset, "Index out of bounds.");
            ASSERT(j < m_indices[i].size(), "Index out of bounds.");
            return m_time_dependent_operators_set[i][j];
        }

        bool is_time_dependent() const { return m_time_dependent_coefficients || m_time_dependent_operators; }
        bool has_time_dependent_coefficients() const { return m_time_dependent_coefficients; }
        bool has_time_dependent_operators() const { return m_time_dependent_operators; }

    protected:
        void setup_time_dependence()
        {
            // iterate through the coefficient tree and set the node to be time dependent if either its coefficients are time dependent
            // or it is a parent of a time dependent node
            for (auto it = m_contraction_info.rbegin(); it != m_contraction_info.rend(); ++it)
            {
                auto &n = *it;
                auto &_cinf = n();

                for (size_t si = 0; si < m_nset; ++si)
                {
                    for (size_t sj = 0; sj < m_indices[si].size(); ++sj)
                    {
                        auto &cinf = _cinf[si][sj];

                        if (cinf.is_dense_time_dependent())
                        {
                            m_time_dependent_operators_set[si][sj] = true;
                            m_time_dependent_operators = true;
                            m_time_dependent_coefficients_set[si][sj] = true;
                            m_time_dependent_coefficients = true;
                        }
                        if (n.is_leaf())
                        {
                            for (size_type ind = cinf.dense_width(); ind < cinf.nterms(); ++ind)
                            {
                                bool time_dependent = false;
                                for (size_type i = 0; i < cinf[ind].nspf_terms(); ++i)
                                {
                                    if (cinf[ind].time_dependent_spf_coeff(i))
                                    {
                                        time_dependent = true;
                                        m_time_dependent_operators_set[si][sj] = true;
                                        m_time_dependent_operators = true;
                                        m_time_dependent_coefficients_set[si][sj] = true;
                                        m_time_dependent_coefficients = true;
                                    }
                                }

                                if (cinf[ind].time_dependent_coeff())
                                {
                                    m_time_dependent_coefficients_set[si][sj] = true;
                                    m_time_dependent_coefficients = true;
                                }
                                if (!m_time_dependent_coefficients)
                                {
                                    for (size_type i = 0; i < cinf[ind].nmf_terms(); ++i)
                                    {
                                        if (cinf[ind].time_dependent_mf_coeff(i))
                                        {
                                            m_time_dependent_coefficients = true;
                                            m_time_dependent_coefficients_set[si][sj] = true;
                                        }
                                    }
                                }

                                cinf[ind].set_is_time_dependent(time_dependent);
                            }
                        }
                        else
                        {
                            for (size_type ind = cinf.dense_width(); ind < cinf.nterms(); ++ind)
                            {
                                bool time_dependent = false;
                                for (size_type i = 0; i < cinf[ind].nspf_terms(); ++i)
                                {
                                    // check its accumulation coefficients
                                    if (cinf[ind].time_dependent_spf_coeff(i))
                                    {
                                        time_dependent = true;
                                        m_time_dependent_operators_set[si][sj] = true;
                                        m_time_dependent_operators = true;
                                        m_time_dependent_coefficients_set[si][sj] = true;
                                        m_time_dependent_coefficients = true;
                                    }

                                    // check the children spfs
                                    const auto &spinds = cinf[ind].spf_indexing()[i];
                                    for (size_type ni = 0; ni < spinds.size(); ++ni)
                                    {
                                        size_type nu = spinds[ni][0];
                                        size_type cri = spinds[ni][1];
                                        if (n[nu]()[si][sj][cri].is_time_dependent())
                                        {
                                            time_dependent = true;
                                            m_time_dependent_operators_set[si][sj] = true;
                                            m_time_dependent_operators = true;
                                            m_time_dependent_coefficients_set[si][sj] = true;
                                            m_time_dependent_coefficients = true;
                                        }
                                    }
                                }

                                if (cinf[ind].time_dependent_coeff())
                                {
                                    m_time_dependent_coefficients_set[si][sj] = true;
                                    m_time_dependent_coefficients = true;
                                }
                                if (!m_time_dependent_coefficients)
                                {
                                    for (size_type i = 0; i < cinf[ind].nmf_terms(); ++i)
                                    {
                                        if (cinf[ind].time_dependent_mf_coeff(i))
                                        {
                                            m_time_dependent_coefficients = true;
                                            m_time_dependent_coefficients_set[si][sj] = true;
                                        }
                                    }
                                }
                                cinf[ind].set_is_time_dependent(time_dependent);
                            }
                        }
                    }
                }
            }
            for (size_t i = 0; i < m_nset; ++i)
            {
                for (size_t j = 0; j < m_indices[i].size(); ++j)
                {
                    if (_m_Eshift[i][j].is_time_dependent())
                    {
                        m_time_dependent_coefficients_set[i][j] = true;
                        m_time_dependent_coefficients = true;
                    }
                }
            }
        }

        void initialise_impl(multiset_SOP<T> &sop, const ttn_type &A, const system_modes &sys,
                             const operator_dictionary<T, backend> *opdict, bool compress,
                             bool exploit_identity, bool use_sparse, size_type nthreads,
                             SOP<T> *common_diagonal = nullptr)
        {
            m_nset = sop.nset();
            ASSERT(sys.nmodes() == A.nleaves(), "Failed to construct sop operator.  The ttn object and sys object do not have compatible numbers of modes.");
            if (opdict != nullptr)
            {
                ASSERT(opdict->nmodes() == sys.nmodes(), "Failed to construct sop operator.  opdict does not have a compatible dimension.");
            }

            CALL_AND_HANDLE(m_contraction_info.construct_topology(A), "Failed to construct topology of multiset_sop_operator.");
            for (auto &cinf : m_contraction_info)
            {
                cinf().resize(m_nset);
            }

            m_mode_operators.resize(m_nset);
            _m_Eshift.resize(m_nset);
            m_Eshift.resize(m_nset);
            m_indices.resize(m_nset);
            m_time_dependent_coefficients_set.resize(m_nset);
            m_time_dependent_operators_set.resize(m_nset);

            struct work_item
            {
                size_t i = 0;
                size_t j = 0;
                SOP<T> *sop = nullptr;
                site_ops_type site_ops;
                single_set_container mode_operators;
                std::vector<sttn_node_data<T, backend>> contraction_info;
            };

            std::vector<work_item> work;
            work.reserve(sop.nterms());
            for (auto &data : sop)
            {
                work_item item;
                item.i = std::get<0>(data.first);
                item.j = std::get<1>(data.first);
                item.sop = &data.second;
                work.emplace_back(std::move(item));
            }

            dispatch_work_items<linalg::blas_backend>(work.size(), nthreads, 0,
                [&](size_type ordinal, size_type)
                {
                    auto &item = work[ordinal];
                    setup_indexing_tree(*item.sop, item.i, item.j, A, sys, compress, exploit_identity,
                                        item.site_ops, item.contraction_info);
                    using sop_op_type = sop_operator<T, backend>;
                    if (opdict == nullptr)
                    {
                        CALL_AND_RETHROW(sop_op_type::set_primitive_operators(item.mode_operators, sys, item.site_ops, use_sparse));
                    }
                    else
                    {
                        CALL_AND_RETHROW(sop_op_type::set_primitive_operators(item.mode_operators, sys, *opdict, item.site_ops, use_sparse));
                    }
                });

            // Merge strictly in the original multiset_SOP map order.  This
            // preserves per-row j/index ordering and duplicate behavior.
            for (const auto &item : work)
            {
                m_indices[item.i].push_back(item.j);
                size_type node_index = 0;
                for (auto &cinf : m_contraction_info)
                {
                    ASSERT(node_index < item.contraction_info.size(), "Missing multiset contraction-info result.");
                    cinf()[item.i].push_back(item.contraction_info[node_index]);
                    ++node_index;
                }
                ASSERT(node_index == item.contraction_info.size(), "Unexpected multiset contraction-info result.");
                m_mode_operators[item.i].push_back(item.mode_operators);
                _m_Eshift[item.i].push_back(item.sop->Eshift());
                m_Eshift[item.i].push_back(T(0.0));
                m_time_dependent_coefficients_set[item.i].push_back(false);
                m_time_dependent_operators_set[item.i].push_back(false);
            }

            if (common_diagonal == nullptr && sop.has_set_identity())
            {
                common_diagonal = &sop.set_identity_component();
            }
            if (common_diagonal != nullptr)
            {
                site_ops_type common_site_ops;
                single_set_container common_ops;
                std::vector<sttn_node_data<T, backend>> common_cinf;
                CALL_AND_HANDLE(setup_indexing_tree(*common_diagonal, 0, 0, A, sys, compress, exploit_identity, common_site_ops, common_cinf),
                                "Failed to compile the common-diagonal SOP.");
                using sop_op_type = sop_operator<T, backend>;
                if (opdict == nullptr)
                {
                    CALL_AND_HANDLE(sop_op_type::set_primitive_operators(common_ops, sys, common_site_ops, use_sparse), "Failed to bind primitive operators for the common-diagonal SOP.");
                }
                else
                {
                    CALL_AND_HANDLE(sop_op_type::set_primitive_operators(common_ops, sys, *opdict, common_site_ops, use_sparse), "Failed to bind primitive operators for the common-diagonal SOP.");
                }

                
                for (const auto &nd : common_cinf)
                {
                    ASSERT(!nd.payload_time_dependent(), "Failed to construct multiset sop operator.  The common-diagonal SOP must not contain time-dependent coefficients.");
                }

                for (size_t alpha = 0; alpha < m_nset; ++alpha)
                {
                    m_indices[alpha].push_back(alpha);
                    size_type node_index = 0;
                    for (auto &cinf : m_contraction_info)
                    {
                        sttn_node_data<T, backend> entry;
                        entry.share_payload_from(common_cinf[node_index]);
                        entry.row() = alpha;
                        entry.col() = alpha;
                        cinf()[alpha].push_back(std::move(entry));
                        ++node_index;
                    }
                    // site_operator elements are shared_ptr-backed, so these per-set container copies alias the primitive operators
                    m_mode_operators[alpha].push_back(common_ops);
                    _m_Eshift[alpha].push_back(common_diagonal->Eshift());
                    m_Eshift[alpha].push_back(T(0.0));
                    m_time_dependent_coefficients_set[alpha].push_back(false);
                    m_time_dependent_operators_set[alpha].push_back(false);
                }
            }

            setup_time_dependence();
            update_coefficients(real_type(0.0), true);
        }

        void setup_indexing_tree(SOP<T> &sop, size_t i, size_t j, const ttn_type &A, const system_modes &sysinf, bool compress, bool exploit_identity, site_ops_type &site_ops, std::vector<sttn_node_data<T, backend>> &result)
        {
            const auto &mode_indices = sysinf.mode_indices();
            ASSERT(mode_indices.size() == A.nleaves(), "Failed to setup indexing tree.  Invalid mode_indices array.");
            for (size_t ii = 0; ii < mode_indices.size(); ++ii)
            {
                ASSERT(mode_indices[ii] < mode_indices.size(), "Failed to setup indexing tree. Invalid mode index.");
            }
            std::set<size_t> inds(mode_indices.begin(), mode_indices.end());
            ASSERT(inds.size() == mode_indices.size(), "Failed to setup indexing tree. Repeated mode index.");
            tree<auto_sop::node_op_info<T>> bp;

            CALL_AND_HANDLE(autoSOP<T>::construct(sop, A, sysinf, bp, site_ops, compress), "Failed to construct spo_operator.  Failed to convert SOP to indexing tree.");

            // now iterate through all nodes in the node_op_info object created by the autoSOP class and the contraction info object
            for (auto z : common::zip(bp, m_contraction_info))
            {
                const auto &h = std::get<0>(z);
                std::vector<operator_contraction_info<T>> contraction_info;
                // and set the contraction info from the autoSOP data
                h.get_contraction_info(contraction_info, exploit_identity);

                sttn_node_data<T, backend> temp;
                temp.set_contraction_info(contraction_info);
                temp.row() = i;
                temp.col() = j;
                result.push_back(std::move(temp));
            }
            bp.clear();
        }

#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void serialize(archive &ar)
        {
            CALL_AND_HANDLE(ar(cereal::make_nvp("Eshift", _m_Eshift)), "Failed to serialise multiset_sop_operator object.  Error when serialising Eshift");
            CALL_AND_HANDLE(ar(cereal::make_nvp("Eshiftv", m_Eshift)), "Failed to serialise multiset_sop_operator object.  Error when serialising Eshift value");
            CALL_AND_HANDLE(ar(cereal::make_nvp("time_dependent_operators_set", m_time_dependent_operators_set)), "Failed to serialise multiset_sop_operator object.  Error when serialising whether time-dependent operators have been set");
            CALL_AND_HANDLE(ar(cereal::make_nvp("time_dependent_coefficients_set", m_time_dependent_coefficients_set)), "Failed to serialise multiset_sop_operator object.  Error when serialising whether time-dependent coefficients have been set");
            CALL_AND_HANDLE(ar(cereal::make_nvp("time_dependent", m_time_dependent)), "Failed to serialise multiset_sop_operator object.  Error when serialising whether the object is time-dependent");
            CALL_AND_HANDLE(ar(cereal::make_nvp("contraction_info", m_contraction_info)), "Failed to serialise multiset_sop_operator object.  Error when serialising the contraction info");
            CALL_AND_HANDLE(ar(cereal::make_nvp("mode_operators", m_mode_operators)), "Failed to serialise multiset_sop_operator object.  Error when serialising the mode operators");
            CALL_AND_HANDLE(ar(cereal::make_nvp("mode_dimension", m_mode_dimension)), "Failed to serialise multiset_sop_operator object.  Error when serialising the mode dimension info");
            CALL_AND_HANDLE(ar(cereal::make_nvp("indices", m_indices)), "Failed to serialise multiset_sop_operator object.  Error when serialising the mode indices info");
            CALL_AND_HANDLE(ar(cereal::make_nvp("nset", m_nset)), "Failed to serialise multiset_sop_operator object.  Error when serialising the nubmer of set variables");
            CALL_AND_HANDLE(ar(cereal::make_nvp("time_dependent_operators", m_time_dependent_operators)), "Failed to serialise multiset_sop_operator object.  Error when serialising whether or not the object has time-dependent operators");
            CALL_AND_HANDLE(ar(cereal::make_nvp("time_dependent_coefficient", m_time_dependent_coefficients)), "Failed to serialise multiset_sop_operator object.  Error when serialising whether or not the object has time-dependent coefficients");
        }

#endif
    }; // class multiset_sop_operator

} // namespace ttns

#endif // PYTTN_TTNS_LIB_OPERATORS_MULTISET_SOP_OPERATOR_HPP_

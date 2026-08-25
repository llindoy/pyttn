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

#ifndef PYTTN_TTNS_LIB_OPERATORS_SOP_OPERATOR_HPP_
#define PYTTN_TTNS_LIB_OPERATORS_SOP_OPERATOR_HPP_

#include <linalg/linalg.hpp>
#include <common/zip.hpp>

#include <memory>
#include <list>
#include <vector>
#include <algorithm>
#include <map>
#include <type_traits>

#include <linalg/linalg.hpp>
#include "../sop/system_information.hpp"
#include "site_operators/site_operator.hpp"
#include "../sop/SOP.hpp"
#include "../sop/autoSOP.hpp"
#include "../sop/coeff_type.hpp"
#include "../sop/operator_dictionaries/operator_dictionary.hpp"

#ifdef CEREAL_LIBRARY_FOUND
#include <cereal/types/vector.hpp>
#endif

namespace ttns
{

    template <typename T, typename backend = linalg::blas_backend>
    class sttn_node_data
    {
    public:
        using real_type = typename linalg::get_real_type<T>::type;
        using elem_type = operator_contraction_info<T>;

        template <typename Y, typename V>
        friend class operator_container;

    protected:
        struct payload
        {
            std::vector<operator_contraction_info<T>> terms;

            // Dense section 
            linalg::matrix<T, backend> dense;
            std::vector<size_t> dense_child_dims;

            // (possibly time-dependent) coefficient expressions 
            std::vector<literal::coeff<T>> dense_raw;
            bool dense_time_dependent = false;
            size_t dense_mf_width = 0;

#ifdef CEREAL_LIBRARY_FOUND
            template <typename archive>
            void serialize(archive &ar)
            {
                CALL_AND_HANDLE(ar(cereal::make_nvp("terms", terms)), "Failed to serialise operator node payload.  Error when serialising the terms.");
                CALL_AND_HANDLE(ar(cereal::make_nvp("dense", dense)), "Failed to serialise operator node payload.  Error when serialising the dense section.");
                CALL_AND_HANDLE(ar(cereal::make_nvp("dense_child_dims", dense_child_dims)), "Failed to serialise operator node payload.  Error when serialising the dense section's child dims.");
                CALL_AND_HANDLE(ar(cereal::make_nvp("dense_mf_width", dense_mf_width)), "Failed to serialise operator node payload.  Error when serialising the dense section's mean field width.");
                CALL_AND_HANDLE(ar(cereal::make_nvp("dense_raw", dense_raw)), "Failed to serialise operator node payload.  Error when serialising the dense section's raw coefficients.");
                CALL_AND_HANDLE(ar(cereal::make_nvp("dense_time_dependent", dense_time_dependent)), "Failed to serialise operator node payload.  Error when serialising whether the dense section is time dependent.");
            }
#endif
        };

        std::shared_ptr<payload> m_p;
        size_t m_i_index = 0;
        size_t m_j_index = 0;

        static const payload &empty_payload()
        {
            static const payload e{};
            return e;
        }

        // read access: never allocates, never detaches
        const payload &rp() const { return m_p ? *m_p : empty_payload(); }

        // write access: allocate on first use; detach (clone) when aliased
        payload &wp()
        {
            if (!m_p)
            {
                m_p = std::make_shared<payload>();
            }
            else if (m_p.use_count() > 1)
            {
                m_p = std::make_shared<payload>(*m_p);
            }
            return *m_p;
        }

    public:
        sttn_node_data() {}

        sttn_node_data(const sttn_node_data &o) = default;
        sttn_node_data(sttn_node_data &&o) = default;
        sttn_node_data &operator=(const sttn_node_data &o) = default;
        sttn_node_data &operator=(sttn_node_data &&o) = default;

        void share_payload_from(const sttn_node_data &o) { m_p = o.m_p; }

        bool payload_shared() const { return bool(m_p) && m_p.use_count() > 1; }

        bool payload_time_dependent() const
        {
            const payload &p = rp();
            if (p.dense_time_dependent)
            {
                return true;
            }
            for (const auto &t : p.terms)
            {
                if (t.is_time_dependent())
                {
                    return true;
                }
            }
            return false;
        }

        void set_contraction_info(const std::vector<operator_contraction_info<T>> &o)
        {
            auto &p = wp();
            p.terms.clear();
            p.terms.resize(o.size());
            for (size_t i = 0; i < o.size(); ++i)
            {
                p.terms[i] = o[i];
            }
        }

        void set_dense(const linalg::matrix<T, backend> &dense, const std::vector<size_t> &child_dense_dims)
        {
            size_t expected_rows = 1;
            for (auto d : child_dense_dims)
            {
                expected_rows *= d;
            }
            ASSERT(dense.shape(0) == expected_rows, "Failed to set dense section.  Row dimension is not the product of child_dense_dims.");
            auto &p = wp();
            p.dense = dense;
            p.dense_child_dims = child_dense_dims;
            p.dense_raw.clear();
            p.dense_time_dependent = false;
        }

        void set_dense(const std::vector<literal::coeff<T>> &raw, const std::vector<size_t> &child_dense_dims, size_t dense_width)
        {
            size_t expected_rows = 1;
            for (auto d : child_dense_dims)
            {
                expected_rows *= d;
            }
            ASSERT(raw.size() == expected_rows * dense_width, "Failed to set dense section.  Raw coefficient array size does not match prod(child_dense_dims) * dense_width.");
            auto &p = wp();
            p.dense_raw = raw;
            p.dense_child_dims = child_dense_dims;
            p.dense.resize(expected_rows, dense_width);
            p.dense_time_dependent = false;
            for (const auto &c : p.dense_raw)
            {
                if (c.is_time_dependent())
                {
                    p.dense_time_dependent = true;
                    break;
                }
            }
            update_dense_coefficients(p, real_type(0.0), true);
        }

        void clear_dense()
        {
            if (!m_p)
            {
                return;
            }
            auto &p = wp();
            p.dense.clear();
            p.dense_child_dims.clear();
            p.dense_raw.clear();
            p.dense_time_dependent = false;
            p.dense_mf_width = 0;
        }


        void set_dense_mf_width(size_t w) { wp().dense_mf_width = w; }

        ~sttn_node_data() {}

        void clear()
        {
            try
            {
                m_p.reset();
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to clear operator node object.");
            }
        }

        void update_coefficients(real_type t, bool force_update = true)
        {
            if (!m_p)
            {
                return;
            }
            if (m_p.use_count() > 1 && !payload_time_dependent())
            {
                return;
            }
            auto &p = wp();
            for (size_t i = 0; i < p.terms.size(); ++i)
            {
                p.terms[i].update_coefficients(t, force_update);
            }
            if (p.dense_time_dependent || force_update)
            {
                update_dense_coefficients(p, t, force_update);
            }
        }

        bool is_dense_time_dependent() const { return rp().dense_time_dependent; }

    protected:
        static void update_dense_coefficients(payload &p, real_type t, bool force_update)
        {
            if (p.dense_raw.empty())
            {
                return;
            }
            size_t nrows = p.dense.shape(0);
            size_t ncols = p.dense.shape(1);

            if constexpr (std::is_same<backend, linalg::blas_backend>::value)
            {
                for (size_t row = 0; row < nrows; ++row)
                {
                    for (size_t col = 0; col < ncols; ++col)
                    {
                        size_t idx = row * ncols + col;
                        if (p.dense_raw[idx].is_time_dependent() || force_update)
                        {
                            p.dense(row, col) = p.dense_raw[idx](t);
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
                // force_update; the block is small (dense_width columns) and this only runs
                // when the node actually carries time-dependent coefficients.
                linalg::matrix<T, linalg::blas_backend> staging(nrows, ncols);
                for (size_t row = 0; row < nrows; ++row)
                {
                    for (size_t col = 0; col < ncols; ++col)
                    {
                        staging(row, col) = p.dense_raw[row * ncols + col](t);
                    }
                }
                p.dense = staging;
            }
        }

    public:
        size_t dense_width() const
        {
            const payload &p = rp();
            return p.dense.size() == 0 ? 0 : p.dense.shape(1);
        }

        bool is_dense_index(size_t i) const { return i < dense_width(); }

        const linalg::matrix<T, backend> &dense_tensor() const { return rp().dense; }
        linalg::matrix<T, backend> &dense_tensor() { return wp().dense; }

        const std::vector<size_t> &dense_child_dims() const { return rp().dense_child_dims; }

        const std::vector<literal::coeff<T>> &dense_raw() const { return rp().dense_raw; }

        size_t nterms() const { return dense_width() + rp().terms.size(); }

        const elem_type &term(size_t i) const
        {
            ASSERT(!is_dense_index(i), "Index refers to the dense section - term() only accesses sparse terms.");
            size_t si = i - dense_width();
            const payload &p = rp();
            ASSERT(si < p.terms.size(), "Index out of bounds.");
            return p.terms[si];
        }

        elem_type &term(size_t i)
        {
            ASSERT(!is_dense_index(i), "Index refers to the dense section - term() only accesses sparse terms.");
            size_t si = i - dense_width();
            auto &p = wp();
            ASSERT(si < p.terms.size(), "Index out of bounds.");
            return p.terms[si];
        }

        const elem_type &operator[](size_t i) const { return term(i); }
        elem_type &operator[](size_t i) { return term(i); }

        size_t dense_mf_width() const { return rp().dense_mf_width; }

        T coeff_at(size_t i) const { return is_dense_index(i) ? T(1.0) : term(i).coeff(); }

        bool is_identity_spf_at(size_t i) const { return is_dense_index(i) ? false : term(i).is_identity_spf(); }

        bool is_identity_mf_at(size_t i) const
        {
            if (i < rp().dense_mf_width)
            {
                return false;
            }
            return is_dense_index(i) ? true : term(i).is_identity_mf();
        }

        // A dense index's time-dependence is tracked at the whole-block level.
        bool is_time_dependent_at(size_t i) const { return is_dense_index(i) ? is_dense_time_dependent() : term(i).is_time_dependent(); }

        const size_t &row() const { return m_i_index; }
        size_t &row() { return m_i_index; }

        const size_t &col() const { return m_j_index; }
        size_t &col() { return m_j_index; }

        size_t nnz() const
        {
            const payload &p = rp();
            size_t ret = dense_width() * (p.dense.size() == 0 ? 0 : p.dense.shape(0));
            for (const auto &t : p.terms)
            {
                ret += t.nspf_terms();
            }
            return ret;
        }

#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void serialize(archive &ar)
        {
            // shared payloads round-trip as aliases (cereal tracks shared_ptr
            // identity), preserving the memory collapse across save/load.
            CALL_AND_HANDLE(ar(cereal::make_nvp("payload", m_p)), "Failed to serialise operator node object.  Error when serialising the payload.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("i_index", m_i_index)), "Failed to serialise operator node object.  Error when serialising i index.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("j_index", m_j_index)), "Failed to serialise operator node object.  Error when serialising j index.");
        }
#endif

    }; // sop_node_data

    namespace node_data_traits
    {
        // clear traits for the operator node data object
        template <typename T, typename backend>
        struct clear_traits<sttn_node_data<T, backend>>
        {
            void operator()(sttn_node_data<T, backend> &t) { CALL_AND_RETHROW(t.clear()); }
        };

        // assignment traits for the tensor and matrix objects
        template <typename T, typename backend>
        struct assignment_traits<sttn_node_data<T, backend>, sttn_node_data<T, backend>>
        {
            using is_applicable = std::true_type;
            inline void operator()(sttn_node_data<T, backend> &o, const sttn_node_data<T, backend> &i) { CALL_AND_RETHROW(o = i); }
        };
    } // namespace node_data_traits

    // a generic sum of product operator object.  This stores all of the operator and indexing required for the evaluation of the sop on a TTN state but
    // doesn't store the buffers needed to perform the required contractions
    template <typename T, typename backend = linalg::blas_backend>
    class sop_operator
    {
    public:
        using size_type = typename linalg::traits<backend>::size_type;
        using real_type = typename linalg::get_real_type<T>::type;

        using op_type = ops::primitive<T, backend>;
        using element_type = site_operator<T, backend>;

        using tree_type = tree<sttn_node_data<T, backend>>;
        using node_type = typename tree_type::node_type;

        using mode_terms_type = std::vector<element_type>;

        using value_type = T;

        using ttn_type = ttn<T, backend>;

        using container_type = std::vector<mode_terms_type>;
        using iterator = typename container_type::iterator;
        using const_iterator = typename container_type::const_iterator;
        using reverse_iterator = typename container_type::reverse_iterator;
        using const_reverse_iterator = typename container_type::const_reverse_iterator;

        using site_ops_type = typename autoSOP<T>::site_ops_type;
        using hrank_info = std::map<std::pair<size_t, size_t>, size_t>;

    protected:
        tree_type m_contraction_info;
        container_type m_mode_operators;
        std::vector<size_type> m_mode_dimension;
        literal::coeff<T> _m_Eshift;
        T m_Eshift;
        bool m_time_dependent_operators = false;
        bool m_time_dependent_coefficients = false;

    public:
        sop_operator() : _m_Eshift(T(0.0)), m_Eshift(T(0.0)) {}
        sop_operator(const sop_operator &o) = default;
        sop_operator(sop_operator &&o) = default;
        sop_operator(SOP<T> &sop, const ttn_type &A, const system_modes &sys, bool compress = true, bool exploit_identity = true, bool use_sparse = true) : _m_Eshift(T(0.0)), m_Eshift(T(0.0))
        {
            CALL_AND_HANDLE(initialise(sop, A, sys, compress, exploit_identity, use_sparse), "Failed to construct sop operator.");
        }
        sop_operator(SOP<T> &sop, const ttn_type &A, const system_modes &sys, const operator_dictionary<T, backend> &opdict, bool compress = true, bool exploit_identity = true, bool use_sparse = true) : _m_Eshift(T(0.0)), m_Eshift(T(0.0))
        {
            CALL_AND_HANDLE(initialise(sop, A, sys, opdict, compress, exploit_identity, use_sparse), "Failed to construct sop operator.");
        }

        sop_operator(tree_type contraction_info, container_type mode_operators, T Eshift = T(0.0))
            : m_contraction_info(std::move(contraction_info)), m_mode_operators(std::move(mode_operators)), _m_Eshift(literal::coeff<T>(Eshift)), m_Eshift(Eshift)
        {
            setup_time_dependence();
            update_coefficients(real_type(0.0), true);
        }

        sop_operator &operator=(const sop_operator &o) = default;
        sop_operator &operator=(sop_operator &&o) = default;

        // resize this object from a tree structure, a SOP object, a system info class and an optional operator dictionary.
        // This implementation does not support composite modes currently.  To do add mode combination
        void initialise(SOP<T> &sop, const ttn_type &A, const system_modes &sys, bool compress = true, bool exploit_identity = true, bool use_sparse = true)
        {
            // first check that the system modes info object is suitable for the resize function that does not take a user defined
            // operator dictionary.  That is none of the system modes can be generic modes
            ASSERT(sys.nmodes() == A.nleaves(), "Failed to construct sop operator.  The ttn object and sys object do not have compatible numbers of modes.");

            // setup the autoSOP indexing object
            site_ops_type site_ops;
            setup_indexing_tree(sop, A, sys, compress, exploit_identity, site_ops);

            CALL_AND_RETHROW(set_primitive_operators(m_mode_operators, sys, site_ops, use_sparse));

            setup_time_dependence();
            _m_Eshift = sop.Eshift();
            update_coefficients(real_type(0.0), true);

            site_ops.clear();
            site_ops.shrink_to_fit();
        }

        void initialise(SOP<T> &sop, const ttn_type &A, const system_modes &sys, const operator_dictionary<T, backend> &opdict, bool compress = true, bool exploit_identity = true, bool use_sparse = true)
        {
            // first check that the system modes info object is suitable for the resize function that does not take a user defined
            // operator dictionary.  That is none of the system modes can be generic modes
            ASSERT(sys.nmodes() == A.nleaves(), "Failed to construct sop operator.  The ttn object and sys object do not have compatible numbers of modes.");
            ASSERT(opdict.nmodes() == sys.nprimitive_modes(), "Failed to construct sop operator.  opdict does not have a compatible dimension.");

            // setup the autoSOP indexing object
            site_ops_type site_ops;
            setup_indexing_tree(sop, A, sys, compress, exploit_identity, site_ops);

            CALL_AND_RETHROW(set_primitive_operators(m_mode_operators, sys, opdict, site_ops, use_sparse));

            setup_time_dependence();
            _m_Eshift = sop.Eshift();
            update_coefficients(real_type(0.0), true);

            site_ops.clear();
            site_ops.shrink_to_fit();
        }

        void clear()
        {
            m_contraction_info.clear();
            m_mode_operators.clear();
            m_mode_dimension.clear();
            _m_Eshift.clear();
        }

        const tree_type &contraction_info() const { return m_contraction_info; }

        bool is_scalar(size_t i, size_t c) const
        {
            ASSERT(i == 0 && c == 0, "Index out of bounds.");
            return m_contraction_info.root()().nterms() == 0;
        }

        bool is_scalar() const
        {
            return m_contraction_info.root()().nterms() == 0;
        }

        size_t nrow(size_t i) const
        {
            ASSERT(i == 0, "Index out of bounds.");
            return 1;
        }
        size_t column_index(size_t i, size_t j) const
        {
            ASSERT(i == 0 && j == 0, "Index out of bounds.");
            return 0;
        }

        const mode_terms_type &operators(size_type nu) const
        {
            return m_mode_operators[nu];
        }

        const mode_terms_type &operator[](size_type nu) const
        {
            return m_mode_operators[nu];
        }

        const mode_terms_type &operator()(size_type nu) const
        {
            return m_mode_operators[nu];
        }

        const element_type &operator()(size_type nu, size_type k) const
        {
            return m_mode_operators[nu][k];
        }

        template <typename RT>
        void update(size_type nu, RT t, RT dt)
        {
            for (size_t term = 0; term < m_mode_operators[nu].size(); ++term)
            {
                m_mode_operators[nu][term].update(t, dt);
            }
        }

        void bond_dimensions(hrank_info &binfo) const
        {
            for (const auto &a : m_contraction_info)
            {
                if (!a.is_root())
                {
                    binfo[std::make_pair(a.id(), a.parent().id())] = a().nterms();
                }
            }
        }

        container_type &mode_operators() { return m_mode_operators; }
        const container_type &mode_operators() const { return m_mode_operators; }

        size_type nterms(size_type nu) const { return m_mode_operators[nu].size(); }
        size_type nmodes() const { return m_mode_operators.size(); }

        iterator begin() { return iterator(m_mode_operators.begin()); }
        iterator end() { return iterator(m_mode_operators.end()); }
        const_iterator begin() const { return const_iterator(m_mode_operators.begin()); }
        const_iterator end() const { return const_iterator(m_mode_operators.end()); }

        reverse_iterator rbegin() { return reverse_iterator(m_mode_operators.rbegin()); }
        reverse_iterator rend() { return reverse_iterator(m_mode_operators.rend()); }
        const_reverse_iterator rbegin() const { return const_reverse_iterator(m_mode_operators.rbegin()); }
        const_reverse_iterator rend() const { return const_reverse_iterator(m_mode_operators.rend()); }

    public:
        size_type nset() const { return 1; }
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
                auto &cinf = n();
                if (cinf.is_dense_time_dependent())
                {
                    m_time_dependent_operators = true;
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
                                m_time_dependent_operators = true;
                                m_time_dependent_coefficients = true;
                            }
                        }

                        if (cinf[ind].time_dependent_coeff())
                        {
                            m_time_dependent_coefficients = true;
                        }
                        if (!m_time_dependent_coefficients)
                        {
                            for (size_type i = 0; i < cinf[ind].nmf_terms(); ++i)
                            {
                                if (cinf[ind].time_dependent_mf_coeff(i))
                                {
                                    m_time_dependent_coefficients = true;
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
                                m_time_dependent_operators = true;
                                m_time_dependent_coefficients = true;
                            }

                            // check the children spfs
                            const auto &spinds = cinf[ind].spf_indexing()[i];
                            for (size_type ni = 0; ni < spinds.size(); ++ni)
                            {
                                size_type nu = spinds[ni][0];
                                size_type cri = spinds[ni][1];
                                if (n[nu]()[cri].is_time_dependent())
                                {
                                    time_dependent = true;
                                    m_time_dependent_operators = true;
                                    m_time_dependent_coefficients = true;
                                }
                            }
                        }

                        if (cinf[ind].time_dependent_coeff())
                        {
                            m_time_dependent_coefficients = true;
                        }
                        if (!m_time_dependent_coefficients)
                        {
                            for (size_type i = 0; i < cinf[ind].nmf_terms(); ++i)
                            {
                                if (cinf[ind].time_dependent_mf_coeff(i))
                                {
                                    m_time_dependent_coefficients = true;
                                }
                            }
                        }
                        cinf[ind].set_is_time_dependent(time_dependent);
                    }
                }
            }
            if (_m_Eshift.is_time_dependent())
            {
                m_time_dependent_coefficients = true;
            }
        }

        void setup_indexing_tree(SOP<T> &sop, const ttn_type &A, const system_modes &sysinf, bool compress, bool exploit_identity, site_ops_type &site_ops)
        {
            const auto &mode_indices = sysinf.mode_indices();
            ASSERT(mode_indices.size() == A.nleaves(), "Failed to setup indexing tree.  Invalid mode_indices array.");
            for (size_t i = 0; i < mode_indices.size(); ++i)
            {
                ASSERT(mode_indices[i] < mode_indices.size(), "Failed to setup indexing tree. Invalid mode index.");
            }
            std::set<size_t> inds(mode_indices.begin(), mode_indices.end());
            ASSERT(inds.size() == mode_indices.size(), "Failed to setup indexing tree. Repeated mode index.");

            tree<auto_sop::node_op_info<T>> bp;

            CALL_AND_HANDLE(m_contraction_info.construct_topology(A), "Failed to construct topology of sop_operator.");
            bool autosop_run = false;
            CALL_AND_HANDLE(autosop_run = autoSOP<T>::construct(sop, A, sysinf, bp, site_ops, compress), "Failed to construct spo_operator.  Failed to convert SOP to indexing tree.");

            if (autosop_run)
            {
                // now iterate through all nodes in the node_op_info object created by the autoSOP class and the contraction info object
                for (auto z : common::zip(bp, m_contraction_info))
                {
                    const auto &h = std::get<0>(z);
                    auto &cinf = std::get<1>(z);
                    std::vector<operator_contraction_info<T>> contraction_info;
                    // and set the contraction info from the autoSOP data
                    h.get_contraction_info(contraction_info, exploit_identity);
                    cinf().set_contraction_info(contraction_info);
                }
                bp.clear();
            }
            else
            {
                // now iterate through all nodes in the node_op_info object created by the autoSOP class and the contraction info object
                for (auto &cinf : m_contraction_info)
                {
                    std::vector<operator_contraction_info<T>> contraction_info;
                    cinf().set_contraction_info(contraction_info);
                }
            }
        }

    protected:
        static void setup_mode_operator(container_type &mode_operators, const system_modes &sys, size_t mode, size_t lmode, std::shared_ptr<op_type> op, bool is_composite_mode)
        {
            size_t smode = sys.mode_index(mode);
            // if this isn't a composite mode then we just bind the operator
            if (!is_composite_mode)
            {
                mode_operators[smode].push_back(element_type(op, smode));
                op = nullptr;
            }
            // otherwise we use this to construct a site operator object
            else
            {
                std::vector<size_t> mode_dims(sys[mode].nmodes());
                for (size_t lmi = 0; lmi < sys[mode].nmodes(); ++lmi)
                {
                    mode_dims[lmi] = sys[mode][lmi].lhd();
                }
                std::vector<std::vector<std::shared_ptr<op_type>>> ops(sys[mode].nmodes());
                ops[lmode].push_back(op);
                CALL_AND_HANDLE(mode_operators[smode].push_back(element_type(ops::site_product_operator<T, backend>{mode_dims, ops}, smode)), "Failed to insert new element in mode operator");
            }
        }

    public:
        static void set_primitive_operators(container_type &mode_operators, const system_modes &sys, site_ops_type &site_ops, bool use_sparse = true)
        {
            using dfop_dict = operator_from_default_dictionaries<T, backend>;

            // now go though and set up the system operator solely using the default dictionaries
            mode_operators.clear();
            mode_operators.resize(sys.nmodes());

            // now we go through and attempt to create the site operators for this class.
            for (size_t mode = 0; mode < sys.nmodes(); ++mode)
            {
                // get the tree mode index corresponding to this system mode index.  Here we note that the compressedSOP object has already reordered
                // everything to tree mode indexing so we will need to access the site_ops from cmode
                size_t cmode = sys.mode_index(mode);
                bool is_composite_mode = sys[mode].nmodes() > 1;

                for (size_t j = 0; j < site_ops[cmode].size(); ++j)
                {
                    // construct a product operator from the site_ops information.  Noting that at this stage the nu is back in primitive node indexing.
                    sPOP t = site_ops[cmode][j];

                    if (t.size() == 1)
                    {
                        // work out the primitive mode it acts on and its label
                        size_t nu = t.ops().front().mode();
                        std::string label = t.ops().front().op();

                        // now get the composite mode index information
                        std::pair<size_t, size_t> op_mode_info = sys.primitive_mode_index(nu);
                        size_t _mode = std::get<0>(op_mode_info);
                        size_t lmode = std::get<1>(op_mode_info);

                        // and make sure that this is consistent with the modes we are iterating over
                        ASSERT(_mode == mode, "Invalid mode encountered.");

                        // construct the basis object for this mode
                        size_t hilbert_space_dimension = sys[mode][lmode].lhd();
                        std::shared_ptr<utils::occupation_number_basis> basis = std::make_shared<utils::direct_product_occupation_number_basis>(hilbert_space_dimension, 1);

                        // query the mode from the default dictionaries
                        std::shared_ptr<op_type> op;
                        CALL_AND_HANDLE(op = dfop_dict::query(label, basis, sys.primitive_mode(nu).type(), use_sparse), "Failed to query operator from dictionary.");

                        // and set up the mode operator
                        setup_mode_operator(mode_operators, sys, mode, lmode, op, is_composite_mode);
                    }
                    else
                    {
                        // determine the mode dimensions for this mode
                        std::vector<size_t> mode_dims(sys[mode].nmodes());
                        for (size_t lmi = 0; lmi < sys[mode].nmodes(); ++lmi)
                        {
                            mode_dims[lmi] = sys[mode][lmi].lhd();
                        }

                        // and build the list of all operators acting on it
                        std::vector<std::vector<std::shared_ptr<op_type>>> ops(sys[mode].nmodes());

                        // iterate over the set of modes
                        for (const auto &op : t.ops())
                        {
                            // get there primitive mode dimension and label
                            size_t nu = op.mode();
                            std::string label = op.op();

                            std::pair<size_t, size_t> op_mode_info = sys.primitive_mode_index(nu);
                            size_t _mode = std::get<0>(op_mode_info);
                            size_t lmode = std::get<1>(op_mode_info);
                            ASSERT(_mode == mode, "Invalid mode encountered.");

                            // construct the local basis object
                            size_t hilbert_space_dimension = sys[mode][lmode].lhd();
                            std::shared_ptr<utils::occupation_number_basis> basis = std::make_shared<utils::direct_product_occupation_number_basis>(hilbert_space_dimension, 1);

                            // and add the new primitive mode operator to act on the correct local mode of the composite mode operator
                            CALL_AND_HANDLE(ops[lmode].push_back(dfop_dict::query(label, basis, sys.primitive_mode(nu).type(), use_sparse)), "Failed to insert new element in mode operator.");
                        }

                        // now construct the mode operator object from this local mode information.
                        CALL_AND_HANDLE(mode_operators[cmode].push_back(element_type(ops::site_product_operator<T, backend>{mode_dims, ops}, cmode)), "Failed to insert new element in mode operator");
                    }
                }
            }
        }

        static void set_primitive_operators(container_type &mode_operators, const system_modes &sys, const operator_dictionary<T, backend> &opdict, site_ops_type &site_ops, bool use_sparse = true)
        {
            using dfop_dict = operator_from_default_dictionaries<T, backend>;

            // now go though and set up the system operator solely using the default dictionaries
            mode_operators.clear();
            mode_operators.resize(sys.nmodes());

            // now we go through and attempt to create the site operators for this class.
            for (size_t mode = 0; mode < sys.nmodes(); ++mode)
            {
                bool is_composite_mode = sys[mode].nmodes() > 1;
                // get the tree mode index corresponding to this system mode index.  Here we note that the compressedSOP object has already reordered
                // everything to tree mode indexing so we will need to access the site_ops from cmode
                size_t cmode = sys.mode_index(mode);

                for (size_t j = 0; j < site_ops[cmode].size(); ++j)
                {
                    // construct a product operator from the site_ops information.  Noting that at this stage the nu is back in primitive node indexing.
                    sPOP t = site_ops[cmode][j];

                    if (t.size() == 1)
                    {
                        // work out the primitive mode it acts on and its label
                        size_t nu = t.ops().front().mode();
                        std::string label = t.ops().front().op();

                        // now get the composite mode index information
                        std::pair<size_t, size_t> op_mode_info = sys.primitive_mode_index(nu);
                        size_t _mode = std::get<0>(op_mode_info);
                        size_t lmode = std::get<1>(op_mode_info);

                        // and make sure that this is consistent with the modes we are iterating over
                        ASSERT(_mode == mode, "Invalid mode encountered.");

                        // construct the basis object for this mode
                        size_t hilbert_space_dimension = sys[mode][lmode].lhd();
                        std::shared_ptr<utils::occupation_number_basis> basis = std::make_shared<utils::direct_product_occupation_number_basis>(hilbert_space_dimension, 1);

                        // query the mode from the default dictionaries
                        std::shared_ptr<op_type> op;
                        CALL_AND_HANDLE(op = opdict.query(nu, label), "Failed to query operatro from user defined dictionary.");

                        if (op != nullptr)
                        {
                            ASSERT(op->size() == hilbert_space_dimension, "Failed to construct sop_operator.  Mode operator from operator dictionary has incorrect size.");
                        }
                        else
                        {
                            CALL_AND_HANDLE(op = dfop_dict::query(label, basis, sys.primitive_mode(nu).type(), use_sparse), "Failed to query operator from dictionary.");
                        }

                        // and set up the mode operator
                        setup_mode_operator(mode_operators, sys, mode, lmode, op, is_composite_mode);
                    }
                    else
                    {
                        // determine the mode dimensions for this mode
                        std::vector<size_t> mode_dims(sys[mode].nmodes());
                        for (size_t lmi = 0; lmi < sys[mode].nmodes(); ++lmi)
                        {
                            mode_dims[lmi] = sys[mode][lmi].lhd();
                        }

                        // and build the list of all operators acting on it
                        std::vector<std::vector<std::shared_ptr<op_type>>> ops(sys[mode].nmodes());

                        // iterate over the set of modes
                        for (const auto &op : t.ops())
                        {
                            // get there primitive mode dimension and label
                            size_t nu = op.mode();
                            std::string label = op.op();

                            std::pair<size_t, size_t> op_mode_info = sys.primitive_mode_index(nu);
                            size_t _mode = std::get<0>(op_mode_info);
                            size_t lmode = std::get<1>(op_mode_info);
                            ASSERT(_mode == mode, "Invalid mode encountered.");

                            // construct the local basis object
                            size_t hilbert_space_dimension = sys[mode][lmode].lhd();
                            std::shared_ptr<utils::occupation_number_basis> basis = std::make_shared<utils::direct_product_occupation_number_basis>(hilbert_space_dimension, 1);

                            std::shared_ptr<op_type> _op;
                            CALL_AND_HANDLE(_op = opdict.query(nu, label), "Failed to query operatro from user defined dictionary.");

                            if (_op != nullptr)
                            {
                                ASSERT(_op->size() == hilbert_space_dimension, "Failed to construct sop_operator.  Mode operator from operator dictionary has incorrect size.");
                            }
                            else
                            {
                                CALL_AND_HANDLE(_op = dfop_dict::query(label, basis, sys.primitive_mode(nu).type(), use_sparse), "Failed to query operator from dictionary.");
                            }

                            // and add the new primitive mode operator to act on the correct local mode of the composite mode operator
                            CALL_AND_HANDLE(ops[lmode].push_back(_op), "Failed to insert new element in mode operator.");
                        }

                        // now construct the mode operator object from this local mode information.
                        CALL_AND_HANDLE(mode_operators[cmode].push_back(element_type(ops::site_product_operator<T, backend>{mode_dims, ops}, cmode)), "Failed to insert new element in mode operator");
                    }
                }
            }
        }

        const T &Eshift_val(size_t i, size_t j) const
        {
            ASSERT(i == 0 && j == 0, "Index out of bounds.");
            return m_Eshift;
        }

        const T &Eshift(size_t i, size_t j) const
        {
            ASSERT(i == 0 && j == 0, "Index out of bounds.");
            return m_Eshift;
        }

        void set_Eshift(const T& v)
        { 
            _m_Eshift = literal::coeff<T>(v);
            m_Eshift = _m_Eshift(0.0); 
        }

        void set_Eshift(const literal::coeff<T> & v)
        { 
            _m_Eshift = v;
            m_Eshift = _m_Eshift(0.0); 
        }

        const T &Eshift() const { return m_Eshift; }
        literal::coeff<T> &Eshift() { return _m_Eshift; }

        void update_coefficients(real_type t, bool force_update = true)
        {
            // we don't need the rest of the operator to be time dependent to update the Eshift term.
            if (m_time_dependent_coefficients || force_update)
            {
                if (_m_Eshift.is_time_dependent() || force_update)
                {
                    m_Eshift = _m_Eshift(t);
                }

                for (auto &n : m_contraction_info)
                {
                    n().update_coefficients(t, force_update);
                }
            }
        }

#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void serialize(archive &ar)
        {
            CALL_AND_HANDLE(ar(cereal::make_nvp("contraction_info", m_contraction_info)), "Failed to serialise sum of product operator.  Failed to serialise array of product operators.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("operators", m_mode_operators)), "Failed to serialise sum of product operator.  Failed to serialise array of product operators.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("mode_dimension", m_mode_dimension)), "Failed to serialise sum of product operator.  Failed to serialise the number of modes.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("Eshift", m_Eshift)), "Failed to serialise operator node object.  Error when serialising Eshift.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("Eshiftv", _m_Eshift)), "Failed to serialise operator node object.  Error when serialising Eshift.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("time_dependent_coeffs", m_time_dependent_coefficients)), "Failed to serialise operator node object.  Error when serialising time dependence.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("time_dependent_operators", m_time_dependent_operators)), "Failed to serialise operator node object.  Error when serialising time dependence.");
        }
#endif
    }; // class sop_operator

} // namespace ttns

#endif // PYTTN_TTNS_LIB_OPERATORS_SOP_OPERATOR_HPP_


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

#include <atomic>
#include <common/zip.hpp>

#include <array>
#include <memory>
#include <vector>
#include <algorithm>
#include <map>
#include <type_traits>

#include <linalg/linalg.hpp>
#include "../sop/system_information.hpp"
#include "site_operators/site_operator.hpp"
#include "sparse_section.hpp"
#include "dense_section.hpp"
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
        using value_type = T;
        using backend_type = backend;
        using real_type = typename linalg::get_real_type<T>::type;
        using elem_type = operator_contraction_info<T>;

        template <typename Y, typename V>
        friend class operator_container;

    public:
        using sparse_type = sparse_section<T>;
        using dense_type = dense_section<T, backend>;

    protected:
        // the terms of the node, shared between copies until one of them writes
        struct data
        {
            sparse_section<T> sparse;
            dense_section<T, backend> dense;

#ifdef CEREAL_LIBRARY_FOUND
            template <typename archive>
            void serialize(archive &ar)
            {
                CALL_AND_RETHROW(sparse.serialize_fields(ar));
                CALL_AND_RETHROW(dense.serialize_fields(ar));
            }
#endif
        };

        std::shared_ptr<data> m_data;
        size_t m_i_index = 0;
        size_t m_j_index = 0;
        // an identity no other object ever has: fresh on construction, copy, assignment and any write that may change the structure
        // (not a coefficient update), so that what is built from this node can be kept for exactly as long as it is valid
        size_t m_uid = next_uid();

        static size_t next_uid() { static std::atomic<size_t> count{0}; return ++count; }

        static const data &empty_data()
        {
            static const data e{};
            return e;
        }

        const data &read_data() const { return m_data ? *m_data : empty_data(); }

        data &write_data()
        {
            m_uid = next_uid();
            return write_data_keep_uid();
        }

        // the data to write without a change of structure
        data &write_data_keep_uid()
        {
            if (!m_data)
            {
                m_data = std::make_shared<data>();
            }
            else if (m_data.use_count() > 1)
            {
                m_data = std::make_shared<data>(*m_data);
            }
            return *m_data;
        }

    public:
        sttn_node_data() {}

        sttn_node_data(const sttn_node_data &o) : m_data(o.m_data), m_i_index(o.m_i_index), m_j_index(o.m_j_index) {}
        sttn_node_data(sttn_node_data &&o) : m_data(std::move(o.m_data)), m_i_index(o.m_i_index), m_j_index(o.m_j_index) {}
        sttn_node_data &operator=(const sttn_node_data &o) { m_data = o.m_data; m_i_index = o.m_i_index; m_j_index = o.m_j_index; m_uid = next_uid(); return *this; }
        sttn_node_data &operator=(sttn_node_data &&o) { m_data = std::move(o.m_data); m_i_index = o.m_i_index; m_j_index = o.m_j_index; m_uid = next_uid(); return *this; }

        size_t uid() const { return m_uid; }

        void share_data_from(const sttn_node_data &o) { m_data = o.m_data; m_uid = next_uid(); }

        bool data_shared() const { return bool(m_data) && m_data.use_count() > 1; }

        bool data_time_dependent() const { return read_data().sparse.is_time_dependent(); }

        void set_contraction_info(const std::vector<operator_contraction_info<T>> &o)
        {
            CALL_AND_RETHROW(write_data().sparse.set_terms(o));
        }

        void set_dense(const linalg::matrix<T, backend> &dense, const std::vector<size_t> &child_dense_dims)
        {
            CALL_AND_RETHROW(write_data().dense.set(dense, child_dense_dims));
        }

        void clear_dense()
        {
            if (!m_data){return;}
            CALL_AND_RETHROW(write_data().dense.clear());
        }


        void set_dense_mf_width(size_t w) { write_data().dense.set_mf_width(w); }

        ~sttn_node_data() {}

        void clear()
        {
            try{m_data.reset(); m_uid = next_uid();}
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to clear operator node object.");
            }
        }

        void update_coefficients(real_type t, bool force_update = true)
        {
            if (!m_data){return;}
            if (m_data.use_count() > 1 && !data_time_dependent()){return;}
            CALL_AND_RETHROW(write_data_keep_uid().sparse.update_coefficients(t, force_update));
        }

    public:
        // Direct access to the two sections.
        const sparse_section<T> &sparse() const { return read_data().sparse; }
        sparse_section<T> &sparse() { return write_data().sparse; }

        const dense_section<T, backend> &dense() const { return read_data().dense; }
        dense_section<T, backend> &dense() { return write_data().dense; }

        // Half open index ranges of the two sections within the concatenated index space.
        std::array<size_t, 2> dense_range() const { return {{size_t(0), dense_width()}}; }
        std::array<size_t, 2> sparse_range() const { return {{dense_width(), nterms()}}; }

        size_t dense_width() const { return read_data().dense.width(); }

        bool is_dense_index(size_t i) const { return i < dense_width(); }

        const linalg::matrix<T, backend> &dense_tensor() const { return read_data().dense.coefficients(); }
        linalg::matrix<T, backend> &dense_tensor() { return write_data().dense.coefficients(); }

        const std::vector<size_t> &dense_child_dims() const { return read_data().dense.child_ranks(); }

        size_t nterms() const { return dense_width() + read_data().sparse.nterms(); }

        const elem_type &term(size_t i) const
        {
            ASSERT(!is_dense_index(i), "Index refers to the dense section - term() only accesses sparse terms.");
            size_t si = i - dense_width();
            return read_data().sparse.term(si);
        }

        elem_type &term(size_t i)
        {
            ASSERT(!is_dense_index(i), "Index refers to the dense section - term() only accesses sparse terms.");
            size_t si = i - dense_width();
            return write_data().sparse.term(si);
        }

        const elem_type &operator[](size_t i) const { return term(i); }
        elem_type &operator[](size_t i) { return term(i); }

        size_t dense_mf_width() const { return read_data().dense.mf_width(); }

        T coeff_at(size_t i) const { return is_dense_index(i) ? T(1.0) : term(i).coeff(); }

        bool is_identity_spf_at(size_t i) const { return is_dense_index(i) ? false : term(i).is_identity_spf(); }

        bool is_identity_mf_at(size_t i) const
        {
            if (i < dense_mf_width()){return false;}
            return is_dense_index(i) ? true : term(i).is_identity_mf();
        }

        // Dense section coefficients are purely numeric and never time dependent.
        bool is_time_dependent_at(size_t i) const { return is_dense_index(i) ? false : term(i).is_time_dependent(); }

        const size_t &row() const { return m_i_index; }
        size_t &row() { m_uid = next_uid(); return m_i_index; }

        const size_t &col() const { return m_j_index; }
        size_t &col() { m_uid = next_uid(); return m_j_index; }

        size_t nnz() const
        {
            const data &d = read_data();
            return d.dense.width() * d.dense.nrows() + d.sparse.nnz();
        }

#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void serialize(archive &ar)
        {
            // shared data round-trips as aliases (cereal tracks shared_ptr identity), preserving the memory collapse across save/load.
            // The key stays "payload" so that archives written before the rename still load.
            CALL_AND_HANDLE(ar(cereal::make_nvp("payload", m_data)), "Failed to serialise operator node object.  Error when serialising the node data.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("i_index", m_i_index)), "Failed to serialise operator node object.  Error when serialising i index.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("j_index", m_j_index)), "Failed to serialise operator node object.  Error when serialising j index.");
            if (archive::is_loading::value){m_uid = next_uid();}
        }
#endif

    }; // sttn_node_data

    namespace node_data_traits
    {
        // clear traits for the operator node data object
        template <typename T, typename backend>
        struct clear_traits<sttn_node_data<T, backend>>{void operator()(sttn_node_data<T, backend> &t) { CALL_AND_RETHROW(t.clear()); }};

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
        // declared by the user: the Krylov solvers of the engines then diagonalise real tridiagonal matrices
        bool m_hermitian = false;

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

        bool is_scalar() const{return m_contraction_info.root()().nterms() == 0;}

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

        const mode_terms_type &operators(size_type nu) const{return m_mode_operators[nu];}
        const mode_terms_type &operator[](size_type nu) const{return m_mode_operators[nu];}
        const mode_terms_type &operator()(size_type nu) const{return m_mode_operators[nu];}
        const element_type &operator()(size_type nu, size_type k) const{return m_mode_operators[nu][k];}

        template <typename RT>
        void update(size_type nu, RT t, RT dt)
        {
            for (size_t term = 0; term < m_mode_operators[nu].size(); ++term){m_mode_operators[nu][term].update(t, dt);}
        }

        void bond_dimensions(hrank_info &binfo) const
        {
            for (const auto &a : m_contraction_info)
            {
                if (!a.is_root()){binfo[std::make_pair(a.id(), a.parent().id())] = a().nterms();}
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

        // whether the user declared the operator Hermitian
        bool hermitian() const { return m_hermitian; }
        void set_hermitian(bool h) { m_hermitian = h; }
        bool has_time_dependent_coefficients() const { return m_time_dependent_coefficients; }
        bool has_time_dependent_operators() const { return m_time_dependent_operators; }

    protected:
        void setup_time_dependence()
        {
            // a term is time dependent if its own accumulation coefficients are, or (at a branch) the single particle operators of the
            // children it is built from; the coefficients are time dependent if any coefficient is
            for (auto it = m_contraction_info.rbegin(); it != m_contraction_info.rend(); ++it)
            {
                auto &n = *it;
                auto &cinf = n();
                for (size_type ind = cinf.dense_width(); ind < cinf.nterms(); ++ind)
                {
                    bool time_dependent = false;
                    for (size_type i = 0; i < cinf[ind].nspf_terms(); ++i)
                    {
                        if (cinf[ind].time_dependent_spf_coeff(i)){time_dependent = true;}
                        if (n.is_leaf()){continue;}
                        for (const auto &spind : cinf[ind].spf_indexing()[i])
                        {
                            if (n[spind[0]]()[spind[1]].is_time_dependent()){time_dependent = true;}
                        }
                    }
                    if (time_dependent)
                    {
                        m_time_dependent_operators = true;
                        m_time_dependent_coefficients = true;
                    }

                    if (cinf[ind].time_dependent_coeff()){m_time_dependent_coefficients = true;}
                    if (!m_time_dependent_coefficients)
                    {
                        for (size_type i = 0; i < cinf[ind].nmf_terms(); ++i)
                        {
                            if (cinf[ind].time_dependent_mf_coeff(i)){m_time_dependent_coefficients = true;}
                        }
                    }
                    cinf[ind].set_is_time_dependent(time_dependent);
                }
            }
            if (_m_Eshift.is_time_dependent()){m_time_dependent_coefficients = true;}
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

    public:
        static void set_primitive_operators(container_type &mode_operators, const system_modes &sys, site_ops_type &site_ops, bool use_sparse = true)
        {
            using dfop_dict = operator_from_default_dictionaries<T, backend>;
            CALL_AND_RETHROW(set_primitive_operators_from(mode_operators, sys, site_ops, [&](size_t nu, const std::string &label, const std::shared_ptr<utils::occupation_number_basis> &basis)
            {
                return dfop_dict::query(label, basis, sys.primitive_mode(nu), use_sparse);
            }));
        }

        static void set_primitive_operators(container_type &mode_operators, const system_modes &sys, const operator_dictionary<T, backend> &opdict, site_ops_type &site_ops, bool use_sparse = true)
        {
            using dfop_dict = operator_from_default_dictionaries<T, backend>;
            // the user's dictionary first, then the default ones
            CALL_AND_RETHROW(set_primitive_operators_from(mode_operators, sys, site_ops, [&](size_t nu, const std::string &label, const std::shared_ptr<utils::occupation_number_basis> &basis)
            {
                std::shared_ptr<op_type> op;
                CALL_AND_HANDLE(op = opdict.query(nu, label), "Failed to query operator from user defined dictionary.");
                if (op == nullptr){return dfop_dict::query(label, basis, sys.primitive_mode(nu), use_sparse);}
                ASSERT(op->size() == basis->nstates(), "Failed to construct sop_operator.  Mode operator from operator dictionary has incorrect size.");
                return op;
            }));
        }

    protected:
        // The site operators of every mode from the site_ops of the autoSOP (in tree mode indexing), each primitive operator given by
        // query(primitive mode, label, basis).  A single operator on a mode that is not composite is bound as it is; anything else
        // acts on the local modes of the mode as a site product operator.
        template <typename Query>
        static void set_primitive_operators_from(container_type &mode_operators, const system_modes &sys, site_ops_type &site_ops, Query &&query)
        {
            mode_operators.clear();
            mode_operators.resize(sys.nmodes());

            for (size_t mode = 0; mode < sys.nmodes(); ++mode)
            {
                const size_t cmode = sys.mode_index(mode);
                const bool is_composite_mode = sys[mode].nmodes() > 1;

                std::vector<size_t> mode_dims(sys[mode].nmodes());
                for (size_t lmi = 0; lmi < sys[mode].nmodes(); ++lmi){mode_dims[lmi] = sys[mode][lmi].lhd();}

                for (size_t j = 0; j < site_ops[cmode].size(); ++j)
                {
                    // the product of operators of this term, in primitive mode indexing
                    sPOP t = site_ops[cmode][j];

                    std::vector<std::vector<std::shared_ptr<op_type>>> ops(sys[mode].nmodes());
                    std::shared_ptr<op_type> single;
                    for (const auto &op : t.ops())
                    {
                        const size_t nu = op.mode();
                        const std::pair<size_t, size_t> op_mode_info = sys.primitive_mode_index(nu);
                        const size_t lmode = std::get<1>(op_mode_info);
                        ASSERT(std::get<0>(op_mode_info) == mode, "Invalid mode encountered.");

                        std::shared_ptr<utils::occupation_number_basis> basis = std::make_shared<utils::direct_product_occupation_number_basis>(sys[mode][lmode].lhd(), 1);
                        CALL_AND_HANDLE(single = query(nu, op.op(), basis), "Failed to query operator from dictionary.");
                        CALL_AND_HANDLE(ops[lmode].push_back(single), "Failed to insert new element in mode operator.");
                    }

                    if (t.size() == 1 && !is_composite_mode){CALL_AND_HANDLE(mode_operators[cmode].push_back(element_type(single, cmode)), "Failed to insert new element in mode operator");}
                    else{CALL_AND_HANDLE(mode_operators[cmode].push_back(element_type(ops::site_product_operator<T, backend>{mode_dims, ops}, cmode)), "Failed to insert new element in mode operator");}
                }
            }
        }

    public:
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
                if (_m_Eshift.is_time_dependent() || force_update){m_Eshift = _m_Eshift(t);}
                for (auto &n : m_contraction_info){n().update_coefficients(t, force_update);}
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


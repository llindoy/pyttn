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

#ifndef PYTTN_TTNS_LIB_TTN_TTN_NODES_TTN_NODE_HPP_
#define PYTTN_TTNS_LIB_TTN_TTN_NODES_TTN_NODE_HPP_

#include <common/exception_handling.hpp>
#include <common/work_dispatcher.hpp>
#include <linalg/linalg.hpp>
#include "../tree/tree.hpp"
#include "../tree/tree_node.hpp"
#include "../tree/ntree.hpp"
#include "capacity_policy.hpp"

#include <vector>
#include <algorithm>
#include <limits>
#include <type_traits>
#include <memory>
#include <new>
#include "../multiset_helpers/multiset_action_selection.hpp"
#include "../multiset_helpers/multiset_execution_context.hpp"

namespace ttns
{

    template <typename T, typename backend = linalg::blas_backend>
    class ttn_node_data
    {
    public:
        using matrix_type = linalg::matrix<T, backend>;
        using tensor_type = linalg::dynTensor<T, backend>;
        using size_type = typename linalg::traits<backend>::size_type;
        using real_type = typename linalg::get_real_type<T>::type;
        using value_type = T;
        using backend_type = backend;

        using shape_type = std::array<size_type, 2>;
        using mode_shape_type = std::vector<size_type>;

        using device_value_type = typename linalg::device_type<T, backend>::type;
        using device_pointer = device_value_type *;
        using const_device_pointer = const device_value_type *;

        using matrix_view_type = linalg::reinterpreted_tensor<T, 2, backend>;
        using const_matrix_view_type = matrix_view_type;

        using view_device_pointer = typename linalg::device_type<T, backend>::type *;

    protected:
        tensor_type m_tensor;

        std::vector<size_type> m_mode_dims;
        std::vector<size_type> m_mode_capacity;
        size_type m_max_hrank;
        size_type m_max_dimen;
        size_type m_true_dim;
        size_type m_complement_true_dim;
        bool m_is_frozen;
        std::weak_ptr<multiset_execution_context> m_execution_context;

        capacity_policy m_policy{};
        shape_type m_matshape{{size_type(0), size_type(0)}};
        matrix_view_type m_matview{size_type(0), false, static_cast<view_device_pointer>(nullptr), size_type(0), size_type(0)};

        friend tree_node<tree_base<ttn_node_data<T, backend>>>;
        friend tree_node<tree_base<std::vector<ttn_node_data<T, backend>>>>;

        template <typename U, typename be>
        friend class ttn_node_data;

    protected:
        std::array<size_type, 2> matrix_shape() const
        {
            const size_type r = m_tensor.tensor_rank();
            size_type d = 0;
            size_type h = 0;
            if (r != 0)
            {
                d = 1;
                h = m_tensor.shape(r - 1);
                for (size_type i = 0; i + 1 < r; ++i){d *= m_tensor.shape(i);}
            }
            return std::array<size_type, 2>({{d, h}});
        }

        static mode_shape_type make_mode_shape(const std::vector<size_type> &mdims, size_type h)
        {
            mode_shape_type s(mdims.size() + 1);
            std::copy(mdims.begin(), mdims.end(), s.begin());
            s.back() = h;
            return s;
        }

        // Restore m_tensor shape from m_mode_dims and the current hierarchical rank.
        void refresh_views()
        {
            const size_type rank = m_tensor.tensor_rank();
            size_type d = 0;
            size_type h = 0;
            if (rank != 0)
            {
                d = 1;
                h = m_tensor.shape(rank - 1);
                for (size_type i = 0; i + 1 < rank; ++i){d *= m_tensor.shape(i);}
            }
            m_matshape[0] = d;
            m_matshape[1] = h;

            const size_type n = d * h;
            view_device_pointer buf = m_tensor.buffer();

            m_matview.~matrix_view_type();
            ::new (static_cast<void *>(&m_matview)) matrix_view_type(n, false, buf, d, h);        
        }

        void resync_mode_shape()
        {
            if (m_mode_dims.empty()){return;}
            size_type prod = 1;
            for (size_type i = 0; i < m_mode_dims.size(); ++i){prod *= m_mode_dims[i];}
            if (prod != m_matshape[0]){return;}
            CALL_AND_HANDLE(m_tensor.set_shape(make_mode_shape(m_mode_dims, m_matshape[1])), "Failed to restore the multi-mode shape of a ttn_node_data object.");
        }

        // The number of elements a COPY of should allocate.
        template <typename U, typename be>
        static size_type copy_allocation_of(const ttn_node_data<U, be> &o)
        {
            return o.allocate_full()
                       ? static_cast<size_type>(o.max_dimen()) * static_cast<size_type>(o.max_hrank())
                       : static_cast<size_type>(o.capacity());
        }

        // Make sure the storage buffer can hold sufficiently many (need) elements
        void ensure_capacity(size_type need)
        {
            // an allocate_full node is read through capacity views spanning max_dimen*max_hrank elements, so its buffer must hold that many however its shape has changed
            if (m_policy.allocate_full)
            {
                const size_type full = logical_capacity();
                const size_type target = (full > need ? full : need);
                if (target <= m_tensor.capacity()) {return;}
                CALL_AND_HANDLE(m_tensor.reserve(target), "Failed to grow the storage of a ttn_node_data object.");
                refresh_views();
                return;
            }
            if (need <= m_tensor.capacity()) {return;}

            const size_type target = static_cast<size_type>(capacity_policy::grow_target(
                static_cast<std::size_t>(m_tensor.capacity()),
                static_cast<std::size_t>(need),
                static_cast<std::size_t>(logical_capacity()),
                m_policy.growth_factor));

            CALL_AND_HANDLE(m_tensor.reserve(target), "Failed to grow the storage of a ttn_node_data object.");
            refresh_views();
        }

        template <typename Other>
        void copy_metadata(Other&& o)
        {
            m_policy = o.policy();

            m_mode_dims = o.m_mode_dims;
            m_mode_capacity = o.m_mode_capacity;
            m_max_hrank = o.m_max_hrank;
            m_max_dimen = o.m_max_dimen;
            m_true_dim = o.m_true_dim;
            m_complement_true_dim = o.m_complement_true_dim;
            m_is_frozen = o.m_is_frozen;
        }
    public:
        ttn_node_data() : m_tensor(), m_mode_dims(), m_mode_capacity(), m_max_hrank(0), m_max_dimen(0), m_true_dim(0), m_complement_true_dim(0), m_is_frozen(false), m_execution_context() {  }
        ttn_node_data(ttn_node_data &&o) noexcept
            : m_tensor(std::move(o.m_tensor)), m_mode_dims(std::move(o.m_mode_dims)), m_mode_capacity(std::move(o.m_mode_capacity)), m_max_hrank(o.m_max_hrank), m_max_dimen(o.m_max_dimen), 
            m_true_dim(o.m_true_dim), m_complement_true_dim(o.m_complement_true_dim), m_is_frozen(o.m_is_frozen), m_execution_context(std::move(o.m_execution_context)), m_policy(o.m_policy)
        {
            refresh_views();
            o.refresh_views();
        }

        ttn_node_data(const ttn_node_data &o) : m_tensor()
        {
            copy_metadata(o);
            CALL_AND_HANDLE(m_tensor.allocate(copy_allocation_of(o)), "Failed to copy assign ttn_node_data. Failed when applying base type copy operator.");
            CALL_AND_HANDLE(m_tensor = o.m_tensor, "Failed to copy assign ttn_node_data. Failed when applying base type copy operator.");
            m_execution_context.reset();            
            refresh_views();
        }

        template <typename U, typename be, typename = typename std::enable_if<not std::is_same<be, backend>::value or not std::is_same<U, T>::value, void>::type>
        ttn_node_data(const ttn_node_data<U, be> &o) : m_tensor()
        {
            copy_metadata(o);
            CALL_AND_HANDLE(m_tensor.allocate(copy_allocation_of(o)), "Failed to copy assign ttn_node_data. Failed when applying base type copy operator.");
            CALL_AND_HANDLE(m_tensor = o.m_tensor, "Failed to copy assign ttn_node_data. Failed when applying base type copy operator.");
            m_execution_context.reset(); 
            refresh_views();  
        }

        ttn_node_data &operator=(const ttn_node_data &o)
        {
            copy_metadata(o);
            const size_type _target = copy_allocation_of(o);
            if (m_tensor.capacity() < _target){CALL_AND_HANDLE(m_tensor.reallocate(_target), "Failed to copy assign ttn_node_data. Failed when applying base type copy operator.");}
            CALL_AND_HANDLE(m_tensor = o.m_tensor, "Failed to copy assign ttn_node_data. Failed when applying base type copy operator.");
            m_execution_context.reset();
            refresh_views();
            return *this;
        }

        template <typename U, typename be>
        typename std::enable_if<not std::is_same<be, backend>::value or not std::is_same<U, T>::value, ttn_node_data &>::type
        operator=(const ttn_node_data<U, be> &o)
        {
            copy_metadata(o);
            const size_type _target = copy_allocation_of(o);
            if (m_tensor.capacity() < _target){CALL_AND_HANDLE(m_tensor.reallocate(_target), "Failed to copy assign ttn_node_data. Failed when applying base type copy operator.");}

            CALL_AND_HANDLE(m_tensor = o.m_tensor, "Failed to copy assign ttn_node_data. Failed when applying base type copy operator.");
            m_execution_context.reset();
            refresh_views();
            return *this;
        }

        ttn_node_data &operator=(ttn_node_data &&o)
        {

            CALL_AND_HANDLE(m_tensor = std::move(o.m_tensor), "Failed to move assign ttn_node_data. Failed when applying base type move operator.");
            m_mode_dims = std::move(o.m_mode_dims);
            m_mode_capacity = std::move(o.m_mode_capacity);
            m_max_hrank = o.m_max_hrank;
            m_true_dim = o.m_true_dim;
            m_complement_true_dim = o.m_complement_true_dim;
            m_is_frozen = o.m_is_frozen;
            m_max_dimen = o.m_max_dimen;
            m_execution_context = std::move(o.m_execution_context);
            m_policy = o.m_policy;
            refresh_views();
            o.refresh_views();
            return *this;
        }

        void bind_execution_context(const std::shared_ptr<multiset_execution_context> &context) { m_execution_context = context; }
        void clear_execution_context() noexcept { m_execution_context.reset(); }
        std::shared_ptr<multiset_execution_context> execution_context() const { return m_execution_context.lock(); }
        const multiset_action_selection *active_selection() const
        {
            auto context = m_execution_context.lock();
            return context && context->active ? &context->selection : nullptr;
        }

        template <typename U, typename ube>
        typename std::enable_if<std::is_convertible<U, T>::value, ttn_node_data &>::type operator=(const linalg::matrix<U, ube> &mat)
        {
            ASSERT(mat.shape() == this->shape(), "Failed to copy assign ttn_node_data from matrix.  The matrix is not the correct size.")
            CALL_AND_HANDLE(m_matview = mat, "Failed to copy assign ttn_node_data from matrix. Failed when applying base type copy operator.");
            refresh_views();
            return *this;
        }

        //shape of matricised form
        const shape_type &shape() const { return m_matshape; }
        size_type shape(size_type i) const
        {
            ASSERT(i < 2, "Unable to access ttn_node_data shape element.  Index out of bounds.");
            return m_matshape[i];
        }
        size_type size() const { return m_tensor.size(); }
        size_type size(size_type i) const
        {
            ASSERT(i < 2, "Unable to access ttn_node_data size element.  Index out of bounds.");
            return m_matshape[i];
        }
        size_type capacity() const { return m_tensor.capacity(); }

        //how memory allocation is handled
        const capacity_policy &policy() const { return m_policy; }
        void set_policy(const capacity_policy &p)
        {
            ASSERT(p.growth_factor >= 1.0, "Failed to set the capacity policy of a ttn_node_data object.  The growth factor must be at least 1.");
            m_policy = p;
        }
        // whether this node was allocated at its logical maximum
        bool allocate_full() const { return m_policy.allocate_full; }
        double growth_factor() const { return m_policy.growth_factor; }
        void set_growth_factor(double f)
        {
            ASSERT(f >= 1.0, "Failed to set the growth factor of a ttn_node_data object.  The growth factor must be at least 1.");
            m_policy.growth_factor = f;
        }

        // the number of elements the node would occupy at its logical maximum shape
        size_type logical_capacity() const { return m_max_dimen * m_max_hrank; }
        // the hrank value for allocation
        size_type hrank_reserve() const { return m_policy.allocate_full ? m_max_hrank : this->shape(1); }

        const value_type &operator()(size_type i, size_type j) const { return m_tensor(i * m_matshape[1] + j); }

        template <typename U = backend>
        typename std::enable_if<std::is_same<U, linalg::blas_backend>::value, value_type &>::type
        operator()(size_type i, size_type j) { return m_tensor(i * m_matshape[1] + j); }

        device_pointer buffer() { return m_tensor.buffer(); }
        const_device_pointer buffer() const { return m_tensor.buffer(); }
        device_pointer data() { return m_tensor.data(); }
        const_device_pointer data() const { return m_tensor.data(); }

        const mode_shape_type &mode_shape() const { return m_tensor.shape(); }
        tensor_type &tensor() { return m_tensor; }
        const tensor_type &tensor() const { return m_tensor; }

        template <typename U>
        typename std::enable_if<std::is_convertible<U, T>::value, ttn_node_data &>::type fill_value(const U &u)
        {
            CALL_AND_HANDLE(m_tensor.fill_value(u), "Failed to fill a ttn_node_data object with a value.");
            return *this;
        }
        ttn_node_data &fill_zeros()
        {
            CALL_AND_HANDLE(m_tensor.fill_zeros(), "Failed to fill a ttn_node_data object with zeros.");
            return *this;
        }
        template <typename Vt>
        ttn_node_data &operator*=(const Vt &v)
        {
            CALL_AND_HANDLE(m_tensor *= v, "Failed to perform operator*= on a ttn_node_data object.");
            return *this;
        }
        template <typename Vt>
        ttn_node_data &operator/=(const Vt &v)
        {
            CALL_AND_HANDLE(m_tensor /= v, "Failed to perform operator/= on a ttn_node_data object.");
            return *this;
        }

        // Static rank views of the storage buffer. 
        template <typename... Args>
        decltype(auto) reinterpret_shape(Args &&...args) { return m_tensor.reinterpret_shape(std::forward<Args>(args)...); }
        template <typename... Args>
        decltype(auto) reinterpret_shape(Args &&...args) const { return m_tensor.reinterpret_shape(std::forward<Args>(args)...); }
        template <typename... Args>
        decltype(auto) reinterpret_capacity(Args &&...args) { return m_tensor.reinterpret_capacity(std::forward<Args>(args)...); }
        template <typename... Args>
        decltype(auto) reinterpret_capacity(Args &&...args) const { return m_tensor.reinterpret_capacity(std::forward<Args>(args)...); }

        //setting tensor values from a matricisation
        template <typename C>
        ttn_node_data &set_matrix(const C &src)
        {
            CALL_AND_HANDLE(set_matrix_impl(src), "Failed to set the matrix of a ttn_node_data object.");
            refresh_views();
            resync_mode_shape();
            refresh_views();
            return *this;
        }

        template <typename U>
        ttn_node_data &set_buffer(const U *src, size_type n)
        {
            ASSERT(m_tensor.size() == n, "Failed to copy buffer from input buffer.  The two objects do not have the same size.");
            using memtransfer = linalg::memory::transfer<linalg::blas_backend, backend>;
            CALL_AND_HANDLE(memtransfer::copy(reinterpret_cast<const_device_pointer>(src), n, m_tensor.buffer()), "Failed to set the buffer of a ttn_node_data object.");
            refresh_views();
            return *this;
        }

        template <typename U, typename be>
        bool can_fit_node(const ttn_node_data<U, be> &o) const
        {
            if (max_hrank() < o.max_hrank()){return false;}
            if (max_dims().size() != o.max_dims().size()){return false;}
            for (size_type i = 0; i < max_dims().size(); ++i){if (max_dim(i) < o.max_dim(i)){return false;}}
            return true;
        }

        void resize(size_type hrank, const std::vector<size_type> &mode_dims)
        {
            m_mode_capacity.resize(mode_dims.size());
            m_mode_dims.resize(mode_dims.size());
            size_type ndimen = 1;
            for (size_type i = 0; i < mode_dims.size(); ++i)
            {
                if (m_mode_capacity[i] < mode_dims[i]){m_mode_capacity[i] = mode_dims[i];}
                ndimen *= mode_dims[i];
                m_mode_dims[i] = mode_dims[i];
            }

            if (ndimen > m_max_dimen){m_max_dimen = ndimen;}
            if (hrank > m_max_hrank){m_max_hrank = hrank;}

            CALL_AND_HANDLE(ensure_capacity(ndimen * hrank), "Failed to resize a ttn_node_data object.  Error when growing its storage.");

            m_tensor.resize(make_mode_shape(mode_dims, hrank));
            refresh_views();
        }

        void reallocate(size_type max_hrank, const std::vector<size_type> &max_mode_dims)
        {
            m_mode_capacity = max_mode_dims;
            m_mode_dims.resize(max_mode_dims.size());
            size_type ndimen = 1;
            for (size_type i = 0; i < max_mode_dims.size(); ++i){ndimen *= max_mode_dims[i];}
            m_max_hrank = max_hrank;
            m_max_dimen = ndimen;
            m_tensor.reallocate(ndimen * max_hrank);
            refresh_views();
        }

        //realllocate it given another ttn node data object (but using the  allocation policy)
        template <typename U, typename be2>
        void reallocate_like(const ttn_node_data<U, be2> &i)
        {
            const auto &max_mode_dims = i.max_dims();
            m_mode_capacity = max_mode_dims;
            m_mode_dims.resize(max_mode_dims.size());
            size_type ndimen = 1;
            for (size_type d = 0; d < max_mode_dims.size(); ++d){ndimen *= max_mode_dims[d];}
            m_max_hrank = i.max_hrank();
            m_max_dimen = ndimen;
            const size_type target = i.allocate_full() ? (ndimen * m_max_hrank) : i.capacity();
            m_tensor.reallocate(target);
            CALL_AND_RETHROW(set_policy(i.policy()));
            refresh_views();
        }

        size_type nmodes() const { return m_mode_dims.size(); }

        bool check_sizes()
        {
            size_type dims = 1;
            for(size_type i = 0; i < m_mode_dims.size(); ++i){dims *= m_mode_dims[i];}
            return dims == this->shape(0);
        }

        size_type hrank(bool use_max_dim = false) const
        {
            if (!use_max_dim){return this->shape(1);}
            else{return m_max_hrank;}
        }
        size_type dimen(bool use_max_dim = false) const
        {
            if (!use_max_dim){return this->shape(0);}
            else{return this->m_max_dimen;}
        }
        size_type dim(size_type n, bool use_max_dim = false) const
        {
            if (!use_max_dim){return m_mode_dims[n];}
            else{return m_mode_capacity[n];}
        }
        const std::vector<size_type> &dims() const{return m_mode_dims;}

        void set_dim(size_type n, size_type dim)
        {
            ASSERT(dim <= this->m_mode_capacity[n], "Failed to set mode dim larger than maximum size.");
            this->m_mode_dims[n] = dim;
            resync_mode_shape();
        }

        void conj(){this->as_matrix() = linalg::conj(this->as_matrix());}
        size_type nelems(bool use_max_dim = false) const { return this->hrank(use_max_dim) * this->dimen(use_max_dim); }
        size_type nset() const { return 1; }
        size_type max_hrank() const { return m_max_hrank; }
        size_type max_dimen() const { return m_max_dimen; }
        size_type max_dim(size_type n) const { return m_mode_capacity[n]; }
        const std::vector<size_type> &max_dims() const { return m_mode_capacity; }

        //multiply for evaluating subtree size that avoids overflow
        static size_type saturating_dimension_product(size_type a, size_type b)
        {
            constexpr size_type ceiling = std::numeric_limits<size_type>::max();
            if (a == 0 || b == 0){return 0;}
            if (a > ceiling / b){return ceiling;}
            return a * b;
        }

        size_type true_dim() const { return m_true_dim; }
        void set_true_dim(size_type d) { m_true_dim = d; }

        size_type complement_true_dim() const { return m_complement_true_dim; }
        void set_complement_true_dim(size_type d) { m_complement_true_dim = d; }

        bool is_frozen() const { return m_is_frozen; }
        void set_frozen(bool frozen) { m_is_frozen = frozen; }

        linalg::reinterpreted_tensor<T, 1, backend> as_rank_1(bool use_max_dim = false)
        {
            if (!use_max_dim){return this->reinterpret_shape(dimen() * hrank());}
            else{return this->reinterpret_capacity(dimen(use_max_dim) * hrank(use_max_dim));}
        }

        linalg::reinterpreted_tensor<const T, 1, backend> as_rank_1(bool use_max_dim = false) const
        {
            if (!use_max_dim){return this->reinterpret_shape(dimen() * hrank());}
            else{return this->reinterpret_capacity(dimen(use_max_dim) * hrank(use_max_dim));}
        }

        linalg::reinterpreted_tensor<T, 2, backend> as_rank_2(bool use_max_dim = false)
        {
            if (!use_max_dim){return this->reinterpret_shape(dimen(), hrank());}
            else{return this->reinterpret_capacity(dimen(use_max_dim), hrank(use_max_dim));}
        }

        linalg::reinterpreted_tensor<const T, 2, backend> as_rank_2(bool use_max_dim = false) const
        {
            if (!use_max_dim){return this->reinterpret_shape(dimen(), hrank());}
            else{return this->reinterpret_capacity(dimen(use_max_dim), hrank(use_max_dim));}
        }

        std::array<size_type, 3> rank_3_shape(size_type mode, bool use_max_dim = false) const
        {
            ASSERT(mode <= nmodes(), "Failed to interpret ttn_node_data as rank 3 tensor.  The mode index is out of bounds.");

            std::array<size_type, 3> shape;
            if (mode < nmodes())
            {
                if (!use_max_dim)
                {
                    shape = std::array<size_type, 3>({{1, dim(mode), hrank()}});
                    for (size_type i = 0; i < mode; ++i){shape[0] *= dim(i);}
                    for (size_type i = mode + 1; i < nmodes(); ++i){shape[2] *= dim(i);}
                }
                else
                {
                    shape = std::array<size_type, 3>({{1, max_dim(mode), max_hrank()}});
                    for (size_type i = 0; i < mode; ++i){shape[0] *= max_dim(i);}
                    for (size_type i = mode + 1; i < nmodes(); ++i){shape[2] *= max_dim(i);}
                }
            }
            else
            {
                if (!use_max_dim){shape = std::array<size_type, 3>({{dimen(), hrank(), 1}});}
                else{shape = std::array<size_type, 3>({{max_dimen(), max_hrank(), 1}});}
            }
            return shape;
        }

        linalg::reinterpreted_tensor<T, 3, backend> as_rank_3(size_type mode, bool use_max_dim = false)
        {
            try
            {
                std::array<size_type, 3> shape = rank_3_shape(mode, use_max_dim);
                return this->reinterpret_shape(shape[0], shape[1], shape[2]);
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to reinterpret hierarchical tucker tensor node as a rank 3 tensor.");
            }
        }

        linalg::reinterpreted_tensor<const T, 3, backend> as_rank_3(size_type mode, bool use_max_dim = false) const
        {
            try
            {
                std::array<size_type, 3> shape = rank_3_shape(mode, use_max_dim);
                return this->reinterpret_shape(shape[0], shape[1], shape[2]);
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to reinterpret hierarchical tucker tensor node as a rank 3 tensor.");
            }
        }

        std::array<size_type, 4> rank_4_shape(size_type mode) const
        {
            ASSERT(mode < nmodes(), "Failed to interpret ttn_node_data as rank 4 tensor.  The mode index is out of bounds.");
            std::array<size_type, 4> shape{{1, dim(mode), 1, hrank()}};
            for (size_type i = 0; i < mode; ++i){shape[0] *= dim(i);}
            for (size_type i = mode + 1; i < nmodes(); ++i){shape[2] *= dim(i);}
            return shape;
        }

        linalg::reinterpreted_tensor<T, 4, backend> as_rank_4(size_type mode)
        {
            std::array<size_type, 4> shape = rank_4_shape(mode);
            return this->reinterpret_shape(shape[0], shape[1], shape[2], shape[3]);
        }

        linalg::reinterpreted_tensor<const T, 4, backend> as_rank_4(size_type mode) const
        {
            std::array<size_type, 4> shape = rank_4_shape(mode);
            return this->reinterpret_shape(shape[0], shape[1], shape[2], shape[3]);
        }

        std::array<size_type, 5> rank_5_shape(size_type modei, size_type modeo) const
        {
            ASSERT(modei <= nmodes() && modeo <= nmodes(), "Failed to interpret ttn_node_data as rank 5 tensor.  The mode index is out of bounds.");

            std::array<size_type, 5> shape;
            if (modeo < nmodes())
            {
                shape = std::array<size_type, 5>({{1, dim(modei), 1, dim(modeo), hrank()}});
                for (size_type i = 0; i < modei; ++i){shape[0] *= dim(i);}
                for (size_type i = modei + 1; i < modeo; ++i){shape[2] *= dim(i);}
                for (size_type i = modeo + 1; i < nmodes(); ++i){shape[4] *= dim(i);}
            }
            else
            {
                shape = std::array<size_type, 5> ({{1, dim(modei), 1, hrank(), 1}});
                for (size_type i = 0; i < modei; ++i){shape[0] *= dim(i);}
                for (size_type i = modei + 1; i < modeo; ++i){shape[2] *= dim(i);}
            }
            return shape;
        }

        linalg::reinterpreted_tensor<T, 5, backend> as_rank_5(size_type modei, size_type modeo)
        {
            try
            {
                ASSERT(modei != modeo, "The two mode indices must be different.")
                if(modei > modeo)
                {
                    size_type c = modei;
                    modei = modeo;
                    modeo = c;
                }
                std::array<size_type, 5> shape = rank_5_shape(modei, modeo);
                return this->reinterpret_shape(shape[0], shape[1], shape[2], shape[3], shape[4]);

            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to reinterpret hierarchical tucker tensor node as a rank 5 tensor.");
            }
        }

        linalg::reinterpreted_tensor<const T, 5, backend> as_rank_5(size_type modei, size_type modeo) const
        {
            try
            {
                ASSERT(modei <= nmodes() && modeo <= nmodes(), "Failed to interpret ttn_node_data as rank 5 tensor.  The mode index is out of bounds.");
                if(modei > modeo)
                {
                    size_type c = modei;
                    modei = modeo;
                    modeo = c;
                }
                std::array<size_type, 5> shape = rank_5_shape(modei, modeo);
                return this->reinterpret_shape(shape[0], shape[1], shape[2], shape[3], shape[4]);

            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to reinterpret hierarchical tucker tensor node as a rank 5 tensor.");
            }
        }

        matrix_view_type &as_matrix() { return m_matview; }
        const matrix_view_type &as_matrix() const { return m_matview; }


        void clear()
        {
            m_mode_dims.clear();
            m_tensor.clear();
            refresh_views();
        }

    public:
        //resize a bond of the tensor zeroing the tensor
        void resize_bond(size_type mode, size_type size)
        {
            try
            {
                if (mode == this->nmodes()){this->resize(size, this->dims());}
                else
                {
                    auto dims = this->dims();
                    dims[mode] = size;
                    this->resize(this->hrank(), dims);
                }
                this->as_matrix().fill_zeros();
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to expand tensor.");
            }
        }

        std::array<size_type, 3> expand_bond(size_type mode, size_type iadd, matrix_type &temp)
        {
            try
            {
                CALL_AND_HANDLE(temp.resize(this->shape(0), this->shape(1)), "Failed to resize temporary array.");
                CALL_AND_HANDLE(temp = this->as_matrix(), "Failed to copy array into temporary buffer.");

                auto atens = this->as_rank_3(mode);
                std::array<size_type, 3> _shape = atens.shape();
                if (mode == this->nmodes()){this->resize(this->hrank() + iadd, this->dims());}
                else
                {
                    auto dims = this->dims();
                    dims[mode] += iadd;
                    this->resize(this->hrank(), dims);
                }
                this->as_matrix().fill_zeros();
                linalg::backend_algebra<backend>::rank_3_strided_copy(temp.buffer(), _shape[0], _shape[1], _shape[2], this->as_matrix().buffer(), _shape[1] + iadd);
                return _shape;
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to expand tensor.");
            }
        }

        void expand_bond(size_type mode, size_type iadd, matrix_type &temp, linalg::random_engine<backend> &rng)
        {
            try
            {
                auto old_shape = this->as_rank_3(mode).shape();
                matrix_type pad;
                CALL_AND_HANDLE(pad.resize(iadd, old_shape[0] * old_shape[2]), "Failed to resize random padding buffer.");
                for (size_type i = 0; i < iadd; ++i) rng.fill_normal(pad[i]);
                const size_type naccepted = prepare_bond_padding(mode, pad, iadd);
                ASSERT(naccepted == iadd, "Random padding did not produce the requested numerical rank.");
                CALL_AND_RETHROW(append_bond_padding(mode, iadd, temp, pad));
                return;

            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to expand tensor.");
            }
        }

        template <typename RType>
        void generate_random_orthogonal(size_type mode, matrix_type &temp, linalg::random_engine<backend> &rng, RType &&r)
        {
            auto atens = this->as_rank_3(mode);
            temp.resize(this->shape(0), this->shape(1));
            auto ttens = temp.reinterpret_shape(atens.shape(1), atens.shape(0), atens.shape(2));

            CALL_AND_HANDLE(ttens = linalg::trans(atens, {1, 0, 2}), "Failed to transpose the atens object into utens.");
            auto tmat = ttens.reinterpret_shape(atens.shape(1), atens.shape(0) * atens.shape(2));

            CALL_AND_HANDLE(r.resize(tmat.shape(1)), "Failed to resize random vector.");
            using orthog = linalg::orthogonal_vector<T, backend>;
            CALL_AND_RETHROW(orthog::generate(tmat, r, rng));
        }

        void expand_bond(size_type mode, size_type iadd, matrix_type &temp, matrix_type &pad)
        {
            try
            {
                const size_type naccepted = prepare_bond_padding(mode, pad, iadd);
                if (naccepted != 0) CALL_AND_RETHROW(append_bond_padding(mode, naccepted, temp, pad));
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to expand tensor.");
            }
        }

        size_type prepare_bond_padding(size_type mode, matrix_type &pad, size_type nrequested)
        {
            auto atens = this->as_rank_3(mode);
            ASSERT(nrequested <= pad.shape(0), "Padding buffer has too few candidate rows.");
            ASSERT(pad.shape(1) == atens.shape(0) * atens.shape(2), "Padding vector dimension is incorrect.");
            matrix_type occ_buffer;
            CALL_AND_HANDLE(occ_buffer.resize(this->shape(0), this->shape(1)), "Failed to resize occupied padding buffer.");
            auto occ_tens = occ_buffer.reinterpret_shape(atens.shape(1), atens.shape(0), atens.shape(2));
            CALL_AND_HANDLE(occ_tens = linalg::trans(atens, {1, 0, 2}), "Failed to transpose occupied subspace for orthogonalisation.");
            auto occ = occ_tens.reinterpret_shape(atens.shape(1), atens.shape(0) * atens.shape(2));
            using orthog = linalg::orthogonal_vector<T, backend>;
            return orthog::orthogonalize_and_compact(occ, pad, nrequested);
        }

        void append_bond_padding(size_type mode, size_type iadd, matrix_type &temp, matrix_type &pad)
        {
            if (iadd == 0) return;
            auto atens = this->as_rank_3(mode);
            const auto old_shape = atens.shape();
            ASSERT(iadd <= pad.shape(0), "Padding buffer has too few rows.");
            ASSERT(pad.shape(1) == old_shape[0] * old_shape[2], "Padding vector dimension is incorrect.");
            std::array<size_type, 3> shape;
            CALL_AND_RETHROW(shape = this->expand_bond(mode, iadd, temp));
            linalg::backend_algebra<backend>::rank_3_strided_append(pad.buffer(), shape[0], shape[1], shape[2], iadd, this->m_tensor.buffer(), shape[1] + iadd);
        }

#ifdef CEREAL_LIBRARY_FOUND
    public:
        using buffer_writer_type = linalg::internal::buffer_writer_wrapper<device_value_type, backend>;

        // Save buffer helper
        struct matrix_base_serialisation_buffer
        {
            device_pointer buf;
            size_type sz;
            size_type cap;
            const shape_type *shp;

            template <typename archive>
            void save(archive &ar) const
            {
                auto bwriter = buffer_writer_type{buf, sz, cap};
                CALL_AND_HANDLE(ar(cereal::make_nvp("buffer", bwriter)), "Failed to serialise ttn_node_data object.  Error when serialising the data buffer.");
                CALL_AND_HANDLE(ar(cereal::make_nvp("shape", *shp)), "Failed to serialise ttn_node_data object.  Error when serialising the matricised shape.");
            }

            template <typename archive>
            void load(archive & /* ar */) { RAISE_EXCEPTION("A ttn_node_data matrix serialisation_buffer cannot be loaded."); }
        };

        template <typename archive>
        void save(archive &ar) const
        {
            matrix_base_serialisation_buffer serialisation_buffer{const_cast<device_pointer>(m_tensor.buffer()), m_tensor.size(), m_tensor.capacity(), &m_matshape};
            CALL_AND_HANDLE(ar(serialisation_buffer), "Failed to serialise ttn_node_data object.  Error when serialising the matrix contents.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("dims", m_mode_dims)), "Failed to serialise ttn_node_object object.  Error when serialising mode dimensions.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("capacity", m_mode_capacity)), "Failed to serialise ttn_node_object object.  Error when serialising mode dimensions.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("maxhrank", m_max_hrank)), "Failed to serialise ttn_node_object object.  Error when serialising mode dimensions.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("maxdimen", m_max_dimen)), "Failed to serialise ttn_node_object object.  Error when serialising mode dimensions.");
        }

        template <typename archive>
        void load(archive &ar)
        {
            matrix_type tmp;
            CALL_AND_HANDLE(ar(tmp), "Failed to deserialise ttn_node_data object.  Error when deserialising the matrix contents.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("dims", m_mode_dims)), "Failed to serialise ttn_node_object object.  Error when serialising mode dimensions.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("capacity", m_mode_capacity)), "Failed to serialise ttn_node_object object.  Error when serialising mode dimensions.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("maxhrank", m_max_hrank)), "Failed to serialise ttn_node_object object.  Error when serialising mode dimensions.");
            CALL_AND_HANDLE(ar(cereal::make_nvp("maxdimen", m_max_dimen)), "Failed to serialise ttn_node_object object.  Error when serialising mode dimensions.");
            CALL_AND_HANDLE(load_from_matrix(tmp), "Failed to deserialise ttn_node_data object.  Error when adopting the deserialised buffer.");

            m_policy = capacity_policy{};
            m_policy.allocate_full = (m_tensor.capacity() >= logical_capacity());
            refresh_views();
            resync_mode_shape();
            refresh_views();
        }

    protected:
        void load_from_matrix(const matrix_type &tmp)
        {
            m_tensor.clear();
            if (tmp.capacity() != 0){CALL_AND_HANDLE(m_tensor.allocate(tmp.capacity()), "Failed to allocate the storage of a deserialised ttn_node_data object.");}
            const shape_type mshape{{tmp.shape(0), tmp.shape(1)}};
            CALL_AND_HANDLE(m_tensor.resize(mshape), "Failed to shape the storage of a deserialised ttn_node_data object.");
            if (tmp.size() != 0)
            {
                using memtransfer = linalg::memory::transfer<backend, backend>;
                CALL_AND_HANDLE(memtransfer::copy(static_cast<const_device_pointer>(tmp.buffer()), tmp.size(), m_tensor.buffer()), "Failed to copy the deserialised buffer into the storage of a ttn_node_data object.");
            }
        }

#endif

    public:
        void set_identity()
        {
            linalg::matrix<T, linalg::blas_backend> ch(this->size(0), this->size(1));
            for (size_type i = 0; i < this->size(0); ++i)
            {
                for (size_type j = 0; j < this->size(1); ++j){ch(i, j) = (i == j ? 1.0 : 0.0);}
            }
            this->operator=(ch);
        }

        void set_random(linalg::random_engine<backend> &rng){CALL_AND_HANDLE(rng.fill_normal(m_tensor), "Failed to fill node with random normal values.");}

        void set_node_state(size_type i, linalg::random_engine<backend> &rng, bool random_unoccupied_initialisation = false)
        {
            size_type s1 = this->shape(0);
            size_type s2 = this->shape(1);

            if (random_unoccupied_initialisation)
            {
                using orthog = linalg::orthogonal_vector<T, backend>;
                linalg::vector<T, linalg::blas_backend> ct(s1);
                ct.fill_zeros();
                ct(i) = T(1.0);
                linalg::matrix<T, backend> cte(s2, s1);
                CALL_AND_HANDLE(cte[0] = ct, "Failed to set first row of results.");
                CALL_AND_RETHROW(orthog::pad_random(cte, 1, rng));
                this->as_matrix() = linalg::trans(cte);
            }
            else
            {
                linalg::matrix<T, linalg::blas_backend> ct(s1, s2);
                ct.fill_zeros();
                ct(i, 0) = T(1.0);

                size_type cu = i;
                size_type cd = i;

                for (size_type j = 1; j < s2; ++j)
                {
                    // for even numbers first attempt to add states with larger excitations and if we have reached the end add fewer excitations
                    if (j % 2 == 0)
                    {
                        if (cu + 1 != s1)
                        {
                            cu += 1;
                            ct(cu, j) = T(1.0);
                        }
                        else if (cd != 0)
                        {
                            cd -= 1;
                            ct(cd, j) = T(1.0);
                        }
                        else
                        {
                            RAISE_EXCEPTION("Failed to set node state unable to set unoccupied vectors.");
                        }
                    }
                    // for odd numbers attempt to add states with fewer excitations and if we have reached the end add states with more excitations
                    else
                    {
                        if (cd != 0)
                        {
                            cd -= 1;
                            ct(cd, j) = T(1.0);
                        }
                        else if (cu + 1 != s1)
                        {
                            cu += 1;
                            ct(cu, j) = T(1.0);
                        }
                        else
                        {
                            RAISE_EXCEPTION("Failed to set node state unable to set unoccupied vectors.");
                        }
                    }
                }
                this->as_matrix() = ct;
            }
        }

        template <typename U, typename be>
        void set_node_vector(const linalg::vector<U, be> &psi0, linalg::random_engine<backend> &rng)
        {
            size_type s1 = this->shape(0);
            size_type s2 = this->shape(1);

            linalg::vector<T, be> _psi0(psi0);
            linalg::matrix<T, backend> ct(s2, s1);
            ct.fill_zeros();
            CALL_AND_HANDLE(ct[0] = _psi0, "Failed to assign psi0 in htucker.");
            using orthog = linalg::orthogonal_vector<T, backend>;
            CALL_AND_RETHROW(orthog::pad_random(ct, 1, rng));

            this->as_matrix() = linalg::trans(ct);
        }

        void set_node_purification(linalg::random_engine<backend> &rng)
        {
            size_type s1 = this->shape(0);
            size_type s2 = this->shape(1);

            linalg::vector<T, linalg::blas_backend> ct(s1);
            ct.fill_zeros();
            size_type ns = static_cast<size_type>(std::sqrt(s1));
            ASSERT(ns * ns == s1, "Cannot setup purification.  The node does not have square local dimension and consequently can not handle a composite system, ancilla state.");
            for (size_t i = 0; i < ns; ++i)
            {
                ct(i * ns + ((i + 1) % ns)) = 1.0 / std::sqrt(ns);
            }
            linalg::matrix<T, backend> cte(s2, s1);
            CALL_AND_HANDLE(cte[0] = ct, "Failed to set first row of results.");
            using orthog = linalg::orthogonal_vector<T, backend>;
            CALL_AND_RETHROW(orthog::pad_random(cte, 1, rng));
            this->as_matrix() = linalg::trans(cte);
        }

        // The sizes used for allocating orthogonality sizes
        static void query_node_sizes(const ttn_node_data<T, backend> &a, std::array<size_type, 3> &sizes, bool is_leaf = false)
        {
            const bool use_max = a.allocate_full();
            size_type _size = a.size();
            if (_size > sizes[0]){sizes[0] = _size;}
            size_type _capacity = a.capacity();
            if (_capacity > sizes[1]){sizes[1] = _capacity;}

            size_type dim2i = a.hrank(use_max) * a.hrank(use_max);
            if (dim2i > sizes[2]){sizes[2] = dim2i;}

            if (!is_leaf)
            {
                for (size_type i = 0; i < a.nmodes(); ++i)
                {
                    dim2i = a.dim(i, use_max) * a.dim(i, use_max);
                    if (dim2i > sizes[2]){sizes[2] = dim2i;}
                }
            }
        }

    protected:
        //Resize for set_matrix()
        template <typename C>
        void set_matrix_impl(const C &src)
        {
            const auto &sshape = src.shape();
            const size_type d = sshape[0];
            const size_type h = sshape[1];
            const size_type n = d * h;

            (void)n;
            const shape_type mshape{{d, h}};
            // default allocate_full mode.
            CALL_AND_HANDLE(ensure_capacity(n), "Failed to grow the storage of a ttn_node_data object before setting its matrix.");
            CALL_AND_HANDLE(m_tensor.resize(mshape), "Failed to reshape the storage of a ttn_node_data object.");
            auto view = m_tensor.reinterpret_shape(d, h);
            CALL_AND_HANDLE(view = src, "Failed to copy the source into the storage of a ttn_node_data object.");
        }

    protected:
        template <typename Itype, typename Atype>
        typename std::enable_if<std::is_integral<Itype>::value, void>::type
        setup_data_from_topology_node(const ntree_node<ntree<Itype, Atype>> &tree_iter, const ntree_node<ntree<Itype, Atype>> &capacity_iter, size_type ndims, bool purification = false, bool allocate_full = true)
        {
            this->m_policy.allocate_full = allocate_full;
            this->m_mode_dims.resize(ndims);
            this->m_mode_capacity.resize(ndims);

            // first we need to go ahead and determine the size of the transfer or basis matrix corresponding to the current node.
            size_type size1 = tree_iter.value();
            size_type size2 = 1;

            // iterate over both the children of the node and the array storing the node info and set the
            // number of primitive functions in the node info array
            size_type index2 = 0;
            for (auto &topology_child : tree_iter)
            {
                size2 *= topology_child.value();
                this->m_mode_dims[index2] = topology_child.value();
                ++index2;
            }

            size_type capacity1 = capacity_iter.value();
            size_type capacity2 = 1;
            index2 = 0;
            for (auto &capacity_child : capacity_iter)
            {
                capacity2 *= capacity_child.value();
                this->m_mode_capacity[index2] = capacity_child.value();
                ++index2;
            }

            // if we are at a leaf node and are a purification square the local hilbert space
            if (ndims == 1 && purification)
            {
                size_type mdim = this->m_mode_dims[0];
                size2 *= mdim;
                this->m_mode_dims[0] *= mdim;

                size_t cdim = this->m_mode_capacity[0];
                capacity2 *= cdim;
                this->m_mode_capacity[0] *= cdim;
            }

            this->m_max_hrank = capacity1;
            this->m_max_dimen = capacity2;

            ASSERT(size1 <= size2, "Failed to construct the ttn.  No single subtensor in the ttn can have a larger hierarchical rank than it has basis functions.");

            // allocate_full allocates maximum size
            m_tensor.reallocate(allocate_full ? capacity2 * capacity1 : size2 * size1);
            m_tensor.resize(make_mode_shape(this->m_mode_dims, size1));
            refresh_views();
            this->fill_zeros();
        }

        template <typename Itype, typename Atype>
        typename std::enable_if<std::is_integral<Itype>::value, void>::type
        setup_data_from_topology_node(const ntree_node<ntree<std::vector<Itype>, Atype>> &tree_iter, const ntree_node<ntree<std::vector<Itype>, Atype>> &capacity_iter, size_type ndims, size_type ind, bool purification = false, bool allocate_full = true)
        {
            this->m_policy.allocate_full = allocate_full;
            this->m_mode_dims.resize(ndims);
            this->m_mode_capacity.resize(ndims);

            // first we need to go ahead and determine the size of the transfer or basis matrix corresponding to the current node.
            size_type size1 = tree_iter.value()[ind];
            size_type size2 = 1;

            // iterate over both the children of the node and the array storing the node info and set the
            // number of primitive functions in the node info array
            size_type index2 = 0;
            for (auto &topology_child : tree_iter)
            {
                size2 *= topology_child.value()[ind];
                this->m_mode_dims[index2] = topology_child.value()[ind];
                ++index2;
            }

            size_type capacity1 = capacity_iter.value()[ind];
            size_type capacity2 = 1;
            index2 = 0;
            for (auto &capacity_child : capacity_iter)
            {
                capacity2 *= capacity_child.value()[ind];
                this->m_mode_capacity[index2] = capacity_child.value()[ind];
                ++index2;
            }

            // if we are at a leaf node and are a purification square the local hildbert space
            if (ndims == 1 && purification)
            {
                size_type mdim = this->m_mode_dims[0];
                size2 *= mdim;
                this->m_mode_dims[0] *= mdim;

                size_t cdim = this->m_mode_capacity[0];
                capacity2 *= cdim;
                this->m_mode_capacity[0] *= cdim;
            }

            this->m_max_hrank = capacity1;
            this->m_max_dimen = capacity2;

            ASSERT(size1 <= size2, "Failed to construct the ttn.  No single subtensor in the ttn can have a larger hierarchical rank than it has basis functions.");

            // allocate_full allocates maximum size
            m_tensor.reallocate(allocate_full ? capacity2 * capacity1 : size2 * size1);
            m_tensor.resize(make_mode_shape(this->m_mode_dims, size1));
            refresh_views();
            this->fill_zeros();
        }
    };


    // View for the ttn node object - non writable
    template <typename T, typename backend = linalg::blas_backend>
    class ttn_node_data_view
    {
    public:
        using value_type = T;
        using backend_type = backend;
        using size_type = typename linalg::traits<backend>::size_type;
        using matrix_view_type = linalg::reinterpreted_tensor<const T, 2, backend>;
        using device_value_type = typename linalg::device_type<T, backend>::type;
        using buffer_type = const device_value_type *;

    private:
        buffer_type m_buffer;
        size_type m_dimen;
        size_type m_hrank;
        const std::vector<size_type> *m_mode_dims;

    public:
        ttn_node_data_view() : m_buffer(nullptr), m_dimen(0), m_hrank(0), m_mode_dims(nullptr) {}

        ttn_node_data_view(buffer_type buffer, size_type dimen, size_type hrank,const std::vector<size_type> &mode_dims) : ttn_node_data_view()
        {
            bind_metadata(dimen, hrank, mode_dims);
            rebind(buffer);
        }

        void bind_metadata(size_type dimen, size_type hrank, const std::vector<size_type> &mode_dims)
        {
            size_type mode_product = 1;
            for (const size_type mode_dim : mode_dims)
            {
                ASSERT(mode_dim == 0 || mode_product <= std::numeric_limits<size_type>::max() / mode_dim, "A node data view has overflowing mode dimensions.");
                mode_product *= mode_dim;
            }
            ASSERT(mode_product == dimen, "A node data view has inconsistent mode dimensions.");
            ASSERT(hrank == 0 || dimen <= std::numeric_limits<size_type>::max() / hrank,"A node data view has overflowing matrix dimensions.");
            m_dimen = dimen;
            m_hrank = hrank;
            m_mode_dims = &mode_dims;
            m_buffer = nullptr;
        }

        void rebind(buffer_type buffer)
        {
            ASSERT(m_mode_dims != nullptr, "A node data view requires bound metadata before rebinding storage.");
            ASSERT(m_dimen == 0 || m_hrank == 0 || buffer != nullptr,"A non-empty node data view requires a non-null buffer.");
            m_buffer = buffer;
        }

        ttn_node_data_view(const ttn_node_data<T, backend> &node) : ttn_node_data_view(node.buffer(), node.dimen(), node.hrank(), node.dims()) {}

        size_type nmodes() const { return m_mode_dims->size(); }
        size_type dimen(bool = false) const { return m_dimen; }
        size_type hrank(bool = false) const { return m_hrank; }
        size_type dim(size_type n, bool = false) const { return (*m_mode_dims)[n]; }
        const std::vector<size_type> &dims() const { return *m_mode_dims; }
        size_type shape(size_type n) const
        {
            ASSERT(n < 2, "A node data view only has matrix dimensions 0 and 1.");
            return n == 0 ? m_dimen : m_hrank;
        }
        size_type size() const { return m_dimen * m_hrank; }
        size_type nelems() const { return size(); }

        matrix_view_type as_matrix() const{return matrix_view_type(m_dimen * m_hrank, true, m_buffer, m_dimen, m_hrank);}

        linalg::reinterpreted_tensor<const T, 3, backend> as_rank_3(size_type mode, bool = false) const
        {
            ASSERT(mode <= nmodes(), "Failed to interpret node data view as rank 3 tensor. The mode index is out of bounds.");
            if (mode == nmodes()){return linalg::reinterpreted_tensor<const T, 3, backend>(m_dimen * m_hrank, true, m_buffer, m_dimen, m_hrank, 1);}

            size_type left = 1;
            size_type right = 1;
            for (size_type i = 0; i < mode; ++i){left *= dim(i);}
            for (size_type i = mode + 1; i < nmodes(); ++i){right *= dim(i);}
            return linalg::reinterpreted_tensor<const T, 3, backend>(m_dimen * m_hrank, true, m_buffer, left, dim(mode), right * m_hrank);
        }
    };

    // Writable ttn view
    template <typename T, typename backend = linalg::blas_backend>
    class ttn_node_data_mutable_view
    {
    public:
        using value_type = T;
        using backend_type = backend;
        using size_type = typename linalg::traits<backend>::size_type;
        using matrix_view_type = linalg::reinterpreted_tensor<T, 2, backend>;
        using device_value_type = typename linalg::device_type<T, backend>::type;
        using buffer_type = device_value_type *;

    private:
        buffer_type m_buffer;
        size_type m_dimen;
        size_type m_hrank;
        const std::vector<size_type> *m_mode_dims;

    public:
        ttn_node_data_mutable_view() : m_buffer(nullptr), m_dimen(0), m_hrank(0), m_mode_dims(nullptr) {}

        ttn_node_data_mutable_view(buffer_type buffer, size_type dimen, size_type hrank, const std::vector<size_type> &mode_dims) : ttn_node_data_mutable_view()
        {
            bind_metadata(dimen, hrank, mode_dims);
            rebind(buffer);
        }

        void bind_metadata(size_type dimen, size_type hrank, const std::vector<size_type> &mode_dims)
        {
            size_type mode_product = 1;
            for (const size_type mode_dim : mode_dims)
            {
                ASSERT(mode_dim == 0 || mode_product <= std::numeric_limits<size_type>::max() / mode_dim, "A mutable node data view has overflowing mode dimensions.");
                mode_product *= mode_dim;
            }
            ASSERT(mode_product == dimen, "A mutable node data view has inconsistent mode dimensions.");
            ASSERT(hrank == 0 || dimen <= std::numeric_limits<size_type>::max() / hrank, "A mutable node data view has overflowing matrix dimensions.");
            m_dimen = dimen;
            m_hrank = hrank;
            m_mode_dims = &mode_dims;
            m_buffer = nullptr;
        }

        void rebind(buffer_type buffer)
        {
            ASSERT(m_mode_dims != nullptr, "A mutable node data view requires bound metadata before rebinding storage.");
            ASSERT(m_dimen == 0 || m_hrank == 0 || buffer != nullptr, "A non-empty mutable node data view requires a non-null buffer.");
            m_buffer = buffer;
        }

        size_type nmodes() const { return m_mode_dims->size(); }
        size_type dimen(bool = false) const { return m_dimen; }
        size_type hrank(bool = false) const { return m_hrank; }
        size_type dim(size_type n, bool = false) const { return (*m_mode_dims)[n]; }
        const std::vector<size_type> &dims() const { return *m_mode_dims; }
        size_type shape(size_type n) const
        {
            ASSERT(n < 2, "A mutable node data view only has matrix dimensions 0 and 1.");
            return n == 0 ? m_dimen : m_hrank;
        }
        size_type size() const { return m_dimen * m_hrank; }
        size_type nelems() const { return size(); }

        matrix_view_type as_matrix() const{return matrix_view_type(m_dimen * m_hrank, true, m_buffer, m_dimen, m_hrank);}

        void fill_zeros() { as_matrix().fill_zeros(); }

        template <typename rhs_type>
        ttn_node_data_mutable_view &operator+=(const rhs_type &rhs)
        {
            as_matrix() += rhs;
            return *this;
        }
    };

    template <typename T, typename backend>
    typename std::enable_if<std::is_same<backend, linalg::blas_backend>::value, std::ostream &>::type
    operator<<(std::ostream &os, const ttn_node_data<T, backend> &t)
    {
        os << "dims: " << "[ ";
        for (size_t i = 0; i < t.nmodes(); ++i)
        {
            os << t.dim(i) << (i + 1 != t.nmodes() ? ", " : "]");
        }
        os << std::endl;
        linalg::matrix<T, backend> tm(t.as_matrix());
        os << tm << std::endl;
        return os;
    }

#ifdef PYTTN_BUILD_CUDA
    template <typename T, typename backend>
    typename std::enable_if<std::is_same<backend, linalg::cuda_backend>::value, std::ostream &>::type
    operator<<(std::ostream &os, const ttn_node_data<T, backend> &t)
    {
        ttn_node_data<T, linalg::blas_backend> odata(t);
        os << odata;
        return os;
    }
#endif

}

#include "node_traits/ttn_node_traits.hpp"
#include "node_traits/tensor_node_traits.hpp"
#include "../orthogonality/decomposition_engine.hpp"
#include "../orthogonality/root_to_leaf_decomposition.hpp"
#include "../orthogonality/leaf_to_root_decomposition.hpp"

namespace ttns
{

    template <template <typename, typename> class node_data_type, typename T, typename backend>
    class ttn_node_helper
    {
    public:
        using matrix_type = linalg::matrix<T, backend>;
        using value_type = node_data_type<T, backend>;
        using tree_type = tree_base<value_type>;
        using base_type = tree_node_base<tree_type>;
        using size_type = typename linalg::traits<backend>::size_type;
        using real_type = typename linalg::get_real_type<T>::type;
        using node_type = typename tree_type::node_type;
        using orthogonality_type = typename node_type::orthogonality_type;

        using engine_type = orthogonality::decomposition_engine<T, backend, std::is_same<backend, linalg::blas_backend>::value>;
        using r2l_core = orthogonality::root_to_leaf_decomposition_engine<T, backend>;
        using l2r_core = orthogonality::leaf_to_root_decomposition_engine<T, backend>;

        template <typename Function>
        static void for_each_set(node_type &A, orthogonality_type &orth, Function &&f)
        {
            size_type requested_nthreads = orth.parallelise() ? orth.nthreads() : 1;
            dispatch_work_items<backend>(A.nset(), requested_nthreads, 0, std::forward<Function>(f));
        }

        template <typename Function>
        static void for_each_selected_set(node_type &/*A*/, orthogonality_type &orth, const multiset_action_selection &selection, Function &&f)
        {
            ASSERT(selection.bound(), "Cannot dispatch an unbound multiset selection.");
            const auto &ids = selection.active_output_rows();
            const size_type nactive = ids.size();
            ASSERT(nactive > 0, "A selected multiset operation requires an active set.");
            size_type requested_nthreads = orth.parallelise() ? orth.nthreads() : 1;
            dispatch_work_items<backend>(nactive, requested_nthreads, 0, [&](size_type ai, size_type tid)
            {
                f(ids[ai], tid);
            });
        }

    public:
        static void decompose_down(node_type &A, orthogonality_type &orth, size_type mode, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false)
        {
            orth.resize_data(A);
            for_each_set(A, orth, [&](size_type i, size_type tid)
            {
                CALL_AND_HANDLE( r2l_core::evaluate(orth.eng(tid), A.dataview(i), orth.U(i), orth.R(i), orth.S(i), orth.work(i), mode, tol, nchi, true, orth.truncation_mode(), save_svd), "Failed to compute the root to leaf decomposition for a node.");
            });
            orth.most_recent_node() = A.id();
        }

        static void decompose_down(node_type &A, orthogonality_type &orth, size_type mode, const multiset_action_selection &selection, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false)
        {
            orth.resize_data(A);
            for_each_selected_set(A, orth, selection, [&](size_type i, size_type tid)
            { CALL_AND_HANDLE(r2l_core::evaluate(orth.eng(tid), A.dataview(i), orth.U(i), orth.R(i), orth.S(i), orth.work(i), mode, tol, nchi, true, orth.truncation_mode(), save_svd), "Failed to compute the selected root to leaf decomposition."); });
            orth.most_recent_node() = A.id();
        }

        //Determine if bond is saturated to capacity, in which case use QR instead of SVD
        static bool bond_at_capacity_down(const node_type &A, size_type mode, size_type i)
        {
            const auto &pa = A.dataview(i);
            const auto &ch = A[mode].dataview(i);
            return (pa.dim(mode) >= pa.max_dim(mode)) || (ch.hrank() >= ch.max_hrank());
        }
        static bool bond_at_capacity_up(const node_type &A, size_type i)
        {
            const auto &d = A.dataview(i);
            return d.hrank() >= d.max_hrank();
        }

        // decompose_down + apply_to_node
        static void decompose_down_and_apply_to_node(node_type &A, orthogonality_type &orth, size_type mode, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false)
        {
            orth.resize_data(A);
            for_each_set(A, orth, [&](size_type i, size_type tid)
            {
                CALL_AND_HANDLE(r2l_core::evaluate(orth.eng(tid), A.dataview(i), orth.U(i), orth.R(i), orth.S(i), orth.work(i), mode, tol, nchi, true, orth.truncation_mode(), save_svd, false, orth.decomposition_mode(), bond_at_capacity_down(A, mode, i)),
                    "Failed to compute the root to leaf decomposition for a node.");
                CALL_AND_HANDLE(r2l_core::apply_to_node(A.dataview(i), orth.U(i)),
                    "Failed to apply result of decomposition to node.");
            });
            orth.most_recent_node() = A.id();
        }

        static void decompose_down_and_apply_to_node(node_type &A, orthogonality_type &orth, size_type mode, const multiset_action_selection &selection, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false)
        {
            orth.resize_data(A);
            for_each_selected_set(A, orth, selection, [&](size_type i, size_type tid)
            {
                CALL_AND_HANDLE(r2l_core::evaluate(orth.eng(tid), A.dataview(i), orth.U(i), orth.R(i), orth.S(i), orth.work(i), mode, tol, nchi, true, orth.truncation_mode(), save_svd, false, orth.decomposition_mode(), bond_at_capacity_down(A, mode, i)), "Failed to compute the selected root to leaf decomposition.");
                CALL_AND_HANDLE(r2l_core::apply_to_node(A.dataview(i), orth.U(i)), "Failed to apply selected decomposition to node.");
            });
            orth.most_recent_node() = A.id();
        }

        static void decompose_up(node_type &A, orthogonality_type &orth, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false)
        {
            orth.resize_data(A);
            for_each_set(A, orth, [&](size_type i, size_type tid)
            {
                CALL_AND_HANDLE(l2r_core::evaluate(orth.eng(tid), A.dataview(i), orth.U(i), orth.R(i), orth.S(i), tol, nchi, true, orth.truncation_mode(), save_svd),
                    "Failed to evaluate the leaf_to_root_decomposition for a given node.");
            });
            orth.most_recent_node() = A.id();
        }

        static void decompose_up(node_type &A, orthogonality_type &orth, const multiset_action_selection &selection, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false)
        {
            orth.resize_data(A);
            for_each_selected_set(A, orth, selection, [&](size_type i, size_type tid)
            { CALL_AND_HANDLE(l2r_core::evaluate(orth.eng(tid), A.dataview(i), orth.U(i), orth.R(i), orth.S(i), tol, nchi, true, orth.truncation_mode(), save_svd), "Failed to compute the selected leaf to root decomposition."); });
            orth.most_recent_node() = A.id();
        }

        // decompose_up + apply_to_node
        static void decompose_up_and_apply_to_node(node_type &A, orthogonality_type &orth, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false)
        {
            orth.resize_data(A);
            for_each_set(A, orth, [&](size_type i, size_type tid)
            {
                CALL_AND_HANDLE(l2r_core::evaluate(orth.eng(tid), A.dataview(i), orth.U(i), orth.R(i), orth.S(i), tol, nchi, true, orth.truncation_mode(), save_svd, orth.decomposition_mode(), bond_at_capacity_up(A, i)),
                    "Failed to evaluate the leaf_to_root_decomposition for a given node.");
                CALL_AND_HANDLE(r2l_core::apply_to_node(A.dataview(i), orth.U(i)),
                    "Failed to apply result of decomposition to node.");
            });
            orth.most_recent_node() = A.id();
        }

        static void decompose_up_and_apply_to_node(node_type &A, orthogonality_type &orth, const multiset_action_selection &selection, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false)
        {
            orth.resize_data(A);
            for_each_selected_set(A, orth, selection, [&](size_type i, size_type tid)
            {
                CALL_AND_HANDLE(l2r_core::evaluate(orth.eng(tid), A.dataview(i), orth.U(i), orth.R(i), orth.S(i), tol, nchi, true, orth.truncation_mode(), save_svd, orth.decomposition_mode(), bond_at_capacity_up(A, i)), "Failed to compute the selected leaf to root decomposition.");
                CALL_AND_HANDLE(r2l_core::apply_to_node(A.dataview(i), orth.U(i)), "Failed to apply selected decomposition to node.");
            });
            orth.most_recent_node() = A.id();
        }

        /*
         * Function for applying results of orthogonality decomposition to a node
         */
        static void apply_to_node(node_type &A, orthogonality_type &orth)
        {
            for_each_set(A, orth, [&](size_type i, size_type)
            {
                CALL_AND_HANDLE(
                    r2l_core::apply_to_node(A.dataview(i), orth.U(i)),
                    "Failed to apply result of decomposition to node.");
            });
        }

        static void apply_to_node(node_type &A, orthogonality_type &orth, const multiset_action_selection &selection)
        {
            for_each_selected_set(A, orth, selection, [&](size_type i, size_type)
            { CALL_AND_HANDLE(r2l_core::apply_to_node(A.dataview(i), orth.U(i)), "Failed to apply selected decomposition to node."); });
        }

        /*
         * Functions for applying bond matrix.  Here we implement four functions that allow for us to apply bond matrices above this node
         * either to this node or its parent, or apply bond matrices below this node either to this node or its child
         */
        // apply the bond matrix stored in orth to the parent of this node.
        static void apply_bond_matrix_to_parent(node_type &A, orthogonality_type &orth)
        {
            ASSERT(orth.most_recent_node() == A.id(), "Cannot apply bond matrix to parent.  The most recently decomposed node is not this node.");
            // apply the action of the current bond matrix to the node.  Here this applies the matrix along the bond pointing down into the node
            for_each_set(A, orth, [&](size_type i, size_type)
            {
                CALL_AND_HANDLE(
                    l2r_core::apply_bond_matrix(A.dataview(i), A.parent().dataview(i), A.child_id(), orth.R(i), orth.work(i)),
                    "Failed to apply bond matrix downwards along the bond.");
            });
        }

        static void apply_bond_matrix_to_parent(node_type &A, orthogonality_type &orth, const multiset_action_selection &selection)
        {
            ASSERT(orth.most_recent_node() == A.id(), "Cannot apply selected bond matrix to parent from an unrelated node.");
            for_each_selected_set(A, orth, selection, [&](size_type i, size_type)
            { CALL_AND_HANDLE(l2r_core::apply_bond_matrix(A.dataview(i), A.parent().dataview(i), A.child_id(), orth.R(i), orth.work(i)), "Failed to apply selected bond matrix to parent."); });
        }

        // apply the bond matrix stored in orth from the parent of this node
        static void apply_bond_matrix_from_parent(node_type &A, orthogonality_type &orth)
        {
            ASSERT(orth.most_recent_node() == A.parent().id(), "Cannot apply bond matrix from parent.  The most recently decomposed node is not the parent of this node.");
            for_each_set(A, orth, [&](size_type i, size_type)
            {
                CALL_AND_HANDLE(
                    r2l_core::apply_bond_matrix(A.dataview(i), orth.R(i), orth.work(i)),
                    "Failed to apply bond matrix downwards along the bond.");
            });
        }

        static void apply_bond_matrix_from_parent(node_type &A, orthogonality_type &orth, const multiset_action_selection &selection)
        {
            ASSERT(orth.most_recent_node() == A.parent().id(), "Cannot apply selected bond matrix from an unrelated parent.");
            for_each_selected_set(A, orth, selection, [&](size_type i, size_type)
            { CALL_AND_HANDLE(r2l_core::apply_bond_matrix(A.dataview(i), orth.R(i), orth.work(i)), "Failed to apply selected bond matrix from parent."); });
        }

        static void apply_bond_matrix_to_child(node_type &A, orthogonality_type &orth, size_type mode)
        {
            ASSERT(orth.most_recent_node() == A.id(), "Cannot apply bond matrix to child.  The most recently decomposed node is not this node.");
            // apply the action of the current bond matrix to the node.  Here this applies the matrix along the bond pointing down into the node
            for_each_set(A, orth, [&](size_type i, size_type)
            {
                CALL_AND_HANDLE(
                    r2l_core::apply_bond_matrix(A[mode].dataview(i), orth.R(i), orth.work(i)),
                    "Failed to apply bond matrix downwards along the bond.");
            });
        }

        static void apply_bond_matrix_to_child(node_type &A, orthogonality_type &orth, size_type mode, const multiset_action_selection &selection)
        {
            ASSERT(orth.most_recent_node() == A.id(), "Cannot apply selected bond matrix to child from an unrelated node.");
            for_each_selected_set(A, orth, selection, [&](size_type i, size_type)
            { CALL_AND_HANDLE(r2l_core::apply_bond_matrix(A[mode].dataview(i), orth.R(i), orth.work(i)), "Failed to apply selected bond matrix to child."); });
        }

        static void apply_bond_matrix_from_child(node_type &A, orthogonality_type &orth, size_type mode)
        {
            ASSERT(orth.most_recent_node() == A[mode].id(), "Cannot apply bond matrix from child.  The most recently decomposed node is not the expected child of this node.");
            // apply the action of the current bond matrix to the node.  Here this applies the matrix along the bond pointing down into the node
            for_each_set(A, orth, [&](size_type i, size_type)
            {
                CALL_AND_HANDLE(
                    l2r_core::apply_bond_matrix(A[mode].dataview(i), A.dataview(i), mode, orth.R(i), orth.work(i)),
                    "Failed to apply bond matrix downwards along the bond.");
            });
        }

        static void apply_bond_matrix_from_child(node_type &A, orthogonality_type &orth, size_type mode, const multiset_action_selection &selection)
        {
            ASSERT(orth.most_recent_node() == A[mode].id(), "Cannot apply selected bond matrix from an unrelated child.");
            for_each_selected_set(A, orth, selection, [&](size_type i, size_type)
            { CALL_AND_HANDLE(l2r_core::apply_bond_matrix(A[mode].dataview(i), A.dataview(i), mode, orth.R(i), orth.work(i)), "Failed to apply selected bond matrix from child."); });
        }

        /*
         * Functions for handling the movement of the orthogonality centre up or down
         */
        static void shift_orthogonality_down(node_type &A, orthogonality_type &orth, size_type mode, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false)
        {
            for_each_set(A, orth, [&](size_type i, size_type tid)
            {
                CALL_AND_HANDLE(
                    r2l_core::evaluate(orth.eng(tid), A.dataview(i), orth.U(i), orth.R(i), orth.S(i), orth.work(i), mode, tol, nchi, true, orth.truncation_mode(), save_svd),
                    "Failed to compute the root to leaf decomposition for a node.");

                // now we need to apply to node and apply the bond matrix enforcing truncation
                CALL_AND_HANDLE(
                    r2l_core::apply_with_truncation(A.dataview(i), A[mode].dataview(i), mode, orth.R(i), orth.U(i)),
                    "Failed to apply the result of the root to leaf decomposition imposing the correct truncation.");
            });
            orth.most_recent_node() = A.id();
        }

        static void shift_orthogonality_down(node_type &A, orthogonality_type &orth, size_type mode, const multiset_action_selection &selection, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false)
        {
            for_each_selected_set(A, orth, selection, [&](size_type i, size_type tid)
            {
                CALL_AND_HANDLE(r2l_core::evaluate(orth.eng(tid), A.dataview(i), orth.U(i), orth.R(i), orth.S(i), orth.work(i), mode, tol, nchi, true, orth.truncation_mode(), save_svd), "Failed to compute the selected root to leaf decomposition.");
                CALL_AND_HANDLE(r2l_core::apply_with_truncation(A.dataview(i), A[mode].dataview(i), mode, orth.R(i), orth.U(i)), "Failed to apply the selected root to leaf decomposition.");
            });
            orth.most_recent_node() = A.id();
        }

        static void shift_orthogonality_up(node_type &A, orthogonality_type &orth, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false)
        {
            for_each_set(A, orth, [&](size_type i, size_type tid)
            {
                CALL_AND_HANDLE(
                    l2r_core::evaluate(orth.eng(tid), A.dataview(i), orth.U(i), orth.R(i), orth.S(i), tol, nchi, true, orth.truncation_mode(), save_svd),
                    "Failed to evaluate the leaf_to_root_decomposition for a given node.");

                // now we need to apply to node and to parent making use of truncation
                CALL_AND_HANDLE(
                    l2r_core::apply_with_truncation(A.dataview(i), A.parent().dataview(i), A.child_id(), orth.R(i), orth.U(i)),
                    "Failed when applying the result of the leaf_to_root_decomposition imposing the correct truncation.");
            });
            orth.most_recent_node() = A.id();
        }

        static void shift_orthogonality_up(node_type &A, orthogonality_type &orth, const multiset_action_selection &selection, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false)
        {
            for_each_selected_set(A, orth, selection, [&](size_type i, size_type tid)
            {
                CALL_AND_HANDLE(l2r_core::evaluate(orth.eng(tid), A.dataview(i), orth.U(i), orth.R(i), orth.S(i), tol, nchi, true, orth.truncation_mode(), save_svd), "Failed to evaluate the selected leaf to root decomposition.");
                CALL_AND_HANDLE(l2r_core::apply_with_truncation(A.dataview(i), A.parent().dataview(i), A.child_id(), orth.R(i), orth.U(i)), "Failed to apply the selected leaf to root decomposition.");
            });
            orth.most_recent_node() = A.id();
        }
    };

    template <typename T, typename backend>
    class tree_node<tree_base<ttn_node_data<T, backend>>> : public tree_node_base<tree_base<ttn_node_data<T, backend>>>
    {
        static_assert(std::is_base_of<linalg::backend_base, backend>::value, "The second template argument to the ttn_node object must be a valid backend.");

    public:
        using matrix_type = linalg::matrix<T, backend>;
        using value_type = ttn_node_data<T, backend>;
        using tree_type = tree_base<value_type>;
        using base_type = tree_node_base<tree_type>;
        using size_type = typename linalg::traits<backend>::size_type;
        using real_type = typename linalg::get_real_type<T>::type;
        using node_type = typename tree_type::node_type;
        using self_type = node_type;
        using node_helper = ttn_node_helper<ttn_node_data, T, backend>;

        using bond_matrix_type = matrix_type;
        using population_matrix_type = linalg::diagonal_matrix<real_type, backend>;

        using engine_type = orthogonality::decomposition_engine<T, backend, std::is_same<backend, linalg::blas_backend>::value>;
        using hrank_type = size_type;

        friend class tree<value_type>;
        friend class tree_base<value_type>;
        friend ttn<T, backend>;
        template <template <typename, typename> class nt, typename U, typename be>
        friend class ttn_base;

        mutable linalg::residency::preference m_preference = linalg::residency::preference::none;


        class orthogonality_type
        {
        public:
            using r2l_core = orthogonality::root_to_leaf_decomposition_engine<T, backend>;

            orthogonality_type() {}
            orthogonality_type(const orthogonality_type &o) = default;
            orthogonality_type(orthogonality_type &&o) = default;

            orthogonality_type &operator=(const orthogonality_type &o) = default;
            orthogonality_type &operator=(orthogonality_type &&o) = default;

            bool is_initialised() const { return m_initialised; }

        public:
            //some functions added for handling decompositions of a general matrix
            template <typename mat_type>
            void resize(const mat_type& mat)
            {
                try
                {
                    size_type maxcapacity = mat.capacity();
                    if(m_U.capacity() < maxcapacity){m_U.reallocate(maxcapacity);}
                    if(m_workspace.capacity() < maxcapacity){m_workspace.reallocate(maxcapacity);}
                    if(m_R.capacity() < maxcapacity){m_R.reallocate(maxcapacity);}
                    if(m_S.capacity() < maxcapacity){m_S.reallocate(maxcapacity);}
                    m_ortho_engine.resize(mat);
                }
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to resize the decomposition engine object to handle matrix.");
                }
            }

            template <typename mat_type>
            size_type decompose(mat_type& mat, real_type tol = real_type(-1), size_type nchi = 0, bool rel_truncate = false, orthogonality::truncation_mode trunc_mode = orthogonality::truncation_mode::singular_values_truncation)
            {
                CALL_AND_RETHROW(this->resize(mat));
                CALL_AND_HANDLE(return m_ortho_engine(mat, m_U, m_R, m_S, tol, nchi, rel_truncate, trunc_mode, false), "Failed to compute decomposition of tensor.");
            }
        public:
            // Size every workspace this engine owns for the whole tree.
            template <typename tree>
            void init(tree &nodes)
            {
                clear();
                query_sizes(nodes);
                const bool use_capacity = nodes.allocate_full();
                size_type maxcapacity = m_maxcapacity;
                size_type maxsize = m_maxsize;
                m_workspace.reallocate(maxcapacity);
                m_U.reallocate(maxcapacity);
                m_U.resize(1, maxsize);

                for (const auto &a : nodes)
                {
                    CALL_AND_HANDLE(r2l_core::resize_r_matrix(a(), m_R, use_capacity), "Failed to resize elements of the r tensor.");
                    m_S.resize(m_R.shape(0), m_R.shape(1));
                }
                try{m_ortho_engine.template resize<r2l_core>(nodes, m_U, m_R, use_capacity);}
                catch (const std::exception &ex)
                {
                    logging::error(ex.what());
                    RAISE_EXCEPTION("Failed to resize the decomposition engine object.");
                }
                m_ortho_engine.minimum_truncated_bond() = m_min_bond;
                m_initialised = true;
            }

            // Point the U and workspace matrices at the node about to be decomposed.
            void resize_data(const self_type &a)
            {
                if (!a().allocate_full())
                {
                    const size_type need = a().shape(0) * a().shape(1);
                    grow_workspace(m_U, need, a().growth_factor());
                    grow_workspace(m_workspace, need, a().growth_factor());
                }
                m_U.resize(a().shape(0), a().shape(1));
                m_workspace.resize(a().shape(0), a().shape(1));
            }

            // Grow a scratch matrix so that it can hold the sequired number of elements
            static void grow_workspace(matrix_type &m, size_type need, double growth_factor)
            {
                if (m.capacity() < need)
                {
                    const size_type target = static_cast<size_type>(capacity_policy::grow_target(static_cast<std::size_t>(m.capacity()), static_cast<std::size_t>(need), 0, growth_factor));
                    CALL_AND_HANDLE(m.reallocate(target), "Failed to grow an orthogonality workspace matrix.");
                }
            }
            void clear()
            {
                m_ortho_engine.clear();
                m_U.clear();
                m_R.clear();
                m_S.clear();
                m_workspace.clear();
                m_most_recent_node = 0;
                m_maxsize = 0;
                m_maxcapacity = 0;
                m_initialised = false;
            }

            template <typename tree>
            void query_sizes(tree &nodes)
            {
                std::array<size_type, 3> sizes{{0, 0, 0}};
                for (const auto &a : nodes){ttn_node_data<T, backend>::query_node_sizes(a(), sizes, a.is_leaf());}
                m_maxsize = sizes[0];
                m_maxcapacity = (sizes[1] > sizes[2] ? sizes[1] : sizes[2]);
            }

            orthogonality::truncation_mode &truncation_mode() { return m_truncation_mode; }
            const orthogonality::truncation_mode &truncation_mode() const { return m_truncation_mode; }
            // unit G-svd: how the sweep's site decompositions are factorised
            orthogonality::decomposition_mode &decomposition_mode() { return m_decomposition_mode; }
            const orthogonality::decomposition_mode &decomposition_mode() const { return m_decomposition_mode; }

            // The narrowest bond a truncation may leave, kept here because init() rebuilds the engines
            size_type minimum_truncated_bond() const { return m_min_bond; }
            void set_minimum_truncated_bond(size_type n)
            {
                m_min_bond = (n < 1 ? 1 : n);
                m_ortho_engine.minimum_truncated_bond() = m_min_bond;
            }

            size_type most_recent_node() const { return m_most_recent_node; }
            size_type &most_recent_node() { return m_most_recent_node; }

            linalg::diagonal_matrix<real_type, backend> &population_matrix() { return m_S; }
            matrix_type &bond_matrix() { return m_R; }
            engine_type &eng() { return m_ortho_engine; }
            matrix_type &work() { return m_workspace; }
            matrix_type &R() { return m_R; }
            matrix_type &U() { return m_U; }
            linalg::diagonal_matrix<real_type, backend> &S() { return m_S; }

            const linalg::diagonal_matrix<real_type, backend> &population_matrix() const { return m_S; }
            const matrix_type &bond_matrix() const { return m_R; }
            const engine_type &eng() const { return m_ortho_engine; }
            const matrix_type &work() const { return m_workspace; }
            const matrix_type &R() const { return m_R; }
            const matrix_type &U() const { return m_U; }
            const linalg::diagonal_matrix<real_type, backend> &S() const { return m_S; }

            linalg::diagonal_matrix<real_type, backend> &population_matrix(size_type) { return m_S; }
            matrix_type &bond_matrix(size_type) { return m_R; }
            engine_type &eng(size_type i)
            {
                ASSERT(i == 0, "Cannot access engine object index out of bounds.");
                return m_ortho_engine;
            }
            matrix_type &work(size_type) { return m_workspace; }
            matrix_type &R(size_type) { return m_R; }
            matrix_type &U(size_type) { return m_U; }
            linalg::diagonal_matrix<real_type, backend> &S(size_type) { return m_S; }

            const linalg::diagonal_matrix<real_type, backend> &population_matrix(size_type) const { return m_S; }
            const matrix_type &bond_matrix(size_type) const { return m_R; }
            const engine_type &eng(size_type i) const
            {
                ASSERT(i == 0, "Cannot access engine object index out of bounds.");
                return m_ortho_engine;
            }
            const matrix_type &work(size_type) const { return m_workspace; }
            const matrix_type &R(size_type) const { return m_R; }
            const matrix_type &U(size_type) const { return m_U; }
            const linalg::diagonal_matrix<real_type, backend> &S(size_type) const { return m_S; }

            size_type nthreads() const { return 1; }
            bool parallelise() const { return false; }

        protected:
            engine_type m_ortho_engine;
            matrix_type m_U;
            matrix_type m_R;
            linalg::diagonal_matrix<real_type, backend> m_S;
            matrix_type m_workspace;
            size_type m_most_recent_node = 0;
            size_type m_maxsize = 0;
            size_type m_maxcapacity = 0;
            bool m_initialised = false;

            orthogonality::truncation_mode m_truncation_mode = orthogonality::truncation_mode::singular_values_truncation;
            orthogonality::decomposition_mode m_decomposition_mode = orthogonality::decomposition_mode::qr_first;
            size_type m_min_bond = 2;
        };

    protected:
        using base_type::m_children;
        using base_type::m_data;
        using base_type::m_parent;

    public:
        std::ostream &output_bond_dimensions(std::ostream &os)
        {
            os << "(";
            os << hrank();
            for (size_t i = 0; i < this->size(); ++i){this->operator[](i).output_bond_dimensions(os);}
            os << ")";
            return os;
        }

    public:
        tree_node() : base_type() {}

        void zero() { m_data.fill_zeros(); }

        size_type maxsize() const { return m_data.size(); }
        size_type maxcapacity() const { return m_data.capacity(); }
        size_type buffer_maxcapacity() const { return m_data.capacity(); }

        // allocation policy of this node's data (see ttn_nodes/capacity_policy.hpp)
        bool allocate_full() const { return m_data.allocate_full(); }
        double growth_factor() const { return m_data.growth_factor(); }
        void set_growth_factor(double f) { m_data.set_growth_factor(f); }
        // the physical capacity actually allocated at this node, and the capacity it would
        // have if it were allocated at its logical maximum.  Summed over the sets for a
        // multiset node; here there is only ever one.
        size_type total_capacity() const { return m_data.capacity(); }
        size_type total_max_capacity() const { return m_data.logical_capacity(); }
        size_type maxhrank(bool use_capacity = false) const { return m_data.hrank(use_capacity); }

        void get_hrank(size_type &res) const { res = m_data.hrank(); }
        void get_max_hrank(size_type &res) const { res = m_data.max_hrank(); }

        size_type hrank() const { return m_data.hrank(); }
        size_type nmodes() const { return m_data.nmodes(); }
        size_type dimen() const { return m_data.dimen(); }
        size_type nset() const { return 1; }
        size_type dim(size_type n) const { return m_data.dim(n); }
        size_type max_dim(size_type n) const { return m_data.max_dim(n); }
        const std::vector<size_type> &dims() const { return m_data.dims(); }
        size_type nbonds() const { return this->size() + (this->is_root() ? 0 : 1); }
        size_t buffer_size() const
        {
            return m_data.size();
        }

        // the  Hilbert-space dimension of the subtree rooted at this node -
        size_type true_dim() const { return m_data.true_dim(); }

        // the  Hilbert-space dimension of everything outside the subtree rooted at this node 
        size_type complement_true_dim() const { return m_data.complement_true_dim(); }

        // whether this node is frozen
        bool is_frozen() const { return m_data.is_frozen(); }

        // whether this node is itself not frozen but its parent is 
        bool parent_bond_frozen() const
        {
            return !this->is_root() && !this->is_frozen() && this->parent().is_frozen();
        }

        void compute_true_dim()
        {
            if (this->is_leaf()){m_data.set_true_dim(m_data.dim(0));}
            else
            {
                size_type td = 1;
                for (size_type i = 0; i < this->size(); ++i){td = ttn_node_data<T, backend>::saturating_dimension_product(td, this->operator[](i).true_dim());}
                m_data.set_true_dim(td);
            }
        }

        void compute_complement_true_dim()
        {
            if (this->is_root())
            {
                m_data.set_complement_true_dim(1);
                return;
            }
            const auto &p = this->parent();
            size_type cd = p.complement_true_dim();
            for (size_type i = 0; i < p.size(); ++i)
            {
                if (i != this->child_id()){cd = ttn_node_data<T, backend>::saturating_dimension_product(cd, p[i].true_dim());}
            }
            m_data.set_complement_true_dim(cd);
        }

        // re-evaluate whether this node is frozen.  
        bool compute_bottom_up_frozen() const
        {
            bool children_frozen = true;
            for (size_type i = 0; i < this->size(); ++i)
            {
                if (!this->operator[](i).is_frozen())
                {
                    children_frozen = false;
                    break;
                }
            }
            return !this->is_root() && children_frozen && (m_data.hrank() >= m_data.true_dim());
        }

        void update_bottom_up_frozen_state(){m_data.set_frozen(compute_bottom_up_frozen());}

        void update_frozen_state()
        {
            bool bottom_up = compute_bottom_up_frozen();

            bool top_down = false;
            if ((this->is_root() || this->parent().is_frozen()) && this->size() > 0)
            {
                size_type unfrozen_count = 0;
                size_type unfrozen_index = 0;
                for (size_type i = 0; i < this->size(); ++i)
                {
                    if (!this->operator[](i).is_frozen())
                    {
                        ++unfrozen_count;
                        unfrozen_index = i;
                    }
                }
                if (unfrozen_count == 1)
                {
                    const auto &q = this->operator[](unfrozen_index);
                    top_down = (q.hrank() >= q.complement_true_dim());
                }
            }

            m_data.set_frozen(bottom_up || top_down);
        }

        const ttn_node_data<T, backend> &operator()(size_type i1) const
        {
            ASSERT(i1 == 0, "Index out of bounds.");
            return m_data;
        }
        ttn_node_data<T, backend> &operator()(size_type i1)
        {
            ASSERT(i1 == 0, "Index out of bounds.");
            return m_data;
        }
        const value_type &operator()() const { return m_data; }
        value_type &operator()() { return m_data; }

        const ttn_node_data<T, backend> &dataview(size_type) const { return m_data; }
        ttn_node_data<T, backend> &dataview(size_type) { return m_data; }

#ifdef CEREAL_LIBRARY_FOUND
        friend class serialisation_node_save_wrapper<node_type, size_type>;
        friend class serialisation_node_load_wrapper<node_type, size_type>;

    public:
        template <typename archive>
        void serialize(archive &ar)
        {
            CALL_AND_HANDLE(ar(cereal::base_class<base_type>(this)), "Failed to serialise ttn_node object.  Error when serialising the base object.");
        }
#endif

    public:
        template <typename U, typename be>
        bool can_fit_node(const ttn_node_data<U, be> &o) const { return m_data.can_fit_node(o); }

    public:
        real_type norm() const
        {
            auto vec = m_data.as_rank_1();
            return std::sqrt(std::real(linalg::dot_product(linalg::conj(vec), vec)));
        }

        template <typename U>
        typename std::enable_if<linalg::is_number<U>::value, self_type &>::type operator*=(const U &u)
        {
            m_data.tensor() *= u;
            return *this;
        }

        template <typename U>
        typename std::enable_if<linalg::is_number<U>::value, self_type &>::type operator/=(const U &u)
        {
            m_data.tensor() /= u;
            return *this;
        }

    public:
        template <typename Itype, typename Atype>
        typename std::enable_if<std::is_integral<Itype>::value, void>::type
        setup_data_from_topology_node(const ntree_node<ntree<Itype, Atype>> &tree_iter, const ntree_node<ntree<Itype, Atype>> &capacity_iter, size_type ndims, size_type /* nset */ = 1, bool purification = false, bool allocate_full = true)
        {
            CALL_AND_RETHROW(m_data.setup_data_from_topology_node(tree_iter, capacity_iter, ndims, purification, allocate_full));
        }

    public:
        static constexpr bool residency_backend()
        {
#ifdef PYTTN_BUILD_CUDA
            return std::is_same<backend, linalg::cuda_backend>::value;
#else
            return false;
#endif
        }

        void set_preference( linalg::residency::preference p) const
        {
            if constexpr (residency_backend()){m_preference = p;}
        }

        linalg::residency::preference residency_preference() const{return m_preference;}
    public:
        void set_node_identity(size_type /*  set_index */ = 0) { m_data.set_identity(); }
        void set_interior_identity_random(size_type /*  set_index */, linalg::random_engine<backend> &rng)
        {
            ASSERT(!this->is_leaf(), "Function is only applicable for leaf state nodes.");
            this->m_data.set_node_state(0, rng, true);
        }
        void set_node_random(linalg::random_engine<backend> &rng) { m_data.set_random(rng); }
        void set_node_random(size_type /* set_index */, linalg::random_engine<backend> &rng) { m_data.set_random(rng); }

        void set_leaf_node_state(size_type /* set_index */, size_type i, linalg::random_engine<backend> &rng, bool random_unoccupied_initialisation = false)
        {
            ASSERT(this->is_leaf(), "Function is only applicable for leaf state nodes.");
            this->m_data.set_node_state(i, rng, random_unoccupied_initialisation);
        }

        template <typename U, typename be>
        void set_leaf_node_vector(size_type /* set_index */, const linalg::vector<U, be> &psi0, linalg::random_engine<backend> &rng)
        {
            ASSERT(this->is_leaf(), "Function is only applicable for leaf state nodes.");
            this->m_data.set_node_vector(psi0, rng);
        }

        void set_leaf_purification(size_type /* set_index */, linalg::random_engine<backend> &rng)
        {
            ASSERT(this->is_leaf(), "Function is only applicable for leaf state nodes.");
            this->m_data.set_node_purification(rng);
        }

        void conj(){this->m_data.conj();}

    public:
        // Functions for handling subsections of the movement of the orthogonality centre up or down
        void decompose_down(orthogonality_type &orth, size_type mode, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false) { CALL_AND_RETHROW(node_helper::decompose_down(*this, orth, mode, tol, nchi, save_svd)); }
        void decompose_up(orthogonality_type &orth, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false) { CALL_AND_RETHROW(node_helper::decompose_up(*this, orth, tol, nchi, save_svd)); }
        void decompose_down_and_apply_to_node(orthogonality_type &orth, size_type mode, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false) { CALL_AND_RETHROW(node_helper::decompose_down_and_apply_to_node(*this, orth, mode, tol, nchi, save_svd)); }
        void decompose_up_and_apply_to_node(orthogonality_type &orth, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false) { CALL_AND_RETHROW(node_helper::decompose_up_and_apply_to_node(*this, orth, tol, nchi, save_svd)); }

        // Function for applying results of orthogonality decomposition to a node
        void apply_to_node(orthogonality_type &orth) { CALL_AND_RETHROW(node_helper::apply_to_node(*this, orth)); }

        // Functions for applying bond matrix.  Here we implement four functions that allow for us to apply bond matrices above this node
        // either to this node or its parent, or apply bond matrices below this node either to this node or its child
        void apply_bond_matrix_to_parent(orthogonality_type &orth) { CALL_AND_RETHROW(node_helper::apply_bond_matrix_to_parent(*this, orth)); }
        void apply_bond_matrix_from_parent(orthogonality_type &orth) { CALL_AND_RETHROW(node_helper::apply_bond_matrix_from_parent(*this, orth)); }
        void apply_bond_matrix_to_child(orthogonality_type &orth, size_type mode) { CALL_AND_RETHROW(node_helper::apply_bond_matrix_to_child(*this, orth, mode)); }
        void apply_bond_matrix_from_child(orthogonality_type &orth, size_type mode) { CALL_AND_RETHROW(node_helper::apply_bond_matrix_from_child(*this, orth, mode)); }

        // Functions for handling the movement of the orthogonality centre up or down
        void shift_orthogonality_down(orthogonality_type &orth, size_type mode, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false) { CALL_AND_RETHROW(node_helper::shift_orthogonality_down(*this, orth, mode, tol, nchi, save_svd)); }
        void shift_orthogonality_up(orthogonality_type &orth, real_type tol = real_type(0), size_type nchi = 0, bool save_svd = false) { CALL_AND_RETHROW(node_helper::shift_orthogonality_up(*this, orth, tol, nchi, save_svd)); }
    };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_TTN_TTN_NODES_TTN_NODE_HPP_//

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

#ifndef PYTTN_TTNS_LIB_TTN_TTN_NODES_MULTISET_NODE_DATA_HPP_
#define PYTTN_TTNS_LIB_TTN_TTN_NODES_MULTISET_NODE_DATA_HPP_

// included by ttn_node.hpp once ttn_node_data is complete

namespace ttns
{
    // The data of one node of a multiset TTN: one tensor per set, packed into a single contiguous buffer.
    //
    // Each set is an ordinary ttn_node_data whose storage is a borrowed block of the buffer, so a set is used exactly as a single
    // set node is.  The blocks are in set order and, once compact() has run, tile the front of the buffer with no gaps.
    //   - A set that shrinks does so inside its own block, which is safe inside a parallel loop over the sets; the gap it leaves
    //     behind is closed by the next compact().
    //   - A set that needs more room than its block asks the node (grow_set).  That moves every later set, so it is serial only,
    //     and any view or pointer into another set of the node taken before it is stale afterwards.
    template <typename T, typename backend>
    class multiset_node_data
    {
    public:
        using set_type = ttn_node_data<T, backend>;
        using tensor_type = typename set_type::tensor_type;
        using size_type = typename set_type::size_type;
        using iterator = typename std::vector<set_type>::iterator;
        using const_iterator = typename std::vector<set_type>::const_iterator;

        template <typename U, typename be>
        friend class multiset_node_data;

    protected:
        tensor_type m_buffer;                  // the storage of every set; its size is the end of the last block
        std::vector<set_type> m_sets;          // set i borrows [m_offset[i], m_offset[i + 1]) of the buffer
        std::vector<size_type> m_offset{0};    // nset + 1 block boundaries
        mutable multiset_flat_layout m_layout; // the sets as blocks of one flat vector, as last asked for (see layout)
        std::weak_ptr<multiset_execution_context> m_execution_context; // that of the state the node belongs to

    public:
        multiset_node_data() {}
        multiset_node_data(const multiset_node_data &o) { CALL_AND_RETHROW(assign(o)); }
        multiset_node_data(multiset_node_data &&o) noexcept { swap(o); }

        multiset_node_data &operator=(const multiset_node_data &o)
        {
            if (this != &o){CALL_AND_RETHROW(assign(o));}
            return *this;
        }
        multiset_node_data &operator=(multiset_node_data &&o) noexcept
        {
            if (this != &o){swap(o);}
            return *this;
        }

        void swap(multiset_node_data &o) noexcept
        {
            m_buffer.swap(o.m_buffer);
            m_sets.swap(o.m_sets);
            m_offset.swap(o.m_offset);
            m_execution_context.swap(o.m_execution_context);
            rebind();
            o.rebind();
        }

        // Copy the sets of any indexable container of node data.  The buffer is reserved once, at the total a copy of each set would
        // allocate for itself.
        template <typename Sets>
        void assign(const Sets &o)
        {
            m_execution_context.reset();
            resize(o.size());
            CALL_AND_RETHROW(reserve_copy_of(o, 0));
            rebind();
            for (size_type i = 0; i < m_sets.size(); ++i){CALL_AND_HANDLE(m_sets[i] = o[i], "Failed to copy a set of a multiset node.");}
            CALL_AND_RETHROW(compact());
        }

        // Copy another node: its buffer in one copy, and the description of each set.
        template <typename U, typename be>
        void assign(const multiset_node_data<U, be> &o)
        {
            m_execution_context.reset();
            m_sets.resize(o.size());
            CALL_AND_RETHROW(reserve_copy_of(o, o.m_buffer.size()));
            CALL_AND_HANDLE(m_buffer = o.m_buffer, "Failed to copy the buffer of a multiset node.");
            m_offset.assign(o.m_offset.begin(), o.m_offset.end());
            rebind();
            for (size_type i = 0; i < m_sets.size(); ++i)
            {
                m_sets[i].copy_metadata(o[i]);
                CALL_AND_HANDLE(m_sets[i].m_tensor.resize(o[i].tensor().shape()), "Failed to copy the shape of a set of a multiset node.");
                m_sets[i].refresh_views();
            }
            CALL_AND_RETHROW(compact());
        }

        // The selection of the sets being updated, when the state the node belongs to is inside a step that has one.
        void bind_execution_context(const std::shared_ptr<multiset_execution_context> &context) { m_execution_context = context; }
        const multiset_action_selection *active_selection() const
        {
            auto context = m_execution_context.lock();
            return context && context->active ? &context->selection : nullptr;
        }

        // the sets, indexed and iterated as a container of single set node data
        size_type size() const { return m_sets.size(); }
        bool empty() const { return m_sets.empty(); }
        set_type &operator[](size_type i) { return m_sets[i]; }
        const set_type &operator[](size_type i) const { return m_sets[i]; }
        iterator begin() { return m_sets.begin(); }
        iterator end() { return m_sets.end(); }
        const_iterator begin() const { return m_sets.begin(); }
        const_iterator end() const { return m_sets.end(); }
        const std::vector<set_type> &sets() const { return m_sets; }

        // the number of elements the buffer holds without reallocating
        size_type buffer_capacity() const { return m_buffer.capacity(); }

        // Change the number of sets.  New sets are empty.
        void resize(size_type n)
        {
            if (n == m_sets.size()){return;}
            const size_type end = m_offset[std::min<size_type>(n, m_sets.size())];
            m_sets.resize(n);
            m_offset.resize(n + 1, end);
            m_buffer.resize(end);
            rebind();
        }

        void clear()
        {
            m_sets.clear();
            m_offset.assign(1, 0);
            m_buffer.clear();
            m_execution_context.reset();
        }

        bool allocate_full() const
        {
            for (const auto &s : m_sets){if (!s.allocate_full()){return false;}}
            return true;
        }

        // whether the sets tile the front of the buffer with no gaps
        bool packed() const
        {
            size_type offset = 0;
            for (size_type i = 0; i < m_sets.size(); ++i)
            {
                if (m_offset[i] != offset){return false;}
                offset += m_sets[i].size();
            }
            return m_offset.back() == offset;
        }

        // Close the gaps left by sets that have shrunk inside their blocks.
        void compact()
        {
            if (!packed()){CALL_AND_RETHROW(relayout(m_sets.size(), 0));}
        }

        // Every set of the node as one vector, set after set.  Gaps are closed first, so not for use inside a parallel loop.
        linalg::reinterpreted_tensor<T, 1, backend> flat()
        {
            CALL_AND_RETHROW(compact());
            return m_buffer.reinterpret_shape(m_buffer.size());
        }

        // The storage of every set as one vector, gaps included, for elementwise operations over the whole node.
        linalg::reinterpreted_tensor<T, 1, backend> elements() { return m_buffer.reinterpret_shape(m_buffer.size()); }
        linalg::reinterpreted_tensor<const T, 1, backend> elements() const { return m_buffer.reinterpret_shape(m_buffer.size()); }
        // where set i starts in elements()
        size_type offset(size_type i) const { return m_offset[i]; }

        // How flat() is laid out: one block per set, in set order.  The node owns the description and gives it a new generation
        // whenever a set has changed shape or moved since it was last asked for, so a generation that has not changed means every
        // offset and view derived from the layout still holds.  Not for use inside a parallel loop, nor on a node with gaps.
        const multiset_flat_layout &layout() const
        {
            bool current = m_layout.blocks.size() == m_sets.size();
            size_type offset = 0;
            for (size_type i = 0; i < m_sets.size(); ++i)
            {
                if (m_offset[i] != offset){RAISE_EXCEPTION("The layout of a multiset node was requested while its buffer has gaps.");}
                current = current && m_layout.blocks[i].shape[0] == m_sets[i].shape(0) && m_layout.blocks[i].shape[1] == m_sets[i].shape(1);
                offset += m_sets[i].size();
            }
            if (m_offset.back() != offset){RAISE_EXCEPTION("The layout of a multiset node was requested while its buffer has gaps.");}
            if (!current)
            {
                m_layout.blocks.resize(m_sets.size());
                for (size_type i = 0; i < m_sets.size(); ++i)
                {
                    auto &block = m_layout.blocks[i];
                    block.global_set_id = i;
                    block.offset = m_offset[i];
                    block.size = m_sets[i].size();
                    block.shape = {m_sets[i].shape(0), m_sets[i].shape(1)};
                }
                m_layout.total_size = offset;
                ++m_layout.generation;
            }
            return m_layout;
        }
        const multiset_flat_layout &layout()
        {
            CALL_AND_RETHROW(compact());
            return static_cast<const multiset_node_data &>(*this).layout();
        }

        // Give a set of this node a block of at least need elements, keeping its contents.
        void grow_set(set_type &s, size_type need){CALL_AND_RETHROW(relayout(static_cast<size_type>(&s - m_sets.data()), need));}

#ifdef CEREAL_LIBRARY_FOUND
    public:
        // The wire format is that of a std::vector of node data: the number of sets, then each set.
        template <typename archive>
        void save(archive &ar) const
        {
            CALL_AND_HANDLE(ar(cereal::make_size_tag(static_cast<cereal::size_type>(m_sets.size()))), "Failed to serialise multiset node data.  Error when serialising the number of sets.");
            for (const auto &s : m_sets){CALL_AND_HANDLE(ar(s), "Failed to serialise multiset node data.  Error when serialising a set.");}
        }

        template <typename archive>
        void load(archive &ar)
        {
            // each set is read by the single set loader into storage of its own and then copied into the buffer
            cereal::size_type n;
            CALL_AND_HANDLE(ar(cereal::make_size_tag(n)), "Failed to deserialise multiset node data.  Error when deserialising the number of sets.");
            std::vector<set_type> sets(static_cast<std::size_t>(n));
            for (auto &s : sets){CALL_AND_HANDLE(ar(s), "Failed to deserialise multiset node data.  Error when deserialising a set.");}
            CALL_AND_RETHROW(assign(sets));
        }
#endif

    protected:
        // Point every set at its block of the buffer.  A set's matrix view is rebuilt in place, so references to it stay valid.
        void rebind()
        {
            for (size_type i = 0; i < m_sets.size(); ++i)
            {
                m_sets[i].m_tensor.borrow(m_buffer.buffer() + m_offset[i], m_offset[i + 1] - m_offset[i]);
                m_sets[i].m_owner = this;
                m_sets[i].refresh_views();
            }
            linalg::residency::policy<backend>::mark_partitioned(static_cast<const void *>(m_buffer.buffer()), m_buffer.size() * sizeof(typename set_type::device_value_type));
        }

        // Reserve what a copy of each set of o would allocate for itself, and at least total elements.
        template <typename Sets>
        void reserve_copy_of(const Sets &o, size_type total)
        {
            size_type n = 0;
            for (size_type i = 0; i < o.size(); ++i){n += set_type::copy_allocation_of(o[i]);}
            CALL_AND_HANDLE(m_buffer.reserve(std::max(n, total)), "Failed to reserve the buffer of a multiset node.");
        }

        // Make sure the buffer holds total elements, growing it by the capacity policy of the sets.
        void reserve(size_type total)
        {
            if (total <= m_buffer.capacity()){return;}
            size_type logical = 0;
            for (const auto &s : m_sets){logical += s.logical_capacity();}
            const double growth = m_sets.empty() ? 1.0 : m_sets[0].growth_factor();
            const size_type target = allocate_full() ? std::max(total, logical)
                                                     : static_cast<size_type>(capacity_policy::grow_target(m_buffer.capacity(), total, logical, growth));
            CALL_AND_HANDLE(m_buffer.reserve(target), "Failed to grow the buffer of a multiset node.");
        }

        // Repack the sets in set order with no gaps, leaving set `grow` (if it is one) a block of at least need elements.
        void relayout(size_type grow, size_type need)
        {
#ifdef USE_OPENMP
            if (omp_in_parallel()){RAISE_EXCEPTION("The sets of a multiset node cannot be moved inside a parallel loop.  A set may only shrink there.");}
#endif
            using memtransfer = linalg::memory::transfer<backend, backend>;
            const size_type n = m_sets.size();
            std::vector<size_type> to(n + 1, 0);
            for (size_type i = 0; i < n; ++i){to[i + 1] = to[i] + (i == grow ? std::max(need, m_sets[i].size()) : m_sets[i].size());}
            CALL_AND_RETHROW(reserve(to[n]));

            // blocks moving towards the front are moved first to last and those moving towards the back last to first, so that no
            // block is written over before it has been moved
            auto *base = m_buffer.buffer();
            for (size_type i = 0; i < n; ++i)
            {
                if (to[i] < m_offset[i]){CALL_AND_HANDLE(memtransfer::move(base + m_offset[i], m_sets[i].size(), base + to[i]), "Failed to move a set of a multiset node.");}
            }
            for (size_type i = n; i-- > 0;)
            {
                if (to[i] > m_offset[i]){CALL_AND_HANDLE(memtransfer::move(base + m_offset[i], m_sets[i].size(), base + to[i]), "Failed to move a set of a multiset node.");}
            }
            m_offset.swap(to);
            m_buffer.resize(m_offset[n]);
            rebind();
        }
    };

    template <typename T, typename backend>
    std::ostream &operator<<(std::ostream &os, const multiset_node_data<T, backend> &t)
    {
        for (size_t i = 0; i < t.size(); ++i){os << "set index: " << i << std::endl << t[i] << std::endl;}
        return os;
    }
} // namespace ttns

#endif // PYTTN_TTNS_LIB_TTN_TTN_NODES_MULTISET_NODE_DATA_HPP_//

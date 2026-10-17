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

#ifndef PYTTN_TTNS_LIB_TTN_TTN_NODES_BLOCKED_BUFFER_HPP_
#define PYTTN_TTNS_LIB_TTN_TTN_NODES_BLOCKED_BUFFER_HPP_

#include <common/exception_handling.hpp>
#include <common/force_inline.hpp>
#include <common/omp.hpp>
#include <linalg/linalg.hpp>
#include <linalg/backends/buffer_transfer.hpp>
#include <algorithm>
#include <vector>

namespace ttns
{
    // One buffer split into consecutive blocks: block i spans [offset(i), offset(i + 1)).
    //
    // The owner says how many elements of each block are in use.  A block may use less than its span, which leaves a gap that
    // relayout closes.  Moving blocks is serial only, and any view into the buffer taken before a relayout is stale after it.
    template <typename T, typename backend>
    class blocked_buffer
    {
    public:
        using tensor_type = linalg::dynTensor<T, backend>;
        using storage_type = typename tensor_type::storage_type;
        using size_type = typename linalg::traits<backend>::size_type;

        template <typename U, typename be>
        friend class blocked_buffer;

    protected:
        tensor_type m_buffer;               // its size is the end of the last block
        std::vector<size_type> m_offset{0}; // nblocks + 1 block boundaries

    public:
        void swap(blocked_buffer &o) noexcept
        {
            m_buffer.swap(o.m_buffer);
            m_offset.swap(o.m_offset);
        }

        // Copy the buffer and the block boundaries of o, keeping the capacity already reserved.
        template <typename U, typename be>
        void assign(const blocked_buffer<U, be> &o)
        {
            CALL_AND_RETHROW(m_buffer = o.m_buffer);
            m_offset.assign(o.m_offset.begin(), o.m_offset.end());
        }

        size_type nblocks() const { return m_offset.size() - 1; }
        size_type size() const { return m_buffer.size(); }
        size_type capacity() const { return m_buffer.capacity(); }
        PYTTN_FORCE_INLINE size_type offset(size_type i) const { return m_offset[i]; }

        void reserve(size_type n) { CALL_AND_RETHROW(m_buffer.reserve(n)); }

        // Change the number of blocks.  New blocks are empty and placed at the end of the blocks that are kept.
        void resize(size_type n)
        {
            const size_type end = m_offset[std::min<size_type>(n, nblocks())];
            m_offset.resize(n + 1, end);
            m_buffer.resize(end);
        }

        void clear()
        {
            m_offset.assign(1, 0);
            m_buffer.clear();
        }

        // Call f(i, view) with a view of the span of every block.
        template <typename F>
        void for_each_block(F &&f)
        {
            const storage_type full = m_buffer.storage();
            for (size_type i = 0; i < nblocks(); ++i){f(i, storage_type(full, m_offset[i], m_offset[i + 1] - m_offset[i]));}
        }

        // Whether the blocks, using used(i) elements each, tile the front of the buffer with no gaps.
        template <typename Used>
        bool packed(Used &&used) const
        {
            size_type offset = 0;
            for (size_type i = 0; i < nblocks(); ++i)
            {
                if (m_offset[i] != offset){return false;}
                offset += used(i);
            }
            return m_offset.back() == offset;
        }

        // Every block as one vector, gaps included.
        PYTTN_FORCE_INLINE linalg::reinterpreted_tensor<T, 1, backend> elements() { return m_buffer.reinterpret_shape(m_buffer.size()); }
        PYTTN_FORCE_INLINE linalg::reinterpreted_tensor<const T, 1, backend> elements() const { return m_buffer.reinterpret_shape(m_buffer.size()); }

        // Repack the blocks in order with no gaps, keeping used(i) elements of each and leaving block `grow` (if it is one) a span
        // of at least need elements.  make_room(total) makes sure the buffer holds total elements.
        template <typename Used, typename MakeRoom>
        void relayout(Used &&used, size_type grow, size_type need, MakeRoom &&make_room)
        {
#ifdef USE_OPENMP
            if (omp_in_parallel()){RAISE_EXCEPTION("The blocks of a buffer cannot be moved inside a parallel loop.  A block may only shrink there.");}
#endif
            const size_type n = nblocks();
            std::vector<size_type> to(n + 1, 0);
            for (size_type i = 0; i < n; ++i){to[i + 1] = to[i] + (i == grow ? std::max(need, used(i)) : used(i));}
            CALL_AND_RETHROW(make_room(to[n]));

            // blocks moving towards the front are moved first to last and those moving towards the back last to first, so that no
            // block is written over before it has been moved
            const auto base = m_buffer.capacity_storage();
            for (size_type i = 0; i < n; ++i)
            {
                if (to[i] < m_offset[i]){CALL_AND_HANDLE(linalg::move_within_storage(base, m_offset[i], to[i], used(i)), "Failed to move a block of a buffer.");}
            }
            for (size_type i = n; i-- > 0;)
            {
                if (to[i] > m_offset[i]){CALL_AND_HANDLE(linalg::move_within_storage(base, m_offset[i], to[i], used(i)), "Failed to move a block of a buffer.");}
            }
            m_offset.swap(to);
            m_buffer.resize(m_offset[n]);
        }
    };
} // namespace ttns

#endif // PYTTN_TTNS_LIB_TTN_TTN_NODES_BLOCKED_BUFFER_HPP_

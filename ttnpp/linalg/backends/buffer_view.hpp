/**
 * This file is part of the pyTTN package.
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

#ifndef PYTTN_LINALG_BACKENDS_BUFFER_VIEW_HPP_
#define PYTTN_LINALG_BACKENDS_BUFFER_VIEW_HPP_

#include <cstddef>
#include <utility>
#include <string>
#include <type_traits>

#include "../linalg_forward_decl.hpp"
#include "buffer_types.hpp"
#include "compute_scope.hpp"
#include <common/exception_handling.hpp>
#include <common/force_inline.hpp>

namespace linalg
{
    //A non-owning view of a contiguous range [offset, offset+size) of a buffer.  The view refers to the parent buffer
    //object rather than its memory, so the parent may be reallocated while the view exists provided the range stays
    //within the parent's size, which is checked on every access.  Moving or destroying the parent invalidates the view.
    //
    //Coherence is tracked by the parent.  A write through a view that does not cover the whole parent is performed as
    //a read_write on the parent so that the elements outside the view are kept valid.
    //
    //A view with a const element type refers to a const parent and only provides read access.  A mutable view converts
    //to a const view.
    template <typename T, typename backend>
    class buffer_view
    {
    public:
        using value_type = T;
        using element_type = std::remove_const_t<T>;
        using backend_type = backend;
        static constexpr bool is_const = std::is_const_v<T>;
        using buffer_type = std::conditional_t<is_const, const buffer<element_type, backend>, buffer<element_type, backend>>;
        static constexpr bool host_only = std::is_same_v<backend, blas_backend>;

        template <typename U, typename B>
        friend class buffer_view;

    private:
        buffer_type *m_parent = nullptr;
        std::size_t m_offset = 0;
        std::size_t m_size = 0;

    public:
        buffer_view() noexcept = default;
        buffer_view(buffer_type &parent) noexcept : m_parent(&parent), m_offset(0), m_size(parent.size()) {}
        PYTTN_FORCE_INLINE buffer_view(buffer_type &parent, std::size_t offset, std::size_t size) : m_parent(&parent), m_offset(offset), m_size(size)
        {
            ASSERT(offset + size <= parent.size(), "Buffer view exceeds the size of its parent buffer.");
        }

        //a view of a view refers directly to the root buffer
        PYTTN_FORCE_INLINE buffer_view(const buffer_view &view, std::size_t offset, std::size_t size) : m_parent(view.m_parent), m_offset(view.m_offset + offset), m_size(size)
        {
            ASSERT(offset + size <= view.m_size, "Buffer view exceeds the size of the view it was taken from.");
        }

        //conversion from a mutable view to a const view
        template <typename U, typename = std::enable_if_t<is_const && std::is_same_v<U, element_type>>>
        buffer_view(const buffer_view<U, backend> &view) noexcept : m_parent(view.m_parent), m_offset(view.m_offset), m_size(view.m_size) {}

        buffer_view(const buffer_view &) noexcept = default;
        buffer_view(buffer_view &&) noexcept = default;
        buffer_view &operator=(const buffer_view &) noexcept = default;
        buffer_view &operator=(buffer_view &&) noexcept = default;
        ~buffer_view() = default;

        std::size_t size() const noexcept { return m_size; }
        std::size_t offset() const noexcept { return m_offset; }
        bool empty() const noexcept { return m_size == 0; }
        bool is_bound() const noexcept { return m_parent != nullptr; }
        buffer_type *parent() const noexcept { return m_parent; }

        //whether the view spans the entire parent buffer
        bool covers_parent() const noexcept { return m_parent != nullptr && m_offset == 0 && m_size == m_parent->size(); }

        bool valid_on(compute_side side) const noexcept { return m_parent != nullptr && m_parent->valid_on(side); }
        bool initialised() const noexcept { return m_parent == nullptr || m_parent->initialised(); }

        //make the parent's contents valid on side ahead of concurrent reads there (see buffer::prepare_read)
        void prepare_read(compute_side side) const
        {
            if constexpr (!host_only){if (m_parent != nullptr){CALL_AND_RETHROW(m_parent->prepare_read(side));}}
            else{(void)side;}
        }

        //whether this view and another view of the same buffer share any elements
        template <typename U, typename B>
        bool overlaps(const buffer_view<U, B> &other) const noexcept
        {
            if constexpr (!std::is_same_v<B, backend>){return false;}
            if (m_parent == nullptr || other.m_parent == nullptr || m_size == 0 || other.m_size == 0){return false;}
            if (static_cast<const void *>(m_parent) != static_cast<const void *>(other.m_parent)){return false;}
            return m_offset < other.m_offset + other.m_size && other.m_offset < m_offset + m_size;
        }

        void reset() noexcept
        {
            m_parent = nullptr;
            m_offset = 0;
            m_size = 0;
        }

        void swap(buffer_view &other) noexcept
        {
            std::swap(m_parent, other.m_parent);
            std::swap(m_offset, other.m_offset);
            std::swap(m_size, other.m_size);
        }

        //a host only backend has a single side, so its accesses skip the computeScope lookup
        PYTTN_FORCE_INLINE const T *read() const
        {
            if constexpr (host_only){CALL_AND_RETHROW(check_bounds()); return offset_pointer(m_parent->read());}
            else{return read(computeScope::active_compute_side());}
        }
        template <bool C = is_const, typename = std::enable_if_t<!C>>
        PYTTN_FORCE_INLINE T *write()
        {
            if constexpr (host_only){CALL_AND_RETHROW(check_bounds()); return offset_pointer(m_parent->write());}
            else{return write(computeScope::active_compute_side());}
        }
        template <bool C = is_const, typename = std::enable_if_t<!C>>
        PYTTN_FORCE_INLINE T *read_write()
        {
            if constexpr (host_only){CALL_AND_RETHROW(check_bounds()); return offset_pointer(m_parent->read_write());}
            else{return read_write(computeScope::active_compute_side());}
        }

        const T *read(compute_side side) const
        {
            CALL_AND_RETHROW(check_bounds());
            return offset_pointer(m_parent->read(side));
        }

        template <bool C = is_const, typename = std::enable_if_t<!C>>
        T *write(compute_side side)
        {
            CALL_AND_RETHROW(check_bounds());
            if (covers_parent()){return offset_pointer(m_parent->write(side));}
            return offset_pointer(m_parent->read_write(side));
        }

        template <bool C = is_const, typename = std::enable_if_t<!C>>
        T *read_write(compute_side side)
        {
            CALL_AND_RETHROW(check_bounds());
            return offset_pointer(m_parent->read_write(side));
        }

    private:
        void check_bounds() const
        {
            ASSERT(m_parent != nullptr, "Cannot access an unbound buffer view.");
            ASSERT(m_offset + m_size <= m_parent->size(), "Buffer view exceeds the size of its parent buffer.");
        }

        template <typename P>
        P *offset_pointer(P *ptr) const noexcept { return ptr == nullptr ? ptr : ptr + m_offset; }
    };

    template <typename T, typename backend>
    void swap(buffer_view<T, backend> &lhs, buffer_view<T, backend> &rhs) noexcept { lhs.swap(rhs); }

    //a view of the elements of a view from offset onwards
    template <typename T, typename backend>
    buffer_view<T, backend> subview_from(const buffer_view<T, backend> &view, std::size_t offset)
    {
        ASSERT(offset <= view.size(), "Buffer view offset exceeds the size of the view.");
        return buffer_view<T, backend>(view, offset, view.size() - offset);
    }

    //a view of n elements starting at offset within a view
    template <typename T, typename backend>
    buffer_view<T, backend> subview(const buffer_view<T, backend> &view, std::size_t offset, std::size_t n) { return buffer_view<T, backend>(view, offset, n); }
}

#endif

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

#ifndef PYTTN_LINALG_BACKENDS_BUFFER_TRANSFER_HPP_
#define PYTTN_LINALG_BACKENDS_BUFFER_TRANSFER_HPP_

#include <cstddef>
#include <type_traits>
#include <array>

#include "../linalg_forward_decl.hpp"
#include "compute_scope.hpp"
#include "buffer_view.hpp"
#include "blas/memory_helper.hpp"

namespace linalg
{
    //the side on which a buffer of the given backend is accessed.  Host only backends are always accessed on the host
    template <typename backend>
    inline compute_side storage_side(compute_side active) noexcept
    {
        if constexpr (std::is_same_v<backend, blas_backend>){return compute_side::host;}
        else{return active;}
    }

    template <typename backend>
    inline compute_side storage_side() noexcept
    {
        if constexpr (std::is_same_v<backend, blas_backend>){return compute_side::host;}
        else{return storage_side<backend>(computeScope::active_compute_side());}
    }

    //Copy the first n elements of src into dst.  Each buffer is accessed on the side the active computeScope selects
    //for its backend, and the transfer is chosen to match.  The element types must have the same layout, which is the
    //case for a value type and its device type.  If n covers the whole of dst it is written, otherwise the remaining
    //elements of dst are preserved.
    template <typename DT, typename DB, typename ST, typename SB>
    void copy_storage(buffer_view<DT, DB> dst, buffer_view<ST, SB> src, std::size_t n)
    {
        using dst_value = std::remove_const_t<DT>;
        static_assert(!std::is_const_v<DT>, "Cannot copy into a const buffer view.");
        static_assert(sizeof(dst_value) == sizeof(std::remove_const_t<ST>), "Cannot copy between buffers with element types of different sizes.");

        ASSERT(n <= dst.size() && n <= src.size(), "Cannot copy more elements than the buffers contain.");
        if (n == 0){return;}

        //copying uninitialised contents gives uninitialised contents and touches no memory
        if (!src.initialised())
        {
            if (n == dst.size() && dst.covers_parent()){dst.parent()->discard();}
            return;
        }

        //copies between host only buffers need not look up the active side
        constexpr bool host_only = std::is_same_v<SB, blas_backend> && std::is_same_v<DB, blas_backend>;
        const compute_side active = host_only ? compute_side::host : computeScope::active_compute_side();
        const compute_side src_side = storage_side<SB>(active);
        const compute_side dst_side = storage_side<DB>(active);

        const dst_value *s = nullptr;
        CALL_AND_HANDLE(s = reinterpret_cast<const dst_value *>(src.read(src_side)), "Failed to access the source buffer.");
        dst_value *d = nullptr;
        CALL_AND_HANDLE(d = (n == dst.size() ? dst.write(dst_side) : dst.read_write(dst_side)), "Failed to access the destination buffer.");
        if (s == d){return;}

        if (src_side == compute_side::host && dst_side == compute_side::host)
        {
            CALL_AND_HANDLE((memory::transfer<blas_backend, blas_backend>::copy(s, n, d)), "Failed to copy host buffer.");
        }
        else if constexpr (!std::is_same_v<SB, blas_backend> || !std::is_same_v<DB, blas_backend>)
        {
            if (src_side == compute_side::device && dst_side == compute_side::device)
            {
                if constexpr (!std::is_same_v<SB, blas_backend> && !std::is_same_v<DB, blas_backend>){CALL_AND_HANDLE((memory::transfer<SB, DB>::copy(s, n, d)), "Failed to copy device buffer.");}
            }
            else if (src_side == compute_side::device)
            {
                if constexpr (!std::is_same_v<SB, blas_backend>){CALL_AND_HANDLE((memory::transfer<SB, blas_backend>::copy(s, n, d)), "Failed to copy device buffer to the host.");}
            }
            else
            {
                if constexpr (!std::is_same_v<DB, blas_backend>){CALL_AND_HANDLE((memory::transfer<blas_backend, DB>::copy(s, n, d)), "Failed to copy host buffer to the device.");}
            }
        }
    }

    //Move n elements within a buffer from offset src to offset dst on the side the active computeScope selects.  The
    //ranges may overlap.  The view must cover both ranges.
    template <typename T, typename B>
    void move_within_storage(buffer_view<T, B> view, std::size_t src, std::size_t dst, std::size_t n)
    {
        static_assert(!std::is_const_v<T>, "Cannot move elements within a const buffer view.");
        ASSERT(src + n <= view.size() && dst + n <= view.size(), "Cannot move elements outside of the buffer view.");
        if (n == 0 || src == dst){return;}

        const compute_side side = storage_side<B>();
        T *ptr = nullptr;
        CALL_AND_HANDLE(ptr = view.read_write(side), "Failed to access the buffer.");
        if (side == compute_side::host){CALL_AND_HANDLE((memory::transfer<blas_backend, blas_backend>::move(ptr + src, n, ptr + dst)), "Failed to move host buffer elements.");}
        else if constexpr (!std::is_same_v<B, blas_backend>){CALL_AND_HANDLE((memory::transfer<B, B>::move(ptr + src, n, ptr + dst)), "Failed to move device buffer elements.");}
    }

    //Copy n contiguous host elements into dst on the side the active computeScope selects.  If n covers the whole of dst
    //it is written, otherwise the remaining elements of dst are preserved.
    template <typename DT, typename DB, typename U>
    void copy_from_host_pointer(buffer_view<DT, DB> dst, const U *src, std::size_t n)
    {
        static_assert(!std::is_const_v<DT>, "Cannot copy into a const buffer view.");
        static_assert(sizeof(DT) == sizeof(U), "Cannot copy between buffers with element types of different sizes.");
        ASSERT(n <= dst.size(), "Cannot copy more elements than the buffer contains.");
        if (n == 0){return;}

        const compute_side side = storage_side<DB>();
        const DT *s = reinterpret_cast<const DT *>(src);
        DT *d = nullptr;
        CALL_AND_HANDLE(d = (n == dst.size() ? dst.write(side) : dst.read_write(side)), "Failed to access the destination buffer.");

        if (side == compute_side::host){CALL_AND_HANDLE((memory::transfer<blas_backend, blas_backend>::copy(s, n, d)), "Failed to copy host buffer.");}
        else if constexpr (!std::is_same_v<DB, blas_backend>){CALL_AND_HANDLE((memory::transfer<blas_backend, DB>::copy(s, n, d)), "Failed to copy host buffer to the device.");}
    }

    //Copy a strided host array into dst, which is written with strides d_strides, on the side the active computeScope
    //selects.
    template <typename DT, typename DB, typename U, std::size_t D>
    void copy_from_host_pointer_noncontiguous(buffer_view<DT, DB> dst, const U *src, const std::array<std::size_t, D> &shape, const std::array<std::size_t, D> &s_strides, const std::array<std::size_t, D> &d_strides)
    {
        static_assert(!std::is_const_v<DT>, "Cannot copy into a const buffer view.");
        static_assert(sizeof(DT) == sizeof(U), "Cannot copy between buffers with element types of different sizes.");

        const compute_side side = storage_side<DB>();
        const DT *s = reinterpret_cast<const DT *>(src);
        DT *d = nullptr;
        CALL_AND_HANDLE(d = dst.read_write(side), "Failed to access the destination buffer.");

        if (side == compute_side::host){CALL_AND_HANDLE((memory::transfer<blas_backend, blas_backend>::copy_noncontiguous(s, shape, s_strides, d, d_strides)), "Failed to copy host buffer.");}
        else if constexpr (!std::is_same_v<DB, blas_backend>){CALL_AND_HANDLE((memory::transfer<blas_backend, DB>::copy_noncontiguous(s, shape, s_strides, d, d_strides)), "Failed to copy host buffer to the device.");}
    }
}

#endif

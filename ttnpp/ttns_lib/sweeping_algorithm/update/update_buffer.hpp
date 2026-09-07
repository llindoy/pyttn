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

#ifndef PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_UPDATE_UPDATE_BUFFER_HPP_
#define PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_UPDATE_UPDATE_BUFFER_HPP_

#include "../../ttn/ms_ttn.hpp"
#include "../../ttn/multiset_helpers/multiset_action_selection.hpp"
#include "../../core/capacity_basis.hpp"
#include "../../core/matrix_element_buffer.hpp"

#ifdef CEREAL_LIBRARY_FOUND
#include <cereal/types/vector.hpp>
#include <linalg/backends/residency_types.hpp>
#endif

namespace ttns
{

  template <typename T, typename backend>
  class multiset_update_buffer
  {
    using size_type = typename linalg::traits<backend>::size_type;
    using ttn_type = ms_ttn<T, backend>;

protected:
    linalg::vector<T, backend> m_Abuf;
    linalg::vector<T, backend> m_original;
    linalg::vector<T, backend> m_resbuf;
    std::vector<linalg::matrix<T, backend>> m_res;
    size_type m_maxcapacity;
    std::vector<size_t> m_set_capacity;
    std::vector<size_t> m_offsets;

  public:
    template <typename buftype>
    void setup(const std::vector<buftype> &A)
    {
        if (m_res.size() != A.size())
        {
            m_res.resize(A.size());
        }
        size_t size = 0;
        m_offsets.resize(A.size());
        for (size_t i = 0; i < m_res.size(); ++i)
        {
            m_offsets[i] = size;
            m_res[i].resize(A[i].size(0), A[i].size(1));
            size += A[i].size();
        }
        m_Abuf.resize(size);
        CALL_AND_HANDLE(ttn_type::flatten(A, m_Abuf), "Failed to flatten buffer.");
        m_original.resize(size);
        CALL_AND_HANDLE(linalg::backend_algebra<backend>::copy(m_Abuf.buffer(), size, m_original.buffer()), "Failed to preserve the multiset update input.");
        m_resbuf.resize(size);
        mark_buffers_scratch();
    }

    /*
     * The flattened node the update evolves, the copy of it kept for the sets a
     * selection does not touch, and the unpack targets are all SCRATCH: setup()
     * re-flattens the current node into m_Abuf and re-takes m_original from it
     * before every use, and the result leaves through ttn_type::unpack into the
     * real node.  Nothing reads across a node boundary through them.  On the
     * A100 this one buffer was the whole story of the multiset case: eight of
     * its transfer sites, all of the same 1 MB allocation, moved 11.1 GB of the
     * 19.1 GB a mixed holstein step moved.
     */
    void mark_buffers_scratch() const
    {
        using namespace linalg::residency;
        mark_scratch<backend>(m_Abuf);
        mark_scratch<backend>(m_original);
        mark_scratch<backend>(m_resbuf);
        mark_scratch_each<backend>(m_res);
    }

    void restore_inactive(const multiset_action_selection &selection)
    {
        ASSERT(selection.bound(), "Cannot restore inactive multiset blocks from an unbound selection.");
        ASSERT(selection.input_active().size() == m_offsets.size(), "Selection and multiset update buffer have different set counts.");
        for (size_t id = 0; id < m_offsets.size(); ++id)
        {
            if (!selection.output_active(id))
            {
                const size_t end = (id + 1 == m_offsets.size()) ? m_Abuf.size() : m_offsets[id + 1];
                linalg::backend_algebra<backend>::copy(m_original.buffer() + m_offsets[id], end - m_offsets[id], m_Abuf.buffer() + m_offsets[id]);
            }
        }
    }

    void unpack_results()
    {
      CALL_AND_HANDLE(ttn_type::unpack(m_resbuf, m_res),
                      "Failed to unpack buffer.");
    }

    // allocate_full follows the state by default (see core/capacity_basis.hpp);
    // the owning update engine passes its own resolved m_sizing_full once that
    // exists (sweeping_algorithm pushes it before initialise() runs).
    void initialise(const ms_ttn<T, backend> &A, bool allocate_full = true)
    {
        clear();

        size_type maxcapacity = 0;
        m_set_capacity = std::vector<size_t>(A.nset(), 0);
        for (const auto &a : A)
        {
            size_type capacity = capacity_basis::buffer_capacity(a, allocate_full);
            if (capacity > maxcapacity)
            {
                maxcapacity = capacity;
            }
            for (size_t i = 0; i < A.nset(); ++i)
            {
                size_type scap = allocate_full ? a()[i].logical_capacity() : a()[i].capacity();
                if (scap > m_set_capacity[i])
                {
                    m_set_capacity[i] = scap;
                }
            }
        }

        m_maxcapacity = maxcapacity;
        CALL_AND_HANDLE(m_Abuf.reallocate(maxcapacity),
                        "Failed to reserve storage for internal types.");
        CALL_AND_HANDLE(m_resbuf.reallocate(maxcapacity),
                        "Failed to reserve storage for internal types.");
        m_res.resize(A.nset());
        for (size_t i = 0; i < A.nset(); ++i)
        {
            m_res[i].reallocate(m_set_capacity[i]);
        }
        mark_buffers_scratch();
    }

    // Optional grow_to_fit hook, called explicitly by the owning update engine's
    // own grow_to_fit (this buffer has no SFINAE hook of its own into
    // sweeping_algorithm - it is a member, not one of the three engines).
    // Grow-only, and conservative for the per-set matrices: s.maxcapacity bounds
    // every set's per-node capacity everywhere in the tree (it is a MAX over
    // nodes of a MAX over sets - see matrix_element_buffer::capacity_summary),
    // so growing every m_res[i] to it is always sufficient, even though a
    // particular set may not itself have grown that far.
    void grow_to_fit(const capacity_summary &s)
    {
        if (s.buffer_maxcapacity > m_maxcapacity)
        {
            m_maxcapacity = s.buffer_maxcapacity;
            CALL_AND_HANDLE(m_Abuf.reallocate(m_maxcapacity), "Failed to grow multiset update buffer storage.");
            CALL_AND_HANDLE(m_resbuf.reallocate(m_maxcapacity), "Failed to grow multiset update buffer storage.");
        }
        if (s.maxcapacity > 0)
        {
            for (size_t i = 0; i < m_res.size(); ++i)
            {
                if (s.maxcapacity > m_set_capacity[i])
                {
                    m_set_capacity[i] = s.maxcapacity;
                    CALL_AND_HANDLE(m_res[i].reallocate(m_set_capacity[i]), "Failed to grow multiset update buffer per-set storage.");
                }
            }
        }
    }

    void clear()
    {
        m_Abuf.clear();
        m_original.clear();
        m_resbuf.clear();
        for (size_t i = 0; i < m_res.size(); ++i)
        {
            m_res[i].clear();
        }
        m_res.clear();
        m_offsets.clear();
    }

    linalg::vector<T, backend> &A() { return m_Abuf; }
    const linalg::vector<T, backend> &A() const { return m_Abuf; }
    const std::vector<size_t> &offsets() const { return m_offsets; }
    const linalg::vector<T, backend> &original() const { return m_original; }
    linalg::vector<T, backend> &resbuf() { return m_resbuf; }
    const linalg::vector<T, backend> &resbuf() const { return m_resbuf; }
    std::vector<linalg::matrix<T, backend>> &res() { return m_res; }
    const std::vector<linalg::matrix<T, backend>> &re() const { return m_res; }


#ifdef CEREAL_LIBRARY_FOUND
    template <typename archive>
    void save(archive& ar) const
    {
        CALL_AND_HANDLE(ar(cereal::make_nvp("maxcapacity", m_maxcapacity)), "Failed to serialise multiset update buffer.  Failed to serialise max capacity.");
        CALL_AND_HANDLE(ar(cereal::make_nvp("set_capacity", m_set_capacity)), "Failed to serialise multiset update buffer.  Failed to serialise set capacity.");
    }
    template <typename archive>
    void load(archive& ar)
    {
        CALL_AND_HANDLE(ar(cereal::make_nvp("maxcapacity", m_maxcapacity)), "Failed to serialise multiset update buffer.  Failed to serialise max capacity.");
        CALL_AND_HANDLE(ar(cereal::make_nvp("set_capacity", m_set_capacity)), "Failed to serialise multiset update buffer.  Failed to serialise set capacity.");


        CALL_AND_HANDLE(m_Abuf.reallocate(m_maxcapacity),
                        "Failed to reserve storage for internal types.");
        CALL_AND_HANDLE(m_resbuf.reallocate(m_maxcapacity),
                        "Failed to reserve storage for internal types.");
        m_res.resize(m_set_capacity.size());
        for (size_t i = 0; i < m_set_capacity.size(); ++i)
        {
            m_res[i].reallocate(m_set_capacity[i]);
        }
    }
#endif

  };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_UPDATE_UPDATE_BUFFER_HPP_

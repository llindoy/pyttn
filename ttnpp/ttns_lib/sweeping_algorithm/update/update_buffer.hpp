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

#include <cmath>

#ifdef CEREAL_LIBRARY_FOUND
#include <cereal/types/vector.hpp>
#endif

namespace ttns
{

  // The selection an eigenproblem is restricted to: the sets a selection updates, coupled to each other only.  An eigenproblem has no
  // room for the constant source the sets that are read but not updated add to a time step, so they are left out, and the updated
  // sets are solved for as if the state held them alone.
  inline multiset_action_selection updated_sets_only(const block_layout &layout, const multiset_action_selection &selection)
  {
    multiset_action_selection updated;
    updated.bind(layout, selection.output_active(), selection.output_active());
    return updated;
  }

  // The scratch of a multiset engine update: the vector the solver runs on when that is not the buffer of the node itself, which is
  // for the bond matrices, and for a node of which a selection updates only some sets.  A set that is not updated is never written.
  template <typename T, typename backend>
  class multiset_update_buffer
  {
    using size_type = typename linalg::traits<backend>::size_type;

protected:
    linalg::vector<T, backend> m_Abuf;
    // not used by the update: part of the archive of every engine
    size_type m_maxcapacity = 0;
    std::vector<size_t> m_set_capacity;

    // f(block, size, offset), with block a storage view of the stretch, for each stretch of updated sets: one set, or a run of them when the sets are packed in one buffer
    template <typename sets_type, typename F>
    static void for_each_updated(sets_type &sets, const multiset_action_selection *selection, bool packed, F &&f)
    {
        const auto updated = [&](size_t i) { return selection == nullptr || selection->output_active(i); };
        size_t offset = 0;
        for (size_t i = 0; i < sets.size();)
        {
            if (!updated(i)){++i; continue;}
            auto block = sets[i].storage();
            using view_type = decltype(block);
            size_t size = 0;
            do{size += sets[i++].size();} while (packed && i < sets.size() && updated(i));
            // a packed run of sets is one view of the buffer they share, starting at the first of them
            if (size != 0){f(size == block.size() ? block : view_type(*block.parent(), block.offset(), size), size, offset);}
            offset += size;
        }
    }

  public:
    // The sets the selection updates (every set without one) as one vector, set after set, followed by `extra` elements left unset.
    template <typename sets_type>
    linalg::vector<T, backend> &gather(const sets_type &sets, const multiset_action_selection *selection, bool packed = false, size_t extra = 0)
    {
        ASSERT(selection == nullptr || (selection->bound() && selection->output_active().size() == sets.size()), "Selection and multiset update have different set counts.");
        size_t size = extra;
        for_each_updated(sets, selection, packed, [&](auto, size_t n, size_t) { size += n; });
        CALL_AND_HANDLE(m_Abuf.resize(size), "Failed to resize the multiset update buffer.");
        m_Abuf.set_scratch();
        for_each_updated(sets, selection, packed, [&](auto block, size_t n, size_t offset) { CALL_AND_HANDLE(linalg::copy_storage(linalg::subview(m_Abuf.storage(), offset, n), block, n), "Failed to gather the updated sets."); });
        return m_Abuf;
    }

    // The squared norm of the gathered sets: their joint weight when the node is the orthogonality centre.
    typename linalg::get_real_type<T>::type gathered_weight() const {return std::real(linalg::dot_product(linalg::conj(m_Abuf), m_Abuf));}

    // Scale the gathered sets to the joint weight w, unless they are zero.
    void rescale_gathered(typename linalg::get_real_type<T>::type w)
    {
        const auto current = gathered_weight();
        if (current > 0){m_Abuf *= T(std::sqrt(w / current));}
    }

    // Write the gathered sets back.
    template <typename sets_type>
    void scatter(sets_type &sets, const multiset_action_selection *selection, bool packed = false)
    {
        for_each_updated(sets, selection, packed, [&](auto block, size_t n, size_t offset) { CALL_AND_HANDLE(linalg::copy_storage(block, linalg::subview(m_Abuf.storage(), offset, n), n), "Failed to scatter the updated sets."); });
    }

    void initialise(const ms_ttn<T, backend> &A, bool allocate_full = true)
    {
        clear();
        m_set_capacity = std::vector<size_t>(A.nset(), 0);
        for (const auto &a : A)
        {
            m_maxcapacity = std::max<size_type>(m_maxcapacity, capacity_basis::buffer_capacity(a, allocate_full));
            for (size_t i = 0; i < A.nset(); ++i)
            {
                m_set_capacity[i] = std::max<size_t>(m_set_capacity[i], allocate_full ? a()[i].logical_capacity() : a()[i].capacity());
            }
        }
    }

    void grow_to_fit(const capacity_summary &s)
    {
        m_maxcapacity = std::max<size_type>(m_maxcapacity, s.buffer_maxcapacity);
        for (auto &c : m_set_capacity){c = std::max<size_t>(c, s.maxcapacity);}
    }

    void clear()
    {
        m_Abuf.clear();
        m_maxcapacity = 0;
    }

#ifdef CEREAL_LIBRARY_FOUND
    template <typename archive>
    void serialize(archive& ar)
    {
        CALL_AND_HANDLE(ar(cereal::make_nvp("maxcapacity", m_maxcapacity)), "Failed to serialise multiset update buffer.  Failed to serialise max capacity.");
        CALL_AND_HANDLE(ar(cereal::make_nvp("set_capacity", m_set_capacity)), "Failed to serialise multiset update buffer.  Failed to serialise set capacity.");
    }
#endif

  };

} // namespace ttns

#endif // PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_UPDATE_UPDATE_BUFFER_HPP_

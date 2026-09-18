/**
 * This files is part of the pyTTN package.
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

#ifndef PYTTN_TTNS_LIB_TTN_ROLL_NODES_HPP_
#define PYTTN_TTNS_LIB_TTN_ROLL_NODES_HPP_

#include <common/exception_handling.hpp>

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace ttns
{
    /*
     * Permute the tensors held by the nodes of a tree without copying any of them: each move
     * (source, destination) sends node `source`'s tensor to node `destination`, and the moves must
     * form a permutation, whose cycles are followed with move assignments.  The topology never
     * changes and a tensor's axes stay attached to the same positions of its node, so with
     * validate set every bond is checked to still agree before anything is moved.  The
     * orthogonality centre is cleared unless the caller passes the node id it keeps.
     */
    template <typename ttn_type>
    void roll_nodes(ttn_type &A, const std::vector<std::pair<std::size_t, std::size_t>> &moves, bool validate = true, long centre = -1)
    {
        using size_type = std::size_t;
        const size_type nnodes = A.size();

        // src_of[n] is the node whose tensor node n holds once the permutation has been applied
        std::vector<size_type> src_of(nnodes);
        for (size_type i = 0; i < nnodes; ++i){src_of[i] = i;}
        std::vector<int> as_source(nnodes, 0), as_destination(nnodes, 0);

        for (const auto &m : moves)
        {
            const size_type s = m.first, d = m.second;
            ASSERT(s < nnodes && d < nnodes, "Failed to roll the nodes of a tree.  A move refers to a node that is not in the tree.");
            ASSERT(as_source[s] == 0, "Failed to roll the nodes of a tree.  A node is the source of more than one move.");
            ASSERT(as_destination[d] == 0, "Failed to roll the nodes of a tree.  A node is the destination of more than one move.");
            as_source[s] = 1;
            as_destination[d] = 1;
            src_of[d] = s;
        }
        for (size_type i = 0; i < nnodes; ++i)
        {
            ASSERT(as_source[i] == as_destination[i], "Failed to roll the nodes of a tree.  The moves are not a permutation: a node gives up its tensor without receiving one, or receives one without giving its own up.");
        }

        // a tensor only makes sense at a node with the same shape of children
        for (const auto &m : moves)
        {
            const auto &sn = A[m.first];
            const auto &dn = A[m.second];
            ASSERT(sn.size() == dn.size(), "Failed to roll the nodes of a tree.  A tensor cannot move to a node with a different number of children.");
            if (sn.is_leaf())
            {
                ASSERT(sn().dim(0) == dn().dim(0), "Failed to roll the nodes of a tree.  A leaf tensor cannot move to a leaf with a different physical dimension.");
            }
        }

        if (validate)
        {
            for (size_type n = 0; n < nnodes; ++n)
            {
                const auto &node = A[n];
                const size_type h = A[src_of[n]]().hrank();
                if (node.is_root())
                {
                    ASSERT(h == A[n]().hrank(), "Failed to roll the nodes of a tree.  The tensor moved to the root does not have the root's rank.");
                }
                else
                {
                    const size_type p = node.parent().id();
                    const size_type k = node.child_id();
                    ASSERT(A[src_of[p]]().dim(k) == h, "Failed to roll the nodes of a tree.  After the move a bond would not agree on its two sides.");
                }
            }
        }

        // follow each cycle, moving tensors into the hole left by the one before
        std::vector<int> done(nnodes, 0);
        for (size_type start = 0; start < nnodes; ++start)
        {
            if (done[start] || src_of[start] == start){continue;}
            auto held = std::move(A[start]());
            size_type hole = start;
            done[start] = 1;
            while (src_of[hole] != start)
            {
                const size_type from = src_of[hole];
                A[hole]() = std::move(A[from]());
                done[from] = 1;
                hole = from;
            }
            A[hole]() = std::move(held);
        }

        if (centre >= 0)
        {
            ASSERT(static_cast<size_type>(centre) < nnodes, "Failed to roll the nodes of a tree.  The declared orthogonality centre is not in the tree.");
            A.force_set_orthogonality_centre(static_cast<size_type>(centre));
        }
        else{A.reset_orthogonality_centre();}
        A.mark_modified();
    }
} // namespace ttns

#endif // PYTTN_TTNS_LIB_TTN_ROLL_NODES_HPP_

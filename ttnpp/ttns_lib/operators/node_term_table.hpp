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

#ifndef PYTTN_TTNS_LIB_OPERATORS_NODE_TERM_TABLE_HPP_
#define PYTTN_TTNS_LIB_OPERATORS_NODE_TERM_TABLE_HPP_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

#include <linalg/linalg.hpp>
#include "site_operators/site_operator.hpp"

namespace ttns
{
    // The statements whose terms an operator node defines: its single particle update, the mean field update of it as a child, its
    // site action, and the action on the bond above it.
    enum class term_kind : std::size_t { spf, mf, action, bond };

    // The sub-terms of a statement of an operator node (see term_kind), as the node defines them: made once for each structure of the
    // node (sttn_node_data::terms), the coefficients read through it on every evaluation.
    //  - spf:    spf[ind] = sum_i c_i (O_i,0 x ... x O_i,n-1) over the sparse terms with single particle factors;
    //  - mf:     mf[ind] = sum_i c_i (O_i,j != f x M_i) over the legs of the parent (its children, then its own parent leg);
    //  - action: sum_i c_i (O_i,0 x ... x O_i,n-1) . M_i over the sparse terms, an identity term one sub-term of its summed factors;
    //  - bond:   sum_ind c_ind spf_ind . M_ind over every term (the dense ones too) with a factor or a mean field.
    // Sub-term i is factor factor[i] (npos: all of them) of term term[i], with on leg j the child spf (on the parent leg the parent's
    // mean field, on a bond its own spf) op[i * nlegs + j] (npos: none), or at a leaf the site operator site[i], and (an action) the
    // mean field mf[i] (npos: the identity).
    template <typename T, typename backend>
    struct node_term_table
    {
        static constexpr std::size_t npos = std::size_t(-1);

        // outputs k: term ind[k], whose sub-terms are subterm[first[k]], ..., subterm[first[k + 1] - 1]
        struct outputs { std::vector<std::size_t> ind, first{0}, subterm; };

        // a leaf's site operator: ops[mode][index], applied through its own apply, as its diagonal, or as the dense copy dense[copy]
        enum class site_kind { general, diagonal, dense };
        struct site_step { std::size_t mode, index; site_kind kind; std::size_t copy; };
        // which site operators a leaf applies as diagonals, and up to which dimension as dense copies (none: all general)
        struct site_policy { bool diagonal = false; std::size_t dense_max = 0; };

        term_kind kind;
        std::size_t uid, parent_uid, nlegs;
        outputs all, time_dependent;            // every output, and those of the time dependent terms
        std::vector<std::size_t> term, factor, op, mf;
        std::vector<std::size_t> varying;       // the sub-terms whose coefficient depends on time
        std::vector<T> value;                   // the coefficients, as made (those of varying are read afresh)
        std::vector<char> live;
        std::vector<site_step> site;
        std::vector<linalg::matrix<T, backend>> dense;

        // the terms of kind k of c over n legs (cp: the parent of c, for a mean field; ops: the site operators of a leaf)
        template <typename C, typename Ops>
        node_term_table(term_kind k, const C &c, const C *cp, std::size_t n, const Ops *ops, site_policy policy)
            : kind(k), uid(c.uid()), parent_uid(cp != nullptr ? cp->uid() : 0), nlegs(n)
        {
            const bool mean_field = kind == term_kind::mf, action = kind == term_kind::action;
            std::vector<const void *> copied;   // the operators of the dense copies
            for (std::size_t ind = kind == term_kind::bond ? 0 : c.dense_width(); ind < c.nterms(); ++ind)
            {
                if (kind == term_kind::bond)
                {
                    // a sparse term left with no single particle factors by ttn_to_sop's tolerance contributes nothing
                    const bool identity = c.is_identity_spf_at(ind);
                    if (ind >= c.dense_width() && !identity && c[ind].nspf_terms() == 0){continue;}
                    add(npos, ind, c.is_dense_index(ind) ? false : c[ind].time_dependent_coeff(), identity ? npos : ind, c.is_identity_mf_at(ind) ? npos : ind);
                    continue;
                }
                const auto &ci = c[ind];
                if (action && ci.is_identity_spf())
                {
                    bool td = ci.time_dependent_coeff();
                    for (std::size_t i = 0; i < ci.nspf_terms(); ++i){td = td || ci.time_dependent_spf_coeff(i);}
                    add(npos, ind, td, npos, c.is_identity_mf_at(ind) ? npos : ind);
                    if constexpr (!std::is_same<Ops, std::nullptr_t>::value){site.push_back({0, 0, site_kind::general, npos});}
                    continue;
                }
                const std::size_t nsub = mean_field ? ci.nmf_terms() : ci.nspf_terms();
                if (!action && ((mean_field ? ci.is_identity_mf() : ci.is_identity_spf()) || nsub == 0)){continue;}
                for (outputs *o : {&all, &time_dependent})
                {
                    if (action || (o == &time_dependent && !ci.is_time_dependent())){continue;}
                    o->ind.push_back(ind);
                    for (std::size_t i = 0; i < nsub; ++i){o->subterm.push_back(term.size() + i);}
                    o->first.push_back(o->subterm.size());
                }
                for (std::size_t i = 0; i < nsub; ++i)
                {
                    const bool td = mean_field ? ci.time_dependent_mf_coeff(i) : ci.time_dependent_spf_coeff(i) || (action && ci.time_dependent_coeff());
                    std::size_t *row = add(i, ind, td, npos, action && !c.is_identity_mf_at(ind) ? ind : npos);
                    auto set = [row](std::size_t j, std::size_t k){if (row[j] == npos){row[j] = k;}};
                    if constexpr (std::is_same<Ops, std::nullptr_t>::value)
                    {
                        if (!mean_field){for (const auto &sp : ci.spf_indexing()[i]){set(sp[0], sp[1]);}}
                        else
                        {
                            const auto &mi = ci.mf_indexing()[i];
                            for (const auto &sp : mi.sibling_indices()){set(sp[0], sp[1]);}
                            if (!cp->is_identity_mf_at(mi.parent_index())){set(n - 1, mi.parent_index());}
                        }
                    }
                    else
                    {
                        const auto &ix = ci.spf_indexing()[i][0];
                        const auto &p = (*ops)[ix[0]][ix[1]].shared_op();
                        site_step st{std::size_t(ix[0]), std::size_t(ix[1]), site_kind::general, npos};
                        if (policy.diagonal && p->kind() == ops::primitive_kind::diagonal){st.kind = site_kind::diagonal;}
                        else if (p->size() <= policy.dense_max)
                        {
                            st.kind = site_kind::dense;
                            for (st.copy = 0; st.copy < copied.size() && copied[st.copy] != p.get(); ++st.copy){}
                            if (st.copy == copied.size()){copied.push_back(p.get()); CALL_AND_HANDLE(dense.push_back(p->todense()), "Failed to make a dense copy of a site operator.");}
                        }
                        site.push_back(st);
                    }
                }
            }
            for (std::size_t i = 0; i < term.size(); ++i){value.push_back(coefficient(c, i));}
        }

        // The terms of a contraction with no operator (a block of a matrix element, an overlap or a trace) over n legs: the one
        // output r, of the one sub-term whose step on leg j is the block r of child j, or none where bit j of identity is set.
        node_term_table(std::size_t n, std::size_t r, std::uint64_t identity) : kind(term_kind::spf), uid(next_uid()), parent_uid(0), nlegs(n)
        {
            all.ind.push_back(r);
            all.subterm.push_back(0);
            all.first.push_back(1);
            std::size_t *row = add(0, r, false, npos, npos);
            for (std::size_t j = 0; j < n; ++j){if (!((identity >> j) & 1)){row[j] = r;}}
            value.push_back(T(1.0));
        }

        // the coefficient of sub-term i
        template <typename C>
        T coeff(const C &c, std::size_t i) const { return live[i] ? coefficient(c, i) : value[i]; }

        template <typename C>
        T coefficient(const C &c, std::size_t i) const
        {
            const std::size_t ind = term[i], f = factor[i];
            if (kind == term_kind::spf){return T(c[ind].spf_coeff(f));}
            if (kind == term_kind::mf){return T(c[ind].mf_coeff(f));}
            if (kind == term_kind::bond){return T(c.coeff_at(ind));}
            if (f != npos){return T(c[ind].spf_coeff(f)) * T(c.coeff_at(ind));}
            T s(0.0);
            for (std::size_t j = 0; j < c[ind].spf_coeff().size(); ++j){s += c[ind].spf_coeff(j);}
            return s * T(c.coeff_at(ind));
        }

    private:
        static std::size_t next_uid(){static std::atomic<std::size_t> count{0}; return ++count;}

        // a sub-term (its op row, all none, returned) of factor f of term ind, with the step k on its one leg and the mean field m
        std::size_t *add(std::size_t f, std::size_t ind, bool td, std::size_t k, std::size_t m)
        {
            if (td){varying.push_back(term.size());}
            live.push_back(td);
            term.push_back(ind);
            factor.push_back(f);
            mf.push_back(m);
            op.resize(op.size() + nlegs, npos);
            if (k != npos){op[op.size() - nlegs] = k;}
            return op.data() + op.size() - nlegs;
        }
    };
} // namespace ttns

#endif // PYTTN_TTNS_LIB_OPERATORS_NODE_TERM_TABLE_HPP_

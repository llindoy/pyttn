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

#ifndef PYTTN_TTNS_LIB_CORE_MULTISET_ENV_BATCH_HPP_
#define PYTTN_TTNS_LIB_CORE_MULTISET_ENV_BATCH_HPP_

#include "multiset_action_batch.hpp"

namespace ttns
{
    // The sparse terms of a multiset environment update, every set pair and every term at once.  A node has legs 0..n-1 (its
    // children) and n (its parent); an update leaves one leg f free:
    //
    //      single particle (f = n):   spf = sum_i c_i  conj(B) . (O_{i,0} x ... x O_{i,n-1}) A
    //      mean field of child f:     mf  = sum_i c_i  conj(B) . (O_{i,j != f} x M_i) A
    //
    // with B the bra set, A the ket set, O the spf (or identity) operators of the children and M the parent mean field (or
    // identity), contracted over every leg but f.  Each sub-term is a chain of n gemms Y[rest, b] = sum_a Y[a, rest] O[b, a] that
    // starts from A with its legs cycled to begin at f + 1 (one transpose per set when f < n) and leaves Y_i[a_f, rest].  The
    // chains of one bra set are stacked into Y_row[W, rest], so its bra contraction is the single gemm P_row = Y_row conj(B_row),
    // and each output is one gemm of its block of P_row with the stacked c_i I, which also sums its sub-terms.  Chains of equal
    // shape form a run.  Each batch is issued as a grouped gemm: one group per chain step across all runs, then one group of the bra
    // contractions across the row shapes, then one group of the outputs across the output shapes.
    //
    // One plan is kept per environment node until the node, its layout generation, the operator or the set pairs change.
    template <typename T, typename backend>
    class multiset_env_update_batch
    {
    public:
        using size_type = std::size_t;
        using mat = linalg::matrix<T, backend>;
        using dvt = typename linalg::traits<mat>::device_value_type;
        using int_type = typename linalg::traits<backend>::int_type;
        static constexpr size_type npos = size_type(-1);

    private:
        enum : unsigned char { op_spf, op_spf_id, op_mf, op_mf_id, op_ident };

        struct op_ref
        {
            unsigned char kind;
            size_type index;
        };
        struct range { size_type begin, end; };
        struct output { size_type row, ci, col, ind, chains, nchains, af, bf, rest, cs, pcol, block; }; // ind == npos: the overlap output
        struct chain { size_type out, sub, S, slot, y; };
        struct row_block { size_type row, W, rest, bf, y, p, fill; };
        struct batch { range outputs, runs, rows; size_type slots, y, p, nptr; };

        struct plan
        {
            const void *node = nullptr, *env = nullptr, *cinf = nullptr;
            size_type generation = 0, free = 0, nlegs = 0;
            bool valid = false;
            std::vector<std::array<size_type, 2>> pairs;

            std::vector<output> outputs;
            std::vector<chain> chains;
            std::vector<op_ref> ops;        // nlegs per chain, the free leg unused
            std::vector<size_type> dims;    // 2 nlegs per output: the ket legs, then the bra legs
            std::vector<range> runs;
            std::vector<row_block> rows;
            std::vector<size_type> scatter; // the outputs of each batch, ordered by the shape of their closing gemm
            std::vector<batch> batches;
            std::vector<size_type> shift;   // offset of the cycled copy of each set, npos when unused
            size_type shift_size = 0, max_slots = 0, max_y = 0, max_p = 0;

            std::vector<T> coeffs;
            bool cstack_valid = false;
            linalg::matrix<T, linalg::blas_backend> cstack_host;
            mat cstack;

            std::vector<typename batch_launches<T, backend>::plan_type> grouped; // the grouped gemm of each batch, recorded on its first run
        };

    public:
        void clear(){*this = multiset_env_update_batch();}

        // The sparse single particle matrices of every pair, and the overlap matrices of the pairs of different sets.  hspf is the
        // environment node of A.
        template <typename cinf_type, typename hnode, typename anode>
        void apply_spo(const cinf_type &cinf, hnode &hspf, const anode &A, const std::vector<std::array<size_t, 2>> &pairs)
        {
            try
            {
                if (pairs.empty()){return;}
                const size_type n = A(pairs[0][0]).nmodes();
                plan &pl = slot(hspf.id());
                if (!matches(pl, A, &hspf, &cinf, n, pairs))
                {
                    CALL_AND_RETHROW(build(pl, A, &hspf, &cinf, n, pairs, [&](size_type row, size_type ci){return size_type(cinf[row][ci].col());},
                        [&](size_type row, size_type ci, bool cross, auto &&add_output, auto &&add_chain)
                        {
                            const auto &c = cinf[row][ci];
                            if (cross)
                            {
                                add_output(npos);
                                add_chain(0, [&](size_type, op_ref &o){o = {op_spf_id, 0};});
                            }
                            const auto sparse = c.sparse_range();
                            for (size_type ind = sparse[0]; ind < sparse[1]; ++ind)
                            {
                                if (c[ind].is_identity_spf() || c[ind].nspf_terms() == 0){continue;}
                                add_output(ind);
                                for (size_type i = 0; i < c[ind].nspf_terms(); ++i)
                                {
                                    add_chain(i, [&](size_type j, op_ref &o)
                                    {
                                        o = cross ? op_ref{op_spf_id, 0} : op_ref{op_ident, 0};
                                        for (const auto &sp : c[ind].spf_indexing()[i]){if (size_type(sp[0]) == j){o = {op_spf, size_type(sp[1])};}}
                                    });
                                }
                            }
                        }));
                }
                CALL_AND_RETHROW(run(pl, hspf, A, [&](size_type row, size_type ci, size_type ind, size_type sub){return T(cinf[row][ci][ind].spf_coeff(sub));}));
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to evaluate the batched sparse terms of a multiset single particle operator update.");
            }
        }

        // The sparse mean field matrices of child mode of A, whose environment node is h, and the overlap matrices of the pairs of
        // different sets.  hinf and hinf_p are the contraction information of h and of its parent.
        template <typename cinf_type, typename hnode, typename anode>
        void apply_mfo(const cinf_type &hinf, const cinf_type &hinf_p, hnode &h, const anode &A, size_type mode, const std::vector<std::array<size_t, 2>> &pairs)
        {
            try
            {
                if (pairs.empty()){return;}
                const size_type n = A(pairs[0][0]).nmodes();
                plan &pl = slot(h.id());
                if (!matches(pl, A, &h, &hinf, mode, pairs))
                {
                    CALL_AND_RETHROW(build(pl, A, &h, &hinf, mode, pairs, [&](size_type row, size_type ci){return size_type(hinf[row][ci].col());},
                        [&](size_type row, size_type ci, bool cross, auto &&add_output, auto &&add_chain)
                        {
                            const auto &c = hinf[row][ci];
                            const auto &cp = hinf_p[row][ci];
                            if (cross)
                            {
                                add_output(npos);
                                add_chain(0, [&](size_type j, op_ref &o){o = (j == n) ? op_ref{op_mf_id, 0} : op_ref{op_spf_id, 0};});
                            }
                            const auto sparse = c.sparse_range();
                            for (size_type ind = sparse[0]; ind < sparse[1]; ++ind)
                            {
                                if (c[ind].is_identity_mf() || c[ind].nmf_terms() == 0){continue;}
                                add_output(ind);
                                for (size_type it = 0; it < c[ind].nmf_terms(); ++it)
                                {
                                    const auto &mi = c[ind].mf_indexing()[it];
                                    const size_type pi = mi.parent_index();
                                    add_chain(it, [&](size_type j, op_ref &o)
                                    {
                                        if (j == n)
                                        {
                                            o = !cp.is_identity_mf_at(pi) ? op_ref{op_mf, pi} : (cross ? op_ref{op_mf_id, 0} : op_ref{op_ident, 0});
                                            return;
                                        }
                                        o = cross ? op_ref{op_spf_id, 0} : op_ref{op_ident, 0};
                                        for (const auto &sp : mi.sibling_indices()){if (size_type(sp[0]) == j){o = {op_spf, size_type(sp[1])};}}
                                    });
                                }
                            }
                        }));
                }
                CALL_AND_RETHROW(run(pl, h.parent(), A, [&](size_type row, size_type ci, size_type ind, size_type sub){return T(hinf[row][ci][ind].mf_coeff(sub));}));
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to evaluate the batched sparse terms of a multiset mean field operator update.");
            }
        }

    private:
        plan &slot(size_type id)
        {
            if (id >= m_plans.size()){m_plans.resize(id + 1);}
            return m_plans[id];
        }

        template <typename anode>
        static bool matches(const plan &pl, const anode &A, const void *env, const void *cinf, size_type free, const std::vector<std::array<size_t, 2>> &pairs)
        {
            if (!pl.valid || pl.node != &A() || pl.generation != A().layout().generation || pl.env != env || pl.cinf != cinf || pl.free != free || pl.pairs.size() != pairs.size()){return false;}
            for (size_type p = 0; p < pairs.size(); ++p){if (pl.pairs[p][0] != pairs[p][0] || pl.pairs[p][1] != pairs[p][1]){return false;}}
            return true;
        }

        static size_type dim(const plan &pl, size_type o, size_type j){return pl.dims[o * 2 * pl.nlegs + j];}
        static bool same_shape(const plan &pl, size_type x, size_type y)
        {
            for (size_type j = 0; j < 2 * pl.nlegs; ++j){if (dim(pl, x, j) != dim(pl, y, j)){return false;}}
            return true;
        }

        // leg j of a set: its children, then its parent
        template <typename sdata>
        static size_type leg(const sdata &a, size_type j){return j < a.nmodes() ? a.dim(j) : a.size(1);}

        template <typename anode, typename Col, typename Enumerate>
        void build(plan &pl, const anode &A, const void *env, const void *cinf, size_type free, const std::vector<std::array<size_t, 2>> &pairs, Col &&col_of, Enumerate &&enumerate)
        {
            const size_type n = A(pairs[0][0]).nmodes(), L = n + 1;
            pl.valid = false;
            pl.node = &A(); pl.generation = A().layout().generation; pl.env = env; pl.cinf = cinf; pl.free = free; pl.nlegs = L;
            pl.pairs.clear(); pl.outputs.clear(); pl.chains.clear(); pl.ops.clear(); pl.dims.clear();
            pl.runs.clear(); pl.rows.clear(); pl.scatter.clear(); pl.batches.clear(); pl.grouped.clear();

            size_type nsets = 0;
            for (const auto &pr : pairs)
            {
                const size_type row = pr[0], ci = pr[1], col = col_of(row, ci);
                pl.pairs.push_back({{row, ci}});
                const auto &a = A(col);
                const auto &b = A(row);
                // an empty block (a set with no active storage) contributes nothing
                if (a.size(0) * a.size(1) == 0 || b.size(0) * b.size(1) == 0){continue;}
                ASSERT(a.nmodes() == n && b.nmodes() == n, "The sets of a multiset node must have the same children.");
                nsets = std::max(nsets, std::max(row, col) + 1);

                auto add_output = [&](size_type ind)
                {
                    output o{};
                    o.row = row; o.ci = ci; o.col = col; o.ind = ind; o.chains = pl.chains.size();
                    pl.outputs.push_back(o);
                    for (size_type j = 0; j < L; ++j){pl.dims.push_back(leg(a, j));}
                    for (size_type j = 0; j < L; ++j){pl.dims.push_back(leg(b, j));}
                };
                auto add_chain = [&](size_type sub, auto &&op)
                {
                    pl.chains.push_back({pl.outputs.size() - 1, sub, 0, 0, 0});
                    ++pl.outputs.back().nchains;
                    for (size_type j = 0; j < L; ++j)
                    {
                        op_ref o{op_ident, 0};
                        if (j != free)
                        {
                            op(j, o);
                            if (o.kind == op_ident){o.index = m_ident.index(leg(a, j));}
                        }
                        pl.ops.push_back(o);
                    }
                };
                enumerate(row, ci, row != col, add_output, add_chain);
            }
            const size_type no = pl.outputs.size();
            if (no == 0){pl.valid = true; return;}

            // order the outputs by shape, so that each run of equal shapes is contiguous, keeping the chains of an output together
            m_order.resize(no);
            std::iota(m_order.begin(), m_order.end(), size_type(0));
            std::sort(m_order.begin(), m_order.end(), [&pl](size_type x, size_type y)
            {
                for (size_type j = 0; j < 2 * pl.nlegs; ++j){if (dim(pl, x, j) != dim(pl, y, j)){return dim(pl, x, j) < dim(pl, y, j);}}
                return x < y;
            });
            m_outputs.clear(); m_chains.clear(); m_ops.clear(); m_dims.clear();
            for (size_type k = 0; k < no; ++k)
            {
                output o = pl.outputs[m_order[k]];
                const size_type first = m_chains.size();
                for (size_type c = o.chains; c < o.chains + o.nchains; ++c)
                {
                    chain ch = pl.chains[c];
                    ch.out = k;
                    m_chains.push_back(ch);
                    m_ops.insert(m_ops.end(), pl.ops.begin() + c * L, pl.ops.begin() + (c + 1) * L);
                }
                m_dims.insert(m_dims.end(), pl.dims.begin() + m_order[k] * 2 * L, pl.dims.begin() + (m_order[k] + 1) * 2 * L);
                o.chains = first;
                m_outputs.push_back(o);
            }
            pl.outputs.swap(m_outputs); pl.chains.swap(m_chains); pl.ops.swap(m_ops); pl.dims.swap(m_dims);

            // shapes, and the largest intermediate of each chain
            for (size_type k = 0; k < no; ++k)
            {
                output &o = pl.outputs[k];
                o.af = dim(pl, k, free);
                o.bf = dim(pl, k, L + free);
                o.rest = 1;
                for (size_type j = 0; j < L; ++j){if (j != free){o.rest *= dim(pl, k, L + j);}}
                size_type total = 1, S = 0;
                for (size_type j = 0; j < L; ++j){total *= dim(pl, k, j);}
                for (size_type s = 0; s + 2 < L; ++s)
                {
                    const size_type j = (free + 1 + s) % L;
                    total = total / dim(pl, k, j) * dim(pl, k, L + j);
                    S = std::max(S, total);
                }
                for (size_type c = o.chains; c < o.chains + o.nchains; ++c){pl.chains[c].S = S;}
            }

            // cut the outputs into batches under the scratch budget
            const size_type budget = std::max<size_type>(multiset_action_batch_bytes() / sizeof(T), size_type(1));
            const size_type nslots = L > 3 ? 2 : (L == 3 ? 1 : 0);
            size_type begin = 0, used = 0;
            pl.max_slots = pl.max_y = pl.max_p = 0;
            for (size_type k = 0; k <= no; ++k)
            {
                const output *o = k < no ? &pl.outputs[k] : nullptr;
                const size_type cost = o ? o->nchains * (nslots * pl.chains[o->chains].S + o->af * (o->rest + o->bf)) : 0;
                if (k == no || (k > begin && used + cost > budget))
                {
                    const batch b = plan_batch(pl, begin, k, nslots);
                    pl.max_slots = std::max(pl.max_slots, b.slots);
                    pl.max_y = std::max(pl.max_y, b.y);
                    pl.max_p = std::max(pl.max_p, b.p);
                    pl.batches.push_back(b);
                    begin = k;
                    used = 0;
                }
                used += cost;
            }

            // the cycled copies of the sets, when the free leg is not the last
            pl.shift.assign(nsets, npos);
            pl.shift_size = 0;
            if (free + 1 < L)
            {
                for (const auto &o : pl.outputs)
                {
                    const std::array<size_type, 2> sets{{o.row, o.col}};
                    for (const size_type s : sets)
                    {
                        if (pl.shift[s] == npos){pl.shift[s] = pl.shift_size; pl.shift_size += A(s).size(0) * A(s).size(1);}
                    }
                }
            }

            pl.grouped.resize(pl.batches.size());
            pl.coeffs.assign(pl.chains.size(), T(0.0));
            pl.cstack_valid = false;
            pl.valid = true;
        }

        // runs, row blocks and offsets of the outputs [ob, oe)
        static batch plan_batch(plan &pl, size_type ob, size_type oe, size_type nslots)
        {
            batch b{};
            b.outputs = {ob, oe};
            b.runs.begin = pl.runs.size();
            size_type nchains = 0;
            for (size_type k = ob; k < oe; ++k)
            {
                const output &o = pl.outputs[k];
                if (k == ob || !same_shape(pl, k - 1, k)){pl.runs.push_back({o.chains, o.chains});}
                pl.runs.back().end = o.chains + o.nchains;
                nchains += o.nchains;
            }
            b.runs.end = pl.runs.size();

            // the row blocks, ordered by shape so that equal shapes share the bra contraction
            b.rows.begin = pl.rows.size();
            for (size_type k = ob; k < oe; ++k)
            {
                const output &o = pl.outputs[k];
                size_type r = b.rows.begin;
                while (r < pl.rows.size() && pl.rows[r].row != o.row){++r;}
                if (r == pl.rows.size()){pl.rows.push_back({o.row, 0, o.rest, o.bf, 0, 0, 0});}
                pl.rows[r].W += o.nchains * o.af;
            }
            b.rows.end = pl.rows.size();
            std::sort(pl.rows.begin() + b.rows.begin, pl.rows.end(), [](const row_block &x, const row_block &y)
            {
                if (x.W != y.W){return x.W < y.W;}
                if (x.bf != y.bf){return x.bf < y.bf;}
                if (x.rest != y.rest){return x.rest < y.rest;}
                return x.row < y.row;
            });
            for (size_type r = b.rows.begin; r < b.rows.end; ++r)
            {
                pl.rows[r].y = b.y;
                pl.rows[r].p = b.p;
                b.y += pl.rows[r].W * pl.rows[r].rest;
                b.p += pl.rows[r].W * pl.rows[r].bf;
            }
            for (size_type k = ob; k < oe; ++k)
            {
                output &o = pl.outputs[k];
                size_type r = b.rows.begin;
                while (pl.rows[r].row != o.row){++r;}
                ASSERT(pl.rows[r].rest == o.rest && pl.rows[r].bf == o.bf, "The outputs of one bra set must share its shape.");
                o.block = r;
                o.pcol = pl.rows[r].fill;
                for (size_type c = o.chains; c < o.chains + o.nchains; ++c)
                {
                    chain &ch = pl.chains[c];
                    ch.y = pl.rows[r].y + pl.rows[r].fill * o.rest;
                    pl.rows[r].fill += o.af;
                    ch.slot = b.slots;
                    b.slots += nslots * ch.S;
                }
            }

            // the outputs, ordered by the shape of their closing gemm
            const size_type sb = pl.scatter.size();
            for (size_type k = ob; k < oe; ++k){pl.scatter.push_back(k);}
            std::sort(pl.scatter.begin() + sb, pl.scatter.end(), [&pl](size_type x, size_type y)
            {
                const output &ox = pl.outputs[x], &oy = pl.outputs[y];
                const std::array<size_type, 5> kx{{ox.af, ox.bf, ox.nchains, pl.rows[ox.block].W, x}}, ky{{oy.af, oy.bf, oy.nchains, pl.rows[oy.block].W, y}};
                return kx < ky;
            });
            b.nptr = 3 * (nchains * (pl.nlegs - 1) + (b.rows.end - b.rows.begin) + (oe - ob));
            return b;
        }

        // the coefficient of every chain, and the stacks c_i I that weight and sum the sub-terms of each output.  Outputs with the
        // same coefficients share a stack.
        template <typename Coeff>
        void refresh_coefficients(plan &pl, Coeff &&coeff)
        {
            bool changed = !pl.cstack_valid;
            for (size_type c = 0; c < pl.chains.size(); ++c)
            {
                const output &o = pl.outputs[pl.chains[c].out];
                const T v = (o.ind == npos) ? T(1.0) : coeff(o.row, o.ci, o.ind, pl.chains[c].sub);
                if (v != pl.coeffs[c]){pl.coeffs[c] = v; changed = true;}
            }
            if (!changed){return;}
            size_type cs = 0;
            m_order.clear();
            for (size_type k = 0; k < pl.outputs.size(); ++k)
            {
                output &o = pl.outputs[k];
                o.cs = npos;
                for (const size_type u : m_order)
                {
                    const output &q = pl.outputs[u];
                    if (q.af == o.af && q.nchains == o.nchains && std::equal(pl.coeffs.begin() + q.chains, pl.coeffs.begin() + q.chains + q.nchains, pl.coeffs.begin() + o.chains)){o.cs = q.cs; break;}
                }
                if (o.cs == npos){o.cs = cs; cs += o.nchains * o.af * o.af; m_order.push_back(k);}
            }
            CALL_AND_HANDLE(pl.cstack_host.resize(1, std::max<size_type>(cs, 1)), "Failed to resize the batched update coefficient stack.");
            T *h = pl.cstack_host.read_write();
            std::fill_n(h, pl.cstack_host.size(), T(0.0));
            for (const size_type u : m_order)
            {
                const output &o = pl.outputs[u];
                for (size_type i = 0; i < o.nchains; ++i)
                {
                    T *blk = h + o.cs + i * o.af * o.af;
                    for (size_type d = 0; d < o.af; ++d){blk[d * o.af + d] = pl.coeffs[o.chains + i];}
                }
            }
            CALL_AND_HANDLE(pl.cstack = pl.cstack_host, "Failed to upload the batched update coefficient stack.");
            pl.cstack_valid = true;
        }

        static void ensure(mat &m, size_type n)
        {
            if (m.size() < n){CALL_AND_HANDLE(m.resize(1, n), "Failed to resize a batched update scratch buffer.");}
            m.set_scratch();
        }

        template <typename enode>
        const dvt *op_pointer(enode &E, const output &o, const op_ref &op, size_type j, size_type n) const
        {
            if (op.kind == op_ident){return static_cast<const dvt *>(m_ident[op.index].read());}
            if (j < n)
            {
                const auto &e = E[j]()(o.row, o.ci);
                return static_cast<const dvt *>((op.kind == op_spf ? e.spf(op.index) : e.spf_id()).read());
            }
            const auto &e = E()(o.row, o.ci);
            return static_cast<const dvt *>((op.kind == op_mf ? e.mf(op.index) : e.mf_id()).read());
        }

        template <typename enode>
        static dvt *output_pointer(enode &E, const output &o, size_type free, size_type n)
        {
            auto &m = (free == n) ? (o.ind == npos ? E()(o.row, o.ci).spf_id() : E()(o.row, o.ci).spf(o.ind))
                                  : (o.ind == npos ? E[free]()(o.row, o.ci).mf_id() : E[free]()(o.row, o.ci).mf(o.ind));
            ASSERT(m.shape(0) == o.bf && m.shape(1) == o.af, "A batched environment matrix does not have the shape of its terms.");
            return m.write();
        }

        template <typename enode, typename anode, typename Coeff>
        void run(plan &pl, enode &E, const anode &A, Coeff &&coeff)
        {
            if (pl.outputs.empty()){return;}
            CALL_AND_RETHROW(refresh_coefficients(pl, coeff));
            ensure(m_shift, std::max<size_type>(pl.shift_size, 1));
            ensure(m_slots, std::max<size_type>(pl.max_slots, 1));
            ensure(m_y, std::max<size_type>(pl.max_y, 1));
            ensure(m_p, std::max<size_type>(pl.max_p, 1));

            const size_type L = pl.nlegs, n = L - 1, free = pl.free;
            linalg::dispatch<backend>([&](auto ops)
            {
                const dvt one(1.0), zero(0.0);
                dvt *sh = m_shift.write();
                dvt *slots = m_slots.write();
                dvt *y = m_y.write();
                dvt *pb = m_p.write();
                const dvt *cst = static_cast<const dvt *>(pl.cstack.read());

                // the sets with their legs cycled to begin at free + 1
                for (size_type s = 0; s < pl.shift.size(); ++s)
                {
                    if (pl.shift[s] == npos){continue;}
                    size_type pre = 1;
                    for (size_type j = 0; j <= free; ++j){pre *= A(s).dim(j);}
                    const size_type post = A(s).size(0) * A(s).size(1) / pre;
                    CALL_AND_HANDLE(ops.transpose(false, int_type(pre), int_type(post), one, static_cast<const dvt *>(A(s).as_matrix().read()), zero, sh + pl.shift[s]),
                                    "Failed to cycle the legs of a set.");
                }
                auto set_data = [&](size_type s) -> const dvt * {return free == n ? static_cast<const dvt *>(A(s).as_matrix().read()) : sh + pl.shift[s];};

                for (size_type bi = 0; bi < pl.batches.size(); ++bi)
                {
                    const batch &b = pl.batches[bi];
                    void **p = m_launches.begin(b.nptr, pl.grouped[bi]);

                    // the operator products, one group per step across the runs
                    for (size_type s = 0; s + 1 < L; ++s)
                    {
                        for (size_type r = b.runs.begin; r < b.runs.end; ++r)
                        {
                            const range run = pl.runs[r];
                            const size_type cnt = run.end - run.begin, o0 = pl.chains[run.begin].out;
                            // the size of the chain before step s, whose earlier steps replaced their ket legs by bra legs
                            size_type total = 1;
                            for (size_type j = 0; j < L; ++j){total *= dim(pl, o0, j);}
                            for (size_type t = 0; t < s; ++t)
                            {
                                const size_type jt = (free + 1 + t) % L;
                                total = total / dim(pl, o0, jt) * dim(pl, o0, L + jt);
                            }
                            const size_type j = (free + 1 + s) % L, a = dim(pl, o0, j), bd = dim(pl, o0, L + j), rest = total / a;
                            for (size_type c = run.begin; c < run.end; ++c)
                            {
                                const chain &ch = pl.chains[c];
                                const output &o = pl.outputs[ch.out];
                                const size_type at = m_launches.offset() + c - run.begin;
                                p[at] = const_cast<dvt *>(op_pointer(E, o, pl.ops[c * L + j], j, n));
                                p[at + cnt] = const_cast<dvt *>(s == 0 ? set_data(o.col) : slots + ch.slot + ((s - 1) % 2) * ch.S);
                                p[at + 2 * cnt] = (s + 2 == L) ? y + ch.y : slots + ch.slot + (s % 2) * ch.S;
                            }
                            m_launches.record(backend::op_t, backend::op_t, bd, rest, a, a, rest, bd, false, cnt);
                        }
                        m_launches.end_group();
                    }

                    // P_row = Y_row conj(B_row), one group across the row shapes
                    for (size_type r = b.rows.begin; r < b.rows.end;)
                    {
                        const row_block &r0 = pl.rows[r];
                        size_type e = r + 1;
                        while (e < b.rows.end && pl.rows[e].W == r0.W && pl.rows[e].bf == r0.bf && pl.rows[e].rest == r0.rest){++e;}
                        const size_type cnt = e - r;
                        for (size_type i = r; i < e; ++i)
                        {
                            const size_type at = m_launches.offset() + i - r;
                            p[at] = y + pl.rows[i].y;
                            p[at + cnt] = const_cast<dvt *>(set_data(pl.rows[i].row));
                            p[at + 2 * cnt] = pb + pl.rows[i].p;
                        }
                        m_launches.record(backend::op_t, backend::op_h, r0.W, r0.bf, r0.rest, r0.rest, r0.bf, r0.W, false, cnt);
                        r = e;
                    }
                    m_launches.end_group();

                    // each output from its block of P_row, one group across the output shapes
                    for (size_type k = b.outputs.begin; k < b.outputs.end;)
                    {
                        const output &q = pl.outputs[pl.scatter[k]];
                        const size_type W = pl.rows[q.block].W;
                        size_type e = k + 1;
                        while (e < b.outputs.end)
                        {
                            const output &x = pl.outputs[pl.scatter[e]];
                            if (x.af != q.af || x.bf != q.bf || x.nchains != q.nchains || pl.rows[x.block].W != W){break;}
                            ++e;
                        }
                        const size_type cnt = e - k;
                        for (size_type i = k; i < e; ++i)
                        {
                            const output &o = pl.outputs[pl.scatter[i]];
                            const size_type at = m_launches.offset() + i - k;
                            p[at] = const_cast<dvt *>(cst + o.cs);
                            p[at + cnt] = pb + pl.rows[o.block].p + o.pcol;
                            p[at + 2 * cnt] = output_pointer(E, o, free, n);
                        }
                        m_launches.record(backend::op_n, backend::op_n, q.af, q.bf, q.nchains * q.af, q.af, W, q.af, false, cnt);
                        k = e;
                    }
                    m_launches.end_group();
                    ASSERT(m_launches.offset() == b.nptr, "The batched update pointer table does not match its plan.");

                    m_launches.stage();
                    for (size_type g = 0; g < m_launches.ngroups(); ++g){CALL_AND_RETHROW(m_launches.issue(g));}
                    CALL_AND_RETHROW(m_launches.finish());
                }
            });
        }

    private:
        std::vector<plan> m_plans; // by environment node
        batch_identities<T, backend> m_ident;
        batch_launches<T, backend> m_launches;
        mat m_shift, m_slots, m_y, m_p;

        // scratch of the plan builds
        std::vector<size_type> m_order;
        std::vector<output> m_outputs;
        std::vector<chain> m_chains;
        std::vector<op_ref> m_ops;
        std::vector<size_type> m_dims;
    };
} // namespace ttns

#endif // PYTTN_TTNS_LIB_CORE_MULTISET_ENV_BATCH_HPP_

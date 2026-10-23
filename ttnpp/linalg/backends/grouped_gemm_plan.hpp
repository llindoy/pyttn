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

#ifndef PYTTN_LINALG_BACKENDS_GROUPED_GEMM_PLAN_HPP_
#define PYTTN_LINALG_BACKENDS_GROUPED_GEMM_PLAN_HPP_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "../linalg_forward_decl.hpp"

// The layout of a grouped gemm: variable-sized gemms (and sums of gemms into one output) run over a pointer table
// (ptr_batch_table::grouped), with the small ones in one launch of a small-problem kernel on the cuda backend.
namespace linalg
{
    // The size limits under which the cuda backend computes a product of a grouped gemm with its own small-problem kernel, all
    // such products of a group in one launch, rather than with cuBLAS.  A product is small when each of m, n and k is at most
    // max_dim and m n k is at most max_work; an output is small when all of its products are.
    struct grouped_gemm_limits
    {
        std::size_t max_dim = std::size_t(1) << 30;
        std::size_t max_work = std::size_t(1) << 21;

        bool small(std::size_t m, std::size_t n, std::size_t k) const {return m <= max_dim && n <= max_dim && k <= max_dim && m * n * k <= max_work;}
        bool operator==(const grouped_gemm_limits &o) const {return max_dim == o.max_dim && max_work == o.max_work;}
        bool operator!=(const grouped_gemm_limits &o) const {return !(*this == o);}
    };

    // The limits in force for the whole process.  A plan finalised under other limits is routed again when it is next used.
    inline grouped_gemm_limits &grouped_gemm_small_limits()
    {
        static grouped_gemm_limits limits;
        return limits;
    }

    namespace grouped_gemm_detail
    {
        // the transform of an operand as the small-problem kernel reads it
        enum grouped_op : std::int32_t { gop_n = 0, gop_t = 1, gop_h = 2 };

        // One output of the small-problem kernel: C = table[c] (m x n, column major with leading dimension ldc) becomes
        // alpha sum_p op(A_p) op(B_p) + beta C over the products [pbegin, pend), with (alpha, beta) the coef-th pair of the
        // coefficient table.  Its 16 x 16 tiles, column of tiles after column of tiles, are the blocks tbegin, tbegin + 1, ... of
        // its group's launch; in a vector group (every output a single column) those blocks are instead its chunks of vector_rows rows.
        struct output_record { std::int32_t c, m, n, ldc, pbegin, pend, tbegin, coef; };
        // One product: A = table[a], B = table[b], the contraction length k, and ops = op(A) + 4 op(B).
        struct product_record { std::int32_t a, b, k, lda, ldb, ops; };
        // One diagonal item: out = alpha diag in, the diagonal applied to the middle index of in read as (npre, d, npost), out in
        // the same layout or (rotate, with npre = 1) as the (npost, d) transpose.  Its elements are begin, begin + 1, ... of its
        // group's diagonal launch, and alpha is the coef-th coefficient (as a pair with beta zero).
        struct diagonal_record { std::int32_t out, diag, in, npre, d, npost, rotate, coef; std::int64_t begin; };

        static constexpr std::size_t tile = 16;
        static constexpr std::size_t vector_rows = 32;
        inline std::size_t align16(std::size_t bytes){return (bytes + 15) & ~std::size_t(15);}
        inline std::size_t tiles(std::size_t m, std::size_t n){return ((m + tile - 1) / tile) * ((n + tile - 1) / tile);}
    } // namespace grouped_gemm_detail

    // The launches of a grouped gemm over a pointer table (ptr_batch_table): groups, run in order, of items that are independent of
    // each other within a group.  An item is either
    //   - a batch: count equal-shaped gemms C_i = alpha op(A_i) op(B_i) + beta C_i whose pointers are at table[offset + i],
    //     table[offset + count + i] and table[offset + 2 count + i] (the layout ptr_batch_table::gemm reads), or
    //   - an output: C = table[c] becomes alpha sum_p op(A_p) op(B_p) + beta C over the products added after it (at least one), or
    //   - a diagonal: table[out] = alpha diag(table[diag]) table[in] on a middle index (diagonal_record), always run by its kernel.
    // finalise() routes each item: the small ones (grouped_gemm_limits) become records of the small-problem kernel, staged behind the
    // pointers in the same copy, and the rest are left to cuBLAS.  The records hold indices into the table rather than pointers, so a
    // plan stays valid while the pointers change from call to call; only the shapes must not change.  op_c (conjugate without
    // transpose) is not supported.
    template <typename T, typename backend>
    class grouped_gemm_plan
    {
    public:
        using transform_type = typename backend::transform_type;
        using int_type = typename traits<backend>::int_type;
        using output_record = grouped_gemm_detail::output_record;
        using product_record = grouped_gemm_detail::product_record;
        using diagonal_record = grouped_gemm_detail::diagonal_record;

        struct batch_item { transform_type opA, opB; int_type m, n, k, lda, ldb, ldc; T alpha, beta; std::size_t offset, count; };
        struct output_item { std::size_t c; int_type m, n, ldc; T alpha, beta; std::size_t pbegin, pend; };
        struct product_item { std::size_t a, b; int_type k, lda, ldb; transform_type opA, opB; };
        struct diagonal_item { std::size_t out, diag, in, npre, d, npost; bool rotate; T alpha; };
        struct large_item { bool batch; std::size_t index; };
        struct group_info
        {
            std::size_t batch_end = 0, output_end = 0;             // the items added up to the end of the group
            std::size_t small_begin = 0, small_end = 0, tiles = 0; // its outputs among the kernel records, and their tile (or vector block) count
            std::size_t large_begin = 0, large_end = 0;            // its items left to cuBLAS, in large()
            bool vector = false;                                   // its small outputs are all single columns, run by the vector kernel
            std::size_t diagonal_end = 0;                          // the diagonals added up to the end of the group
            std::size_t elements = 0;                              // the elements of its diagonals, one launch
        };

        void clear(){*this = grouped_gemm_plan();}

        bool built() const {return m_built;}
        std::size_t nptr() const {return m_nptr;}
        std::size_t nbatches() const {return m_batches.size();}
        std::size_t noutputs() const {return m_outputs.size();}
        std::size_t nproducts() const {return m_products.size();}
        std::size_t ngroups() const {return m_groups.size();}
        const group_info &group(std::size_t g) const {return m_groups[g];}
        std::size_t group_batch_begin(std::size_t g) const {return g == 0 ? 0 : m_groups[g - 1].batch_end;}
        std::size_t group_output_begin(std::size_t g) const {return g == 0 ? 0 : m_groups[g - 1].output_end;}
        std::size_t group_diagonal_begin(std::size_t g) const {return g == 0 ? 0 : m_groups[g - 1].diagonal_end;}
        std::size_t ndiagonals() const {return m_diagonals.size();}
        const batch_item &batch(std::size_t i) const {return m_batches[i];}
        const output_item &output(std::size_t i) const {return m_outputs[i];}
        const large_item &large(std::size_t i) const {return m_large[i];}
        std::size_t nsmall() const {return m_nsmall;}  // outputs computed by the kernel
        std::size_t nlarge() const {return m_large.size();}  // items left to cuBLAS
        std::size_t nkernel_groups() const {std::size_t r = 0; for (const auto &g : m_groups){r += g.tiles != 0 ? 1 : 0;} return r;}
        const grouped_gemm_limits &limits() const {return m_limits;}

        // The kernel records start record_offset() pointers into the staged table (so 16 byte aligned), which then takes
        // table_words() pointers in all.  coef_offset() and product_offset() are byte offsets into the records.
        std::size_t record_offset() const {return (m_nptr + 1) & ~std::size_t(1);}
        std::size_t table_words() const {return record_offset() + m_records.size() / sizeof(void *);}
        const unsigned char *records() const {return m_records.data();}
        std::size_t record_bytes() const {return m_records.size();}
        std::size_t coef_offset() const {return m_coef_offset;}
        std::size_t product_offset() const {return m_product_offset;}
        std::size_t diagonal_offset() const {return m_diagonal_offset;}

        void add_batch(transform_type opA, transform_type opB, int_type m, int_type n, int_type k, int_type lda, int_type ldb, int_type ldc, T alpha, T beta, std::size_t offset, std::size_t count)
        {
            check_op(opA);
            check_op(opB);
            m_built = false;
            m_batches.push_back({opA, opB, m, n, k, lda, ldb, ldc, alpha, beta, offset, count});
        }

        // whether batch i is the one add_batch would add from these arguments
        bool same_batch(std::size_t i, transform_type opA, transform_type opB, int_type m, int_type n, int_type k, int_type lda, int_type ldb, int_type ldc, T alpha, T beta, std::size_t offset, std::size_t count) const
        {
            if (i >= m_batches.size()){return false;}
            const batch_item &x = m_batches[i];
            return x.opA == opA && x.opB == opB && x.m == m && x.n == n && x.k == k && x.lda == lda && x.ldb == ldb && x.ldc == ldc &&
                   x.alpha == alpha && x.beta == beta && x.offset == offset && x.count == count;
        }

        void add_output(std::size_t c, int_type m, int_type n, int_type ldc, T alpha, T beta)
        {
            m_built = false;
            m_outputs.push_back({c, m, n, ldc, alpha, beta, m_products.size(), m_products.size()});
        }

        // whether output i is the one add_output would add from these arguments
        bool same_output(std::size_t i, std::size_t c, int_type m, int_type n, int_type ldc, T alpha, T beta) const
        {
            if (i >= m_outputs.size()){return false;}
            const output_item &x = m_outputs[i];
            return x.c == c && x.m == m && x.n == n && x.ldc == ldc && x.alpha == alpha && x.beta == beta;
        }

        // a product of the last output added, which must be in the open group
        void add_product(std::size_t a, std::size_t b, int_type k, int_type lda, int_type ldb, transform_type opA, transform_type opB)
        {
            if (m_outputs.size() == group_output_begin(m_groups.size())){RAISE_EXCEPTION("A grouped gemm product was added with no open output to add it to.");}
            check_op(opA);
            check_op(opB);
            m_built = false;
            m_products.push_back({a, b, k, lda, ldb, opA, opB});
            m_outputs.back().pend = m_products.size();
        }

        // whether product i is the one add_product would add from these arguments
        bool same_product(std::size_t i, std::size_t a, std::size_t b, int_type k, int_type lda, int_type ldb, transform_type opA, transform_type opB) const
        {
            if (i >= m_products.size()){return false;}
            const product_item &x = m_products[i];
            return x.a == a && x.b == b && x.k == k && x.lda == lda && x.ldb == ldb && x.opA == opA && x.opB == opB;
        }

        void add_diagonal(std::size_t out, std::size_t diag, std::size_t in, std::size_t npre, std::size_t d, std::size_t npost, bool rotate, T alpha)
        {
            m_built = false;
            m_diagonals.push_back({out, diag, in, npre, d, npost, rotate, alpha});
        }

        // close the group: the items added since the last end_group run after the earlier groups, in any order among themselves
        void end_group()
        {
            m_built = false;
            group_info g;
            g.batch_end = m_batches.size();
            g.output_end = m_outputs.size();
            g.diagonal_end = m_diagonals.size();
            m_groups.push_back(g);
        }

        // Route the items for a table of nptr pointers, closing an open group, and lay out the kernel records.
        void finalise(std::size_t nptr, const grouped_gemm_limits &limits)
        {
            if (m_batches.size() != group_batch_begin(m_groups.size()) || m_outputs.size() != group_output_begin(m_groups.size()) || m_diagonals.size() != group_diagonal_begin(m_groups.size())){end_group();}
            m_built = false;
            m_nptr = nptr;
            m_limits = limits;
            m_large.clear();

            std::vector<output_record> outs;
            std::vector<product_record> prods;
            std::vector<diagonal_record> diags;
            std::vector<T> coefs;
            for (std::size_t g = 0; g < m_groups.size(); ++g)
            {
                group_info &gr = m_groups[g];
                gr.small_begin = outs.size();
                gr.large_begin = m_large.size();
                std::size_t tiles_used = 0;
                // the record of an output whose products are prods[pbegin, end)
                auto add_record = [&](std::size_t c, int_type m, int_type n, int_type ldc, std::size_t pbegin, const T &alpha, const T &beta)
                {
                    const std::int32_t coef = coefficient(coefs, alpha, beta);
                    outs.push_back({index(c), narrow(m), narrow(n), narrow(ldc), narrow(pbegin), narrow(prods.size()), narrow(tiles_used), coef});
                    tiles_used += grouped_gemm_detail::tiles(static_cast<std::size_t>(m), static_cast<std::size_t>(n));
                };

                for (std::size_t i = group_batch_begin(g); i < gr.batch_end; ++i)
                {
                    const batch_item &x = m_batches[i];
                    if (x.count == 0 || x.m == 0 || x.n == 0){continue;}
                    if (x.offset + 3 * x.count > nptr){RAISE_EXCEPTION("A grouped gemm batch reads past its pointer table.");}
                    if (!limits.small(static_cast<std::size_t>(x.m), static_cast<std::size_t>(x.n), static_cast<std::size_t>(x.k))){m_large.push_back({true, i}); continue;}
                    const std::int32_t ops = op_code(x.opA) + 4 * op_code(x.opB);
                    for (std::size_t e = 0; e < x.count; ++e)
                    {
                        const std::size_t pbegin = prods.size();
                        prods.push_back({index(x.offset + e), index(x.offset + x.count + e), narrow(x.k), narrow(x.lda), narrow(x.ldb), ops});
                        add_record(x.offset + 2 * x.count + e, x.m, x.n, x.ldc, pbegin, x.alpha, x.beta);
                    }
                }

                for (std::size_t o = group_output_begin(g); o < gr.output_end; ++o)
                {
                    const output_item &x = m_outputs[o];
                    if (x.pbegin == x.pend){RAISE_EXCEPTION("A grouped gemm output has no products.");}
                    if (x.m == 0 || x.n == 0){continue;}
                    if (x.c >= nptr){RAISE_EXCEPTION("A grouped gemm output reads past its pointer table.");}
                    // the whole output goes where its largest product would
                    bool small = true;
                    for (std::size_t p = x.pbegin; p < x.pend; ++p)
                    {
                        const product_item &q = m_products[p];
                        if (q.a >= nptr || q.b >= nptr){RAISE_EXCEPTION("A grouped gemm product reads past its pointer table.");}
                        small = small && limits.small(static_cast<std::size_t>(x.m), static_cast<std::size_t>(x.n), static_cast<std::size_t>(q.k));
                    }
                    if (!small){m_large.push_back({false, o}); continue;}
                    const std::size_t pbegin = prods.size();
                    for (std::size_t p = x.pbegin; p < x.pend; ++p)
                    {
                        const product_item &q = m_products[p];
                        prods.push_back({index(q.a), index(q.b), narrow(q.k), narrow(q.lda), narrow(q.ldb), op_code(q.opA) + 4 * op_code(q.opB)});
                    }
                    add_record(x.c, x.m, x.n, x.ldc, pbegin, x.alpha, x.beta);
                }

                // a group whose small outputs are all single columns runs the vector kernel, one block per vector_rows rows of an output
                gr.vector = outs.size() > gr.small_begin;
                for (std::size_t o = gr.small_begin; o < outs.size(); ++o){gr.vector = gr.vector && outs[o].n == 1;}
                if (gr.vector)
                {
                    tiles_used = 0;
                    for (std::size_t o = gr.small_begin; o < outs.size(); ++o)
                    {
                        outs[o].tbegin = narrow(tiles_used);
                        tiles_used += (static_cast<std::size_t>(outs[o].m) + grouped_gemm_detail::vector_rows - 1) / grouped_gemm_detail::vector_rows;
                    }
                }
                if (tiles_used > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())){RAISE_EXCEPTION("A grouped gemm group has more tiles than one launch can take.");}
                gr.small_end = outs.size();
                gr.tiles = tiles_used;
                gr.large_end = m_large.size();

                gr.elements = 0;
                for (std::size_t i = group_diagonal_begin(g); i < gr.diagonal_end; ++i)
                {
                    const diagonal_item &x = m_diagonals[i];
                    if (x.rotate && x.npre != 1){RAISE_EXCEPTION("A rotating grouped gemm diagonal must have npre = 1.");}
                    diags.push_back({index(x.out), index(x.diag), index(x.in), narrow(x.npre), narrow(x.d), narrow(x.npost), x.rotate ? 1 : 0, coefficient(coefs, x.alpha, T(0.0)), static_cast<std::int64_t>(gr.elements)});
                    gr.elements += x.npre * x.d * x.npost;
                }
            }
            m_nsmall = outs.size();

            static_assert(16 % sizeof(void *) == 0, "The grouped gemm records are laid out in 16 byte units of the pointer table.");
            m_coef_offset = grouped_gemm_detail::align16(outs.size() * sizeof(output_record));
            m_product_offset = m_coef_offset + grouped_gemm_detail::align16(coefs.size() * sizeof(T));
            m_diagonal_offset = m_product_offset + grouped_gemm_detail::align16(prods.size() * sizeof(product_record));
            m_records.assign(m_diagonal_offset + grouped_gemm_detail::align16(diags.size() * sizeof(diagonal_record)), static_cast<unsigned char>(0));
            if (!outs.empty()){std::memcpy(m_records.data(), static_cast<const void *>(outs.data()), outs.size() * sizeof(output_record));}
            if (!coefs.empty()){std::memcpy(m_records.data() + m_coef_offset, static_cast<const void *>(coefs.data()), coefs.size() * sizeof(T));}
            if (!prods.empty()){std::memcpy(m_records.data() + m_product_offset, static_cast<const void *>(prods.data()), prods.size() * sizeof(product_record));}
            if (!diags.empty()){std::memcpy(m_records.data() + m_diagonal_offset, static_cast<const void *>(diags.data()), diags.size() * sizeof(diagonal_record));}
            m_built = true;
        }

        // route the plan again if the limits have changed since it was finalised
        void ensure(const grouped_gemm_limits &limits)
        {
            if (m_built && limits != m_limits){finalise(m_nptr, limits);}
        }

        // Output o as a loop of gemm(opA, opB, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc) calls over table, which holds pointers
        // on the side gemm runs on: the first product takes beta, the rest accumulate.
        template <typename Gemm>
        void loop_output(std::size_t o, void *const *table, Gemm &&gemm) const
        {
            const output_item &x = m_outputs[o];
            if (x.m == 0 || x.n == 0){return;}
            T *C = static_cast<T *>(table[x.c]);
            for (std::size_t p = x.pbegin; p < x.pend; ++p)
            {
                const product_item &q = m_products[p];
                const T beta = p == x.pbegin ? x.beta : T(1.0);
                gemm(q.opA, q.opB, x.m, x.n, q.k, x.alpha, static_cast<const T *>(table[q.a]), q.lda, static_cast<const T *>(table[q.b]), q.ldb, beta, C, x.ldc);
            }
        }

        // diagonal i over table, which holds pointers on the host
        void loop_diagonal(std::size_t i, void *const *table) const
        {
            const diagonal_item &x = m_diagonals[i];
            T *out = static_cast<T *>(table[x.out]);
            const T *diag = static_cast<const T *>(table[x.diag]);
            const T *in = static_cast<const T *>(table[x.in]);
            for (std::size_t l = 0; l < x.npre * x.d * x.npost; ++l)
            {
                const std::size_t j = (l / x.npost) % x.d;
                out[x.rotate ? (l % x.npost) * x.d + j : l] = x.alpha * diag[j] * in[l];
            }
        }

    private:
        static void check_op(transform_type op)
        {
            if (!(op == backend::op_n || op == backend::op_t || op == backend::op_h)){RAISE_EXCEPTION("A grouped gemm does not support the conjugate-without-transpose pseudo transform.");}
        }
        static std::int32_t op_code(transform_type op)
        {
            return op == backend::op_n ? std::int32_t(grouped_gemm_detail::gop_n) : (op == backend::op_t ? std::int32_t(grouped_gemm_detail::gop_t) : std::int32_t(grouped_gemm_detail::gop_h));
        }
        template <typename I>
        static std::int32_t narrow(I v)
        {
            if (v < I(0) || static_cast<std::size_t>(v) > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())){RAISE_EXCEPTION("A grouped gemm extent does not fit the kernel records.");}
            return static_cast<std::int32_t>(v);
        }
        std::int32_t index(std::size_t i) const
        {
            if (i >= m_nptr){RAISE_EXCEPTION("A grouped gemm reads past its pointer table.");}
            return narrow(i);
        }
        static std::int32_t coefficient(std::vector<T> &coefs, const T &alpha, const T &beta)
        {
            for (std::size_t i = 0; i + 1 < coefs.size(); i += 2){if (coefs[i] == alpha && coefs[i + 1] == beta){return narrow(i / 2);}}
            coefs.push_back(alpha);
            coefs.push_back(beta);
            return narrow(coefs.size() / 2 - 1);
        }

        std::vector<batch_item> m_batches;
        std::vector<output_item> m_outputs;
        std::vector<product_item> m_products;
        std::vector<diagonal_item> m_diagonals;
        std::vector<group_info> m_groups;
        std::vector<large_item> m_large;
        std::vector<unsigned char> m_records;
        std::size_t m_nptr = 0, m_nsmall = 0, m_coef_offset = 0, m_product_offset = 0, m_diagonal_offset = 0;
        grouped_gemm_limits m_limits;
        bool m_built = false;
    };
} // namespace linalg

#endif // PYTTN_LINALG_BACKENDS_GROUPED_GEMM_PLAN_HPP_

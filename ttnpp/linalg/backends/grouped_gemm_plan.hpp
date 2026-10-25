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
#include <complex>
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
        // the multiprocessors a launch spreads its blocks over, which sets the tile size of a group (grouped_gemm_detail::group_tile)
        std::size_t sms = 108;

        bool small(std::size_t m, std::size_t n, std::size_t k) const {return m <= max_dim && n <= max_dim && k <= max_dim && m * n * k <= max_work;}
        bool operator==(const grouped_gemm_limits &o) const {return max_dim == o.max_dim && max_work == o.max_work && sms == o.sms;}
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
        // coefficient table.  Its tiles (of its group's tile side), column of tiles after column of tiles, are the blocks tbegin,
        // tbegin + 1, ... of its group's launch, for each of its chunks of k in turn (tile_layout); in a vector group (every
        // output a single column) its blocks of rows instead (vector_layout).  When it has more than one chunk, chunk c sums into
        // scratch[scratch + c m n, ...) of the plan's scratch and a second launch adds the chunks.
        struct output_record { std::int32_t c, m, n, ldc, pbegin, pend, tbegin, coef, chunks, scratch; };
        // One product: A = table[a], B = table[b], the contraction length k, and ops = op(A) + 4 op(B).
        struct product_record { std::int32_t a, b, k, lda, ldb, ops; };
        // One diagonal item: out = alpha diag in, the diagonal applied to the middle index of in read as (npre, d, npost), out in
        // the same layout or (rotate, with npre = 1) as the (npost, d) transpose.  Its elements are begin, begin + 1, ... of its
        // group's diagonal launch, and alpha is the coef-th coefficient (as a pair with beta zero).
        struct diagonal_record { std::int32_t out, diag, in, npre, d, npost, rotate, coef; std::int64_t begin; };
        // One scatter item: out = table[out] (m x n, column major with leading dimension ldc) becomes sum_p alpha_p in_p (plus out when
        // accumulate) over its sources [sbegin, send), in_p = table[in] the contiguous m x n column major source and alpha_p its
        // coef-th coefficient.  Its elements are begin, begin + 1, ... of its group's scatter launch.
        struct scatter_record { std::int32_t out, m, n, ldc, accumulate, sbegin, send, pad; std::int64_t begin; };
        struct source_record { std::int32_t in, coef; };

        // the smallest tile side of the small-problem kernel, and the sides it is built for
        static constexpr std::size_t tile = 16;
        static constexpr std::size_t tile_sides[3] = {16, 32, 64};
        inline std::size_t align16(std::size_t bytes){return (bytes + 15) & ~std::size_t(15);}
        inline std::size_t tiles(std::size_t m, std::size_t n, std::size_t ts = tile){return ((m + ts - 1) / ts) * ((n + ts - 1) / ts);}

        // The tile side of a launch of the small-problem kernel over outs, whose k are the summed contraction lengths of their
        // products.  A launch takes about the longer of its busiest block and its whole work spread over sms multiprocessors,
        // both counted in multiply-adds over whole tiles (padding included) and weighted by the side: larger tiles run faster per
        // multiply-add, much more so in a lone block than in a full device (weights fitted on an A100, complex double).  The
        // side of least such time is taken.
        inline std::size_t group_tile(const output_record *outs, const std::size_t *k, std::size_t nout, std::size_t sms)
        {
            constexpr double lone[3] = {1.5, 0.87, 0.57}, full[3] = {1.0, 0.8, 0.75};
            std::size_t best = tile;
            double best_time = 0;
            const double spread = static_cast<double>(sms > 0 ? sms : 1);
            for (std::size_t s = 0; s < 3; ++s)
            {
                const std::size_t ts = tile_sides[s];
                double busiest = 0, total = 0;
                for (std::size_t o = 0; o < nout; ++o)
                {
                    const double block = static_cast<double>(ts * ts) * static_cast<double>(k[o]);
                    busiest = block > busiest ? block : busiest;
                    total += block * static_cast<double>(tiles(static_cast<std::size_t>(outs[o].m), static_cast<std::size_t>(outs[o].n), ts));
                }
                const double t = lone[s] * busiest > full[s] * total / spread ? lone[s] * busiest : full[s] * total / spread;
                if (s == 0 || t < best_time){best = ts; best_time = t;}
            }
            return best;
        }

        // Lay out the blocks of outs, per_chunk(o) blocks for each of the chunks(o) chunks of output o: its tbegin, chunks and
        // scratch (the offset of its partial sums, chunks m n of them, when it has more than one chunk).  Returns the blocks, and
        // sets scratch to the elements of the partial sums.
        template <typename PerChunk, typename Chunks>
        inline std::size_t place(output_record *outs, std::size_t nout, PerChunk &&per_chunk, Chunks &&chunks, std::size_t &scratch)
        {
            std::size_t b = 0;
            scratch = 0;
            for (std::size_t o = 0; o < nout; ++o)
            {
                const std::size_t c = chunks(o), mn = static_cast<std::size_t>(outs[o].m) * static_cast<std::size_t>(outs[o].n);
                outs[o].tbegin = static_cast<std::int32_t>(b);
                outs[o].chunks = static_cast<std::int32_t>(c);
                outs[o].scratch = static_cast<std::int32_t>(c > 1 ? scratch : 0);
                scratch += c > 1 ? c * mn : 0;
                b += per_chunk(o) * c;
            }
            return b;
        }

        // The rows of a block of 256 threads of the vector kernel for an output of m rows: 1, 8 or 32, the fewest that take it
        // whole (32 past that).  Its 256 / rows threads to a row each sum a slot of every chunk of k (vector_layout).
        inline std::size_t vector_rows(std::size_t m){return m == 1 ? 1 : (m <= 8 ? 8 : 32);}

        // The layout of a vector group of the outputs outs, whose k are the summed contraction lengths of their products: an
        // output of m rows is cut into blocks of rows = vector_rows(m) rows, and its terms (counted over its products in turn)
        // into chunks of per_thread terms a thread, per_thread 256 / rows terms, a block for each.  per_thread is 64 (measured
        // best on an A100 over most shapes), halved (to no less than 16) while the group has fewer than 2 blocks a multiprocessor,
        // so that a few long outputs still spread over the device, or doubled while it has more than 16, to keep its partial sums
        // few.  Sets each output's tbegin, chunks and scratch (the offset of its partial sums, when it has more than one chunk),
        // and returns the blocks; scratch is set to the elements of the partial sums.
        inline std::size_t vector_layout(output_record *outs, const std::size_t *k, std::size_t nout, std::size_t sms, std::size_t &per_thread, std::size_t &scratch)
        {
            auto chunks = [&](std::size_t o, std::size_t pt){const std::size_t l = pt * (256 / vector_rows(static_cast<std::size_t>(outs[o].m))); return k[o] == 0 ? std::size_t(1) : (k[o] + l - 1) / l;};
            auto row_blocks = [&](std::size_t o){const std::size_t m = static_cast<std::size_t>(outs[o].m); return (m + vector_rows(m) - 1) / vector_rows(m);};
            auto blocks = [&](std::size_t pt)
            {
                std::size_t b = 0;
                for (std::size_t o = 0; o < nout; ++o){b += row_blocks(o) * chunks(o, pt);}
                return b;
            };
            std::size_t kmax = 1;
            for (std::size_t o = 0; o < nout; ++o){kmax = k[o] > kmax ? k[o] : kmax;}
            const std::size_t few = 2 * (sms > 0 ? sms : 1), many = 16 * (sms > 0 ? sms : 1);
            per_thread = 64;
            while (per_thread > 16 && blocks(per_thread) < few){per_thread /= 2;}
            while (per_thread < kmax && blocks(per_thread) > many){per_thread *= 2;}
            return place(outs, nout, row_blocks, [&](std::size_t o){return chunks(o, per_thread);}, scratch);
        }

        // The layout of a tile group of side ts of the outputs outs, whose k are the summed contraction lengths of their products:
        // an output's blocks are its tiles for each of its chunks of chunk terms in turn.  The chunk is the whole of the longest k
        // (one chunk each), halved (to a multiple of 64 terms, no less than 256) while the group has fewer than 2 blocks a
        // multiprocessor, so that a few long outputs still spread over the device.  Sets each output's tbegin, chunks and scratch,
        // and returns the blocks; scratch is set to the elements of the partial sums.
        inline std::size_t tile_layout(output_record *outs, const std::size_t *k, std::size_t nout, std::size_t ts, std::size_t sms, std::size_t &chunk, std::size_t &scratch)
        {
            auto chunks = [&](std::size_t o, std::size_t l){return k[o] == 0 ? std::size_t(1) : (k[o] + l - 1) / l;};
            auto tiles_of = [&](std::size_t o){return tiles(static_cast<std::size_t>(outs[o].m), static_cast<std::size_t>(outs[o].n), ts);};
            auto blocks = [&](std::size_t l)
            {
                std::size_t b = 0;
                for (std::size_t o = 0; o < nout; ++o){b += tiles_of(o) * chunks(o, l);}
                return b;
            };
            auto round64 = [](std::size_t l){return (l + 63) / 64 * 64;};
            std::size_t kmax = 1;
            for (std::size_t o = 0; o < nout; ++o){kmax = k[o] > kmax ? k[o] : kmax;}
            chunk = round64(kmax);
            while (chunk > 256 && blocks(chunk) < 2 * (sms > 0 ? sms : 1)){chunk = round64(chunk / 2) > 256 ? round64(chunk / 2) : 256;}
            return place(outs, nout, tiles_of, [&](std::size_t o){return chunks(o, chunk);}, scratch);
        }
    } // namespace grouped_gemm_detail

    // The launches of a grouped gemm over a pointer table (ptr_batch_table): groups, run in order, of items that are independent of
    // each other within a group.  An item is either
    //   - an output: C = table[c] becomes alpha sum_p op(A_p) op(B_p) + beta C over the products added after it (at least one), or
    //   - a diagonal: table[out] = alpha diag(table[diag]) table[in] on a middle index (diagonal_record), always run by its kernel, or
    //   - a scatter: the strided block table[out] (+)= sum_p alpha_p table[in_p] (scatter_record), always run by its kernel.
    // finalise() routes each output: the small ones (grouped_gemm_limits) of a type the kernels are built for (grouped_kernel_type)
    // become records of the small-problem kernel, staged behind the pointers in the same copy, and the rest are left to cuBLAS.  The records hold indices into the table rather than pointers, so a
    // plan stays valid while the pointers change from call to call; only the shapes must not change.  op_c (conjugate without
    // transpose) is not supported.
    // the element types the small-problem kernels are built for (the device's complex double specialises it beside the kernels)
    template <typename T>
    struct grouped_kernel_type : std::integral_constant<bool, std::is_same<T, double>::value || std::is_same<T, std::complex<double>>::value> {};

    template <typename T, typename backend>
    class grouped_gemm_plan
    {
    public:
        using transform_type = typename backend::transform_type;
        using int_type = typename traits<backend>::int_type;
        using output_record = grouped_gemm_detail::output_record;
        using product_record = grouped_gemm_detail::product_record;
        using diagonal_record = grouped_gemm_detail::diagonal_record;
        using scatter_record = grouped_gemm_detail::scatter_record;
        using source_record = grouped_gemm_detail::source_record;

        struct output_item { std::size_t c; int_type m, n, ldc; T alpha, beta; std::size_t pbegin, pend; };
        struct product_item { std::size_t a, b; int_type k, lda, ldb; transform_type opA, opB; };
        struct diagonal_item { std::size_t out, diag, in, npre, d, npost; bool rotate; T alpha; };
        struct scatter_item { std::size_t out, m, n, ldc; bool accumulate; std::size_t sbegin, send; };
        struct source_item { std::size_t in; T alpha; };
        struct large_item { std::size_t index; };
        struct group_info
        {
            std::size_t output_end = 0;                            // the outputs added up to the end of the group
            std::size_t small_begin = 0, small_end = 0, tiles = 0; // its outputs among the kernel records, and their tile (or vector block) count
            std::size_t tile = grouped_gemm_detail::tile;          // the tile side of its small-problem launch
            std::size_t chunk = 0, scratch = 0;                    // its terms a chunk (a thread a chunk, in a vector group), and the scratch its partial sums take
            std::size_t large_begin = 0, large_end = 0;            // its items left to cuBLAS, in large()
            bool vector = false;                                   // its small outputs are all single columns, run by the vector kernel
            std::size_t diagonal_end = 0;                          // the diagonals added up to the end of the group
            std::size_t elements = 0;                              // the elements of its diagonals, one launch
            std::size_t scatter_end = 0;                           // the scatters added up to the end of the group
            std::size_t scatter_elements = 0;                      // the elements of its scatters, one launch
        };

        void clear(){*this = grouped_gemm_plan();}

        bool built() const {return m_built;}
        // the pointers of the table: those finalise() was given, then one more, at scratch_slot(), the device scratch of
        // scratch_elements() elements of T (null when none) that the owner provides for the vector groups' partial sums
        std::size_t nptr() const {return m_nptr;}
        std::size_t scratch_slot() const {return m_nptr - 1;}
        std::size_t scratch_elements() const {return m_scratch;}
        std::size_t nproducts() const {return m_products.size();}
        std::size_t ngroups() const {return m_groups.size();}
        const group_info &group(std::size_t g) const {return m_groups[g];}
        std::size_t group_output_begin(std::size_t g) const {return g == 0 ? 0 : m_groups[g - 1].output_end;}
        std::size_t group_diagonal_begin(std::size_t g) const {return g == 0 ? 0 : m_groups[g - 1].diagonal_end;}
        std::size_t group_scatter_begin(std::size_t g) const {return g == 0 ? 0 : m_groups[g - 1].scatter_end;}
        const output_item &output(std::size_t i) const {return m_outputs[i];}
        const large_item &large(std::size_t i) const {return m_large[i];}
        std::size_t nsmall() const {return m_nsmall;}  // outputs computed by the kernel
        std::size_t nlarge() const {return m_large.size();}  // items left to cuBLAS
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
        std::size_t scatter_offset() const {return m_scatter_offset;}
        std::size_t source_offset() const {return m_source_offset;}

        void add_output(std::size_t c, int_type m, int_type n, int_type ldc, T alpha, T beta)
        {
            m_built = false;
            m_outputs.push_back({c, m, n, ldc, alpha, beta, m_products.size(), m_products.size()});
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

        void add_diagonal(std::size_t out, std::size_t diag, std::size_t in, std::size_t npre, std::size_t d, std::size_t npost, bool rotate, T alpha)
        {
            m_built = false;
            m_diagonals.push_back({out, diag, in, npre, d, npost, rotate, alpha});
        }

        // a scatter into the m x n block at table[out] (leading dimension ldc), whose sources are added after it with add_source
        void add_scatter(std::size_t out, std::size_t m, std::size_t n, std::size_t ldc, bool accumulate)
        {
            m_built = false;
            m_scatters.push_back({out, m, n, ldc, accumulate, m_sources.size(), m_sources.size()});
        }

        // a source of the last scatter added: table[in], contiguous m x n column major, times alpha
        void add_source(std::size_t in, T alpha)
        {
            if (m_scatters.size() == group_scatter_begin(m_groups.size())){RAISE_EXCEPTION("A grouped gemm scatter source was added with no open scatter to add it to.");}
            m_built = false;
            m_sources.push_back({in, alpha});
            m_scatters.back().send = m_sources.size();
        }

        // close the group: the items added since the last end_group run after the earlier groups, in any order among themselves
        void end_group()
        {
            m_built = false;
            group_info g;
            g.output_end = m_outputs.size();
            g.diagonal_end = m_diagonals.size();
            g.scatter_end = m_scatters.size();
            m_groups.push_back(g);
        }

        // Route the items for a table of nptr pointers, closing an open group, and lay out the kernel records.
        void finalise(std::size_t nptr, const grouped_gemm_limits &limits)
        {
            if (m_outputs.size() != group_output_begin(m_groups.size()) || m_diagonals.size() != group_diagonal_begin(m_groups.size()) || m_scatters.size() != group_scatter_begin(m_groups.size())){end_group();}
            m_built = false;
            m_nptr = nptr + 1;
            m_scratch = 0;
            m_limits = limits;
            m_large.clear();

            std::vector<output_record> outs;
            std::vector<product_record> prods;
            std::vector<diagonal_record> diags;
            std::vector<scatter_record> scats;
            std::vector<source_record> srcs;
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
                    outs.push_back({index(c), narrow(m), narrow(n), narrow(ldc), narrow(pbegin), narrow(prods.size()), 0, coef, 1, 0});
                };

                for (std::size_t o = group_output_begin(g); o < gr.output_end; ++o)
                {
                    const output_item &x = m_outputs[o];
                    if (x.pbegin == x.pend){RAISE_EXCEPTION("A grouped gemm output has no products.");}
                    if (x.m == 0 || x.n == 0){continue;}
                    if (x.c >= nptr){RAISE_EXCEPTION("A grouped gemm output reads past its pointer table.");}
                    // the whole output goes where its largest product would
                    bool small = grouped_kernel_type<T>::value;
                    for (std::size_t p = x.pbegin; p < x.pend; ++p)
                    {
                        const product_item &q = m_products[p];
                        if (q.a >= nptr || q.b >= nptr){RAISE_EXCEPTION("A grouped gemm product reads past its pointer table.");}
                        small = small && limits.small(static_cast<std::size_t>(x.m), static_cast<std::size_t>(x.n), static_cast<std::size_t>(q.k));
                    }
                    if (!small){m_large.push_back({o}); continue;}
                    const std::size_t pbegin = prods.size();
                    for (std::size_t p = x.pbegin; p < x.pend; ++p)
                    {
                        const product_item &q = m_products[p];
                        prods.push_back({index(q.a), index(q.b), narrow(q.k), narrow(q.lda), narrow(q.ldb), op_code(q.opA) + 4 * op_code(q.opB)});
                    }
                    add_record(x.c, x.m, x.n, x.ldc, pbegin, x.alpha, x.beta);
                }

                // a group whose small outputs are all single columns runs the vector kernel (vector_layout); the others run the tile
                // kernel, one block per tile of the side group_tile picks
                gr.vector = outs.size() > gr.small_begin;
                for (std::size_t o = gr.small_begin; o < outs.size(); ++o){gr.vector = gr.vector && outs[o].n == 1;}
                gr.tile = grouped_gemm_detail::tile;
                gr.chunk = gr.scratch = 0;
                if (outs.size() > gr.small_begin)
                {
                    std::vector<std::size_t> k(outs.size() - gr.small_begin, 0);
                    for (std::size_t o = gr.small_begin; o < outs.size(); ++o)
                    {
                        for (std::int32_t p = outs[o].pbegin; p < outs[o].pend; ++p){k[o - gr.small_begin] += static_cast<std::size_t>(prods[p].k);}
                    }
                    if (gr.vector){tiles_used = grouped_gemm_detail::vector_layout(outs.data() + gr.small_begin, k.data(), k.size(), limits.sms, gr.chunk, gr.scratch);}
                    else
                    {
                        gr.tile = grouped_gemm_detail::group_tile(outs.data() + gr.small_begin, k.data(), k.size(), limits.sms);
                        tiles_used = grouped_gemm_detail::tile_layout(outs.data() + gr.small_begin, k.data(), k.size(), gr.tile, limits.sms, gr.chunk, gr.scratch);
                    }
                    m_scratch = gr.scratch > m_scratch ? gr.scratch : m_scratch;
                    if (gr.scratch > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())){RAISE_EXCEPTION("A grouped gemm group needs more scratch than its records can index.");}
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

                gr.scatter_elements = 0;
                for (std::size_t i = group_scatter_begin(g); i < gr.scatter_end; ++i)
                {
                    const scatter_item &x = m_scatters[i];
                    if (x.ldc < x.m){RAISE_EXCEPTION("A grouped gemm scatter has a leading dimension shorter than its rows.");}
                    const std::size_t sbegin = srcs.size();
                    for (std::size_t q = x.sbegin; q < x.send; ++q){srcs.push_back({index(m_sources[q].in), coefficient(coefs, m_sources[q].alpha, T(0.0))});}
                    scats.push_back({index(x.out), narrow(x.m), narrow(x.n), narrow(x.ldc), x.accumulate ? 1 : 0, narrow(sbegin), narrow(srcs.size()), 0, static_cast<std::int64_t>(gr.scatter_elements)});
                    gr.scatter_elements += x.m * x.n;
                }
            }
            m_nsmall = outs.size();

            static_assert(16 % sizeof(void *) == 0, "The grouped gemm records are laid out in 16 byte units of the pointer table.");
            m_coef_offset = grouped_gemm_detail::align16(outs.size() * sizeof(output_record));
            m_product_offset = m_coef_offset + grouped_gemm_detail::align16(coefs.size() * sizeof(T));
            m_diagonal_offset = m_product_offset + grouped_gemm_detail::align16(prods.size() * sizeof(product_record));
            m_scatter_offset = m_diagonal_offset + grouped_gemm_detail::align16(diags.size() * sizeof(diagonal_record));
            m_source_offset = m_scatter_offset + grouped_gemm_detail::align16(scats.size() * sizeof(scatter_record));
            m_records.assign(m_source_offset + grouped_gemm_detail::align16(srcs.size() * sizeof(source_record)), static_cast<unsigned char>(0));
            if (!outs.empty()){std::memcpy(m_records.data(), static_cast<const void *>(outs.data()), outs.size() * sizeof(output_record));}
            if (!coefs.empty()){std::memcpy(m_records.data() + m_coef_offset, static_cast<const void *>(coefs.data()), coefs.size() * sizeof(T));}
            if (!prods.empty()){std::memcpy(m_records.data() + m_product_offset, static_cast<const void *>(prods.data()), prods.size() * sizeof(product_record));}
            if (!diags.empty()){std::memcpy(m_records.data() + m_diagonal_offset, static_cast<const void *>(diags.data()), diags.size() * sizeof(diagonal_record));}
            if (!scats.empty()){std::memcpy(m_records.data() + m_scatter_offset, static_cast<const void *>(scats.data()), scats.size() * sizeof(scatter_record));}
            if (!srcs.empty()){std::memcpy(m_records.data() + m_source_offset, static_cast<const void *>(srcs.data()), srcs.size() * sizeof(source_record));}
            m_built = true;
        }

        // route the plan again if the limits have changed since it was finalised
        void ensure(const grouped_gemm_limits &limits)
        {
            if (m_built && limits != m_limits){finalise(m_nptr - 1, limits);}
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

        // scatter i over table, which holds pointers on the host
        void loop_scatter(std::size_t i, void *const *table) const
        {
            const scatter_item &x = m_scatters[i];
            T *out = static_cast<T *>(table[x.out]);
            for (std::size_t j = 0; j < x.n; ++j)
            {
                for (std::size_t l = 0; l < x.m; ++l)
                {
                    T v = x.accumulate ? out[l + j * x.ldc] : T(0.0);
                    for (std::size_t q = x.sbegin; q < x.send; ++q){v += m_sources[q].alpha * static_cast<const T *>(table[m_sources[q].in])[l + j * x.m];}
                    out[l + j * x.ldc] = v;
                }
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
            if (i + 1 >= m_nptr){RAISE_EXCEPTION("A grouped gemm reads past its pointer table.");}
            return narrow(i);
        }
        static std::int32_t coefficient(std::vector<T> &coefs, const T &alpha, const T &beta)
        {
            for (std::size_t i = 0; i + 1 < coefs.size(); i += 2){if (coefs[i] == alpha && coefs[i + 1] == beta){return narrow(i / 2);}}
            coefs.push_back(alpha);
            coefs.push_back(beta);
            return narrow(coefs.size() / 2 - 1);
        }

        std::vector<output_item> m_outputs;
        std::vector<product_item> m_products;
        std::vector<diagonal_item> m_diagonals;
        std::vector<scatter_item> m_scatters;
        std::vector<source_item> m_sources;
        std::vector<group_info> m_groups;
        std::vector<large_item> m_large;
        std::vector<unsigned char> m_records;
        std::size_t m_nptr = 0, m_scratch = 0, m_nsmall = 0, m_coef_offset = 0, m_product_offset = 0, m_diagonal_offset = 0, m_scatter_offset = 0, m_source_offset = 0;
        grouped_gemm_limits m_limits;
        bool m_built = false;
    };
} // namespace linalg

#endif // PYTTN_LINALG_BACKENDS_GROUPED_GEMM_PLAN_HPP_

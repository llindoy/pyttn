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

#ifndef PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_SUBSPACE_EXPANSION_TWO_SITE_ENERGY_VARIATIONS_HPP_
#define PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_SUBSPACE_EXPANSION_TWO_SITE_ENERGY_VARIATIONS_HPP_

#include <algorithm>
#include <type_traits>

#include "../../core/expansion_terms.hpp"
#include "../environment/sum_of_product_operator_env.hpp"
#include "../../ttn/orthogonality/decomposition_engine.hpp"
#include <common/work_dispatcher.hpp>
#include "../../core/prepare_inputs.hpp"
#include <linalg/backends/dispatch.hpp>
#include <linalg/algebra/indexed/indexed.hpp>

namespace ttns
{
    // The expansion eigensolver restarts from a fresh direction after a breakdown, so that every requested Ritz value is computed.  Its
    // breakdown test is relative: the two site variance has no fixed scale, and an absolute floor of 1e-14 sits above the variances
    // the spawning threshold keeps.  1e-8 clears the round-off residual of a converged direction and stays well below the smallest
    // genuine Krylov direction.
    static constexpr double subspace_expansion_breakdown_relative_threshold = 1e-8;

    template <typename solver_type>
    inline void configure_expansion_krylov(solver_type &solver)
    {
        using real_type = std::remove_reference_t<decltype(solver.breakdown_relative_threshold())>;
        solver.breakdown_relative_threshold() = static_cast<real_type>(subspace_expansion_breakdown_relative_threshold);
        solver.deflated_restart() = true;
    }

    template <typename T, typename backend = linalg::blas_backend>
    class two_site_variations
    {
    public:
        using value_type = T;
        using real_type = typename linalg::get_real_type<T>::type;
        using size_type = typename linalg::traits<backend>::size_type;

        using environment_type = sop_environment<T, backend>;

        using env_container_type = typename environment_type::container_type;
        using env_node_type = typename env_container_type::node_type;
        using env_value_type = typename env_container_type::value_type;
        using env_type = typename environment_type::environment_type;
        using sop_node_type = typename environment_type::sop_node_type;

        using hnode = ttn_node<value_type, backend>;
        using hdata = ttn_node_data<value_type, backend>;
        using vec = linalg::vector<value_type, backend>;
        using mat = linalg::matrix<value_type, backend>;
        using triad = std::vector<mat>;
        using rank_4 = std::vector<linalg::tensor<value_type, 3, backend>>;
        using dmat_type = linalg::diagonal_matrix<real_type, backend>;
        using context_type = linalg::indexed::context<T, backend>;

    protected:
        size_type m_nthreads = 1;
        // evaluation context of the indexed matvec and its intermediate t1
        mutable linalg::indexed::context<T, backend> m_ctx;
        mutable mat m_t1;

    public:
        two_site_variations() {}

        two_site_variations(const two_site_variations &o) = default;
        two_site_variations(two_site_variations &&o) = default;
        two_site_variations &operator=(const two_site_variations &o) = default;
        two_site_variations &operator=(two_site_variations &&o) = default;

    public:
        void set_nthreads(size_type n) { m_nthreads = n < 1 ? 1 : n; m_ctx.set_nthreads(m_nthreads); }
        size_type nthreads() const { return m_nthreads; }
        // preallocate the matvec scratch for nodes of up to capacity elements (and contraction workspaces of workspace elements)
        void reserve_scratch(size_type capacity, size_type workspace) { m_ctx.reserve(std::max(capacity, workspace)); }

    public:
        static inline size_type get_nterms(const sttn_node_data<T, backend> &h)
        {
            size_type two_site_energy_terms = 0;
            for (size_type ind = 0; ind < h.nterms(); ++ind)
            {
                if (!h.is_identity_mf_at(ind) && !h.is_identity_spf_at(ind))
                {
                    ++two_site_energy_terms;
                }
            }
            return two_site_energy_terms;
        }

        static inline void set_indices(const sttn_node_data<T, backend> &h, linalg::vector<size_type> &hinds, linalg::vector<T> &coeffs)
        {
            size_type two_site_energy_terms = 0;
            for (size_type ind = 0; ind < h.nterms(); ++ind)
            {
                if (!h.is_identity_mf_at(ind) && !h.is_identity_spf_at(ind))
                {
                    hinds[two_site_energy_terms] = ind;
                    coeffs[two_site_energy_terms] = h.coeff_at(ind);
                    ++two_site_energy_terms;
                }
            }
        }

        // R_r -= a (a^dagger R_r): the lower terms projected onto the orthogonal complement of the ket matrix a
        template <typename amat>
        static void project_lower(context_type &ctx, const amat &a, triad &res, size_type nterms, size_type nworkers)
        {
            using namespace linalg::indexed;
            const index_set r{nterms};
            const auto R = family(r, res);
            ctx.set_nthreads(nworkers);
            evaluate(ctx, into(res)[r] -= a * (linalg::adjoint(a) * R[r]));
        }

        // R_r -= A x (A^dagger R_r): the upper terms projected onto the orthogonal complement of the ket A, a rank 3 tensor open
        // at the bond
        template <typename atype>
        static void project_upper(context_type &ctx, const atype &A3, rank_4 &res, size_type nterms, size_type nworkers)
        {
            using namespace linalg::indexed;
            const index_set r{nterms};
            const auto R = family(r, res);
            ctx.set_nthreads(nworkers);
            evaluate(ctx, into(res)[r] -= mode_product(tensordot(R[r], conj(A3), axes(0, 2), axes(0, 2)), A3, 1));
        }

        // R_r = sum_i c_i K_i(A F) for the terms t of the lower node, its dense terms included (see expansion_term_view)
        template <typename terms_type>
        static void lower_terms(context_type &ctx, const terms_type &t)
        {
            using namespace linalg::indexed;
            const index_set &r = t.index();
            CALL_AND_HANDLE(evaluate(ctx, into(t.dense().outputs()) = dense_contract(t.dense()), into(t.outputs())[t.segments()] = sum(r, t.coeff()[r] * mode_chain(t.ket()[r], t.chains()))),
                            "Failed to construct the two site energy terms of the lower node.");
        }

        // R_r = sum_i c_i K_i(A) M_i^T for the terms t of the upper node, its dense terms included (see expansion_term_view)
        template <typename terms_type>
        static void upper_terms(context_type &ctx, const terms_type &t)
        {
            using namespace linalg::indexed;
            const index_set &r = t.index();
            CALL_AND_HANDLE(evaluate(ctx, into(t.dense().outputs()) = dense_contract(t.dense()), into(t.outputs())[t.segments()] = sum(r, t.coeff()[r] * mode_chain(t.ket()[r], t.chains()) * t.mean_fields()[r])),
                            "Failed to construct the two site energy terms of the upper node.");
        }

        // The terms hinds of the node A further from the root (environment node h), each times the bond matrix rmat, projected onto the
        // complement of A when asked.  AF is scratch for A rmat; ctx the evaluation context (a temporary one when null).
        static inline void construct_two_site_energy_terms_lower(hnode &A, const sop_node_type &hinf, const env_node_type &h, const env_type &hprim, triad &res, triad &AF,
                                                                  const linalg::vector<size_type> &hinds, const mat &rmat, size_type nworkers, bool apply_projector = true, context_type *ctx = nullptr)
        {
            try
            {
                const auto &a = A().as_matrix();
                CALL_AND_RETHROW(prepare_inputs<backend>(nworkers, A(), rmat, hprim.mode_operators()));
                CALL_AND_RETHROW(prepare_environment<backend>(nworkers, h));
                if (AF.empty()){AF.resize(1);}
                CALL_AND_HANDLE(AF[0].resize(a.shape(0), rmat.shape(1)), "Failed to resize the product of a node and its bond matrix.");
                CALL_AND_HANDLE(AF[0] = a * rmat, "Failed to apply the bond matrix.");
                context_type local;
                context_type &c = ctx != nullptr ? *ctx : local;
                c.set_nthreads(nworkers);
                using cinf_type = sttn_node_data<T, backend>;
                if (A.is_leaf()){CALL_AND_RETHROW(lower_terms(c, expansion_term_view<false, false, true, cinf_type, const env_node_type, hdata, env_type, mat>(hinf(), nullptr, h, A(), &hprim, &AF, 0, hinds, nullptr, 0, res)));}
                else{CALL_AND_RETHROW(lower_terms(c, expansion_term_view<false, false, false, cinf_type, const env_node_type, hdata, env_type, mat>(hinf(), nullptr, h, A(), &hprim, &AF, 0, hinds, nullptr, 0, res)));}
                if (apply_projector){CALL_AND_HANDLE(project_lower(c, a, res, hinds.size(), nworkers), "Failed to project the two site energy terms.");}
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to compute the one site objects used in the construction of the two site Hamiltonian.");
            }
        }

        // The terms hinds of the node A closer to the root, h the environment node of its child the bond leads to (see the lower terms).
        static inline void construct_two_site_energy_terms_upper(hnode &A, const sop_node_type &hinf, const env_node_type &h, rank_4 &res, const linalg::vector<size_type> &hinds, size_type nworkers,
                                                                  bool apply_projector = true, context_type *ctx = nullptr)
        {
            try
            {
                const size_type mode = h.child_id();
                const auto &h_p = h.parent();
                CALL_AND_RETHROW(prepare_inputs<backend>(nworkers, A()));
                CALL_AND_RETHROW(prepare_environment<backend>(nworkers, h_p));
                context_type local;
                context_type &c = ctx != nullptr ? *ctx : local;
                c.set_nthreads(nworkers);
                using cinf_type = sttn_node_data<T, backend>;
                CALL_AND_RETHROW(upper_terms(c, expansion_term_view<false, true, false, cinf_type, const env_node_type, hdata, env_type, linalg::tensor<T, 3, backend>>(hinf(), &hinf.parent()(), h_p, A(), nullptr, nullptr, 0, hinds, nullptr, mode, res)));
                if (apply_projector){CALL_AND_HANDLE(project_upper(c, A().as_rank_3(mode), res, hinds.size(), nworkers), "Failed to project the two site energy terms.");}
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to compute the one site objects used in the construction of the two site Hamiltonian.");
            }
        }

        static inline void construct_two_site_energy(const linalg::vector<T> &hcoeff, const triad &h2s1, const rank_4 &h2s2, mat &temp, mat &res)
        {
#ifdef TRACE_LOG
            logging::trace("computing the two site energy variance associated with two tensors.");
#endif
            try
            {
                ASSERT(h2s1.size() == h2s2.size(), "Incorrect site terms.");
                ASSERT(h2s1.size() == hcoeff.size(), "Incorrect site terms.");
                if (h2s1.size() == 0)
                {
                    CALL_AND_HANDLE(res.fill_zeros(), "Failed to fill the two site energy object with zeros.");
                    return;
                }

                CALL_AND_HANDLE(temp.fill_zeros(), "Failed to fill the two site energy object with zeros.");
                auto ttens = temp.reinterpret_shape(h2s2[0].size(0), h2s1[0].size(0), h2s2[0].size(2));
                auto rtens = res.reinterpret_shape(h2s1[0].size(0), h2s2[0].size(0), h2s2[0].size(2));
                for (size_type r = 0; r < h2s1.size(); ++r)
                {
                    auto contraction = contract_mode(hcoeff[r] * h2s1[r], h2s2[r]);
                    CALL_AND_HANDLE(ttens += contraction, "Failed to contract element into res.");
                }
                rtens = linalg::transpose(ttens, {1, 0, 2});
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to compute two site energy.");
            }
        }

        // res = M^dagger M v (MconjM) or conj(M M^dagger) v, with M = sum_r c_r op1_r (x) op2_r: Eq. (M-apply).  M^dagger M v is
        // accumulated as its conjugate M^T conj(t1) and conjugated at the end.
        template <typename vtype, typename rtype>
        inline void operator()(const vtype &v, const linalg::vector<T> &hcoeff, triad &op1, rank_4 &op2, size_type nterms, bool MconjM, rtype &res) const
        {
            using namespace linalg::indexed;
            try
            {
                if (op2.size() == 0 || nterms == 0){res = T(0.0) * v; return;}

                const index_set r{nterms};
                const auto O1 = family(r, op1);
                const auto O2 = family(r, op2);
                const auto c = coefficients(r, hcoeff);
                const size_type d0 = op2[0].shape(0), d2 = op2[0].shape(2);
                if (MconjM)
                {
                    m_t1.resize(op1[0].shape(0), 1);
                    auto t1 = m_t1.reinterpret_shape(m_t1.size());
                    auto V = v.reinterpret_shape(d0, 1, d2);
                    auto R = res.reinterpret_shape(d0, 1, d2);
                    evaluate(m_ctx, into(t1) = sum(r, c[r] * O1[r] * as_vector(tensordot(O2[r], V, axes(0, 2), axes(0, 2)))),
                                    into(R) = conj(sum(r, mode_product(O2[r], c[r] * (trans(O1[r]) * linalg::conj(t1)), 0))));
                }
                else
                {
                    m_t1.resize(d0 * d2, 1);
                    auto t1 = m_t1.reinterpret_shape(d0, 1, d2);
                    evaluate(m_ctx, into(t1) = sum(r, mode_product(O2[r], c[r] * trans(O1[r]) * v, 0)),
                                    into(res) = sum(r, conj(c[r]) * (conj(O1[r]) * as_vector(tensordot(conj(O2[r]), t1, axes(0, 2), axes(0, 2))))));
                }
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to apply two-site energy variance object.");
            }
        }

        static inline real_type sum_of_squares(const dmat_type &pops)
        {
            pops.from_host();
            real_type total = real_type(0);
            for (size_type i = 0; i < pops.size(); ++i)
            {
                total += pops.at(i) * pops.at(i);
            }
            return total;
        }

        // refresh: read the populations back from the device first (not needed again while they are unchanged since the last read)
        static inline size_type count_below_threshold(const dmat_type &pops, real_type norm, real_type threshold, orthogonality::truncation_mode trunc_mode, bool refresh = true)
        {
            if (refresh){pops.from_host();}
            size_type count = 0;
            for (size_type i = 0; i < pops.size(); ++i)
            {
                if (trunc_mode == orthogonality::truncation_mode::singular_values_truncation)
                {
                    if (pops.at(i) / norm < threshold)
                    {
                        ++count;
                    }
                }
                else
                {
                    if (pops.at(i) * pops.at(i) / norm < threshold)
                    {
                        ++count;
                    }
                }
            }
            return count;
        }

        // The number of two site variance directions a bond takes: at most max_add and at most what the tensor on the other side of
        // the bond supports beyond the current bond dimension.  The variance has no more independent directions than that, but its
        // spectrum is that of M^dagger M, which resolves the null space of M to eps * lambda_max only: with a spawning threshold
        // below sqrt(eps) relative to the largest singular value null directions are counted as survivors (and the cross set terms of
        // a multiset reach the row set through overlap matrices that are no exact projectors).  Past the support of the other tensor
        // its next decomposition is rank deficient and returns a rectangular bond matrix.
        static inline size_type limit_spawned_directions(size_type nadd, size_type max_add, size_type other_support, size_type bond_dim)
        {
            const size_type room = other_support > bond_dim ? other_support - bond_dim : 0;
            if (nadd > max_add){nadd = max_add;}
            return nadd > room ? room : nadd;
        }

        static inline size_type count_truncation_survivors(const linalg::diagonal_matrix<T, linalg::blas_backend> &S, size_type neigs_evaluated, orthogonality::truncation_mode trunc_mode, real_type scale, real_type threshold)
        {
            size_type nadd = 0;
            for (size_type i = 0; i < neigs_evaluated; ++i)
            {
                real_type sv = 0;
                CALL_AND_HANDLE(sv = std::real(S.at(i)), "Failed to access two site energy variance eigenvalues.");
                if (trunc_mode == orthogonality::truncation_mode::singular_values_truncation)
                {
                    if (sv > 0)
                    {
                        sv = std::sqrt(sv) * scale;
                    }
                }
                else
                {
                    if (sv > 0)
                    {
                        sv = sv * scale * scale;
                    }
                }

                if (std::isfinite(sv) && sv < real_type(1e50) && sv > threshold){++nadd;}
            }
            return nadd;
        }

        // Whether the norms of the two site terms rule out a spawn, whatever the eigensolver would return.  T = sum_r |c_r| |op1_r|_F
        // |op2_r|_F bounds the largest singular value of the two site matrix M = sum_r c_r op1_r op2_r (the squared norms go to one
        // tensor that is read back once), and every Ritz value is at most T^2 (1 + eps), with eps of the order of the rounding of
        // the term by term matvec, which the margin covers: count_truncation_survivors then returns zero.
        bool bound_rules_out_spawn(const linalg::vector<T> &hcoeff, const triad &op1, const rank_4 &op2, size_type nterms, linalg::tensor<T, 3, backend> &norms,
                                   linalg::tensor<T, 3, linalg::blas_backend> &norms_host, orthogonality::truncation_mode trunc_mode, real_type scale, real_type threshold) const
        {
            using namespace linalg::indexed;
            CALL_AND_HANDLE(norms.resize(2, nterms, 1), "Failed to resize the term norm buffer.");
            norms.set_scratch();
            auto N1 = norms[0];
            auto N2 = norms[1];
            const index_set r{nterms};
            const auto O1 = family(r, op1);
            const auto O2 = family(r, op2);
            CALL_AND_HANDLE(evaluate(m_ctx, into(N1)[r] = dot(conj(O1[r]), O1[r]), into(N2)[r] = dot(conj(O2[r]), O2[r])), "Failed to evaluate the term norms.");
            CALL_AND_HANDLE(norms_host = norms, "Failed to copy the term norms to the host.");
            real_type bound = 0;
            for (size_type i = 0; i < nterms; ++i)
            {
                bound += std::abs(hcoeff[i]) * std::sqrt(std::abs(std::real(norms_host(0, i, 0)))) * std::sqrt(std::abs(std::real(norms_host(1, i, 0))));
            }
            const real_type sv = (trunc_mode == orthogonality::truncation_mode::singular_values_truncation) ? bound * scale : bound * bound * scale * scale;
            return sv <= threshold * (real_type(1) - real_type(1e-6));
        }

        static inline void resize_two_site_buffers(triad &two_site_1, rank_4 &two_site_2, size_type n, const hdata &a1, const hdata &a2, size_type mode)
        {
            auto atens = a2.as_rank_3(mode);
            for (size_type _n = 0; _n < n; ++_n)
            {
                CALL_AND_HANDLE(two_site_1[_n].resize(a1.shape(0), a1.shape(1)), "Failed to reshape two-site energy buffer object.");
                CALL_AND_HANDLE(two_site_2[_n].resize(atens.shape(0), atens.shape(1), atens.shape(2)), "Failed to reshape two-site energy buffer object.");
            }
        }

        static inline void expand_matrix(mat &r, mat &temp, size_type iadd)
        {
#ifdef TRACE_LOG
            logging::trace("expanding the size of a matrix by adding rows and columns to it.");
#endif
            CALL_AND_HANDLE(temp.resize(r.shape(0), r.shape(1)), "Failed to resize temporary array.");
            CALL_AND_HANDLE(temp = r, "Failed to copy array into temporary buffer.");
            CALL_AND_HANDLE(r.resize(r.shape(0) + iadd, r.shape(1) + iadd), "Failed to resize matrix.");
            // Fill the entire r matrix with zeros to avoid any issues with uninitialised values
            CALL_AND_HANDLE(r.fill_zeros(), "Failed to fill the r matrix with zeros.");
            CALL_AND_HANDLE(r.set_subblock(temp), "Failed to expand R matrix");
        }
    };

#ifdef CEREAL_LIBRARY_FOUND

#endif


} // namespace ttns

#endif // PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_SUBSPACE_EXPANSION_TWO_SITE_ENERGY_VARIATIONS_HPP_//

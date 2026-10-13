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

#ifndef PYTTN_LINALG_UTILS_ORTHOGONAL_VECTOR_HPP_
#define PYTTN_LINALG_UTILS_ORTHOGONAL_VECTOR_HPP_

#include "linalg_utils.hpp"
#include "../dense.hpp"
#include <cmath>
#include <limits>

namespace linalg
{

    template <typename T, typename backend>
    class orthogonal_vector
    {
    public:
        using real_type = typename get_real_type<T>::type;
        using size_type = typename traits<backend>::size_type;

    public:
        template <typename occ_type, typename candidate_type>
        static size_type orthogonalize_and_compact(const occ_type &occupied, candidate_type &candidates, size_type nrequested){
            ASSERT(nrequested <= candidates.shape(0), "Too many candidate vectors requested.");
            const size_type dim = candidates.shape(1);
            const real_type eps = std::numeric_limits<real_type>::epsilon();
            const real_type dim_scale = static_cast<real_type>(std::max<size_type>(1, dim));
            size_type accepted = 0;

            for (size_type i = 0; i < nrequested; ++i)
            {
                auto candidate = candidates[i];
                real_type initial_norm = std::sqrt(std::real(dot_product(conj(candidate), candidate)));
                if (!std::isfinite(initial_norm) || initial_norm == real_type(0)) continue;

                // MGS2 against both the occupied space and already accepted candidates.
                for (size_type pass = 0; pass < 2; ++pass)
                {
                    for (size_type j = 0; j < occupied.shape(0); ++j)
                    {
                        candidate -= dot_product(conj(occupied[j]), candidate) * occupied[j];
                    }
                    for (size_type j = 0; j < accepted; ++j)
                    {
                        candidate -= dot_product(conj(candidates[j]), candidate) * candidates[j];
                    }
                }

                real_type residual_norm = std::sqrt(std::real(dot_product(conj(candidate), candidate)));
                const real_type rank_tol = real_type(32) * eps * dim_scale * initial_norm;
                if (!std::isfinite(residual_norm) || residual_norm <= rank_tol) continue;

                candidate /= residual_norm;
                // A final residual check catches a normalization/rounding
                // failure without introducing a backend-specific host path.
                real_type final_norm = std::sqrt(std::real(dot_product(conj(candidate), candidate)));
                if (!std::isfinite(final_norm) || final_norm == real_type(0)) continue;
                if (final_norm != real_type(1)) candidate /= final_norm;

                if (accepted != i) candidates[accepted] = candidate;
                ++accepted;
            }

            for (size_type i = accepted; i < nrequested; ++i) candidates[i].fill_zeros();
            return accepted;
        }

        template <typename mattype>
        static void pad_random(mattype &&ct, size_type iskip, random_engine<backend> &rng, real_type tol = 1e-12)
        {
            ASSERT(iskip <= std::min(ct.shape(0), ct.shape(1)), "Invalid occupied basis size.");
            const size_type max_attempts = 64;
            for (size_type i = iskip; i < std::min(ct.shape(0), ct.shape(1)); ++i)
            {
                bool vector_generated = false;
                for (size_type attempt = 0; attempt < max_attempts && !vector_generated; ++attempt)
                {
                    // generate a random vector
                    rng.fill_normal(ct[i]);
                    real_type initial_norm = std::sqrt(std::real(dot_product(conj(ct[i]), ct[i])));
                    if (!std::isfinite(initial_norm) || initial_norm <= tol) continue;

                    for (size_type pass = 0; pass < 2; ++pass)
                    {
                        for (size_type j = 0; j < i; ++j)
                        {
                            ct[i] -= dot_product(conj(ct[j]), ct[i]) * ct[j];
                        }
                    }
                    real_type norm = std::sqrt(std::real(dot_product(conj(ct[i]), ct[i])));
                    real_type rank_tol = real_type(32) * std::numeric_limits<real_type>::epsilon() *
                                         static_cast<real_type>(std::max<size_type>(1, ct.shape(1))) * initial_norm;
                    if (std::isfinite(norm) && norm > std::max(tol, rank_tol))
                    {
                        ct[i] /= norm;
                        vector_generated = true;
                    }
                }
                if (!vector_generated)
                {
                    RAISE_NUMERIC("Unable to generate a numerically independent random padding vector.");
                }
            }
        }

        template <typename mattype, typename rettype>
        static void generate(mattype &&ct, rettype &&x, random_engine<backend> &rng, real_type tol = 1e-12)
        {
            bool vector_generated = false;

            ASSERT(x.size() == ct.shape(1), "Cannot generate random vector output vector is not the correct size.");
            ASSERT(ct.shape(0) < ct.shape(1), "Cannot generate random orthogonal output vector if the matrix fully spans the space.");

            // a basis that is not finite, or that spans the space numerically, never gives a vector: give up rather than loop
            const size_type max_attempts = 64;
            for (size_type attempt = 0; !vector_generated; ++attempt)
            {
                if (attempt == max_attempts){RAISE_NUMERIC("Unable to generate a random vector orthogonal to the basis: the basis is not finite or spans the space.");}
                // generate a random vector
                rng.fill_normal(x);

                // now we normalise it
                x /= std::sqrt(std::real(dot_product(conj(x), x)));

                // now we attempt to modified gram-schmidt this
                // if we run into linear dependence then we need to try another random vector
                for (size_type j = 0; j < ct.shape(0); ++j)
                {
                    x -= dot_product(conj(ct[j]), x) * ct[j];
                }

                // now we compute the norm of the new vector
                real_type norm = std::sqrt(std::real(dot_product(conj(x), x)));
                if (norm > tol)
                {
                    x /= norm;
                    vector_generated = true;
                }
            }
        }
    };

} // linalg

#endif // PYTTN_LINALG_UTILS_ORTHOGONAL_VECTOR_HPP_

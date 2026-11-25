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

#ifndef PYTTN_UTILS_OCCUPATION_NUMBER_BASIS_INDEXING_HPP_
#define PYTTN_UTILS_OCCUPATION_NUMBER_BASIS_INDEXING_HPP_

#include <vector>
#include <cstdint>
#include <cstddef>
#include <algorithm>
#include <cmath>
#include <memory>
#include <utility>
#include <complex>
#include <unordered_set>
#include <tuple>

#include <linalg/linalg.hpp>
#include <common/exception_handling.hpp>

namespace utils
{
    class occupation_number_basis
    {
    public:
        occupation_number_basis() : m_D(0), m_K(0), m_nm1(0), m_np1(0) {}
        virtual ~occupation_number_basis() {};

        virtual void clear() = 0;

        virtual void get_state(size_t i, std::vector<size_t> &res) const = 0;
        virtual size_t get_occupation(size_t i, size_t k) const = 0;
        virtual bool contains_state(const std::vector<size_t> &ind) const = 0;
        virtual size_t get_index(const std::vector<size_t> &ind) const = 0;

        virtual bool contains_raised_state(size_t i, size_t k) const = 0;
        virtual bool contains_lowered_state(size_t i, size_t k) const = 0;

        // we want to see if it has an element where k1 is lowered and k2 is raised
        virtual bool contains_adjacent_state(size_t i, size_t k1, size_t k2) const = 0;

        virtual size_t get_raised_index(size_t i, size_t k) const = 0;

        virtual size_t get_lowered_index(size_t i, size_t k) const = 0;

        virtual size_t get_adjacent_index(size_t i, size_t k1, size_t k2) const = 0;

        size_t nstates() const { return m_D; }
        size_t nmodes() const { return m_K; }
        size_t Nconnections_lower_states() const { return m_nm1; }
        size_t Nconnections_higher_states() const { return m_np1; }

        virtual size_t Nprods() const { return 1; }
        virtual bool is_direct_product() const { return false; }

        size_t dim(size_t i) const
        {
            ASSERT(i < m_K, "Index out of bounds.");
            return m_localdims[i];
        }

    protected:
        std::vector<size_t> m_localdims;
        size_t m_D;
        size_t m_K;
        size_t m_nm1;
        size_t m_np1;
    };
    /*
     * A class for indexing a direct product occupation number basis
     * Similarly for a direct product occupation number basis all of the indexing is completely trivial.
     */

    class direct_product_occupation_number_basis : public occupation_number_basis
    {
        using bt = occupation_number_basis;

    protected:
        std::vector<size_t> m_stride; // an array storing the occupation numbers of a

    public:
        direct_product_occupation_number_basis() : bt() {}
        direct_product_occupation_number_basis(size_t L, size_t K) : bt()
        {
            initialise(L, K);
        }

        template <typename vect_type>
        direct_product_occupation_number_basis(const vect_type &N) : bt()
        {
            CALL_AND_HANDLE(initialise(N), "Failed to construct occupation number indexing object.");
        }

        template <typename iter_type, typename = typename std::enable_if<!std::is_integral<iter_type>::value, void>::type>
        direct_product_occupation_number_basis(iter_type i1, iter_type i2) : bt()
        {
            CALL_AND_HANDLE(initialise(i1, i2), "Failed to construct occupation number indexing object.");
        }

        direct_product_occupation_number_basis(const direct_product_occupation_number_basis &o) = default;
        direct_product_occupation_number_basis(direct_product_occupation_number_basis &&o) = default;

        direct_product_occupation_number_basis &operator=(const direct_product_occupation_number_basis &o) = default;
        direct_product_occupation_number_basis &operator=(direct_product_occupation_number_basis &&o) = default;
        ~direct_product_occupation_number_basis() {}

        virtual void clear()
        {
            bt::m_localdims.clear();
            bt::m_D = 0;
            bt::m_K = 0;
        }

        virtual size_t Nprods() const { return m_K; }
        virtual bool is_direct_product() const { return true; }

        void initialise(size_t L, size_t K)
        {
            try
            {
                bt::m_K = K;
                bt::m_localdims.resize(K);
                m_stride.resize(K);

                for (size_t i = 0; i < K; ++i)
                {
                    bt::m_localdims[i] = L;
                }

                setup_dim_and_stride();
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to initialise occupation number indexing object.");
            }
        }

        template <typename vect_type>
        void initialise(const vect_type &N)
        {
            try
            {
                ASSERT(N.size() != 0, "wk must have at least 1 element.");
                bt::m_K = N.size();
                bt::m_localdims.resize(bt::m_K);
                m_stride.resize(bt::m_K);

                for (size_t i = 0; i < bt::m_K; ++i)
                {
                    bt::m_localdims[i] = N[i];
                }
                setup_dim_and_stride();
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to initialise occupation number indexing object.");
            }
        }

        template <typename iter_type, typename = typename std::enable_if<!std::is_integral<iter_type>::value, void>::type>
        void initialise(iter_type i1, iter_type i2)
        {
            try
            {
                std::vector<int64_t> wk(i1, i2);
                CALL_AND_RETHROW(initialise(wk));
            }
            catch (const std::exception &ex)
            {
                logging::error(ex.what());
                RAISE_EXCEPTION("Failed to initialise occupation number indexing object.");
            }
        }

        virtual void get_state(size_t i, std::vector<size_t> &res) const
        {
            ASSERT(i < bt::m_D, "Unable to occupation occupation number by index.  Invalid index.");
            res.resize(bt::m_K);
            size_t counter = i;
            for (size_t k = 0; k < bt::m_K; ++k)
            {
                res[k] = counter / m_stride[k];
                counter = counter - res[k] * m_stride[k];
            }
        }

        virtual size_t get_occupation(size_t i, size_t kind) const
        {
            ASSERT(i < bt::m_D, "Unable to occupation occupation number by index.  Invalid index.");
            ASSERT(kind < bt::m_K, "Unable to occupation occupation number by index.  Invalid index.");
            size_t resk = 0;
            size_t counter = i;
            for (size_t k = 0; k < bt::m_K; ++k)
            {
                resk = counter / m_stride[k];
                if (k == kind)
                {
                    return resk;
                }
                counter = counter - resk * m_stride[k];
            }
            RAISE_EXCEPTION("Something went exceptionally wrong in the get occupation call.");
        }

        virtual bool contains_state(const std::vector<size_t> &ind) const
        {
            for (size_t k = 0; k < bt::m_K; ++k)
            {
                if (ind[k] >= bt::m_localdims[k])
                {
                    return false;
                }
            }
            return true;
        }

        virtual size_t get_index(const std::vector<size_t> &ind) const
        {
            size_t res = 0;
            for (size_t k = 0; k < bt::m_K; ++k)
            {
                res += m_stride[k] * ind[k];
            }
            return res;
        }

        virtual bool contains_raised_state(size_t i, size_t kind) const
        {
            ASSERT(i < bt::m_D, "Unable to occupation occupation number by index.  Invalid index.");
            ASSERT(kind < bt::m_K, "Unable to occupation occupation number by index.  Invalid index.");
            size_t resk = 0;
            size_t counter = i;
            for (size_t k = 0; k < bt::m_K; ++k)
            {
                resk = counter / m_stride[k];
                if (k == kind)
                {
                    return (resk + 1 != bt::m_localdims[kind]);
                }
                counter = counter - resk * m_stride[k];
            }
            return false;
        }

        virtual bool contains_lowered_state(size_t i, size_t kind) const
        {
            ASSERT(i < bt::m_D, "Unable to occupation occupation number by index.  Invalid index.");
            ASSERT(kind < bt::m_K, "Unable to occupation occupation number by index.  Invalid index.");
            size_t resk = 0;
            size_t counter = i;
            for (size_t k = 0; k < bt::m_K; ++k)
            {
                resk = counter / m_stride[k];
                if (k == kind)
                {
                    return (resk != 0);
                }
                counter = counter - resk * m_stride[k];
            }
            return false;
        }

        // we want to see if it has an element where k1 is lowered and k2 is raised
        virtual bool contains_adjacent_state(size_t i, size_t k1, size_t k2) const
        {
            ASSERT(i < bt::m_D && k1 < bt::m_K && k2 < bt::m_K, "Unable to get index of raised term.  Index out of bounds.");

            // if k1 == k2 then the elements are the same and so this isn't an adjacent term
            if (k1 == k2)
            {
                return false;
            }

            size_t resk = 0;
            size_t counter = i;
            bool valid_state = true;
            for (size_t k = 0; k < bt::m_K; ++k)
            {
                resk = counter / m_stride[k];
                if (k == k1)
                {
                    valid_state = valid_state && (resk != 0);
                }
                else if (k == k2)
                {
                    valid_state = valid_state && (resk + 1 != bt::m_localdims[k]);
                }
                counter = counter - resk * m_stride[k];
            }
            return valid_state;
        }

        virtual size_t get_raised_index(size_t i, size_t kind) const
        {
            ASSERT(i < bt::m_D && kind < bt::m_K, "Unable to get index of raised term.  Index out of bounds.");

            size_t resk = 0;
            size_t counter = i;
            size_t index = 0;
            for (size_t k = 0; k < bt::m_K; ++k)
            {
                resk = counter / m_stride[k];
                if (k == kind)
                {
                    ASSERT(resk + 1 != bt::m_localdims[k], "Raised index will be out of bounds.");
                    index += (resk + 1) * m_stride[k];
                }
                else
                {
                    index += resk * m_stride[k];
                }
                counter = counter - resk * m_stride[k];
            }
            return index;
        }

        virtual size_t get_lowered_index(size_t i, size_t kind) const
        {
            ASSERT(i < bt::m_D && kind < bt::m_K, "Unable to get index of raised term.  Index out of bounds.");

            size_t resk = 0;
            size_t counter = i;
            size_t index = 0;
            for (size_t k = 0; k < bt::m_K; ++k)
            {
                resk = counter / m_stride[k];
                if (k == kind)
                {
                    ASSERT(resk != 0, "Lowered index will be out of bounds.");
                    index += (resk - 1) * m_stride[k];
                }
                else
                {
                    index += resk * m_stride[k];
                }
                counter = counter - resk * m_stride[k];
            }
            return index;
        }

        virtual size_t get_adjacent_index(size_t i, size_t k1, size_t k2) const
        {
            ASSERT(i < bt::m_D && k1 < bt::m_K && k2 < bt::m_K, "Unable to get index of adjacent term.  Index out of bounds.");

            ASSERT(k1 != k2, "Unable to get index of adjacent term.  If k1 == k2 then this is not an adjacent term.");

            size_t resk = 0;
            size_t counter = i;
            size_t index = 0;
            for (size_t k = 0; k < bt::m_K; ++k)
            {
                resk = counter / m_stride[k];
                if (k == k1)
                {
                    ASSERT(resk != 0, "Failed to get index of adjacent term.  Index out of bounds.");
                    index += (resk - 1) * m_stride[k];
                }
                else if (k == k2)
                {
                    ASSERT(resk + 1 != bt::m_localdims[k], "Failed to get index of adjacent term.  Index out of bounds.");
                    index += (resk + 1) * m_stride[k];
                }
                else
                {
                    index += resk * m_stride[k];
                }
                counter = counter - resk * m_stride[k];
            }
            return index;
        }

    protected:
        void setup_dim_and_stride()
        {
            size_t counter = bt::m_K;
            m_stride[counter - 1] = 1;

            for (size_t k = 1; k < bt::m_K; ++k)
            {
                --counter;
                m_stride[counter - 1] = bt::m_localdims[counter] * m_stride[counter];
                bt::m_D *= bt::m_localdims[counter - 1];
            }

            bt::m_D = 1;
            for (size_t k = 0; k < bt::m_K; ++k)
            {
                bt::m_D *= bt::m_localdims[k];
            }
        }
    };
} // namespace utils

#endif // PYTTN_UTILS_OCCUPATION_NUMBER_BASIS_INDEXING_HPP_//

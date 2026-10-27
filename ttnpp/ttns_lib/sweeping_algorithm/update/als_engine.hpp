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

#ifndef PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_UPDATE_ALS_ENGINE_HPP_
#define PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_UPDATE_ALS_ENGINE_HPP_

#include "../environment/als_env.hpp"

namespace ttns
{

    // ALS update engine for optimising ttns against a target ttnExpression 
    template <typename T, typename backend, template <typename, typename> class ttn_class, template <typename, typename, template <typename, typename> class> class Environment>
    class als_engine;

    template <typename T, typename backend>
    class als_engine<T, backend, ttn, als_environment>
    {
    public:
        using size_type = typename linalg::traits<backend>::size_type;
        using real_type = typename linalg::get_real_type<T>::type;
        using environment_type = als_environment<T, backend, ttn>;

        using env_container_type = typename environment_type::container_type;
        using env_node_type = typename env_container_type::node_type;
        using env_data_type = typename env_container_type::value_type;
        using env_type = typename environment_type::environment_type;

        using ttn_type = ttn<T, backend>;
        using hnode = typename ttn_type::node_type;

        using mat_type = linalg::matrix<T, backend>;
        using bond_matrix_type = typename ttn_type::bond_matrix_type;

        using buffer_type = typename environment_type::buffer_type;
        static constexpr std::string_view class_info{"als:"};

        struct parameter_list
        {
            parameter_list() : damping(1.0) {}
            parameter_list(real_type d) : damping(d) {}
            parameter_list(const parameter_list &o) = default;
            parameter_list(parameter_list &&o) = default;
            parameter_list &operator=(const parameter_list &o) = default;
            parameter_list &operator=(parameter_list &&o) = default;

            real_type damping;
        };

    protected:
        real_type m_damping;

    public:
        als_engine() : m_damping(1.0) {}
        als_engine(const ttn_type &A, real_type damping = 1.0) : m_damping(damping)
        {
            CALL_AND_HANDLE(initialise(A, damping), "Failed to construct als_engine.");
        }
        als_engine(const als_engine &o) = default;
        als_engine(als_engine &&o) = default;

        als_engine &operator=(const als_engine &o) = default;
        als_engine &operator=(als_engine &&o) = default;

        void initialise(const ttn_type & /*A*/, real_type damping = 1.0) { m_damping = damping; }
        void initialise(const ttn_type &A, const parameter_list &p) { CALL_AND_RETHROW(initialise(A, p.damping)); }
        void initialise(const ttn_type &A, parameter_list &&p) { CALL_AND_RETHROW(initialise(A, p.damping)); }

        void clear() {}
        void grow_to_fit(const capacity_info &) {}
        void set_sizing_full(bool) {}
        void advance_half_step() {}

        real_type &damping() { return m_damping; }
        const real_type &damping() const { return m_damping; }

        T E() const { return T(0); }

        size_type update_site_tensor(hnode &A, const environment_type &env, env_node_type &h, const env_type &op)
        {
#ifdef TRACE_LOG
            logging::trace("performing als site tensor update.");
#endif
            auto &Av = A().as_matrix();
            mat_type result(Av.shape(0), Av.shape(1));
            result.fill_zeros();

            size_type node_index = A.id();
            size_type ti = 0;
            op.als_for_each_term([&](const ttnExpressionTermBase<T, backend> &term)
                                  {
                als_env_slice<T, backend> slice(h, ti);
                CALL_AND_HANDLE(term.als_env_tensor(node_index, A, slice, env.buffer(), env.plans(ti), result), "Failed to evaluate ALS environment tensor contribution.");
                ++ti; });

            if (m_damping >= real_type(1.0))
            {
                Av = result;
            }
            else
            {
                Av = m_damping * result + (real_type(1.0) - m_damping) * Av;
            }
            return 0;
        }

        void update_bond_tensor(bond_matrix_type & /* r */, const environment_type & /* env */, env_node_type & /* h */, const env_type & /* op */, const multiset_action_selection * = nullptr) {}
        void advance_hamiltonian(ttn_type &, environment_type &, env_container_type &, env_type &) {}

#ifdef CEREAL_LIBRARY_FOUND
    public:
        template <typename archive>
        void save(archive &ar) const
        {
            CALL_AND_HANDLE(ar(cereal::make_nvp("damping", m_damping)), "Failed to serialise als engine.");
        }
        template <typename archive>
        void load(archive &ar)
        {
            CALL_AND_HANDLE(ar(cereal::make_nvp("damping", m_damping)), "Failed to serialise als engine.");
        }
#endif

    }; // class als_engine

} // namespace ttns

#endif // PYTTN_TTNS_LIB_SWEEPING_ALGORITHM_UPDATE_ALS_ENGINE_HPP_

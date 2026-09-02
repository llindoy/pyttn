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

#ifndef PYTTN_TTNS_LIB_SOP_OPERATOR_DICTIONARIES_DEFAULT_OPERATOR_DICTIONARIES_HPP_
#define PYTTN_TTNS_LIB_SOP_OPERATOR_DICTIONARIES_DEFAULT_OPERATOR_DICTIONARIES_HPP_

#include "fermionic_operator.hpp"
#include "bosonic_operator.hpp"
#include "spin_operator.hpp"
#include "pauli_operator.hpp"
#include "nlevel_operator.hpp"
#include "dvr_operator.hpp"

#include <unordered_map>

#include "../system_information.hpp"

namespace ttns
{
    namespace fermion
    {

        template <typename T>
        class default_fermion_operator_dictionary
        {
        public:
            using op_type = std::shared_ptr<single_site_operator<T>>;
            using dict_type = std::unordered_map<std::string, op_type>;

            static bool in_dict(const std::string &key)
            {
                return (s_dict.find(key) != s_dict.end());
            }

            static op_type query(const std::string &key)
            {
                auto it = s_dict.find(key);
                ASSERT(it != s_dict.end(), "Failed to query default fermion operator.  Operator not recognised.");
                return (*it).second;
            }

        protected:
            static dict_type s_dict;
        };

        template <typename T>
        typename default_fermion_operator_dictionary<T>::dict_type default_fermion_operator_dictionary<T>::s_dict =
            {
                // bind the creation operators
                {std::string("cdag"), std::make_shared<creation<T>>()},
                {std::string("cd"), std::make_shared<creation<T>>()},
                {std::string("adag"), std::make_shared<creation<T>>()},
                {std::string("ad"), std::make_shared<creation<T>>()},
                {std::string("fdag"), std::make_shared<creation<T>>()},
                {std::string("fd"), std::make_shared<creation<T>>()},
                // bind the annihilation<T> operators
                {std::string("c"), std::make_shared<annihilation<T>>()},
                {std::string("a"), std::make_shared<annihilation<T>>()},
                {std::string("f"), std::make_shared<annihilation<T>>()},
                // bind the number operators
                {std::string("n"), std::make_shared<number<T>>()},
                {std::string("cdagc"), std::make_shared<number<T>>()},
                {std::string("cdc"), std::make_shared<number<T>>()},
                {std::string("adaga"), std::make_shared<number<T>>()},
                {std::string("ada"), std::make_shared<number<T>>()},
                {std::string("fdagf"), std::make_shared<number<T>>()},
                {std::string("fdf"), std::make_shared<number<T>>()},
                // bind the vacancy operators
                {std::string("v"), std::make_shared<vacancy<T>>()},
                {std::string("jw"), std::make_shared<jordan_wigner<T>>()}};
    } // namespace fermion

    namespace boson
    {

        template <typename T>
        class default_boson_operator_dictionary
        {
        public:
            using op_type = std::shared_ptr<single_site_operator<T>>;
            using dict_type = std::unordered_map<std::string, op_type>;

            static bool in_dict(const std::string &key)
            {
                return (s_dict.find(key) != s_dict.end());
            }

            static op_type query(const std::string &key)
            {
                auto it = s_dict.find(key);
                ASSERT(it != s_dict.end(), "Failed to query default bosonic operator.  Operator not recognised.");
                return (*it).second;
            }

        protected:
            static dict_type s_dict;
        };

        template <typename T>
        typename default_boson_operator_dictionary<T>::dict_type default_boson_operator_dictionary<T>::s_dict =
            {
                // bind the creation operators
                {std::string("cdag"), std::make_shared<creation<T>>()},
                {std::string("cd"), std::make_shared<creation<T>>()},
                {std::string("adag"), std::make_shared<creation<T>>()},
                {std::string("ad"), std::make_shared<creation<T>>()},
                {std::string("bdag"), std::make_shared<creation<T>>()},
                {std::string("bd"), std::make_shared<creation<T>>()},
                // bind the annihilation<T> operators
                {std::string("c"), std::make_shared<annihilation<T>>()},
                {std::string("a"), std::make_shared<annihilation<T>>()},
                {std::string("b"), std::make_shared<annihilation<T>>()},
                // bind the number operators
                {std::string("n"), std::make_shared<number<T>>()},
                {std::string("cdagc"), std::make_shared<number<T>>()},
                {std::string("cdc"), std::make_shared<number<T>>()},
                {std::string("adaga"), std::make_shared<number<T>>()},
                {std::string("ada"), std::make_shared<number<T>>()},
                {std::string("bdagb"), std::make_shared<number<T>>()},
                {std::string("bdb"), std::make_shared<number<T>>()},
                // bind the position operators
                {std::string("x"), std::make_shared<position<T>>()},
                {std::string("q"), std::make_shared<position<T>>()},
                // bind the moment operators
                {std::string("p"), std::make_shared<momentum<T>>()},
                // bind the kinetic energy operators
                {std::string("ke"), std::make_shared<kinetic_energy<T>>()},                
        };

    } // namespace boson

    namespace spin
    {

        template <typename T>
        class default_spin_operator_dictionary
        {
        public:
            using op_type = std::shared_ptr<single_site_operator<T>>;
            using dict_type = std::unordered_map<std::string, op_type>;

            static bool in_dict(const std::string &key)
            {
                return (s_dict.find(key) != s_dict.end());
            }

            static op_type query(const std::string &key)
            {
                auto it = s_dict.find(key);
                ASSERT(it != s_dict.end(), "Failed to query default spin operator.  Operator not recognised.");
                return (*it).second;
            }

        protected:
            static dict_type s_dict;
        };

        template <typename T>
        typename default_spin_operator_dictionary<T>::dict_type default_spin_operator_dictionary<T>::s_dict =
            {
                // bind the spin raising operators
                {std::string("s+"), std::make_shared<S_p<T>>()},
                {std::string("sp"), std::make_shared<S_p<T>>()},
                // bind the spin lower operators
                {std::string("s-"), std::make_shared<S_m<T>>()},
                {std::string("sm"), std::make_shared<S_m<T>>()},
                // bind the spin x operators
                {std::string("sx"), std::make_shared<S_x<T>>()},
                {std::string("x"), std::make_shared<S_x<T>>()},
                // bind the spin y operators
                {std::string("sy"), std::make_shared<S_y<T>>()},
                {std::string("y"), std::make_shared<S_y<T>>()},
                // bind the spin z operators
                {std::string("sz"), std::make_shared<S_z<T>>()},
                {std::string("z"), std::make_shared<S_z<T>>()}};

    } // namespace spin

    namespace pauli
    {

        template <typename T>
        class default_pauli_operator_dictionary
        {
        public:
            using op_type = std::shared_ptr<single_site_operator<T>>;
            using dict_type = std::unordered_map<std::string, op_type>;

            static bool in_dict(const std::string &key)
            {
                return (s_dict.find(key) != s_dict.end());
            }

            static op_type query(const std::string &key)
            {
                auto it = s_dict.find(key);
                if(it == s_dict.end())
                {
                    if(nlevel::valid_two_level(key))
                    {
                        CALL_AND_RETHROW(return std::make_shared<nlevel::nlevel_op<T>>(key));
                    }
                    else
                    {
                        RAISE_EXCEPTION("Failed to query default pauli operator.  Operator not recognised.")
                    }
                }
                else
                {
                    return (*it).second;
                }
            }

        protected:
            static dict_type s_dict;
        };

        template <typename T>
        typename default_pauli_operator_dictionary<T>::dict_type default_pauli_operator_dictionary<T>::s_dict =
            {
                // bind the pauli raising operators
                {std::string("s+"), std::make_shared<sigma_p<T>>()},
                {std::string("sp"), std::make_shared<sigma_p<T>>()},
                {std::string("sigma+"), std::make_shared<sigma_p<T>>()},
                {std::string("sigmap"), std::make_shared<sigma_p<T>>()},
                // bind the pauli lower operators
                {std::string("s-"), std::make_shared<sigma_m<T>>()},
                {std::string("sm"), std::make_shared<sigma_m<T>>()},
                {std::string("sigma-"), std::make_shared<sigma_m<T>>()},
                {std::string("sigmam"), std::make_shared<sigma_m<T>>()},
                // bind the pauli x operators
                {std::string("sigmax"), std::make_shared<sigma_x<T>>()},
                {std::string("x"), std::make_shared<sigma_x<T>>()},
                {std::string("sx"), std::make_shared<sigma_x<T>>()},
                // bind the pauli y operators
                {std::string("sigmay"), std::make_shared<sigma_y<T>>()},
                {std::string("y"), std::make_shared<sigma_y<T>>()},
                {std::string("sy"), std::make_shared<sigma_y<T>>()},
                // bind the pauli z operators
                {std::string("sigmaz"), std::make_shared<sigma_z<T>>()},
                {std::string("z"), std::make_shared<sigma_z<T>>()},
                {std::string("sz"), std::make_shared<sigma_z<T>>()}};

    } // namespace pauli

    template <typename T>
    std::shared_ptr<single_site_operator<T>> query_default_operator_dictionary(const mode_type &type, const std::string &label)
    {
        using fermi_dict = fermion::default_fermion_operator_dictionary<T>;
        using bose_dict = boson::default_boson_operator_dictionary<T>;
        using pauli_dict = pauli::default_pauli_operator_dictionary<T>;
        using spin_dict = spin::default_spin_operator_dictionary<T>;
        switch (type)
        {
        case mode_type::FERMION_MODE:
            CALL_AND_RETHROW(return fermi_dict::query(label));

        case mode_type::BOSON_MODE:
            if(bose_dict::in_dict(label))
            {
                CALL_AND_RETHROW(return bose_dict::query(label));
            }
            else if(label.find(std::string("disp")) != std::string::npos)
            {
                std::regex r("disp\\((.*?)\\)");
                std::smatch m;
                bool match = std::regex_search(label, m, r);
                std::string disp_string("");
                if (match)
                {
                    disp_string = m[1].str();
                }
                else
                {
                    RAISE_EXCEPTION("Failed to load displacement operator.  Invalid displacement.")
                }

                CALL_AND_RETHROW(return std::make_shared<boson::displacement<T>>(disp_string));
            }
            else
            {
                CALL_AND_RETHROW(return std::make_shared<boson::operator_power<T>>(label));
            }
            break;
            
        case mode_type::QUBIT_MODE:
            CALL_AND_RETHROW(return pauli_dict::query(label));

        case mode_type::SPIN_MODE:
            CALL_AND_RETHROW(return spin_dict::query(label));
        
        case mode_type::NLEVEL_MODE:
            CALL_AND_RETHROW(return std::make_shared<nlevel::nlevel_op<T>>(label));

        case mode_type::GENERIC_MODE:
            RAISE_EXCEPTION("No default mode dictionary for generic mode types.");

        case mode_type::DVR_MODE:
            RAISE_EXCEPTION("Failed to query the default operator dictionary for a dvr mode.  The dvr operators depend on the basis of the mode, so the full primitive_mode_data object is required.");

        };
        return std::shared_ptr<single_site_operator<T>>(nullptr);
    }

    // The dvr operators are all defined by the basis attached to the mode rather than by its type
    // alone, so any caller that has the full primitive_mode_data object should use this overload.
    // Every other mode type is forwarded to the type only version above.
    template <typename T>
    std::shared_ptr<single_site_operator<T>> query_default_operator_dictionary(const primitive_mode_data &mode, const std::string &label)
    {
        if (mode.type() == mode_type::DVR_MODE)
        {
            ASSERT(mode.info() != nullptr, "Failed to query the default operator dictionary for a dvr mode.  The mode does not store a basis.");
            std::shared_ptr<dvr::dvr_basis<double>> basis = std::dynamic_pointer_cast<dvr::dvr_basis<double>>(mode.info());
            ASSERT(basis != nullptr, "Failed to query the default operator dictionary for a dvr mode.  The basis stored by the mode is not a dvr basis.");
            CALL_AND_RETHROW(return dvr::query_dvr_operator<T>(basis, label));
        }
        CALL_AND_RETHROW(return query_default_operator_dictionary<T>(mode.type(), label));
    }

} // namespace ttns

#endif // PYTTN_TTNS_LIB_SOP_OPERATOR_DICTIONARIES_DEFAULT_OPERATOR_DICTIONARIES_HPP_

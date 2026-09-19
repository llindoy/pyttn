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

#ifndef PYTHON_BINDING_LINALG_HOST_SVD_COST_DICT_HPP
#define PYTHON_BINDING_LINALG_HOST_SVD_COST_DICT_HPP

#include <linalg/decompositions/singular_value_decomposition/singular_value_decomposition_base.hpp>

#include <pybind11/pybind11.h>

#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>
#include <string>

// The constants of the host/device singular value decomposition cost model as a python
// dict, and the reverse.  Every entry point that reads or writes them goes through this
// pair, so that they all speak the same keys with the same validation.
namespace pyttn_host_svd_costs
{
    // Every constant of the model: the dict key and where it lives.  The enabled flag is
    // not here, being a bool that both directions handle separately.
    inline const std::vector<std::pair<const char *, double linalg::host_svd_cost_constants::*>> &entries()
    {
        using c = linalg::host_svd_cost_constants;
        static const std::vector<std::pair<const char *, double c::*>> e = {
            {"a_gesvd", &c::a_gesvd}, {"b_gesvd", &c::b_gesvd}, {"p_gesvd", &c::p_gesvd},
            {"a_qr", &c::a_qr}, {"b_qr", &c::b_qr}, {"p_qr", &c::p_qr},
            {"a_host", &c::a_host}, {"b_host", &c::b_host}, {"p_host", &c::p_host},
            {"pcie_bandwidth", &c::pcie_bandwidth}, {"copy_latency", &c::copy_latency},
            {"real_scale_device", &c::real_scale_device}, {"real_scale_host", &c::real_scale_host}};
        return e;
    }

    inline pybind11::dict to_dict()
    {
        const auto &c = linalg::host_svd_costs();
        pybind11::dict d;
        d["enabled"] = pybind11::bool_(c.enabled);
        for (const auto &e : entries()){d[e.first] = pybind11::float_(c.*(e.second));}
        return d;
    }

    // Apply a mapping of constants, leaving every key it does not mention alone; an unknown
    // or invalid key is an error rather than a silent no-op.
    inline void apply(const pybind11::dict &costs)
    {
        auto &c = linalg::host_svd_costs();
        for (const auto &item : costs)
        {
            const std::string key = pybind11::cast<std::string>(pybind11::str(item.first));
            if (key == "enabled")
            {
                c.enabled = pybind11::cast<bool>(pybind11::reinterpret_borrow<pybind11::object>(item.second));
                continue;
            }
            double linalg::host_svd_cost_constants::*slot = nullptr;
            for (const auto &e : entries())
            {
                if (key == e.first){slot = e.second; break;}
            }
            if (slot == nullptr)
            {
                throw std::invalid_argument("unknown singular value decomposition cost constant '" + key + "' (expected the keys of get_host_svd_costs)");
            }
            double v = 0.0;
            try
            {
                v = pybind11::cast<double>(pybind11::reinterpret_borrow<pybind11::object>(item.second));
            }
            catch (const std::exception &)
            {
                throw std::invalid_argument("the singular value decomposition cost constant '" + key + "' must be a float");
            }
            if (!std::isfinite(v))
            {
                throw std::invalid_argument("the singular value decomposition cost constant '" + key + "' must be finite");
            }
            if (v < 0.0)
            {
                throw std::invalid_argument("the singular value decomposition cost constant '" + key + "' must not be negative");
            }
            c.*slot = v;
        }
    }

    // The one setter behind pyttn.set_host_svd_costs: a mapping, keyword arguments, or both.
    inline void apply_args(const pybind11::object &costs, const pybind11::kwargs &kw)
    {
        if (!costs.is_none())
        {
            if (!pybind11::isinstance<pybind11::dict>(costs))
            {
                throw std::invalid_argument("set_host_svd_costs takes a dict of constants, keyword arguments, or both");
            }
            apply(pybind11::reinterpret_borrow<pybind11::dict>(costs));
        }
        if (kw.size() != 0){apply(pybind11::reinterpret_borrow<pybind11::dict>(kw));}
    }
} // namespace pyttn_host_svd_costs

#endif // PYTHON_BINDING_LINALG_HOST_SVD_COST_DICT_HPP

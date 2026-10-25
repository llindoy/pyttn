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

#define TTNS_REGISTER_COMPLEX_DOUBLE

#ifdef CEREAL_LIBRARY_FOUND
#include <cereal/archives/binary.hpp>
#include <cereal/archives/json.hpp>
#endif

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <regex>
#include <sstream>
#include <string>

#include <pybind11/cast.h>
#include <pybind11/complex.h>
#include <pybind11/functional.h>
#include <pybind11/operators.h>
#include <pybind11/pybind11.h>
#include <pybind11/pytypes.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>

#include "pyttn_typedef.hpp"
#include "lazy_context.hpp"

#include <linalg/algebra/indexed/dense_core.hpp>

#include "linalg/backend.hpp"
#include "linalg/orthogonal_vector_gen.hpp"
#include "linalg/sparseMatrix.hpp"
#include "linalg/tensor.hpp"

#include "utils/discretisation.hpp"
#include "utils/orthopol.hpp"

#include "ttns/sop/state.hpp"
#include "ttns/sop/SOP.hpp"
#include "ttns/sop/liouville_space.hpp"
#include "ttns/sop/symbolic_transpose.hpp"

#include "ttns/sop/operator_dictionary.hpp"
#include "ttns/sop/sSOP.hpp"
#include "ttns/sop/system_information.hpp"
#include "ttns/sop/toDense.hpp"

#include "ttns/sop/models/models.hpp"

#include "ttns/ttn/ntree.hpp"
#include "ttns/ttn/ttn.hpp"

#include "ttns/ttn/ms_ttn.hpp"

#include "ttns/observables/matrix_element.hpp"
#include "ttns/observables/rdm.hpp"
#include "ttns/observables/ttndo_trace.hpp"

#include "ttns/operators/product_operator.hpp"
#include "ttns/operators/siteOperators.hpp"
#include "ttns/operators/sop_operator.hpp"
#include "ttns/operators/ttn_to_sop.hpp"
#include "ttns/ttn/ttnAlgebra/ttnExpression.hpp"
#include "ttns/operators/Op.hpp"
#include "ttns/operators/applyOp.hpp"

#include "ttns/algorithms/dmrg.hpp"
#include "ttns/algorithms/tdvp.hpp"
#include "ttns/algorithms/als.hpp"
#include "ttns/algorithms/krylov_initialise.hpp"
#include "ttns/algorithms/tci.hpp"

#ifdef SPDLOG_LIBRARY_FOUND
    #include <spdlog/spdlog.h>
    #include <spdlog/sinks/basic_file_sink.h>
    #include "spdlog/sinks/stdout_color_sinks.h"
#endif

namespace py = pybind11;

template <typename... Args>
using overload_cast_ = pybind11::detail::overload_cast_impl<Args...>;

// The algorithms bound for each kind of state: one binding template per algorithm, instantiated per state and backend.
template <template <typename, typename> class ttn_class, typename backend>
void initialise_state_algorithms(py::module &m)
{
    initialise_dmrg_onesite<ttn_class, backend>(m);
    initialise_dmrg_adaptive<ttn_class, backend>(m);
    initialise_tdvp_onesite<ttn_class, backend>(m);
    initialise_tdvp_adaptive<ttn_class, backend>(m);
    initialise_krylov_initialise<ttn_class, backend>(m);
}

PYBIND11_MODULE(ttnpp, m)
{
    m.doc() = R"mydelimiter(
        TTN++ Python bindings   
      )mydelimiter";
    auto m_linalg = m.def_submodule("linalg", R"mydelimiter(
        Linear algebra submodule for TTNS library."
        )mydelimiter");
    auto m_orthopol = m.def_submodule("utils", R"mydelimiter(
        Orthogonal polynomials submodule for TTNS library.
        )mydelimiter");

    auto m_models = m.def_submodule("models", R"mydelimiter(
        Submodule of the TTNS Library containing pre-defined models specifying system and Hamiltonian information.
        )mydelimiter");

    auto m_ops = m.def_submodule("ops", R"mydelimiter(
        Operator submodule for TTNS library.
        )mydelimiter");

    python_bindings::bind_lazy_context(m);

#ifdef PYTTN_BUILD_CUDA
    auto m_cuda = m.def_submodule("cuda", R"mydelimiter(
        Submodule containing all cuda accelerated pyTTN classes."
        )mydelimiter");

    auto m_linalg_gpu = m_cuda.def_submodule("linalg", R"mydelimiter(
        Linear algebra submodule for TTNS library."
        )mydelimiter");

    auto m_models_gpu = m_cuda.def_submodule("models", R"mydelimiter(
        Pre-defined models specifying system and Hamiltonian information.
        )mydelimiter");
    auto m_ops_gpu = m_cuda.def_submodule("ops", R"mydelimiter(
        Operator submodule for TTNS library.
        )mydelimiter");

#endif

#ifdef SPDLOG_LIBRARY_FOUND
    m.def("set_logger", &spdlog::set_default_logger);
    m.def("get_logger", &spdlog::default_logger);
    m.def("init_logger", [](const std::string& label, const std::string& ofname)
    {        
        auto logger = spdlog::basic_logger_mt(label, ofname);
        spdlog::set_default_logger(logger);
    });
    m.def("init_logger", [](const std::string& label)
    {        
        auto logger = spdlog::stderr_color_mt(label);
        spdlog::set_default_logger(logger);
    });
    m.def("set_logging_level", [](const int& level)
    {   
        spdlog::default_logger()->set_level(static_cast<spdlog::level::level_enum>(level));}
    );

    py::enum_<spdlog::level::level_enum>(m, "LogLevel")
        .value("trace", spdlog::level::level_enum::trace)
        .value("debug", spdlog::level::level_enum::debug)
        .value("info", spdlog::level::level_enum::info)
        .value("warn", spdlog::level::level_enum::warn)
        .value("err", spdlog::level::level_enum::err)
        .value("critical", spdlog::level::level_enum::critical)
        .value("off", spdlog::level::level_enum::off);
#endif

    m.def("set_dense_core_block_bytes", [](long long bytes)
          { linalg::indexed::dense_core_block_bytes() = bytes < 1 ? std::size_t(1) : static_cast<std::size_t>(bytes); }, py::arg("bytes"), R"mydelim(
        Set the size in bytes that the running tensor of a dense TTNO core contraction may reach before the core is
        contracted a block at a time.

        :param bytes: The byte budget. Values below 1 are clamped to 1, which contracts one core index at a time.
        :type bytes: int
        )mydelim");

    m.def("get_dense_core_block_bytes", []()
          { return linalg::indexed::dense_core_block_bytes(); }, R"mydelim(
        Get the byte budget of the running tensor of a dense TTNO core contraction.

        :returns: The byte budget (Default: 256 MiB)
        :rtype: int
        )mydelim");

    //
    // Wrap the required linear algebra types to enable python based instantiation
    // of operators.
    //
    // initialise the blas backend objects
    initialise_blas_backend(m_linalg);

    // Bound on the top level module, and pushes the default BLAS thread count
    // (1) down to the linked BLAS at import time.
    initialise_blas_thread_control(m);

    // Process-wide singular value decomposition settings, also on the top level module.
    initialise_host_svd_controls(m);

    // The compute side selection, also on the top level module.
    initialise_compute_scope(m);

    // The CPU implementations
    initialise_tensors(m_linalg);
    initialise_sparse_matrices(m_linalg);
    initialise_orthogonal_vector(m_linalg);

#ifdef PYTTN_BUILD_CUDA
    // initialise the cuda environment objects
    initialise_cuda_backend(m_linalg_gpu);
    initialise_plan_cache_cuda(m_cuda);
    initialise_grouped_gemm_cuda(m_cuda);

    // the GPU implementations
    initialise_tensors_cuda(m_linalg_gpu);
    initialise_sparse_matrices_cuda(m_linalg_gpu);
    initialise_orthogonal_vector_cuda(m_linalg_gpu);

#endif
    
    //
    // Wrap the required utils functions
    //
    initialise_orthopol<pyttn_real_type>(m_orthopol);
    initialise_discretisation<pyttn_real_type>(m_orthopol);

    //
    // Wrap the sOP functionality
    //
    initialise_sSOP(m);
    initialise_system_info(m);
    //initialise_state(m);
    initialise_SOP(m);

    initialise_operator_dictionary(m);
    initialise_liouville_space(m);
    initialise_symbolic_transpose(m);

    initialise_convert_to_dense(m);

    //
    // Wrap the models functionality included in SOP
    //
    initialise_models(m_models);

#ifdef PYTTN_BUILD_CUDA
    // the GPU implementations
    initialise_operator_dictionary_cuda(m_cuda);
#endif

    //
    // Wrap core ttns functionality
    //
    initialise_ntree(m);
    // must precede initialise_ttn: ttn::apply_operator has eval_mode default arguments
    initialise_eval_mode_enum(m);

    initialise_ttn(m);
    initialise_msttn(m);

#ifdef PYTTN_BUILD_CUDA
    initialise_ttn_cuda(m_cuda);
    initialise_msttn_cuda(m_cuda);
#endif

    initialise_matrix_element(m);
    initialise_rdm(m);
    initialise_ttndo_trace(m);

#ifdef PYTTN_BUILD_CUDA
    initialise_matrix_element_cuda(m_cuda);
    initialise_rdm_cuda(m_cuda);
    initialise_ttndo_trace_cuda(m_cuda);
#endif

    initialise_site_operators(m_ops);
    initialise_product_operator(m);
    initialise_sop_operator(m);
    initialise_Op(m);
    initialise_apply_op(m);
    initialise_ttn_expression(m);

#ifdef PYTTN_BUILD_CUDA

    initialise_site_operators_cuda(m_ops_gpu);
    initialise_product_operator_cuda(m_cuda);
    initialise_sop_operator_cuda(m_cuda);
    initialise_Op_cuda(m_cuda);
    initialise_apply_op_cuda(m_cuda);
    initialise_ttn_expression_cuda(m_cuda);

#endif

    //
    // Wrap the core algorithms for operating on ttns
    //
    initialise_truncation_mode(m);
    initialise_state_algorithms<ttns::ttn, linalg::blas_backend>(m);
    initialise_state_algorithms<ttns::ms_ttn, linalg::blas_backend>(m);
    initialise_shift_invert_dmrg_ttn(m);

    initialise_als_ttn(m);

    initialise_tci_ttn(m);

    // ttn_to_sop's ms_ttn_to_sop binding takes ms_ttn_matrix (registered by
    // initialise_tci_ttn above) as a parameter type, so this must run after it.
    initialise_ttn_to_sop_ttn(m);
#ifdef PYTTN_BUILD_CUDA

    initialise_state_algorithms<ttns::ttn, linalg::cuda_backend>(m_cuda);
    initialise_state_algorithms<ttns::ms_ttn, linalg::cuda_backend>(m_cuda);

    initialise_als_ttn_cuda(m_cuda);

    initialise_shift_invert_dmrg_ttn_cuda(m_cuda);

    // Registers only the backend-generic materialisation surface - see the comment in
    // cuda/ttns/operators/ttn_to_sop_ttn.cu for why ttn_to_sop itself stays blas-only.
    initialise_ttn_to_sop_ttn_cuda(m_cuda);

#endif

}

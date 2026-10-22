include(CheckIPOSupported)

# Default CUDA architecture if not set - see the top-level CMakeLists.txt's identical comment:
# "native" (CMake >=3.24) auto-detects the locally present GPU rather than building device code
# for a hardcoded multi-arch list (which takes nvcc roughly N times as long). Pass an explicit
# -DCMAKE_CUDA_ARCHITECTURES=75;80;86 (or any subset) to build a portable wheel for multiple/absent
# GPUs instead.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    if(CMAKE_VERSION VERSION_LESS 3.24)
        set(CMAKE_CUDA_ARCHITECTURES 75 80 86 CACHE STRING "CUDA architectures to build for" FORCE)
        message(STATUS "CMAKE_CUDA_ARCHITECTURES was not set and CMake <3.24 (no \"native\" support). Defaulting to: ${CMAKE_CUDA_ARCHITECTURES}")
    else()
        set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures to build for" FORCE)
        message(STATUS "CMAKE_CUDA_ARCHITECTURES was not set. Defaulting to: ${CMAKE_CUDA_ARCHITECTURES} (auto-detected from the local GPU)")
    endif()
endif()


if(NOT USE_CUDA)
    set(BINDING_SRC
        pyttn.cpp logging.cpp linalg_blas_instantiation.cpp
        linalg/tensor.cpp linalg/backend.cpp linalg/sparseMatrix.cpp linalg/orthogonal_vector_gen.cpp
        utils/orthopol.cpp utils/discretisation.cpp
        ttns/sop/sSOP.cpp ttns/sop/SOP.cpp ttns/sop/system_information.cpp ttns/sop/models/models.cpp
        ttns/sop/operator_dictionary.cpp ttns/sop/liouville_space.cpp ttns/sop/symbolic_transpose.cpp
        #ttns/sop/state.cpp 
        ttns/sop/toDense.cpp
        ttns/ttn/ntree.cpp ttns/ttn/ttn.cpp ttns/ttn/ms_ttn.cpp ttns/ttn/ttnAlgebra/ttnExpression.cpp
        ttns/observables/matrix_element.cpp ttns/observables/rdm.cpp ttns/observables/ttndo_trace.cpp
        ttns/operators/siteOperators.cpp ttns/operators/product_operator.cpp ttns/operators/sop_operator.cpp ttns/operators/Op.cpp ttns/operators/applyOp.cpp
        ttns/operators/ttn_to_sop_ttn.cpp
        ttns/algorithms/dmrg_onesite_ttn.cpp ttns/algorithms/dmrg_shift_invert_ttn.cpp  ttns/algorithms/dmrg_adapt_ttn.cpp  ttns/algorithms/dmrg_onesite_msttn.cpp  ttns/algorithms/dmrg_adapt_msttn.cpp
        ttns/algorithms/tdvp_onesite_ttn.cpp  ttns/algorithms/tdvp_adapt_ttn.cpp  ttns/algorithms/tdvp_onesite_msttn.cpp  ttns/algorithms/tdvp_adapt_msttn.cpp
        ttns/algorithms/als_onesite_ttn.cpp
        ttns/algorithms/krylov_initialise_ttn.cpp  ttns/algorithms/krylov_initialise_msttn.cpp
        ttns/algorithms/tci_ttn.cpp
    )
else()
    add_compile_definitions(PYTTN_BUILD_CUDA)
    enable_language(CUDA)

    #suppress warnings arising from spdlog.
    set(CUDA_WARNING_SUPPRESSION "-Xcudafe --diag_suppress=128 -Xcudafe --diag_suppress=2417")

    set(CMAKE_CUDA_FLAGS "${CUDA_WARNING_SUPPRESSION} -Xptxas -O3 --extended-lambda --expt-relaxed-constexpr ${CMAKE_CUDA_FLAGS} ")
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(BINDING_SRC
        pyttn.cpp logging.cpp linalg_blas_instantiation.cpp
        cuda/linalg/tensor.cu cuda/linalg/backend.cu linalg/backend.cpp cuda/linalg/sparseMatrix.cu cuda/linalg/orthogonal_vector_gen.cu cuda/linalg/linalg_cuda_instantiation.cu

        utils/orthopol.cpp utils/discretisation.cpp
        ttns/sop/sSOP.cpp ttns/sop/SOP.cpp ttns/sop/system_information.cpp ttns/sop/models/models.cpp
        ttns/sop/operator_dictionary.cpp cuda/ttns/sop/operator_dictionary.cu
        cuda/ttns/sop/liouville_space.cu cuda/ttns/sop/symbolic_transpose.cu
        #ttns/sop/state.cpp 
        ttns/sop/toDense.cpp
        ttns/ttn/ntree.cpp cuda/ttns/ttn/ttn.cu cuda/ttns/ttn/ms_ttn.cu cuda/ttns/ttn/ttnAlgebra/ttnExpression.cu
        cuda/ttns/observables/matrix_element.cu cuda/ttns/observables/rdm.cu cuda/ttns/observables/ttndo_trace.cu
        cuda/ttns/operators/siteOperators.cu cuda/ttns/operators/product_operator.cu cuda/ttns/operators/sop_operator.cu cuda/ttns/operators/Op.cu cuda/ttns/operators/applyOp.cu
        ttns/operators/ttn_to_sop_ttn.cpp cuda/ttns/operators/ttn_to_sop_ttn.cu
        cuda/ttns/algorithms/dmrg_onesite_ttn.cu  cuda/ttns/algorithms/dmrg_adapt_ttn.cu  cuda/ttns/algorithms/dmrg_onesite_msttn.cu  cuda/ttns/algorithms/dmrg_adapt_msttn.cu
        cuda/ttns/algorithms/dmrg_shift_invert_ttn.cu
        cuda/ttns/algorithms/tdvp_onesite_ttn.cu  cuda/ttns/algorithms/tdvp_adapt_ttn.cu  cuda/ttns/algorithms/tdvp_onesite_msttn.cu  cuda/ttns/algorithms/tdvp_adapt_msttn.cu
        cuda/ttns/algorithms/als_onesite_ttn.cu
        cuda/ttns/algorithms/krylov_initialise_ttn.cu  cuda/ttns/algorithms/krylov_initialise_msttn.cu
        ttns/algorithms/tci_ttn.cpp

        ${CMAKE_SOURCE_DIR}/cuda/cuda_backend.cu ${CMAKE_SOURCE_DIR}/cuda/cuda_environment.cu

    )
    set(CUDA_LIBS
        #cuda_backend
        CUDA::cublas
        CUDA::cusparse
        CUDA::cusolver
        CUDA::curand
        CUDA::cutensor
        CUDA::cudart
    )
endif()

message(STATUS "pyttn src: ${BINDING_SRC}")


set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(ttnpp SHARED ${BINDING_SRC})
set_target_properties(ttnpp PROPERTIES PREFIX "")

# A pybind11 module only needs to export its own init symbol, so hidden visibility keeps the
# template instantiations out of the dynamic symbol table, shrinking the module and the link.
set_target_properties(ttnpp PROPERTIES CXX_VISIBILITY_PRESET hidden
                                       CUDA_VISIBILITY_PRESET hidden
                                       VISIBILITY_INLINES_HIDDEN ON)

target_include_directories(ttnpp PUBLIC ${CMAKE_SOURCE_DIR}/ttnpp  ${PYBIND11_INCLUDE_DIRS} ${CEREAL_INCLUDE_DIRS})

# The logging backend (spdlog/fmt) and the common instantiations of the heaviest linalg kernels are compiled once
# (logging.cpp, linalg_*_instantiation.cpp) rather than in every binding file.
target_compile_definitions(ttnpp PRIVATE PYTTN_EXTERN_LOGGING PYTTN_EXTERN_LINALG)

if(USE_SPDLOG)
target_include_directories(ttnpp PUBLIC ${SPDLOG_INCLUDE_DIRS})
endif()

# Include directories
target_link_libraries(ttnpp PUBLIC ttnpp_core pybind11::module ${LINALG_LIBS})

if(USE_CUDA)
# Include directories
target_link_libraries(ttnpp PUBLIC ${CUDA_LIBS})

endif()

if(EVAL_BUT_DONT_APPLY)
  target_compile_definitions(ttnpp PUBLIC ALLOW_EVAL_BUT_DONT_APPLY=0)
endif()


# macOS fix
if(APPLE)
    set_target_properties(ttnpp PROPERTIES LINK_FLAGS "-undefined dynamic_lookup")
endif()


install(
    TARGETS ttnpp
    DESTINATION ${CMAKE_INSTALL_PREFIX}
)

if(PYTTN_BUILD_SELFTEST AND NOT EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/selftest/linalg_selftest.cpp)
    message(WARNING "PYTTN_BUILD_SELFTEST is set but python/selftest is not present (it is a local development setup); the selftest modules are not built.")
    set(PYTTN_BUILD_SELFTEST OFF)
endif()
if(PYTTN_BUILD_SELFTEST)
    set(SELFTEST_SRC selftest/linalg_selftest.cpp)

    if(USE_CUDA)
        set_source_files_properties(selftest/linalg_selftest.cpp PROPERTIES LANGUAGE CUDA)
        list(APPEND SELFTEST_SRC ${CMAKE_SOURCE_DIR}/cuda/cuda_backend.cu ${CMAKE_SOURCE_DIR}/cuda/cuda_environment.cu)
    endif()

    add_library(_linalg_selftest SHARED ${SELFTEST_SRC})
    set_target_properties(_linalg_selftest PROPERTIES PREFIX "")

    target_include_directories(_linalg_selftest PUBLIC ${CMAKE_SOURCE_DIR}/ttnpp ${PYBIND11_INCLUDE_DIRS} ${CEREAL_INCLUDE_DIRS})

    if(USE_SPDLOG)
        target_include_directories(_linalg_selftest PUBLIC ${SPDLOG_INCLUDE_DIRS})
    endif()

    target_link_libraries(_linalg_selftest PUBLIC ttnpp_core pybind11::module ${LINALG_LIBS})

    if(USE_CUDA)
        target_link_libraries(_linalg_selftest PUBLIC ${CUDA_LIBS})
        set_target_properties(_linalg_selftest PROPERTIES POSITION_INDEPENDENT_CODE ON)
    endif()

    # macOS fix
    if(APPLE)
        set_target_properties(_linalg_selftest PROPERTIES LINK_FLAGS "-undefined dynamic_lookup")
    endif()

    install(
        TARGETS _linalg_selftest
        DESTINATION ${CMAKE_INSTALL_PREFIX}
    )

    add_library(_ttns_selftest SHARED selftest/ttns_selftest.cpp)
    set_target_properties(_ttns_selftest PROPERTIES PREFIX "")

    target_include_directories(_ttns_selftest PUBLIC ${CMAKE_SOURCE_DIR}/ttnpp ${PYBIND11_INCLUDE_DIRS} ${CEREAL_INCLUDE_DIRS})

    if(USE_SPDLOG)
        target_include_directories(_ttns_selftest PUBLIC ${SPDLOG_INCLUDE_DIRS})
    endif()

    target_link_libraries(_ttns_selftest PUBLIC ttnpp_core pybind11::module ${LINALG_LIBS})

    # macOS fix
    if(APPLE)
        set_target_properties(_ttns_selftest PROPERTIES LINK_FLAGS "-undefined dynamic_lookup")
    endif()

    install(
        TARGETS _ttns_selftest
        DESTINATION ${CMAKE_INSTALL_PREFIX}
    )

    set(KRON_SELFTEST_SRC selftest/kron_selftest.cpp)

    if(USE_CUDA)
        set_source_files_properties(selftest/kron_selftest.cpp PROPERTIES LANGUAGE CUDA)
        list(APPEND KRON_SELFTEST_SRC ${CMAKE_SOURCE_DIR}/cuda/cuda_backend.cu ${CMAKE_SOURCE_DIR}/cuda/cuda_environment.cu)
    endif()

    add_library(_kron_selftest SHARED ${KRON_SELFTEST_SRC})
    set_target_properties(_kron_selftest PROPERTIES PREFIX "")

    target_include_directories(_kron_selftest PUBLIC ${CMAKE_SOURCE_DIR}/ttnpp ${PYBIND11_INCLUDE_DIRS} ${CEREAL_INCLUDE_DIRS})

    if(USE_SPDLOG)
        target_include_directories(_kron_selftest PUBLIC ${SPDLOG_INCLUDE_DIRS})
    endif()

    target_link_libraries(_kron_selftest PUBLIC ttnpp_core pybind11::module ${LINALG_LIBS})

    if(USE_CUDA)
        target_link_libraries(_kron_selftest PUBLIC ${CUDA_LIBS})
        set_target_properties(_kron_selftest PROPERTIES POSITION_INDEPENDENT_CODE ON)
    endif()

    # macOS fix
    if(APPLE)
        set_target_properties(_kron_selftest PROPERTIES LINK_FLAGS "-undefined dynamic_lookup")
    endif()

    install(
        TARGETS _kron_selftest
        DESTINATION ${CMAKE_INSTALL_PREFIX}
    )
    set(SVD_SELFTEST_SRC selftest/svd_selftest.cpp)

    if(USE_CUDA)
        set_source_files_properties(selftest/svd_selftest.cpp PROPERTIES LANGUAGE CUDA)
        list(APPEND SVD_SELFTEST_SRC ${CMAKE_SOURCE_DIR}/cuda/cuda_backend.cu ${CMAKE_SOURCE_DIR}/cuda/cuda_environment.cu)
    endif()

    add_library(_svd_selftest SHARED ${SVD_SELFTEST_SRC})
    set_target_properties(_svd_selftest PROPERTIES PREFIX "")

    target_include_directories(_svd_selftest PUBLIC ${CMAKE_SOURCE_DIR}/ttnpp ${PYBIND11_INCLUDE_DIRS} ${CEREAL_INCLUDE_DIRS})

    if(USE_SPDLOG)
        target_include_directories(_svd_selftest PUBLIC ${SPDLOG_INCLUDE_DIRS})
    endif()

    target_link_libraries(_svd_selftest PUBLIC ttnpp_core pybind11::module ${LINALG_LIBS})

    if(USE_CUDA)
        target_link_libraries(_svd_selftest PUBLIC ${CUDA_LIBS})
        set_target_properties(_svd_selftest PROPERTIES POSITION_INDEPENDENT_CODE ON)
    endif()

    # macOS fix
    if(APPLE)
        set_target_properties(_svd_selftest PROPERTIES LINK_FLAGS "-undefined dynamic_lookup")
    endif()

    install(
        TARGETS _svd_selftest
        DESTINATION ${CMAKE_INSTALL_PREFIX}
    )

    # further local test modules and the checks of the local selftest build
    include(${CMAKE_CURRENT_SOURCE_DIR}/selftest/selftest.cmake OPTIONAL)
endif()

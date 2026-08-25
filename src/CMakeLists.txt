cmake_minimum_required(VERSION 3.12)
project(operator_test)

include(CheckIPOSupported)

get_property(dirs DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} PROPERTY INCLUDE_DIRECTORIES)


option(BUILD_SIAM "build siam" OFF)

if(USE_GEMM3M)
    add_compile_definitions(USE_GEMM3M)
endif()


if(COMPILER_SET)
else()
    if(MSVC)
        message(FATAL_ERROR "Request MSVC compiler.  I don't know how this works so exiting.")
    else()
        set(CMAKE_CXX_FLAGS "-O3 -g -Wall -Wextra -Wshadow -pedantic -Wold-style-cast")
        option(WITH_WERROR "Compile with '-Werror' C++ compiler flag" ON)
        if(WITH_WERROR)
            #set(CMAKE_CXX_FLAGS "-Werror ${CMAKE_CXX_FLAGS}")
        endif(WITH_WERROR)

        #additional compilation flags for GNU compilers
        if("${CMAKE_CXX_COMPILER_ID}" STREQUAL "GNU")
            SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fcx-fortran-rules -flto=auto")
        #additional compilation flags for inteal compilers
        elseif ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "Intel")
            SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -qopt-report=3 -O3 -xHost -restrict")
            message(STATUS "using intel compiler.")
        elseif ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "IntelLLVM")
            SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native -qopt-report=3 ")

        elseif ( ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "Clang") )
            find_package(LLVM REQUIRED)
            find_package(Clang REQUIRED)
            set(LINALG_LIBS ${LINALG_LIBS} ${LLVM_LIBRARIES} ${CLANG_LIBS})
            
            #if we are using clang then find threads
            set(CMAKE_THREAD_LIBS_INIT "-lpthread")
            set(CMAKE_HAVE_THREADS_LIBRARY 1)
            set(CMAKE_USE_WIN32_THREADS_INIT 0)
            set(CMAKE_USE_PTHREADS_INIT 1)
            set(THREADS_PREFER_PTHREAD_FLAG ON)
            set(CMAKE_CXX_FLAGS "-stdlib=libc++ ${CMAKE_CXX_FLAGS}")
            set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -stdlib=libc++ ")
        elseif (  ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "AppleClang") )                
            #if we are using clang then find threads
            set(CMAKE_THREAD_LIBS_INIT "-lpthread")
            set(CMAKE_HAVE_THREADS_LIBRARY 1)
            set(CMAKE_USE_PTHREADS_INIT 1)
            set(THREADS_PREFER_PTHREAD_FLAG ON)
            set(CMAKE_CXX_FLAGS "-stdlib=libc++ ${CMAKE_CXX_FLAGS}")
            set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -stdlib=libc++ ")
        endif()
        

        if(CMAKE_VERSION VERSION_LESS 3.1)
            set(CMAKE_CXX_FLAGS "-std=c++17 ${CMAKE_CXX_FLAGS}")
        else()
          if(NOT DEFINED CMAKE_CXX_STANDARD OR CMAKE_CXX_STANDARD STREQUAL "98")
            set(CMAKE_CXX_STANDARD 17)
          endif()

          if(CMAKE_CXX_STANDARD GREATER 17)
            cmake_minimum_required(VERSION 3.8)
          endif()

          set(CMAKE_CXX_STANDARD_REQUIRED ON)
        endif()
    endif()
endif()
message(STATUS ${CMAKE_CXX_FLAGS})
add_executable(operator_test.x operator_test_ms.cpp)

target_include_directories(operator_test.x PUBLIC ${CMAKE_SOURCE_DIR}/ttnpp   ${CEREAL_INCLUDE_DIRS}  $<$<BOOL:${USE_SPDLOG}>:${SPDLOG_INCLUDE_DIRS}>)
target_include_directories(operator_test.x SYSTEM PUBLIC ${TTNS_INCLUDE_DIRECTORIES} ${cereal_INCLUDE_DIR} ${spdlog_INCLUDE_DIR})
target_link_libraries(operator_test.x PRIVATE ${LINALG_LIBS} ${LIBS} ${OpenMP_LIBS})

check_ipo_supported(RESULT ipo)
if(ipo)
set_property(TARGET operator_test.x PROPERTY VISIBILITY_INLINES_HIDDEN TRUE)
endif()

install(TARGETS operator_test.x
        DESTINATION ${CMAKE_SOURCE_DIR}/bin)

# Correctness tests for op_to_ttno (ttnpp/ttns_lib/operators/op_to_ttno.hpp) - decomposing a
# dense N-body Op into a TTNO over the state's own tree.
add_executable(op_to_ttno_test.x op_to_ttno_test.cpp)

target_include_directories(op_to_ttno_test.x PUBLIC ${CMAKE_SOURCE_DIR}/ttnpp   ${CEREAL_INCLUDE_DIRS}  $<$<BOOL:${USE_SPDLOG}>:${SPDLOG_INCLUDE_DIRS}>)
target_include_directories(op_to_ttno_test.x SYSTEM PUBLIC ${TTNS_INCLUDE_DIRECTORIES} ${cereal_INCLUDE_DIR} ${spdlog_INCLUDE_DIR})
target_link_libraries(op_to_ttno_test.x PRIVATE ${LINALG_LIBS} ${LIBS} ${OpenMP_LIBS})

if(ipo)
set_property(TARGET op_to_ttno_test.x PROPERTY VISIBILITY_INLINES_HIDDEN TRUE)
endif()

install(TARGETS op_to_ttno_test.x
        DESTINATION ${CMAKE_SOURCE_DIR}/bin)

# Correctness tests for op_layer (ttnpp/ttns_lib/operators/op_to_ttno.hpp) - an ordered product
# of operators applied as one ttno.
add_executable(op_layer_test.x op_layer_test.cpp)

target_include_directories(op_layer_test.x PUBLIC ${CMAKE_SOURCE_DIR}/ttnpp   ${CEREAL_INCLUDE_DIRS}  $<$<BOOL:${USE_SPDLOG}>:${SPDLOG_INCLUDE_DIRS}>)
target_include_directories(op_layer_test.x SYSTEM PUBLIC ${TTNS_INCLUDE_DIRECTORIES} ${cereal_INCLUDE_DIR} ${spdlog_INCLUDE_DIR})
target_link_libraries(op_layer_test.x PRIVATE ${LINALG_LIBS} ${LIBS} ${OpenMP_LIBS})

if(ipo)
set_property(TARGET op_layer_test.x PROPERTY VISIBILITY_INLINES_HIDDEN TRUE)
endif()

install(TARGETS op_layer_test.x
        DESTINATION ${CMAKE_SOURCE_DIR}/bin)

# Regression test for the ttnAlgebra lazy-evaluation framework (ttnpp/ttns_lib/ttn/ttnAlgebra) -
# a separate executable, not a replacement for operator_test.x.
add_executable(ttn_algebra_test.x ttn_algebra_test.cpp)

target_include_directories(ttn_algebra_test.x PUBLIC ${CMAKE_SOURCE_DIR}/ttnpp   ${CEREAL_INCLUDE_DIRS}  $<$<BOOL:${USE_SPDLOG}>:${SPDLOG_INCLUDE_DIRS}>)
target_include_directories(ttn_algebra_test.x SYSTEM PUBLIC ${TTNS_INCLUDE_DIRECTORIES} ${cereal_INCLUDE_DIR} ${spdlog_INCLUDE_DIR})
target_link_libraries(ttn_algebra_test.x PRIVATE ${LINALG_LIBS} ${LIBS} ${OpenMP_LIBS})

if(ipo)
set_property(TARGET ttn_algebra_test.x PROPERTY VISIBILITY_INLINES_HIDDEN TRUE)
endif()

install(TARGETS ttn_algebra_test.x
        DESTINATION ${CMAKE_SOURCE_DIR}/bin)

# Regression test for the maxvol / prrLU pivot-selection primitives
# (ttnpp/linalg/decompositions/maxvol) used by tree cross interpolation.
add_executable(maxvol_test.x maxvol_test.cpp)

target_include_directories(maxvol_test.x PUBLIC ${CMAKE_SOURCE_DIR}/ttnpp   ${CEREAL_INCLUDE_DIRS}  $<$<BOOL:${USE_SPDLOG}>:${SPDLOG_INCLUDE_DIRS}>)
target_include_directories(maxvol_test.x SYSTEM PUBLIC ${TTNS_INCLUDE_DIRECTORIES} ${cereal_INCLUDE_DIR} ${spdlog_INCLUDE_DIR})
target_link_libraries(maxvol_test.x PRIVATE ${LINALG_LIBS} ${LIBS} ${OpenMP_LIBS})

if(ipo)
set_property(TARGET maxvol_test.x PROPERTY VISIBILITY_INLINES_HIDDEN TRUE)
endif()

install(TARGETS maxvol_test.x
        DESTINATION ${CMAKE_SOURCE_DIR}/bin)

# NOTE: combine() (ttnpp/ttns_lib/operators/sop_operator_algebra.hpp) and
# ttn_to_sop() (ttnpp/ttns_lib/operators/ttn_to_sop.hpp) were previously covered
# here by standalone sop_operator_algebra_test.x / ttn_to_sop_test.x native
# executables. Now that both have pybind11 bindings, that coverage (diagonal
# checks, todense()-vs-diag(V.todense()) comparison, sparsification, the
# max_total_terms guard, and the DMRG-vs-dense-diagonalisation integration
# check) lives in tests/pyttn/operators/test_sop_operator_algebra.py and
# tests/pyttn/operators/test_ttn_to_sop.py instead, exercised through the real
# Python API rather than a separate native entry point.

# NOTE: tree_cross_interpolation itself (ttnpp/ttns_lib/ttn/ttnAlgebra/tree_cross_interpolation.hpp)
# was previously covered here by standalone tci_test.x / tci_random_tree_test.x native executables.
# Now that it has pybind11 bindings, that coverage (including the randomly generated at-most-ternary
# topologies and large-tensor cases) lives in tests/pyttn/algorithms/test_tci.py instead, exercised
# through the real Python API rather than a separate native entry point. maxvol_test.x remains
# native because maxvol/prrLU have no Python bindings at all (internal-only implementation details).

# NOTE: ms_tree_cross_interpolation (ttnpp/ttns_lib/ttn/ttnAlgebra/ms_tree_cross_interpolation.hpp),
# ms_ttn_matrix (ttnpp/ttns_lib/ttn/ms_ttn_matrix.hpp) and ms_ttn_to_sop
# (ttnpp/ttns_lib/operators/ms_ttn_to_sop.hpp) were previously covered here by standalone
# ms_tci_test.x / ms_ttn_to_sop_test.x native executables. Now that all three have pybind11
# bindings, that coverage (vector/matrix mode, flatten(), diagonal and off-diagonal block
# checks) lives in tests/pyttn/algorithms/test_ms_tci.py and
# tests/pyttn/operators/test_ms_ttn_to_sop.py instead, exercised through the real Python API.

# Focused native verification for exact multiset set populations.  This target
# deliberately links the same out-of-line set_weights implementation used by
# the Python extension, including real and complex BLAS instantiations.
add_executable(set_weights_test.x
               set_weights_test.cpp)
target_include_directories(set_weights_test.x PUBLIC ${CMAKE_SOURCE_DIR}/ttnpp ${CEREAL_INCLUDE_DIRS}
                            $<$<BOOL:${USE_SPDLOG}>:${SPDLOG_INCLUDE_DIRS}>)
target_include_directories(set_weights_test.x SYSTEM PUBLIC ${TTNS_INCLUDE_DIRECTORIES}
                            ${cereal_INCLUDE_DIR} ${spdlog_INCLUDE_DIR})
target_link_libraries(set_weights_test.x PRIVATE ${LINALG_LIBS} ${LIBS} ${OpenMP_LIBS})

add_executable(subspace_padding_test.x
               subspace_padding_test.cpp)
target_include_directories(subspace_padding_test.x PUBLIC ${CMAKE_SOURCE_DIR}/ttnpp ${CEREAL_INCLUDE_DIRS}
                            $<$<BOOL:${USE_SPDLOG}>:${SPDLOG_INCLUDE_DIRS}>)
target_include_directories(subspace_padding_test.x SYSTEM PUBLIC ${TTNS_INCLUDE_DIRECTORIES}
                            ${cereal_INCLUDE_DIR} ${spdlog_INCLUDE_DIR})
target_link_libraries(subspace_padding_test.x PRIVATE ${LINALG_LIBS} ${LIBS} ${OpenMP_LIBS})

add_executable(work_dispatcher_test.x
               work_dispatcher_test.cpp)
target_include_directories(work_dispatcher_test.x PUBLIC ${CMAKE_SOURCE_DIR}/ttnpp ${CEREAL_INCLUDE_DIRS}
                            $<$<BOOL:${USE_SPDLOG}>:${SPDLOG_INCLUDE_DIRS}>)
target_include_directories(work_dispatcher_test.x SYSTEM PUBLIC ${TTNS_INCLUDE_DIRECTORIES}
                            ${cereal_INCLUDE_DIR} ${spdlog_INCLUDE_DIR})
target_link_libraries(work_dispatcher_test.x PRIVATE ${LINALG_LIBS} ${LIBS} ${OpenMP_LIBS})
if(USE_OPENMP AND OpenMP_CXX_FOUND)
    target_compile_definitions(work_dispatcher_test.x PRIVATE USE_OPENMP)
    target_link_libraries(work_dispatcher_test.x PRIVATE OpenMP::OpenMP_CXX)
endif()

add_executable(common_diagonal_test.x
               common_diagonal_test.cpp)
target_include_directories(common_diagonal_test.x PUBLIC ${CMAKE_SOURCE_DIR}/ttnpp ${CEREAL_INCLUDE_DIRS}
                            $<$<BOOL:${USE_SPDLOG}>:${SPDLOG_INCLUDE_DIRS}>)
target_include_directories(common_diagonal_test.x SYSTEM PUBLIC ${TTNS_INCLUDE_DIRECTORIES}
                            ${cereal_INCLUDE_DIR} ${spdlog_INCLUDE_DIR})
target_link_libraries(common_diagonal_test.x PRIVATE ${LINALG_LIBS} ${LIBS} ${OpenMP_LIBS})
target_compile_options(common_diagonal_test.x PRIVATE -fno-lto)
target_link_options(common_diagonal_test.x PRIVATE -fno-lto)

add_executable(multiset_initialise_test.x
               multiset_initialise_test.cpp)
target_include_directories(multiset_initialise_test.x PUBLIC ${CMAKE_SOURCE_DIR}/ttnpp ${CEREAL_INCLUDE_DIRS}
                            $<$<BOOL:${USE_SPDLOG}>:${SPDLOG_INCLUDE_DIRS}>)
target_include_directories(multiset_initialise_test.x SYSTEM PUBLIC ${TTNS_INCLUDE_DIRECTORIES}
                            ${cereal_INCLUDE_DIR} ${spdlog_INCLUDE_DIR})
target_link_libraries(multiset_initialise_test.x PRIVATE ${LINALG_LIBS} ${LIBS} ${OpenMP_LIBS})
target_compile_options(multiset_initialise_test.x PRIVATE -fno-lto)
target_link_options(multiset_initialise_test.x PRIVATE -fno-lto)

add_executable(expmv_arnoldi_test.x
               expmv_arnoldi_test.cpp)
target_include_directories(expmv_arnoldi_test.x PUBLIC ${CMAKE_SOURCE_DIR}/ttnpp ${CEREAL_INCLUDE_DIRS}
                            $<$<BOOL:${USE_SPDLOG}>:${SPDLOG_INCLUDE_DIRS}>)
target_include_directories(expmv_arnoldi_test.x SYSTEM PUBLIC ${TTNS_INCLUDE_DIRECTORIES}
                            ${cereal_INCLUDE_DIR} ${spdlog_INCLUDE_DIR})
target_link_libraries(expmv_arnoldi_test.x PRIVATE ${LINALG_LIBS} ${LIBS} ${OpenMP_LIBS})

add_executable(matrix_exponential_pade_test.x
               matrix_exponential_pade_test.cpp)
target_include_directories(matrix_exponential_pade_test.x PUBLIC ${CMAKE_SOURCE_DIR}/ttnpp ${CEREAL_INCLUDE_DIRS}
                            $<$<BOOL:${USE_SPDLOG}>:${SPDLOG_INCLUDE_DIRS}>)
target_include_directories(matrix_exponential_pade_test.x SYSTEM PUBLIC ${TTNS_INCLUDE_DIRECTORIES}
                            ${cereal_INCLUDE_DIR} ${spdlog_INCLUDE_DIR})
target_link_libraries(matrix_exponential_pade_test.x PRIVATE ${LINALG_LIBS} ${LIBS} ${OpenMP_LIBS})

add_executable(multiset_holstein_diagnostic.x
               multiset_holstein_diagnostic.cpp)
target_include_directories(multiset_holstein_diagnostic.x PUBLIC ${CMAKE_SOURCE_DIR}/ttnpp ${CEREAL_INCLUDE_DIRS}
                            $<$<BOOL:${USE_SPDLOG}>:${SPDLOG_INCLUDE_DIRS}>)
target_include_directories(multiset_holstein_diagnostic.x SYSTEM PUBLIC ${TTNS_INCLUDE_DIRECTORIES}
                            ${cereal_INCLUDE_DIR} ${spdlog_INCLUDE_DIR})
target_link_libraries(multiset_holstein_diagnostic.x PRIVATE ${LINALG_LIBS} ${LIBS} ${OpenMP_LIBS})
target_compile_options(multiset_holstein_diagnostic.x PRIVATE -fno-lto $<$<BOOL:${USE_OPENMP}>:-fopenmp>)
target_compile_definitions(multiset_holstein_diagnostic.x PRIVATE $<$<BOOL:${USE_OPENMP}>:USE_OPENMP>)
target_link_options(multiset_holstein_diagnostic.x PRIVATE -fno-lto $<$<BOOL:${USE_OPENMP}>:-fopenmp>)

add_executable(binary_tree_blas_benchmark.x
               binary_tree_blas_benchmark.cpp)
target_include_directories(binary_tree_blas_benchmark.x PUBLIC ${CMAKE_SOURCE_DIR}/ttnpp ${CEREAL_INCLUDE_DIRS}
                            $<$<BOOL:${USE_SPDLOG}>:${SPDLOG_INCLUDE_DIRS}>)
target_include_directories(binary_tree_blas_benchmark.x SYSTEM PUBLIC ${TTNS_INCLUDE_DIRECTORIES}
                            ${cereal_INCLUDE_DIR} ${spdlog_INCLUDE_DIR})
target_link_libraries(binary_tree_blas_benchmark.x PRIVATE ${LINALG_LIBS} ${LIBS} ${OpenMP_LIBS})
target_compile_options(binary_tree_blas_benchmark.x PRIVATE -fno-lto $<$<BOOL:${USE_OPENMP}>:-fopenmp>)
target_compile_definitions(binary_tree_blas_benchmark.x PRIVATE PYTTN_PROFILE_SWEEP $<$<BOOL:${USE_OPENMP}>:USE_OPENMP>)
target_link_options(binary_tree_blas_benchmark.x PRIVATE -fno-lto $<$<BOOL:${USE_OPENMP}>:-fopenmp>)

add_executable(multiset_binary_tree_blas_benchmark.x
               multiset_binary_tree_blas_benchmark.cpp)
target_include_directories(multiset_binary_tree_blas_benchmark.x PUBLIC ${CMAKE_SOURCE_DIR}/ttnpp ${CEREAL_INCLUDE_DIRS}
                            $<$<BOOL:${USE_SPDLOG}>:${SPDLOG_INCLUDE_DIRS}>)
target_include_directories(multiset_binary_tree_blas_benchmark.x SYSTEM PUBLIC ${TTNS_INCLUDE_DIRECTORIES}
                            ${cereal_INCLUDE_DIR} ${spdlog_INCLUDE_DIR})
target_link_libraries(multiset_binary_tree_blas_benchmark.x PRIVATE ${LINALG_LIBS} ${LIBS} ${OpenMP_LIBS})
target_compile_options(multiset_binary_tree_blas_benchmark.x PRIVATE -fno-lto $<$<BOOL:${USE_OPENMP}>:-fopenmp>)
target_compile_definitions(multiset_binary_tree_blas_benchmark.x PRIVATE PYTTN_PROFILE_SWEEP $<$<BOOL:${USE_OPENMP}>:USE_OPENMP>)
target_link_options(multiset_binary_tree_blas_benchmark.x PRIVATE -fno-lto $<$<BOOL:${USE_OPENMP}>:-fopenmp>)

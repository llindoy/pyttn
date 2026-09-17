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
            set(CMAKE_thread_LIBS_INIT "-lpthread")
            set(CMAKE_HAVE_THREADS_LIBRARY 1)
            set(CMAKE_USE_WIN32_THREADS_INIT 0)
            set(CMAKE_USE_PthreadS_INIT 1)
            set(threadS_PREFER_Pthread_FLAG ON)
            set(CMAKE_CXX_FLAGS "-stdlib=libc++ ${CMAKE_CXX_FLAGS}")
            set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -stdlib=libc++ ")
        elseif (  ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "AppleClang") )                
            #if we are using clang then find threads
            set(CMAKE_thread_LIBS_INIT "-lpthread")
            set(CMAKE_HAVE_THREADS_LIBRARY 1)
            set(CMAKE_USE_PthreadS_INIT 1)
            set(threadS_PREFER_Pthread_FLAG ON)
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

# Public example programs.  Every .cpp in this folder is a standalone executable built against the
# header-only ttnpp library with the same include, link and OpenMP settings.
function(ttnpp_add_executable target source)
    add_executable(${target} ${source})
    target_include_directories(${target} PUBLIC ${CMAKE_SOURCE_DIR}/ttnpp ${CEREAL_INCLUDE_DIRS}
                               $<$<BOOL:${USE_SPDLOG}>:${SPDLOG_INCLUDE_DIRS}>)
    target_include_directories(${target} SYSTEM PUBLIC ${TTNS_INCLUDE_DIRECTORIES}
                               ${cereal_INCLUDE_DIR} ${spdlog_INCLUDE_DIR})
    target_link_libraries(${target} PRIVATE ${LINALG_LIBS} ${LIBS} ${OpenMP_LIBS})
    target_compile_options(${target} PRIVATE $<$<BOOL:${USE_OPENMP}>:-fopenmp>)
    target_compile_definitions(${target} PRIVATE $<$<BOOL:${USE_OPENMP}>:USE_OPENMP>)
    target_link_options(${target} PRIVATE $<$<BOOL:${USE_OPENMP}>:-fopenmp>)
    check_ipo_supported(RESULT ipo)
    if(ipo)
        set_property(TARGET ${target} PROPERTY VISIBILITY_INLINES_HIDDEN TRUE)
    endif()
    install(TARGETS ${target} DESTINATION ${CMAKE_SOURCE_DIR}/bin)
endfunction()

ttnpp_add_executable(ttns_toolkit.x ttns_toolkit.cpp)
ttnpp_add_executable(spin_boson.x spin_boson.cpp)
ttnpp_add_executable(spin_boson_multiset.x spin_boson_multiset.cpp)
ttnpp_add_executable(spin_boson_pseudomode.x spin_boson_pseudomode.cpp)
ttnpp_add_executable(pyrazine_operator.x pyrazine_operator.cpp)
ttnpp_add_executable(operator_gen.x operator_gen.cpp)
ttnpp_add_executable(operator_optimisation.x operator_optimisation.cpp)
if(BUILD_SIAM)
    ttnpp_add_executable(siam.x siam.cpp)
endif()

# Development-only tests, benchmarks and diagnostics live in the untracked src/test/ folder;
# build them when the folder is present.
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/test/CMakeLists.txt)
    add_subdirectory(test)
endif()

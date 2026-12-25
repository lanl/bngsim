# Tests for bngsim Phase A

# Resolve test data directory at compile time
set(TEST_DATA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/data")

# NFsim is compiled for link-time optimization in a release build
# (NFSIM_ENABLE_LTO). Where it is a static archive (BNGSIM_BUILD_PYTHON), its
# objects can hold only the compiler's intermediate code, so a test that links
# it must be linked with LTO as well. GCC's linker plugin and Apple's and
# Microsoft's linkers do that unasked; Clang with GNU ld does not (GH #1810).
if(TARGET nfsim)
    get_target_property(_bngsim_nfsim_ipo nfsim INTERPROCEDURAL_OPTIMIZATION_RELEASE)
    get_target_property(_bngsim_nfsim_type nfsim TYPE)
    if(_bngsim_nfsim_ipo AND _bngsim_nfsim_type STREQUAL "STATIC_LIBRARY")
        set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
    endif()
endif()

add_executable(test_bngsim test_bngsim.cpp)
# test_concurrent_clone_compile_evaluate (issue #257) spawns std::threads. On
# Apple that needs no extra link, but on glibc/libstdc++ std::thread without
# -pthread builds and then aborts at the first thread creation, so ask CMake for
# the platform's thread library rather than relying on the default.
find_package(Threads REQUIRED)
target_link_libraries(test_bngsim PRIVATE bngsim Threads::Threads)
target_compile_definitions(test_bngsim PRIVATE TEST_DATA_DIR="${TEST_DATA_DIR}")
# test_statement_forms_refused compiles an expression nested to the parser's
# depth limit, which needs more stack than a default thread has (#2453). On
# Linux and macOS it runs on a pthread with a 256 MB stack; on Windows, where
# CI does not build this suite, on the main thread, reserved here at the same.
if(MSVC)
    target_link_options(test_bngsim PRIVATE "/STACK:268435456")
elseif(WIN32)
    target_link_options(test_bngsim PRIVATE "-Wl,--stack,268435456")
endif()
add_test(NAME bngsim_tests COMMAND test_bngsim)

# Validation against run_network reference outputs
add_executable(test_validation test_validation.cpp)
target_link_libraries(test_validation PRIVATE bngsim)
target_compile_definitions(test_validation PRIVATE TEST_DATA_DIR="${TEST_DATA_DIR}")
add_test(NAME bngsim_validation COMMAND test_validation)

# ─── Optimized dense linear solver (GH #84) ─────────────────────────────────
add_executable(test_lapack_dense_linsol test_lapack_dense_linsol.cpp)
target_link_libraries(test_lapack_dense_linsol PRIVATE bngsim)
add_test(NAME lapack_dense_linsol_test COMMAND test_lapack_dense_linsol)

# ─── Dense eigenvalues for the stability certificate (issue #78) ─────────────
add_executable(test_dense_eigenvalues test_dense_eigenvalues.cpp)
target_link_libraries(test_dense_eigenvalues PRIVATE bngsim)
add_test(NAME dense_eigenvalues_test COMMAND test_dense_eigenvalues)

# ─── C API tests (Session 61, NEXT_STEPS P3) ────────────────────────────────
# test_c_api reads its model from argv[1] (a .net path) rather than a
# TEST_DATA_DIR compile define, and exits non-zero if given none. Register it
# with a minimal valid model; it is model-agnostic (the reserved-name and
# error-path cases dominate), so simple_decay.net exercises every branch.
add_executable(test_c_api test_c_api.cpp)
target_link_libraries(test_c_api PRIVATE bngsim)
add_test(NAME c_api_test COMMAND test_c_api "${TEST_DATA_DIR}/simple_decay.net")

# ─── Cold-start seed-count rounding policy (GH #51) ──────────────────────────
# Header-only target: seed_count_rounding.hpp has no link dependencies, so it
# does not pull bngsim's interface include dirs transitively. It still needs
# both src/ (for the header itself) and include/ (seed_count_rounding.hpp
# includes bngsim/platform_compat.hpp, the Windows getpid() shim from GH #150)
# on the search path, or the standalone target fails to compile.
add_executable(test_seed_count_rounding test_seed_count_rounding.cpp)
target_include_directories(test_seed_count_rounding PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/include)
set_target_properties(test_seed_count_rounding PROPERTIES
    CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
add_test(NAME seed_count_rounding_test COMMAND test_seed_count_rounding)

# ─── The crossing record and its pure functions (#1781 phase 3.2, #2049) ────────
# Header-only (src/crossing_record.hpp needs only the standard library), so the
# target links nothing: the functions are tested on records written by hand, apart
# from any engine.
add_executable(test_crossing_record test_crossing_record.cpp)
target_include_directories(test_crossing_record PRIVATE ${CMAKE_SOURCE_DIR}/src)
set_target_properties(test_crossing_record PROPERTIES
    CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
add_test(NAME crossing_record_test COMMAND test_crossing_record)

# ─── The parts of the held engine that need no model (#2428) ────────────────────
# Each is compiled in here: on a shared bngsim their symbols are hidden.
add_executable(test_held_parts test_held_parts.cpp
    ${CMAKE_SOURCE_DIR}/src/held_clock_search.cpp
    ${CMAKE_SOURCE_DIR}/src/held_order.cpp
    ${CMAKE_SOURCE_DIR}/src/held_schedule.cpp
    ${CMAKE_SOURCE_DIR}/src/held_turn_search.cpp
    ${CMAKE_SOURCE_DIR}/src/held_turns.cpp)
target_include_directories(test_held_parts PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/include)
set_target_properties(test_held_parts PROPERTIES
    CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
add_test(NAME held_parts_test COMMAND test_held_parts)

# ─── NFsim library integration test (Phase C.5) ──────────────────────────────
if(BNGSIM_BUILD_NFSIM)
    # NFsim test data: vendored alongside the source
    set(NFSIM_TEST_DATA_DIR "${TEST_DATA_DIR}/nfsim")

    add_executable(test_nfsim_library test_nfsim_library.cpp)
    target_link_libraries(test_nfsim_library PRIVATE nfsim)
    target_compile_definitions(test_nfsim_library PRIVATE
        NFSIM_TEST_DATA_DIR="${NFSIM_TEST_DATA_DIR}"
    )
    # C++17: muParser replaced by ExprTk, no more std::auto_ptr
    set_target_properties(test_nfsim_library PROPERTIES
        CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    add_test(NAME nfsim_library_test COMMAND test_nfsim_library)

    # ─── NfsimSimulator wrapper test (Phase C.5 Step 2) ───────────────────────
    add_executable(test_nfsim_simulator test_nfsim_simulator.cpp)
    target_link_libraries(test_nfsim_simulator PRIVATE bngsim)
    target_compile_definitions(test_nfsim_simulator PRIVATE
        NFSIM_TEST_DATA_DIR="${NFSIM_TEST_DATA_DIR}"
    )
    set_target_properties(test_nfsim_simulator PROPERTIES
        CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    add_test(NAME nfsim_simulator_test COMMAND test_nfsim_simulator)

    add_executable(nfsim_connectivity_diag nfsim_connectivity_diag.cpp)
    target_link_libraries(nfsim_connectivity_diag PRIVATE nfsim)
    set_target_properties(nfsim_connectivity_diag PROPERTIES
        CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
endif()

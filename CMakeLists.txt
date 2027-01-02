cmake_minimum_required(VERSION 3.20)

# Version is sourced exclusively from pyproject.toml (issue #31).
# Parse the literal here so CMake, the C++ extension, and any
# downstream CMake consumer all see the same string without manual
# duplication.
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/pyproject.toml" _bngsim_pyproject)
string(REGEX MATCH "\nversion[ \t]*=[ \t]*\"([0-9]+\\.[0-9]+\\.[0-9]+)\""
       _bngsim_version_match "${_bngsim_pyproject}")
if(NOT _bngsim_version_match)
    message(FATAL_ERROR
        "Could not extract version from pyproject.toml. "
        "Expected a top-level line of the form: version = \"X.Y.Z\"")
endif()
set(BNGSIM_VERSION "${CMAKE_MATCH_1}")
unset(_bngsim_pyproject)
unset(_bngsim_version_match)

project(bngsim VERSION ${BNGSIM_VERSION} LANGUAGES CXX C)

# Build-provenance stamp (issue #125). Capture the source commit at configure
# time so the compiled extension can answer "which source produced me?". This
# is the string half of the stale-binary guard: a separately-built _bngsim_core
# (editable.rebuild=false, #23) can silently lag the source tree and drive false
# correctness verdicts through the bespoke oracles. The Python-side guard in
# bngsim/_build_provenance.py uses mtime as the *verdict*; this commit string is
# the human-readable identity it prints. Best-effort: a build from an exported
# tarball with no .git falls back to "unknown", and a dirty tree is flagged.
set(BNGSIM_BUILD_COMMIT "unknown")
find_package(Git QUIET)
if(Git_FOUND)
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" -C "${CMAKE_CURRENT_SOURCE_DIR}"
                rev-parse --short=12 HEAD
        OUTPUT_VARIABLE _bngsim_git_commit
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE _bngsim_git_rc
        ERROR_QUIET
    )
    if(_bngsim_git_rc EQUAL 0 AND _bngsim_git_commit)
        set(BNGSIM_BUILD_COMMIT "${_bngsim_git_commit}")
        execute_process(
            COMMAND "${GIT_EXECUTABLE}" -C "${CMAKE_CURRENT_SOURCE_DIR}"
                    status --porcelain --untracked-files=no
            OUTPUT_VARIABLE _bngsim_git_dirty
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        if(_bngsim_git_dirty)
            set(BNGSIM_BUILD_COMMIT "${BNGSIM_BUILD_COMMIT}+dirty")
        endif()
        unset(_bngsim_git_dirty)
    endif()
    unset(_bngsim_git_commit)
    unset(_bngsim_git_rc)
endif()
message(STATUS "BNGsim: build commit = ${BNGSIM_BUILD_COMMIT}")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# No floating-point contraction in anything this build compiles: bngsim,
# SUNDIALS (added below with FetchContent, so it inherits this directory's
# options), NFsim, RuleMonkey and the unit tests. A prebuilt dependency (a
# system SUNDIALS under BNGSIM_USE_SYSTEM_SUNDIALS, a system or wheel
# SuiteSparse) keeps whatever its packager chose. GCC contracts by default (-ffp-contract=fast,
# even across statements), so whether `a*b + c` is fused into one rounding
# depends on whether the target has a fused multiply-add, and that is the
# toolchain's default -march, not anything this project chose. ubuntu-26.04's
# GCCs default to -march=x86-64-v3 (--with-arch-64=x86-64-v3), where
# ubuntu-24.04's target plain x86-64: the same source built on the two images
# rounded CVODE's arithmetic differently from the first step on, and every
# result that sits on a knife edge (a step size collapsing at a discontinuity,
# a march sliding along a switch surface, a steady state at its tolerance)
# went the other way. Unfused, a build gives the same bits whichever x86-64
# level its compiler targets, and arm64 (where Clang contracts within an
# expression) rounds the arithmetic as x86-64 does; the platforms' libm can
# still differ in the last place. The generated C (_FP_CONTRACT_OFF in
# _codegen.py, issue #963) and ExprTk (below) were already built this way.
# MSVC does not contract under its default /fp:precise.
add_compile_options(
    "$<$<COMPILE_LANG_AND_ID:C,GNU,Clang,AppleClang>:-ffp-contract=off>"
    "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-ffp-contract=off>")

# Build shared library by default
option(BUILD_SHARED_LIBS "Build shared libraries" ON)
option(BNGSIM_BUILD_TESTS "Build unit tests" ON)
option(BNGSIM_BUILD_PYTHON "Build pybind11 Python bindings" OFF)
option(BNGSIM_ENABLE_KLU "Enable SuiteSparse/KLU sparse Jacobian support when available" ON)
# Opt-in hard failure (GH #209). When ON, a configure that cannot find/verify
# SuiteSparse/KLU is a FATAL_ERROR instead of a silent dense-only fallback —
# so an HPC/CI deployment can never ship a dense-only build unnoticed.
option(BNGSIM_REQUIRE_KLU "Fail the build if SuiteSparse/KLU is not found/usable" OFF)
# Gold-standard self-sufficiency (GH #209): when no system SuiteSparse/KLU is
# found, build a pinned KLU subset from source and bundle it beside the
# extension, so an sdist `pip install` on a box with no SuiteSparse still gets
# the sparse solver instead of failing (REQUIRE_KLU) or degrading to dense.
option(BNGSIM_KLU_AUTOBUILD "Build+bundle a pinned SuiteSparse/KLU subset from source when none is found" ON)

# When building Python bindings, build everything as static libraries so the
# extension module (.so/.dylib) is fully self-contained.
if(BNGSIM_BUILD_PYTHON)
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

# ─── SUNDIALS v7.x ─────────────────────────────────────────────────────────────
# Two modes:
#   1. Managed fetch (default) — FetchContent from the pinned official release
#      archive recorded in third_party/sundials/VENDOR.json
#   2. System SUNDIALS         — uses find_package() for environment-managed
#      builds such as conda-forge
#
# Refresh the pinned managed-fetch metadata only through
# bngsim/scripts/vendor_sundials.py. See bngsim/scripts/SUNDIALS_VENDORING.md.
# Set -DBNGSIM_USE_SYSTEM_SUNDIALS=ON to use a pre-installed SUNDIALS (≥7.0).

option(BNGSIM_USE_SYSTEM_SUNDIALS "Use system-installed SUNDIALS instead of FetchContent" OFF)
set(BNGSIM_SUNDIALS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/sundials")
set(BNGSIM_SUNDIALS_VENDOR_METADATA "${BNGSIM_SUNDIALS_DIR}/VENDOR.json")

set(BNGSIM_LINK_KLU OFF)
set(BNGSIM_KLU_DISABLE_REASON "explicitly disabled")

# ─── Portable SuiteSparse/KLU discovery (GH #209) ─────────────────────────────
# Replaces the old hardcoded `foreach(_prefix /opt/homebrew /usr/local /usr)`
# probe, which ignored CMAKE_PREFIX_PATH/$CONDA_PREFIX/module trees and so left
# every Linux/HPC build silently dense-only (O(N^3) on a sparse Jacobian).
#
# find_path/find_library resolve, in precedence order:
#   1. an explicit -DKLU_INCLUDE_DIR / -DKLU_LIBRARY (already-set cache → no-op),
#   2. -DKLU_LIBRARY_DIR and the *_ROOT / $CONDA_PREFIX env hints,
#   3. CMAKE_PREFIX_PATH (honored natively by find_*),
#   4. the historical system prefixes (brew, vanilla Linux /usr).
# Nothing is FORCE-stomped, so a user-passed prefix always wins. SUNDIALS' KLU
# TPL consumes KLU_INCLUDE_DIR + KLU_LIBRARY_DIR, so we derive the library dir
# from the resolved libklu. Sets BNGSIM_KLU_FOUND ON/OFF.
macro(_bngsim_discover_klu)
    find_path(KLU_INCLUDE_DIR
        NAMES klu.h
        HINTS
            ${KLU_ROOT} ${SUITESPARSE_ROOT}
            $ENV{KLU_ROOT} $ENV{SUITESPARSE_ROOT} $ENV{CONDA_PREFIX}
        PATH_SUFFIXES include include/suitesparse suitesparse
        PATHS /opt/homebrew /usr/local /usr
    )
    find_library(KLU_LIBRARY
        NAMES klu
        HINTS
            ${KLU_LIBRARY_DIR} ${KLU_ROOT} ${SUITESPARSE_ROOT}
            $ENV{KLU_ROOT} $ENV{SUITESPARSE_ROOT} $ENV{CONDA_PREFIX}
        PATH_SUFFIXES lib lib64
        PATHS /opt/homebrew /usr/local /usr
    )
    if(KLU_INCLUDE_DIR AND KLU_LIBRARY)
        # Respect an explicit -DKLU_LIBRARY_DIR; otherwise derive it from the
        # resolved library so the SUNDIALS KLU TPL can locate libklu + friends
        # (amd, colamd, btf, suitesparseconfig live alongside it).
        if(NOT KLU_LIBRARY_DIR)
            get_filename_component(_bngsim_klu_libdir "${KLU_LIBRARY}" DIRECTORY)
            set(KLU_LIBRARY_DIR "${_bngsim_klu_libdir}"
                CACHE PATH "SuiteSparse/KLU library directory")
            unset(_bngsim_klu_libdir)
        endif()
        set(BNGSIM_KLU_FOUND ON)
    else()
        set(BNGSIM_KLU_FOUND OFF)
    endif()
endmacro()

# Shared actionable failure for -DBNGSIM_REQUIRE_KLU=ON (GH #209). Called from
# whichever SUNDIALS branch finds KLU unavailable, so a required-KLU build fails
# fast with a fix-it message instead of degrading to the dense solver.
macro(_bngsim_require_klu_or_die _reason)
    if(BNGSIM_REQUIRE_KLU)
        message(FATAL_ERROR
            "SuiteSparse/KLU is required (-DBNGSIM_REQUIRE_KLU=ON) but was not "
            "found/usable: ${_reason}.\n"
            "Large/genome-scale models route the CVODE Newton solve to the sparse "
            "KLU direct solver; without it the dense fallback factorizes the full "
            "N x N Jacobian at O(N^3) (e.g. ~45 GB / hours for a 75k-species "
            "network). Install SuiteSparse, then re-configure:\n"
            "  - macOS:         brew install suite-sparse\n"
            "  - Debian/Ubuntu: apt-get install libsuitesparse-dev\n"
            "  - RHEL/Fedora:   dnf install suitesparse-devel\n"
            "  - conda:         conda install -c conda-forge suitesparse\n"
            "  - HPC module:    module load suitesparse\n"
            "If the prefix is non-standard, point CMake at it (any one of):\n"
            "  -DCMAKE_PREFIX_PATH=<prefix>   (or export CONDA_PREFIX=<prefix>)\n"
            "  -DKLU_ROOT=<prefix>  /  -DSUITESPARSE_ROOT=<prefix>\n"
            "  -DKLU_INCLUDE_DIR=<dir>  -DKLU_LIBRARY_DIR=<dir>\n"
            "Or drop the requirement: -DBNGSIM_REQUIRE_KLU=OFF (default), or "
            "disable sparse support entirely with -DBNGSIM_ENABLE_KLU=OFF."
        )
    endif()
endmacro()

# Gold-standard fallback (GH #209): build the pinned SuiteSparse/KLU subset from
# source at configure time (ci/build_suitesparse.sh) and bundle the shared libs
# next to the extension, so `pip install` from an sdist gets KLU even with no
# system SuiteSparse — instead of failing (REQUIRE_KLU) or silently degrading to
# the dense O(N^3) solver. Reuses the same recipe as the wheels, but tells it to
# emit relocatable install names (@rpath/$ORIGIN) since no delocate/auditwheel
# runs on an sdist install; the extension gets a matching rpath below.
#
# Gated to non-Windows (Windows ships a wheel; its from-source build needs the
# MSVC generator handling in ci/build_suitesparse.ps1). On any failure this
# leaves BNGSIM_KLU_FOUND OFF so the caller falls through to require-or-die.
# The failure this used to hit in practice was a host with no BLAS, where
# SuiteSparse_config's find_package(BLAS REQUIRED) killed the configure before
# KLU was reached — a hard `pip install` failure on a bare Linux box (GH #178).
# ci/build_suitesparse.sh now skips that probe, so the fallback is genuinely
# self-sufficient rather than self-sufficient-where-a-BLAS-happens-to-exist.
# Where _bngsim_autobuild_klu builds KLU. A KLU that resolves under it, on this
# configure or one before it, is bundled beside the extension (see below).
set(_bngsim_klu_autobuild_prefix "${CMAKE_BINARY_DIR}/_bngsim_klu_autobuild")

macro(_bngsim_autobuild_klu)
    if(WIN32)
        message(STATUS
            "BNGsim: SuiteSparse/KLU auto-build is not supported on Windows — "
            "install the published wheel or SuiteSparse and re-configure.")
    else()
        find_program(BNGSIM_BASH bash)
        find_program(BNGSIM_GIT git)
        if(NOT BNGSIM_BASH OR NOT BNGSIM_GIT)
            message(STATUS
                "BNGsim: SuiteSparse/KLU auto-build needs both bash and git on "
                "PATH; not found — skipping the from-source fallback.")
        else()
            set(_bngsim_klu_prefix "${_bngsim_klu_autobuild_prefix}")
            set(_bngsim_ss_script "${CMAKE_CURRENT_SOURCE_DIR}/ci/build_suitesparse.sh")
            # Relocatable install: @rpath install-names plus an rpath so the KLU
            # dylibs find each other once copied beside the extension.
            set(_bngsim_ss_env "")
            if(APPLE)
                list(APPEND _bngsim_ss_env
                    "SS_INSTALL_NAME_DIR=@rpath" "SS_INSTALL_RPATH=@loader_path")
                if(CMAKE_OSX_DEPLOYMENT_TARGET)
                    list(APPEND _bngsim_ss_env
                        "MACOSX_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET}")
                endif()
            else()
                list(APPEND _bngsim_ss_env "SS_INSTALL_RPATH=$ORIGIN")
            endif()
            message(STATUS
                "BNGsim: SuiteSparse/KLU not found — building the pinned KLU "
                "subset from source into ${_bngsim_klu_prefix} (one-time, ~1-2 min) …")
            execute_process(
                COMMAND ${CMAKE_COMMAND} -E env ${_bngsim_ss_env}
                        ${BNGSIM_BASH} ${_bngsim_ss_script} ${_bngsim_klu_prefix}
                RESULT_VARIABLE _bngsim_ss_rc)
            if(NOT _bngsim_ss_rc EQUAL 0)
                message(STATUS
                    "BNGsim: SuiteSparse/KLU auto-build FAILED (exit ${_bngsim_ss_rc}); "
                    "see the output above. Falling back to system discovery result.")
            else()
                # Re-discover against the freshly built prefix. Clear any cached
                # NOTFOUND from the first probe so find_* actually re-searches.
                unset(KLU_INCLUDE_DIR CACHE)
                unset(KLU_LIBRARY CACHE)
                unset(KLU_LIBRARY_DIR CACHE)
                set(KLU_ROOT "${_bngsim_klu_prefix}")
                _bngsim_discover_klu()
                if(BNGSIM_KLU_FOUND)
                    message(STATUS
                        "BNGsim: built SuiteSparse/KLU from source — "
                        "lib=${KLU_LIBRARY_DIR}")
                else()
                    message(STATUS
                        "BNGsim: SuiteSparse/KLU auto-build installed but KLU is "
                        "still not discoverable under ${_bngsim_klu_prefix}.")
                endif()
            endif()
        endif()
    endif()
endmacro()

# A required-KLU build with sparse support explicitly disabled is contradictory.
if(BNGSIM_REQUIRE_KLU AND NOT BNGSIM_ENABLE_KLU)
    message(FATAL_ERROR
        "-DBNGSIM_REQUIRE_KLU=ON contradicts -DBNGSIM_ENABLE_KLU=OFF: cannot "
        "require KLU while sparse support is disabled. Enable KLU "
        "(-DBNGSIM_ENABLE_KLU=ON, the default) or drop -DBNGSIM_REQUIRE_KLU.")
endif()

if(BNGSIM_USE_SYSTEM_SUNDIALS)
    # Request the KLU linear-solver components as OPTIONAL so the configure does
    # not hard-fail on a system SUNDIALS built without KLU; whether they actually
    # arrived is verified by target existence below (GH #209 Part 5) rather than
    # assumed from BNGSIM_ENABLE_KLU.
    find_package(SUNDIALS 7.0 REQUIRED
        COMPONENTS
            cvodes
            kinsol
            nvecserial
            sunmatrixdense
            sunlinsoldense
        OPTIONAL_COMPONENTS
            sunmatrixsparse
            sunlinsolklu
    )
    message(STATUS "Using system SUNDIALS: ${SUNDIALS_DIR}")

    # include/bngsim/dq_jacobian.hpp forms the dense difference quotient that
    # CVODE forms with no Jacobian, cvLsDenseDQJac, as the vendored release forms
    # it, bit for bit, so that a row whose step crosses a jump can be mended
    # (issue #1002). Against another release the quotient is still a valid one,
    # but need not be that release's own: a run can differ from its own CVODE's
    # in the last digits. No CI leg builds against another release (issue #1335).
    #
    # The check only advises, so it is best-effort: metadata it cannot read skips
    # it with a note instead of failing the configure. Releases compare by
    # major.minor: a patch release of the vendored one (7.2.0 beside 7.2.1) left
    # cvode_ls.c and cvodes_ls.c as they were.
    set(_bngsim_sundials_vendored_tag "")
    set(_bngsim_sundials_tag_error "")
    if(EXISTS "${BNGSIM_SUNDIALS_VENDOR_METADATA}")
        file(READ "${BNGSIM_SUNDIALS_VENDOR_METADATA}" _bngsim_sundials_vendor_json)
        string(JSON _bngsim_sundials_vendored_tag ERROR_VARIABLE _bngsim_sundials_tag_error
            GET "${_bngsim_sundials_vendor_json}" source authoritative_release_tag)
    endif()
    string(REGEX MATCH "[0-9]+\\.[0-9]+" _bngsim_sundials_vendored_mm
        "${_bngsim_sundials_vendored_tag}")
    string(REGEX MATCH "^[0-9]+\\.[0-9]+" _bngsim_sundials_system_mm "${SUNDIALS_VERSION}")
    if(_bngsim_sundials_tag_error OR NOT _bngsim_sundials_vendored_mm)
        message(STATUS "Could not read the vendored SUNDIALS release from "
            "${BNGSIM_SUNDIALS_VENDOR_METADATA}, so the system SUNDIALS is not checked "
            "against it (issue #1335)")
    elseif(NOT _bngsim_sundials_system_mm STREQUAL _bngsim_sundials_vendored_mm)
        if(SUNDIALS_VERSION)
            set(_bngsim_sundials_system_release "${SUNDIALS_VERSION}")
        else()
            set(_bngsim_sundials_system_release "of an unreported release")
        endif()
        message(WARNING
            "System SUNDIALS ${_bngsim_sundials_system_release} is not the vendored "
            "${_bngsim_sundials_vendored_tag}. bngsim's dense difference quotient "
            "(jacobian=\"fd\", or a law the closed form declines) reproduces CVODE "
            "${_bngsim_sundials_vendored_mm}'s. With this release it is still a valid "
            "quotient, but can differ from this CVODE's own in the last digits, and no "
            "CI leg tests the combination (issue #1335).")
    endif()

    # Verify the system SUNDIALS really provides KLU instead of assuming it: a
    # conda-forge/system SUNDIALS can be built without the KLU solver even when
    # SuiteSparse headers are installed on the box.
    if(BNGSIM_ENABLE_KLU)
        if(TARGET SUNDIALS::sunlinsolklu AND TARGET SUNDIALS::sunmatrixsparse)
            set(BNGSIM_LINK_KLU ON)
        else()
            set(BNGSIM_KLU_DISABLE_REASON
                "system SUNDIALS was built without the KLU linear solver")
            _bngsim_require_klu_or_die("${BNGSIM_KLU_DISABLE_REASON}")
        endif()
    endif()
else()
    include(FetchContent)

    if(NOT EXISTS "${BNGSIM_SUNDIALS_VENDOR_METADATA}")
        message(FATAL_ERROR
            "Missing SUNDIALS vendoring metadata: ${BNGSIM_SUNDIALS_VENDOR_METADATA}\n"
            "Refresh the pinned fetch metadata explicitly via\n"
            "  python3 bngsim/scripts/vendor_sundials.py --archive /tmp/sundials-vendor-candidate/<release>.tar.gz\n"
            "See bngsim/scripts/SUNDIALS_VENDORING.md for the supported workflow."
        )
    endif()

    file(READ "${BNGSIM_SUNDIALS_VENDOR_METADATA}" _bngsim_sundials_vendor_json)

    function(_bngsim_sundials_json_get out_var)
        string(JSON _value ERROR_VARIABLE _error GET "${_bngsim_sundials_vendor_json}" ${ARGN})
        if(_error)
            list(JOIN ARGN "." _path)
            message(FATAL_ERROR
                "Malformed SUNDIALS vendoring metadata in ${BNGSIM_SUNDIALS_VENDOR_METADATA}: "
                "could not read ${_path}: ${_error}"
            )
        endif()
        set(${out_var} "${_value}" PARENT_SCOPE)
    endfunction()

    _bngsim_sundials_json_get(BNGSIM_SUNDIALS_RELEASE_TAG source authoritative_release_tag)
    _bngsim_sundials_json_get(BNGSIM_SUNDIALS_SOURCE_URL source authoritative_release_asset_url)
    _bngsim_sundials_json_get(BNGSIM_SUNDIALS_SOURCE_SHA256 files source_archive sha256)
    _bngsim_sundials_json_get(BNGSIM_SUNDIALS_TAG_COMMIT source tag_commit)

    message(STATUS
        "Using pinned SUNDIALS release ${BNGSIM_SUNDIALS_RELEASE_TAG} "
        "(${BNGSIM_SUNDIALS_TAG_COMMIT})"
    )
    # BNGSIM_SUNDIALS_ARCHIVE in the environment names a local copy to read
    # instead (lanl/bngsim#1607); URL_HASH below checks either one.
    include("${BNGSIM_SUNDIALS_DIR}/source_archive.cmake")
    bngsim_sundials_source_url(_bngsim_sundials_url "${BNGSIM_SUNDIALS_SOURCE_URL}")
    message(STATUS "SUNDIALS source archive: ${_bngsim_sundials_url}")

    set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
    set(BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
    set(BUILD_CVODE OFF CACHE BOOL "" FORCE)   # Superseded by CVODES
    set(BUILD_ARKODE OFF CACHE BOOL "" FORCE)
    set(BUILD_IDA OFF CACHE BOOL "" FORCE)
    set(BUILD_IDAS OFF CACHE BOOL "" FORCE)
    set(BUILD_KINSOL ON CACHE BOOL "" FORCE)    # Required for steady-state solver
    set(BUILD_CVODES ON CACHE BOOL "" FORCE)   # Required for forward sensitivities
    set(EXAMPLES_ENABLE_C OFF CACHE BOOL "" FORCE)
    set(EXAMPLES_ENABLE_CXX OFF CACHE BOOL "" FORCE)
    set(SUNDIALS_BUILD_WITH_MONITORING OFF CACHE BOOL "" FORCE)
    set(SUNDIALS_BUILD_WITH_PROFILING OFF CACHE BOOL "" FORCE)

    # SUNDIALS' nested POSIX timer probe can leave timers disabled on the
    # universal macOS Ninja build even when clock_gettime() is available.
    # Seed the cache so sundials_profiler.c stays buildable in our local build.
    if(APPLE)
        set(SUNDIALS_POSIX_TIMERS ON CACHE BOOL "" FORCE)
        set(POSIX_TIMERS_NEED_POSIX_C_SOURCE TRUE CACHE BOOL "" FORCE)
    endif()

    # ── KLU sparse direct solver (SuiteSparse) ──────────────────────────────
    # Enable KLU in the managed SUNDIALS for sparse Jacobian support. Discovery
    # is portable (GH #209): _bngsim_discover_klu honors CMAKE_PREFIX_PATH,
    # $CONDA_PREFIX, KLU_ROOT/SUITESPARSE_ROOT, an explicit
    # -DKLU_INCLUDE_DIR/-DKLU_LIBRARY_DIR, and the historical system prefixes —
    # so brew, vanilla Linux /usr, conda, and HPC module trees all resolve with
    # no CMake edits. SUNDIALS' KLU TPL reads KLU_INCLUDE_DIR + KLU_LIBRARY_DIR
    # (set by the macro from the resolved libklu); nothing is FORCE-stomped.
    if(BNGSIM_ENABLE_KLU)
        _bngsim_discover_klu()
        # A cache from an earlier configure can name a libklu that is gone (the
        # autobuild prefix deleted, a system package removed): find_* does not
        # search again for a cached result. Forget it and search afresh, so a
        # missing autobuild is rebuilt rather than linked against.
        if(BNGSIM_KLU_FOUND AND NOT EXISTS "${KLU_LIBRARY}")
            message(STATUS "BNGsim: cached SuiteSparse/KLU ${KLU_LIBRARY} no longer "
                           "exists — searching again.")
            unset(KLU_INCLUDE_DIR CACHE)
            unset(KLU_LIBRARY CACHE)
            unset(KLU_LIBRARY_DIR CACHE)
            _bngsim_discover_klu()
        endif()
        # No system SuiteSparse? Build the pinned KLU subset from source
        # (self-sufficient sdist installs) before giving up. Sets BNGSIM_KLU_FOUND
        # on success.
        if(NOT BNGSIM_KLU_FOUND AND BNGSIM_KLU_AUTOBUILD)
            _bngsim_autobuild_klu()
        endif()
        # A KLU under the autobuild prefix is bundled beside the extension
        # (install rule + rpath below), whether this configure built it or one
        # before it did: a re-configure finds it through the cache and skips the
        # autobuild, and without the bundle the install cannot load
        # @rpath/libklu. A prefix test, not a regex: the build path is the
        # user's and can hold `+`, `(` or `[`.
        set(BNGSIM_KLU_AUTOBUILT OFF)
        if(BNGSIM_KLU_FOUND)
            cmake_path(IS_PREFIX _bngsim_klu_autobuild_prefix "${KLU_LIBRARY_DIR}" NORMALIZE
                       _bngsim_klu_is_autobuilt)
            if(_bngsim_klu_is_autobuilt AND IS_DIRECTORY "${KLU_LIBRARY_DIR}")
                set(BNGSIM_KLU_AUTOBUILT ON)
                set(BNGSIM_KLU_BUNDLE_DIR "${KLU_LIBRARY_DIR}")
                message(STATUS "BNGsim: bundling the SuiteSparse/KLU built from source "
                               "beside the extension — lib=${KLU_LIBRARY_DIR}")
            endif()
            unset(_bngsim_klu_is_autobuilt)
        endif()
        if(BNGSIM_KLU_FOUND)
            set(ENABLE_KLU ON CACHE BOOL "" FORCE)
            message(STATUS "BNGsim: found SuiteSparse/KLU — "
                           "include=${KLU_INCLUDE_DIR} lib=${KLU_LIBRARY_DIR}")
        else()
            # Fail fast (before downloading/building SUNDIALS) when KLU is
            # required; otherwise warn and continue dense-only.
            _bngsim_require_klu_or_die("not found on any search prefix")
            message(WARNING
                "BNGsim: SuiteSparse/KLU not found — sparse Jacobian support "
                "DISABLED, large models fall back to the dense O(N^3) solver. "
                "Install SuiteSparse (brew/apt/dnf/conda/module) and/or pass "
                "-DCMAKE_PREFIX_PATH / -DKLU_ROOT; pass -DBNGSIM_REQUIRE_KLU=ON "
                "to make this fatal. See GH #209.")
            set(ENABLE_KLU OFF CACHE BOOL "" FORCE)
            set(BNGSIM_KLU_DISABLE_REASON "KLU not found")
        endif()
    else()
        set(ENABLE_KLU OFF CACHE BOOL "" FORCE)
        set(BNGSIM_KLU_DISABLE_REASON "explicitly disabled")
        message(STATUS "BNGsim: sparse Jacobian support explicitly disabled")
    endif()

    # The one local carry in the fetched source (VENDOR.json, local_carries):
    # CVODES's staggered sensitivity corrector, which did not restore a step
    # its RHS refused (lanl/bngsim#1301). A build tree fetched under an older
    # revision of it fetches afresh; checked below, since a
    # FETCHCONTENT_SOURCE_DIR_SUNDIALS override skips the patch step.
    set(_bngsim_carry_marker "BNGSIM LOCAL CARRY (lanl/bngsim#1301, r3)")
    include("${BNGSIM_SUNDIALS_DIR}/discard_stale_fetch.cmake")
    bngsim_discard_stale_sundials_fetch(
        "${FETCHCONTENT_BASE_DIR}" "${CMAKE_BINARY_DIR}" "${_bngsim_carry_marker}"
        "${FETCHCONTENT_SOURCE_DIR_SUNDIALS}" "${FETCHCONTENT_FULLY_DISCONNECTED}")
    FetchContent_Declare(
        sundials
        URL "${_bngsim_sundials_url}"
        URL_HASH "SHA256=${BNGSIM_SUNDIALS_SOURCE_SHA256}"
        DOWNLOAD_EXTRACT_TIMESTAMP FALSE
        PATCH_COMMAND "${CMAKE_COMMAND}" -DSUNDIALS_SOURCE_DIR=<SOURCE_DIR>
                      -P "${BNGSIM_SUNDIALS_DIR}/carry_cvodes_staggered_restore.cmake"
    )
    FetchContent_MakeAvailable(sundials)

    file(READ "${sundials_SOURCE_DIR}/src/cvodes/cvodes.c" _bngsim_cvodes_c)
    string(FIND "${_bngsim_cvodes_c}" "${_bngsim_carry_marker}" _bngsim_carry_at)
    unset(_bngsim_cvodes_c)
    if(_bngsim_carry_at EQUAL -1)
        message(FATAL_ERROR
            "The SUNDIALS source at ${sundials_SOURCE_DIR} lacks the current "
            "lanl/bngsim#1301 carry, which forward-sensitivity runs need to be right. "
            "A FETCHCONTENT_SOURCE_DIR_SUNDIALS copy: apply it to a pristine "
            "src/cvodes/cvodes.c with\n"
            "  cmake -DSUNDIALS_SOURCE_DIR=${sundials_SOURCE_DIR} -P "
            "${BNGSIM_SUNDIALS_DIR}/carry_cvodes_staggered_restore.cmake\n"
            "A build tree configured with FETCHCONTENT_FULLY_DISCONNECTED=ON: configure "
            "it once with that OFF, so the stale fetch is replaced.")
    endif()
    set(BNGSIM_SUNDIALS_CARRIES_1301 ON)
    # The fetched source's private CVODES headers, which
    # src/cvodes_roundoff_steps.c reads its count of t + h == t steps through
    # (issue #1837). A system SUNDIALS installs none.
    set(BNGSIM_SUNDIALS_PRIVATE_INCLUDE_DIRS
        "${sundials_SOURCE_DIR}/src/cvodes" "${sundials_SOURCE_DIR}/src/sundials")

    if(ENABLE_KLU)
        set(BNGSIM_LINK_KLU ON)
    endif()

    unset(_bngsim_sundials_vendor_json)
    unset(_bngsim_sundials_url)
endif()

# ─── ExprTk (vendored header-only) ────────────────────────────────────────────
# ExprTk is a single header file vendored in third_party/exprtk/.
# Builds must stay reproducible and must not silently mutate the source tree.
# Refreshes belong in bngsim/scripts/vendor_exprtk.py, which also updates the
# vendoring metadata and upstream guardrails alongside exprtk.hpp.
#
# This block, and the bngsim::expression target below, run BEFORE
# add_subdirectory(third_party/nfsim) and add_subdirectory(third_party/rulemonkey)
# on purpose: both vendored engines probe `if(TARGET bngsim::expression)` to
# reuse the host's ExprTk evaluator / BNG-compat layer instead of compiling a
# duplicate copy of exprtk.hpp + bngsim::ExprTkEvaluator. RuleMonkey links the
# evaluator directly (its evaluator IS bngsim::ExprTkEvaluator); NFsim's
# mu::Parser shim links bngsim::expression so it can forward to the host's
# single mratio() + reserved-symbol-remap source. See issues #39 and #49.
set(BNGSIM_EXPRTK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/exprtk")
set(BNGSIM_EXPRTK_HEADER "${CMAKE_CURRENT_SOURCE_DIR}/third_party/exprtk/exprtk.hpp")
set(BNGSIM_EXPRTK_VENDOR_METADATA "${BNGSIM_EXPRTK_DIR}/VENDOR.json")

# Every translation unit that compiles ExprTk is built without floating-point
# contraction (issue #963). A state switch's residual `(lhs)-(rhs)` and its
# condition `lhs > rhs` are two expressions, and the residual's sign stands for
# the condition only if both round lhs and rhs alike. Clang contracts within an
# expression by default, and where the target has a fused multiply-add (arm64)
# it fused ExprTk's one-expression node for `(x*y)-(z*w)`: `(Aobs^2)-(thr^2)`
# read +5.75e-17 with A on thr, the rounding error of thr*thr, while the
# condition compared the two rounded squares and read false. A run sat on that
# surface until its timeout. GCC in a GNU dialect contracts even across
# statements. Unfused, the difference of two doubles is 0 exactly when they are
# equal, so the residual is 0 on the surface and positive only past it, as on
# x86-64, where nothing is fused.
#
# The option goes on each target that compiles exprtk.hpp, not on
# bngsim_expression alone: ExprTk is header-only, so every such target emits
# its own copy of the node templates, and the linker keeps one. With it on
# bngsim_expression only, NFsim's copy (its mu::Parser shim includes
# exprtk.hpp) was the one kept, and the residual still read 5.75e-17. The
# option is for GCC and Clang; MSVC is left at its defaults. The directory-wide
# add_compile_options after project() now gives every target the same flag;
# this one stays on the ExprTk targets so their copies keep it whatever the
# directory's options become.
set(BNGSIM_EXPRTK_COMPILE_OPTIONS $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-ffp-contract=off>)

if(NOT EXISTS "${BNGSIM_EXPRTK_HEADER}")
    message(FATAL_ERROR
        "Missing vendored ExprTk header: ${BNGSIM_EXPRTK_HEADER}\n"
        "Restore third_party/exprtk from the repository, or refresh it explicitly via\n"
        "  python3 bngsim/scripts/vendor_exprtk.py --exprtk-repo /tmp/exprtk-vendor-candidate\n"
        "See bngsim/scripts/EXPRTK_VENDORING.md for the supported vendoring workflow."
    )
endif()

if(NOT EXISTS "${BNGSIM_EXPRTK_VENDOR_METADATA}")
    message(FATAL_ERROR
        "Missing ExprTk vendoring metadata: ${BNGSIM_EXPRTK_VENDOR_METADATA}\n"
        "Refresh third_party/exprtk through bngsim/scripts/vendor_exprtk.py so exprtk.hpp\n"
        "and VENDOR.json stay pinned together."
    )
endif()

# ─── bngsim::expression — ExprTk evaluator as a standalone target ─────────────
# src/expression.cpp (bngsim::ExprTkEvaluator) is built as its own static
# target rather than as a plain entry in BNGSIM_SOURCES, so the vendored
# RuleMonkey can detect and link it via `if(TARGET bngsim::expression)` —
# guaranteeing exactly one compiled copy of the bngsim:: expression symbols
# and one exprtk.hpp per binary (the alternative is a duplicate-symbol / ODR
# hazard across two static archives). Must be declared before
# add_subdirectory(third_party/rulemonkey). See issue #39.
add_library(bngsim_expression STATIC src/expression.cpp)
add_library(bngsim::expression ALIAS bngsim_expression)
target_include_directories(bngsim_expression
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/exprtk)
target_compile_features(bngsim_expression PUBLIC cxx_std_17)
set_target_properties(bngsim_expression PROPERTIES POSITION_INDEPENDENT_CODE ON)
# -Wall -Wextra (issue #583) are informational, not -Werror: they put what the
# compiler sees in src/ into every build log. Not -Wmissing-field-initializers:
# src/ initializes option and state structs as `T x{a, b}` on purpose, leaving
# the trailing members to their default member initializers, which is all eight
# of its findings when this was added. bngsim and _bngsim_core take them too.
set(BNGSIM_WARNING_OPTIONS -Wall -Wextra -Wno-missing-field-initializers)
# ExprTk-heavy translation units can exceed MSVC's default section limit.
target_compile_options(bngsim_expression PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:/bigobj>
    ${BNGSIM_EXPRTK_COMPILE_OPTIONS}
    "$<$<NOT:$<CXX_COMPILER_ID:MSVC>>:${BNGSIM_WARNING_OPTIONS}>"
)

# ─── NFsim (vendored static library) ───────────────────────────────────────────
# Declared after bngsim::expression so the vendored NFsim object target can link
# it (below) and the mu::Parser ExprTk shim can #include <bngsim/expr_compat.hpp>
# to forward to the host's single mratio() + reserved-symbol-remap source. See
# issue #49.
option(BNGSIM_BUILD_NFSIM "Build vendored NFsim as a static library for in-process simulation" ON)

if(BNGSIM_BUILD_NFSIM)
    # NFsim source is vendored in third_party/nfsim/src/ — no external path needed
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/nfsim/src/NFcore/NFcore.hh")
        message(STATUS "Building vendored NFsim from: third_party/nfsim/src/")
        # The vendored export intentionally omits muParser, so NFsim must use
        # the ExprTk-backed compatibility parser path on every configure.
        # Upstream NFsim now exposes BUILD_LIBRARY / BUILD_EXECUTABLE toggles;
        # force the embedded-library configuration here rather than carrying a
        # local fork of NFsim's top-level build logic.
        set(NFSIM_BUILD_LIBRARY ON CACHE BOOL "" FORCE)
        set(NFSIM_BUILD_EXECUTABLE OFF CACHE BOOL "" FORCE)
        set(NFSIM_USE_EXPRTK ON CACHE BOOL "" FORCE)
        # Upstream NFsim builds its targets with release LTO where the
        # toolchain supports it (NFSIM_ENABLE_LTO, default ON since upstream's
        # Aug 2026 performance work; in the vendored copy since the refresh to
        # 9b00d42). Keep it on: an embedded run fires reactions about a tenth
        # faster with it (GH #1810). pybind11 links the extension module with
        # LTO in a release build already, and nothing in this build contracts
        # floating-point arithmetic (-ffp-contract=off above; MSVC does not
        # contract), so inlining across NFsim's files has no multiply-add to
        # fuse (on macOS arm64 every corpus model and NFsim fixture gives the
        # same output at the same seed with it on as off). Pin it, so that
        # a refresh's seed-for-seed check (GH #519) compares NFsim built the
        # same way before and after.
        #
        # Only in a release build that leaves LTO on, though. NFsim's
        # directory sets CMAKE_BUILD_TYPE to Release, so its targets' release
        # LTO would apply under every single-config build type, and the
        # sanitizer jobs build RelWithDebInfo with
        # CMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF to keep the runner's memory
        # in bounds. A multi-config generator applies it to Release alone.
        get_property(_bngsim_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
        string(TOUPPER "${CMAKE_BUILD_TYPE}" _bngsim_build_type)
        if(DEFINED CMAKE_INTERPROCEDURAL_OPTIMIZATION AND
                NOT CMAKE_INTERPROCEDURAL_OPTIMIZATION)
            set(_bngsim_nfsim_lto OFF)
        elseif(_bngsim_multi_config OR _bngsim_build_type STREQUAL "RELEASE")
            set(_bngsim_nfsim_lto ON)
        else()
            set(_bngsim_nfsim_lto OFF)
        endif()
        set(NFSIM_ENABLE_LTO ${_bngsim_nfsim_lto} CACHE BOOL "" FORCE)
        add_subdirectory(third_party/nfsim)

        # The vendored NFsim mu::Parser ExprTk shim (third_party/nfsim/src/
        # NFfunction/nfsim_funcparser.h) forwards to the host's single source of
        # the BNG-compat primitives — mratio() and the reserved-symbol remap —
        # via #include <bngsim/expr_compat.hpp> instead of carrying a hand-ported
        # copy (issue #49). Link bngsim::expression into the vendored NFsim
        # targets so:
        #   * its PUBLIC include/ usage requirement reaches the NFsim object
        #     compiles (so the shim's #include resolves), and
        #   * the final link records the dependency and orders
        #     libbngsim_expression after the NFsim objects.
        # expression.cpp is compiled exactly once (in the bngsim_expression
        # target); NFsim only *links* that archive, it does not recompile the
        # evaluator, so there is no duplicate-symbol / ODR hazard. This mirrors
        # the RuleMonkey handoff (issue #39), which links bngsim::expression for
        # the analogous reason.
        if(NOT TARGET bngsim::expression)
            message(FATAL_ERROR
                "bngsim::expression must be declared before add_subdirectory(third_party/nfsim) "
                "so the vendored NFsim mu::Parser shim can forward to the host BNG-compat "
                "primitives instead of carrying a hand-ported copy (issue #49).")
        endif()
        # GH #126: the vendored NFsim tree no longer carries its own byte-identical
        # src/NFfunction/exprtk/exprtk.hpp (pruned from the vendor export). The
        # mu::Parser shim includes the host's bngsim/exprtk_as_written.hpp, whose
        # `#include "exprtk.hpp"` resolves against the single host snapshot in
        # third_party/exprtk. The vendored NFsim CMakeLists still
        # appends its (now-absent) src/NFfunction/exprtk to the include path — a
        # harmless dead -I, mirroring the long-standing pruned-muParser pattern — so
        # we supply the real header directory on the NFsim targets here rather than
        # carry a redirect inside the vendored tree (keeps the carry queue empty of
        # this cleanup). bngsim::expression exposes third_party/exprtk only PRIVATEly,
        # so linking it does not propagate the dir; add it explicitly.
        if(TARGET NFsim_objects)
            target_link_libraries(NFsim_objects PRIVATE bngsim::expression)
            target_include_directories(NFsim_objects PRIVATE ${BNGSIM_EXPRTK_DIR})
            # ExprTk-heavy NFsim TUs (e.g. NFfunction/localFunction.cpp) exceed
            # MSVC's default COFF section limit; /bigobj raises it. GH #150.
            # Mirrors the same flag on bngsim_expression and bngsim below. And
            # ExprTk is compiled unfused here too, or this target's copy of its
            # templates can be the one linked (issue #963; see
            # BNGSIM_EXPRTK_COMPILE_OPTIONS).
            target_compile_options(NFsim_objects PRIVATE
                $<$<CXX_COMPILER_ID:MSVC>:/bigobj>
                ${BNGSIM_EXPRTK_COMPILE_OPTIONS})
        endif()
        if(TARGET nfsim)
            target_link_libraries(nfsim PUBLIC bngsim::expression)
            target_include_directories(nfsim PUBLIC ${BNGSIM_EXPRTK_DIR})
        endif()
    else()
        message(WARNING "Vendored NFsim source not found at third_party/nfsim/src/, "
                        "disabling BNGSIM_BUILD_NFSIM")
        set(BNGSIM_BUILD_NFSIM OFF)
    endif()
endif()

# ─── RuleMonkey (vendored static library) ─────────────────────────────────────
option(BNGSIM_BUILD_RULEMONKEY "Build vendored RuleMonkey for in-process nf_exact/rm simulation" ON)

if(BNGSIM_BUILD_RULEMONKEY)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/rulemonkey/include/rulemonkey/simulator.hpp")
        message(STATUS "Building vendored RuleMonkey from: third_party/rulemonkey/")
        set(RULEMONKEY_BUILD_CLI OFF CACHE BOOL "" FORCE)
        set(RULEMONKEY_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(RULEMONKEY_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(RULEMONKEY_INSTALL OFF CACHE BOOL "" FORCE)
        if(NOT TARGET bngsim::expression)
            message(FATAL_ERROR
                "bngsim::expression must be declared before add_subdirectory(third_party/rulemonkey) "
                "so vendored RuleMonkey reuses the host ExprTk evaluator instead of compiling "
                "a duplicate copy.")
        endif()
        add_subdirectory(third_party/rulemonkey)
        get_target_property(_bngsim_rulemonkey_link_libraries rulemonkey LINK_LIBRARIES)
        if(NOT _bngsim_rulemonkey_link_libraries)
            set(_bngsim_rulemonkey_link_libraries "")
        endif()
        list(FIND _bngsim_rulemonkey_link_libraries bngsim::expression _bngsim_rulemonkey_expr_index)
        if(_bngsim_rulemonkey_expr_index EQUAL -1)
            message(FATAL_ERROR
                "Vendored RuleMonkey must link bngsim::expression inside BNGsim. "
                "The upstream RuleMonkey CMake handoff changed and would reintroduce duplicate "
                "ExprTkEvaluator symbols. Refresh the vendoring guardrails before proceeding.")
        endif()
        unset(_bngsim_rulemonkey_expr_index)
        unset(_bngsim_rulemonkey_link_libraries)
        set_target_properties(rulemonkey PROPERTIES POSITION_INDEPENDENT_CODE ON)
        # MSVC's <cmath> hides POSIX math constants (M_PI, M_E, ...) unless
        # _USE_MATH_DEFINES is set before <cmath> is pulled in. The vendored
        # RuleMonkey source also defines this defensively at the top of
        # expr_eval.cpp; we apply it as a target-wide compile definition so
        # any future vendored TU using <cmath> + M_PI / M_E stays portable
        # on MSVC. No-op on POSIX toolchains (Clang/GCC/Apple).
        target_compile_definitions(rulemonkey PRIVATE _USE_MATH_DEFINES)
    else()
        message(WARNING "Vendored RuleMonkey source not found at third_party/rulemonkey/, "
                        "disabling BNGSIM_BUILD_RULEMONKEY")
        set(BNGSIM_BUILD_RULEMONKEY OFF)
    endif()
endif()

# ─── MIR (vendored in-process micro-JIT for the codegen RHS, GH #78) ──────────
# Prototype backend. When ON, the code-generated ODE RHS can be JIT-compiled
# in-process with c2mir + MIR_gen (~1-2 ms) instead of shelling out to
# `cc -O3` + dlopen (~80 ms-seconds). Default OFF: the cc-subprocess + dlopen
# codegen backend and the ExprTk fallback are unchanged when MIR is disabled.
option(BNGSIM_ENABLE_MIR "Build the vendored MIR micro-JIT backend for the codegen RHS (GH #78, prototype)" OFF)

# Issue #1215: the address space, in MB, each MIR context reserves for its code
# (MIR_CODE_RESERVE_SIZE). third_party/mir/README.md.bngsim says why 32.
#
# Declared and checked outside the MIR block, so that it is read on every
# configure: scripts/rebuild_editable.py passes it every time (GH #459), and a
# value passed but never read draws CMake's "not used by the project" warning
# on every build without MIR.
set(BNGSIM_MIR_CODE_RESERVE_MB "32" CACHE STRING
    "Address space in MB each MIR context reserves for its code (issue #1215; 0 = none, at most 2048)")
if(NOT BNGSIM_MIR_CODE_RESERVE_MB MATCHES "^[0-9]+$")
    message(FATAL_ERROR "BNGSIM_MIR_CODE_RESERVE_MB must be a whole number of MB, "
                        "not '${BNGSIM_MIR_CODE_RESERVE_MB}'")
endif()
# x86-64's ±2 GB is the farthest any MIR target's direct branches reach, so a
# larger reservation keeps no more code in reach. And math(EXPR) is 64-bit:
# from 2^43 MB up it wraps the byte count to a negative or zero size, which MIR
# would quietly turn into no reservation at all.
if(BNGSIM_MIR_CODE_RESERVE_MB GREATER 2048)
    message(FATAL_ERROR "BNGSIM_MIR_CODE_RESERVE_MB must be at most 2048 MB, "
                        "not '${BNGSIM_MIR_CODE_RESERVE_MB}'")
endif()

if(BNGSIM_ENABLE_MIR)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/mir/c2mir/c2mir.c")
        message(STATUS "Building vendored MIR micro-JIT from: third_party/mir/")
        # Three translation units; each #includes the host target backend under
        # a target-macro guard, so only the host arch's files are read. Compiled
        # as C (gnu11 — MIR uses GNU extensions). Warnings silenced: third-party.
        add_library(bngsim_mir STATIC
            third_party/mir/mir.c
            third_party/mir/mir-gen.c
            third_party/mir/c2mir/c2mir.c
        )
        set_target_properties(bngsim_mir PROPERTIES
            C_STANDARD 11
            C_EXTENSIONS ON
            POSITION_INDEPENDENT_CODE ON
        )
        # Consumers (bngsim's MirJit shim) include "mir-gen.h" and "c2mir.h".
        target_include_directories(bngsim_mir PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third_party/mir>
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third_party/mir/c2mir>
        )
        # MIR needs the dynamic-loader lib (dlsym for external resolve) and, on
        # platforms where libm is a separate library, libm. On Apple libm is
        # part of libSystem (always linked), so an explicit -lm is redundant —
        # and because libm also arrives transitively (SUNDIALS), the redundant
        # entry trips a benign `ld: warning: ignoring duplicate libraries: -lm`.
        # On Windows (MSVC, GH #3) there is no separate libm — the math runtime
        # lives in the C runtime — and CMAKE_DL_LIBS is empty (no libdl; the MIR
        # import table is a static libm/libc table, not dlsym). So link libm only
        # on the Unix-y platforms where it is a real, separate archive.
        # C2MIR_PARALLEL is intentionally left undefined → single-threaded gen,
        # no pthread dependency.
        target_link_libraries(bngsim_mir PUBLIC ${CMAKE_DL_LIBS})
        if(NOT APPLE AND NOT WIN32)
            target_link_libraries(bngsim_mir PUBLIC m)
        endif()
        target_compile_options(bngsim_mir PRIVATE
            $<$<C_COMPILER_ID:GNU,Clang,AppleClang>:-w>
            $<$<C_COMPILER_ID:MSVC>:/w>
        )
        # Issue #1215: the size of MIR's code reservation, from
        # BNGSIM_MIR_CODE_RESERVE_MB (declared and checked above); Windows and
        # 32-bit hosts keep MIR's own 0. PUBLIC because MirJit's code allocator
        # tells the reservation from the rest of MIR's mappings by its size.
        if(NOT WIN32 AND CMAKE_SIZEOF_VOID_P EQUAL 8)
            math(EXPR BNGSIM_MIR_CODE_RESERVE_BYTES "${BNGSIM_MIR_CODE_RESERVE_MB} * 1024 * 1024")
            message(STATUS "MIR code reservation: ${BNGSIM_MIR_CODE_RESERVE_MB} MB per context")
        else()
            set(BNGSIM_MIR_CODE_RESERVE_BYTES 0)
        endif()
        target_compile_definitions(bngsim_mir PUBLIC
            MIR_CODE_RESERVE_SIZE=${BNGSIM_MIR_CODE_RESERVE_BYTES})
    else()
        message(WARNING "Vendored MIR source not found at third_party/mir/, "
                        "disabling BNGSIM_ENABLE_MIR")
        set(BNGSIM_ENABLE_MIR OFF)
    endif()
endif()

# ─── Library target ────────────────────────────────────────────────────────────
# When building Python bindings, build bngsim as a static library so the
# extension module is self-contained (no separate libbngsim.dylib needed).
if(BNGSIM_BUILD_PYTHON)
    set(BUILD_SHARED_LIBS OFF)
endif()

# NB: src/expression.cpp is built as the separate bngsim::expression target
# (declared above, before the RuleMonkey subdirectory) and linked in below.
set(BNGSIM_SOURCES
    src/model.cpp
    src/model_dual.cpp
    src/model_builder.cpp
    src/net_file_loader.cpp
    src/bng2_operators.cpp
    src/table_function.cpp
    src/cvode_simulator.cpp
    src/held_engine.cpp
    src/held_start.cpp
    src/held_first_flows.cpp
    src/held_flags.cpp
    src/held_batch.cpp
    src/held_clock.cpp
    src/held_clock_search.cpp
    src/held_guard.cpp
    src/held_columns_batch.cpp
    src/held_event_columns.cpp
    src/held_event_jump.cpp
    src/held_tied_fires.cpp
    src/held_order.cpp
    src/held_as_written.cpp
    src/held_schedule.cpp
    src/held_turn_search.cpp
    src/held_turns.cpp
    src/held_settle.cpp
    src/held_normal.cpp
    src/held_comparisons.cpp
    src/held_slid_triggers.cpp
    src/held_slides.cpp
    src/held_classify.cpp
    src/held_surfaces.cpp
    src/held_column_jump.cpp
    src/held_followers.cpp
    src/held_replay.cpp
    src/held_roots.cpp
    src/held_run.cpp
    src/held_ends.cpp
    src/held_march.cpp
    src/held_integrator.cpp
    src/held_columns.cpp
    src/held_screen.cpp
    src/held_host.cpp
    src/held_timers.cpp
    src/held_events.cpp
    src/held_firing.cpp
    src/held_size_jumps.cpp
    src/held_strict_twins.cpp
    src/held_crossing_sides.cpp
    src/held_repeat_guard.cpp
    src/held_resting_reads.cpp
    src/held_pending_events.cpp
    src/held_triggers.cpp
    src/held_event_start.cpp
    src/held_columns_host.cpp
    src/held_hypot_corner.cpp
    src/value_difference.cpp
    src/smooth_term.cpp
    src/ssa_simulator.cpp
    src/result.cpp
    src/bngsim_api.cpp
    src/steady_state.cpp
    src/newton_guard.cpp
    src/dense_eigenvalues.cpp
    src/lapack_dense_linsol.cpp
    src/mir_jit_cache.cpp
)

# CVODES' count of the steps too small to move its clock (issue #1837), read
# through the fetched source's private header. Only that one file sees it.
if(BNGSIM_SUNDIALS_PRIVATE_INCLUDE_DIRS)
    list(APPEND BNGSIM_SOURCES src/cvodes_roundoff_steps.c src/cvodes_order_one.c)
    set_source_files_properties(src/cvodes_roundoff_steps.c src/cvodes_order_one.c PROPERTIES
        INCLUDE_DIRECTORIES "${BNGSIM_SUNDIALS_PRIVATE_INCLUDE_DIRS}")
endif()

# Conditionally add NFsim simulator wrapper
if(BNGSIM_BUILD_NFSIM)
    list(APPEND BNGSIM_SOURCES src/nfsim_simulator.cpp)
endif()

# Conditionally add RuleMonkey simulator wrapper
if(BNGSIM_BUILD_RULEMONKEY)
    list(APPEND BNGSIM_SOURCES src/rulemonkey_simulator.cpp)
endif()

# ─── Optimized dense linear solver (GH #84) ──────────────────────────────────
# A custom SUNLinearSolver (src/lapack_dense_linsol.cpp) factors large, dense
# Jacobians with a blocked BLAS dgetrf while keeping SUNDIALS' built-in
# triangular back-solve. macOS links the Accelerate framework (always present,
# no new dependency); other platforms link a system LAPACK (e.g. OpenBLAS). The
# source always compiles — when no backend is found it falls back to the
# built-in dense LU at runtime — so the build succeeds everywhere. We resolve
# the library here and link it (with the BNGSIM_HAS_LAPACK_DENSE define) after
# the target is declared, mirroring the KLU conditional-link pattern.
option(BNGSIM_ENABLE_LAPACK_DENSE
       "Enable the optimized BLAS dgetrf dense linear solver (GH #84)" ON)
set(BNGSIM_LAPACK_DENSE OFF)
set(BNGSIM_LAPACK_DENSE_LIBS "")
set(BNGSIM_LAPACK_DENSE_BACKEND "")
if(BNGSIM_ENABLE_LAPACK_DENSE)
    if(APPLE)
        find_library(BNGSIM_ACCELERATE_FRAMEWORK Accelerate)
        if(BNGSIM_ACCELERATE_FRAMEWORK)
            set(BNGSIM_LAPACK_DENSE ON)
            set(BNGSIM_LAPACK_DENSE_LIBS "${BNGSIM_ACCELERATE_FRAMEWORK}")
            set(BNGSIM_LAPACK_DENSE_BACKEND "Accelerate")
        endif()
    else()
        # This solver calls the Fortran dgetrf_ symbol directly, so its integer
        # type must match the selected LAPACK library. Probe the selected
        # library and compile the solver for the detected ABI: 32-bit integers
        # for LP64 LAPACK, 64-bit integers for ILP64 LAPACK.
        if(NOT DEFINED BLA_SIZEOF_INTEGER)
            set(BLA_SIZEOF_INTEGER ANY)
        endif()
        find_package(LAPACK QUIET)
        if(LAPACK_FOUND)
            if(CMAKE_CROSSCOMPILING)
                message(STATUS "BNGsim: optimized dense solver DISABLED "
                               "(cannot verify LAPACK integer ABI while cross-compiling)")
            else()
                include(CheckCSourceRuns)
                set(_bngsim_saved_required_libs "${CMAKE_REQUIRED_LIBRARIES}")
                set(CMAKE_REQUIRED_LIBRARIES ${LAPACK_LIBRARIES})
                check_c_source_runs([=[
extern void dgetrf_(const int *m, const int *n, double *a, const int *lda, int *ipiv,
                    int *info);

int main(void) {
    int n = 2;
    int lda = 2;
    int info = -999;
    int ipiv[2] = {0, 0};
    double a[4] = {0.0, 1.0, 2.0, 3.0};
    dgetrf_(&n, &n, a, &lda, ipiv, &info);
    if (info != 0) return 1;
    if (ipiv[0] != 2) return 2;
    if (ipiv[1] != 2) return 3;
    return 0;
}
]=] BNGSIM_LAPACK_DGETRF_INT32_RUNS)
                check_c_source_runs([=[
#include <stdint.h>

extern void dgetrf_(const int64_t *m, const int64_t *n, double *a, const int64_t *lda,
                    int64_t *ipiv, int64_t *info);

int main(void) {
    int64_t n = 2;
    int64_t lda = 2;
    int64_t info = -999;
    int64_t ipiv[2] = {0, 0};
    double a[4] = {0.0, 1.0, 2.0, 3.0};
    dgetrf_(&n, &n, a, &lda, ipiv, &info);
    if (info != 0) return 1;
    if (ipiv[0] != 2) return 2;
    if (ipiv[1] != 2) return 3;
    return 0;
}
]=] BNGSIM_LAPACK_DGETRF_INT64_RUNS)
                set(CMAKE_REQUIRED_LIBRARIES "${_bngsim_saved_required_libs}")
                unset(_bngsim_saved_required_libs)
                if(BNGSIM_LAPACK_DGETRF_INT32_RUNS)
                    set(BNGSIM_LAPACK_DENSE ON)
                    set(BNGSIM_LAPACK_DENSE_LIBS "${LAPACK_LIBRARIES}")
                    set(BNGSIM_LAPACK_DENSE_BACKEND "system LAPACK (32-bit integer ABI)")
                elseif(BNGSIM_LAPACK_DGETRF_INT64_RUNS)
                    set(BNGSIM_LAPACK_DENSE ON)
                    set(BNGSIM_LAPACK_DENSE_LIBS "${LAPACK_LIBRARIES}")
                    set(BNGSIM_LAPACK_DENSE_BACKEND "system LAPACK (64-bit integer ABI)")
                    set(BNGSIM_LAPACK_DENSE_INT64 ON)
                else()
                    message(STATUS "BNGsim: optimized dense solver DISABLED "
                                   "(LAPACK dgetrf_ did not pass either integer ABI check)")
                endif()
            endif()
        endif()
    endif()
endif()

add_library(bngsim ${BNGSIM_SOURCES})

# ExprTk-heavy translation units can exceed MSVC's default section limit.
# BNGSIM_WARNING_OPTIONS: see bngsim_expression above.
target_compile_options(bngsim PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:/bigobj>
    "$<$<NOT:$<CXX_COMPILER_ID:MSVC>>:${BNGSIM_WARNING_OPTIONS}>"
)

target_include_directories(bngsim
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/exprtk
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

# NFsim simulator needs NFsim headers. SYSTEM, so the -Wall -Wextra above report
# src/nfsim_simulator.cpp and not the vendored headers it includes; without it,
# NFsim's own unused parameters were all 19 warnings of a default build.
if(BNGSIM_BUILD_NFSIM)
    target_include_directories(bngsim SYSTEM PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/nfsim/src
    )
    target_compile_definitions(bngsim PUBLIC BNGSIM_HAS_NFSIM=1)
endif()

if(BNGSIM_BUILD_RULEMONKEY)
    target_compile_definitions(bngsim PUBLIC BNGSIM_HAS_RULEMONKEY=1)
endif()

# Whether CVODES carries the lanl/bngsim#1301 fix (the fetched source always
# does). A system SUNDIALS does not: a sensitivity run there can step past a
# refused state uncorrected, and is refused only where an output falls in it.
if(BNGSIM_SUNDIALS_CARRIES_1301)
    target_compile_definitions(bngsim PRIVATE BNGSIM_SUNDIALS_CARRIES_1301=1)
else()
    message(WARNING
        "System SUNDIALS lacks the lanl/bngsim#1301 fix to CVODES's staggered "
        "sensitivity corrector: a forward-sensitivity run whose RHS refuses a state "
        "can come back wrong. Use the fetched SUNDIALS for sensitivity work.")
endif()

# Whether a run counts the steps CVODE takes where t + h == t, and says so
# (issue #1837): the fetched SUNDIALS only, whose private header holds the count.
if(BNGSIM_SUNDIALS_PRIVATE_INCLUDE_DIRS)
    target_compile_definitions(bngsim PRIVATE BNGSIM_SUNDIALS_COUNTS_ROUNDOFF_STEPS=1)
else()
    message(WARNING
        "System SUNDIALS installs no private CVODES header, so a run counts none of "
        "the steps CVODE takes where t + h == t (lanl/bngsim#1837): such a run "
        "returns with no RoundoffStepWarning, and solver_stats['n_roundoff_steps'] "
        "reads 0. Use the fetched SUNDIALS to be told of them.")
endif()

# MIR micro-JIT backend (GH #78). Linked PRIVATE — the JIT is an internal
# implementation detail of the codegen RHS path; MIR's headers do not leak into
# bngsim's public ABI (mir_jit.hpp guards all MIR includes behind BNGSIM_HAS_MIR).
if(BNGSIM_ENABLE_MIR)
    target_link_libraries(bngsim PRIVATE bngsim_mir)
    target_compile_definitions(bngsim PRIVATE BNGSIM_HAS_MIR=1)
endif()

target_link_libraries(bngsim
    PUBLIC
        bngsim::expression
        SUNDIALS::cvodes
        SUNDIALS::kinsol
        SUNDIALS::nvecserial
        SUNDIALS::sunmatrixdense
        SUNDIALS::sunlinsoldense
)

# KLU sparse solver: link conditionally.
# SUNDIALS FetchContent creates alias targets SUNDIALS::sunlinsolklu when
# ENABLE_KLU is ON. We check ENABLE_KLU (which we set and SUNDIALS reads)
# as the authoritative signal.
if(BNGSIM_LINK_KLU)
    target_link_libraries(bngsim PUBLIC
        SUNDIALS::sunmatrixsparse
        SUNDIALS::sunlinsolklu
    )
    target_compile_definitions(bngsim PUBLIC BNGSIM_HAS_KLU=1)
    if(BNGSIM_USE_SYSTEM_SUNDIALS)
        message(STATUS "BNGsim: sparse Jacobian support ENABLED (system KLU)")
    else()
        message(STATUS "BNGsim: sparse Jacobian support ENABLED (KLU)")
    endif()
else()
    message(STATUS "BNGsim: sparse Jacobian support DISABLED (${BNGSIM_KLU_DISABLE_REASON})")
endif()

# Optimized dense linear solver (GH #84): link the resolved BLAS backend and
# define BNGSIM_HAS_LAPACK_DENSE. Absent (no Accelerate / no system LAPACK), the
# custom solver source still compiles but lapack_dense_available() returns false
# and make_dense_linear_solver() always returns the solver on the built-in GETRF.
if(BNGSIM_LAPACK_DENSE)
    target_link_libraries(bngsim PUBLIC ${BNGSIM_LAPACK_DENSE_LIBS})
    target_compile_definitions(bngsim PUBLIC BNGSIM_HAS_LAPACK_DENSE=1)
    if(BNGSIM_LAPACK_DENSE_INT64)
        target_compile_definitions(bngsim PUBLIC BNGSIM_LAPACK_DENSE_INT64=1)
    endif()
    message(STATUS "BNGsim: optimized dense solver ENABLED (${BNGSIM_LAPACK_DENSE_BACKEND})")
elseif(BNGSIM_ENABLE_LAPACK_DENSE)
    message(STATUS "BNGsim: optimized dense solver DISABLED (no BLAS/LAPACK found) — built-in dense LU")
else()
    message(STATUS "BNGsim: optimized dense solver explicitly disabled — built-in dense LU")
endif()

# Link against libnfsim when NFsim is enabled
if(BNGSIM_BUILD_NFSIM)
    target_link_libraries(bngsim PRIVATE nfsim)
endif()

# Link against RuleMonkey when enabled
if(BNGSIM_BUILD_RULEMONKEY)
    target_link_libraries(bngsim PRIVATE RuleMonkey::rulemonkey)
endif()

set_target_properties(bngsim PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
    OUTPUT_NAME bngsim
)

# ─── Tests ─────────────────────────────────────────────────────────────────────
if(BNGSIM_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# ─── Python bindings ────────────────────────────────────────────────────────────
if(BNGSIM_BUILD_PYTHON)
    # Pin pybind11_DIR to the interpreter this configure targets, falling back to
    # the runtime-Python candidates that keep the editable rebuild path working
    # after its build-isolation venv is gone (#23, #229, #288). The ordering is
    # the whole substance of that module; it is documented there.
    include("${CMAKE_CURRENT_LIST_DIR}/cmake/BngsimResolvePybind11.cmake")
    bngsim_resolve_pybind11_dir()

    set(PYBIND11_FINDPYTHON ON)
    find_package(pybind11 CONFIG REQUIRED)
    message(STATUS "BNGsim: pybind11 ${pybind11_VERSION} (${pybind11_DIR})")

    pybind11_add_module(_bngsim_core MODULE src/_bngsim_core.cpp)
    target_link_libraries(_bngsim_core PRIVATE bngsim)
    target_include_directories(_bngsim_core PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    # Stamp the version into the extension via a compile define, so the
    # C++ side never holds its own literal copy (issue #31). The build commit
    # (issue #125) is stamped the same way so the loaded binary can report the
    # source it was built from — the identity half of the stale-binary guard.
    # pybind11's version joins them for the same reason one layer out (issue
    # #288): which pybind11 compiled a given extension was previously recorded
    # nowhere at all, in the wheel or anywhere else, which is what made building
    # against the wrong one silent.
    target_compile_definitions(_bngsim_core PRIVATE
        BNGSIM_VERSION_STR="${PROJECT_VERSION}"
        BNGSIM_BUILD_COMMIT_STR="${BNGSIM_BUILD_COMMIT}"
        BNGSIM_PYBIND11_VERSION_STR="${pybind11_VERSION}"
    )
    # The MIR define is PRIVATE on the bngsim static lib, so it does not reach this
    # pybind TU; without it mir_jit.hpp compiles to the inert stub and any direct
    # MirJit use here (GH #149 SSA propensity-JIT binding) throws. The MIR symbols
    # already link in transitively via the static bngsim lib; this only flips the
    # header to the real implementation. (No-op when MIR is OFF.)
    # Whether a run counts its steps where t + h == t, for capabilities() (issue #1929).
    if(BNGSIM_SUNDIALS_PRIVATE_INCLUDE_DIRS)
        target_compile_definitions(_bngsim_core PRIVATE BNGSIM_SUNDIALS_COUNTS_ROUNDOFF_STEPS=1)
    endif()
    if(BNGSIM_ENABLE_MIR)
        target_compile_definitions(_bngsim_core PRIVATE BNGSIM_HAS_MIR=1)
        # Bring in MIR's PUBLIC include dirs (c2mir.h / mir-gen.h) so the header's
        # MIR includes resolve in this TU; symbols already arrive via bngsim.
        target_link_libraries(_bngsim_core PRIVATE bngsim_mir)
    endif()
    # The single pybind binding TU registers the whole API and can exceed
    # MSVC's default COFF section limit; /bigobj raises it. GH #150.
    target_compile_options(_bngsim_core PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/bigobj>
        "$<$<NOT:$<CXX_COMPILER_ID:MSVC>>:${BNGSIM_WARNING_OPTIONS}>")

    # When building for Python, link bngsim statically into the extension
    # so the .so/.dylib is self-contained (no separate libbngsim needed).
    set_target_properties(bngsim PROPERTIES POSITION_INDEPENDENT_CODE ON)

    # scikit-build-core handles install destination.
    # wheel.install-dir = "bngsim" in pyproject.toml, so DESTINATION "."
    # puts the .so at bngsim/_bngsim_core.so (inside the Python package).
    install(TARGETS _bngsim_core DESTINATION .)

    # When KLU was built from source (no system SuiteSparse — the sdist
    # fallback), delocate/auditwheel does not run, so bundle the shared libs
    # ourselves: copy them into bngsim/.dylibs and point the extension's rpath
    # there. The libs already carry @rpath/$ORIGIN install-names + an rpath to
    # find each other (ci/build_suitesparse.sh, SS_INSTALL_* env). No-op on the
    # wheel path, where system KLU is discovered and the repair tool bundles it.
    if(BNGSIM_KLU_AUTOBUILT)
        # Copy the whole KLU shared-lib set (SuiteSparse ships each as a
        # real file + a SONAME symlink + an unversioned dev symlink). We match
        # every dylib/so, not just the SONAME the extension references: matching
        # only the SONAME would select the *symlink* while excluding its real
        # target, leaving a dangling link the wheel writer drops. The writer
        # dereferences the symlinks into copies, so the bundle carries a few
        # redundant copies — acceptable for this no-system-SuiteSparse fallback.
        install(DIRECTORY "${BNGSIM_KLU_BUNDLE_DIR}/" DESTINATION .dylibs
                FILES_MATCHING PATTERN "*.dylib" PATTERN "*.so*")
        if(APPLE)
            set_property(TARGET _bngsim_core APPEND PROPERTY
                INSTALL_RPATH "@loader_path/.dylibs")
        else()
            set_property(TARGET _bngsim_core APPEND PROPERTY
                INSTALL_RPATH "$ORIGIN/.dylibs")
        endif()
    endif()
endif()

# ─── Install (C++ library — standalone builds only) ───────────────────────
# When building Python bindings, bngsim is statically linked into the
# extension module. No need to install the library or headers into the wheel.
if(NOT BNGSIM_BUILD_PYTHON)
install(TARGETS bngsim bngsim_expression
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
)
install(DIRECTORY include/bngsim DESTINATION include)
endif()

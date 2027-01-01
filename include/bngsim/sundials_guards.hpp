// bngsim/include/bngsim/sundials_guards.hpp — RAII wrappers for SUNDIALS resources
//
// Eliminates manual cleanup blocks in cvode_simulator.cpp and steady_state.cpp.
// Each guard owns a single SUNDIALS resource and frees it in its destructor.
// Non-copyable, movable. All guards are safe to destroy when holding nullptr.
//
// Used by the CVODE and steady-state solvers to keep cleanup exception-safe.

#pragma once

#include "bngsim/platform_compat.hpp"
#include "bngsim/utf8.hpp"

#include <cvodes/cvodes.h>
#include <kinsol/kinsol.h>
#include <nvector/nvector_serial.h>
#include <sundials/sundials_context.h>
#include <sundials/sundials_errors.h>
#include <sundials/sundials_logger.h>
#include <sunlinsol/sunlinsol_dense.h>
#include <sunmatrix/sunmatrix_dense.h>

#include <cstdlib> // std::getenv
#include <cstring> // std::strcmp
#include <memory>
#include <string>
#include <utility> // std::exchange
#include <vector>

namespace bngsim {

// ─── SUNContext ──────────────────────────────────────────────────────────────

// Whether the caller has said where SUNDIALS' warnings go (issue #1680):
// SUNLOGGER_WARNING_FILENAME set and not empty, which is how SUNDIALS reads it
// when it makes a context's logger. Where it is set, bngsim does not move the
// warnings: not to standard error when a context is made, and not to the null
// device where a run drops them itself (the restarts of a root model, KINSOL).
inline bool caller_routes_sundials_warnings() {
    const char *own = std::getenv("SUNLOGGER_WARNING_FILENAME");
    return own != nullptr && *own != '\0';
}

// Send a context's warnings to the null device, unless the caller has said where
// they go. For a run that restarts CVODE at its model's switches and events. Its steps
// can be so short that t + h rounds to t, which draws a warning on a run that is right:
// the first ones of a run that starts late, and with switches="live" the first ones
// after every restart.
inline void drop_sundials_warnings(SUNContext ctx) {
    SUNLogger logger = nullptr;
    if (!caller_routes_sundials_warnings() && SUNContext_GetLogger(ctx, &logger) == SUN_SUCCESS &&
        logger != nullptr)
        SUNLogger_SetWarningFilename(logger, null_device);
}

// Whether the caller asked for everything SUNDIALS says: BNGSIM_LOG_SPENT_BATCHES
// set to anything but "" or "0". bngsim then drops neither CVODE's "mxstep
// steps taken" line, which it resumes from (issue #1124, item 13), nor the
// [ERROR] line of an attempt that jacobian="auto" may retry (issue #2276).
inline bool caller_keeps_all_sundials_errors() {
    const char *keep = std::getenv("BNGSIM_LOG_SPENT_BATCHES");
    return keep != nullptr && *keep != '\0' && std::strcmp(keep, "0") != 0;
}

struct SunContextGuard {
    SUNContext ctx = nullptr;
    // What SUNContext_Create returned where it made no context, for the
    // message sun_context_failure builds.
    SUNErrCode create_error = SUN_SUCCESS;

    SunContextGuard() {
        create_error = SUNContext_Create(SUN_COMM_NULL, &ctx);
        if (create_error != SUN_SUCCESS) {
            ctx = nullptr;
            return;
        }
        // SUNDIALS' default logger writes its warnings to the process's
        // standard output (issue #1680). A run that is right can draw one:
        // A -> 0 at k = 1e9 from t = 1e6 put eleven "[WARNING] ... t + h = t
        // on the next step" lines into the stdout of the script that called
        // it, past sys.stdout, so into whatever that script prints or pipes.
        // They go to standard error here, where SUNDIALS already sends its
        // errors (#447 kept those). SUNLOGGER_WARNING_FILENAME, which SUNDIALS
        // reads when it creates the logger, is the caller's own choice of
        // where they go and is left as set: "stdout" puts them back, the null
        // device drops them. Every context bngsim makes is made here, so the
        // time course, the steady-state march and KINSOL all follow. The runs
        // that drop a context's warnings (register_roots, the steady-state
        // march's roots, KINSOL) do so after this, and only where the caller
        // has not set the variable either.
        if (!caller_routes_sundials_warnings()) {
            SUNLogger logger = nullptr;
            if (SUNContext_GetLogger(ctx, &logger) == SUN_SUCCESS && logger != nullptr)
                SUNLogger_SetWarningFilename(logger, "stderr");
        }
    }
    ~SunContextGuard() {
        if (ctx)
            SUNContext_Free(&ctx);
    }

    explicit operator bool() const { return ctx != nullptr; }
    operator SUNContext() const { return ctx; }

    SunContextGuard(const SunContextGuard &) = delete;
    SunContextGuard &operator=(const SunContextGuard &) = delete;
    SunContextGuard(SunContextGuard &&o) noexcept
        : ctx(std::exchange(o.ctx, nullptr)),
          create_error(std::exchange(o.create_error, SUN_SUCCESS)) {}
    SunContextGuard &operator=(SunContextGuard &&o) noexcept {
        if (this != &o) {
            if (ctx)
                SUNContext_Free(&ctx);
            ctx = std::exchange(o.ctx, nullptr);
            create_error = std::exchange(o.create_error, SUN_SUCCESS);
        }
        return *this;
    }
};

// The message for a context SunContextGuard could not make, *where* naming the
// solver ("" for a time course). SUNDIALS opens the file each
// SUNLOGGER_*_FILENAME names when it makes a context's logger; where it cannot
// (a directory that does not exist) it makes no context (SUN_ERR_FILE_OPEN), so
// every run and every solve fails here. "SUNContext_Create failed" alone gave
// no hint of the variable: the message names those set.
inline std::string sun_context_failure(const SunContextGuard &guard, const char *where) {
    std::string message = std::string("SUNContext_Create failed") + where;
    if (guard.create_error == SUN_SUCCESS)
        return message;
    message += std::string(": ") + SUNGetErrMsg(guard.create_error);
    if (guard.create_error == SUN_ERR_FILE_OPEN) {
        std::string named;
        for (const char *variable : {"SUNLOGGER_ERROR_FILENAME", "SUNLOGGER_WARNING_FILENAME",
                                     "SUNLOGGER_INFO_FILENAME", "SUNLOGGER_DEBUG_FILENAME"}) {
            const char *value = std::getenv(variable);
            if (value != nullptr && *value != '\0')
                named +=
                    std::string(named.empty() ? "" : ", ") + variable + "=" + shown_as_utf8(value);
        }
        message += ". SUNDIALS opens the log files named by " + named +
                   " when it makes a solver context, and could not open one: name a file "
                   "that can be created, or stdout, stderr or the null device, or unset "
                   "the variable";
    }
    return message;
}

// ─── N_Vector ────────────────────────────────────────────────────────────────

struct NVectorGuard {
    N_Vector v = nullptr;

    NVectorGuard() = default;
    explicit NVectorGuard(N_Vector nv) : v(nv) {}
    ~NVectorGuard() {
        if (v)
            N_VDestroy(v);
    }

    explicit operator bool() const { return v != nullptr; }
    operator N_Vector() const { return v; }
    double *data() { return N_VGetArrayPointer(v); }
    const double *data() const { return N_VGetArrayPointer(v); }

    NVectorGuard(const NVectorGuard &) = delete;
    NVectorGuard &operator=(const NVectorGuard &) = delete;
    NVectorGuard(NVectorGuard &&o) noexcept : v(std::exchange(o.v, nullptr)) {}
    NVectorGuard &operator=(NVectorGuard &&o) noexcept {
        if (this != &o) {
            if (v)
                N_VDestroy(v);
            v = std::exchange(o.v, nullptr);
        }
        return *this;
    }
};

// ─── N_Vector array (from N_VCloneVectorArray) ──────────────────────────────

struct NVectorArrayGuard {
    N_Vector *arr = nullptr;
    int count = 0;

    NVectorArrayGuard() = default;
    NVectorArrayGuard(N_Vector *a, int n) : arr(a), count(n) {}
    ~NVectorArrayGuard() {
        if (arr)
            N_VDestroyVectorArray(arr, count);
    }

    explicit operator bool() const { return arr != nullptr; }
    N_Vector operator[](int i) const { return arr[i]; }

    NVectorArrayGuard(const NVectorArrayGuard &) = delete;
    NVectorArrayGuard &operator=(const NVectorArrayGuard &) = delete;
    NVectorArrayGuard(NVectorArrayGuard &&o) noexcept
        : arr(std::exchange(o.arr, nullptr)), count(std::exchange(o.count, 0)) {}
    NVectorArrayGuard &operator=(NVectorArrayGuard &&o) noexcept {
        if (this != &o) {
            if (arr)
                N_VDestroyVectorArray(arr, count);
            arr = std::exchange(o.arr, nullptr);
            count = std::exchange(o.count, 0);
        }
        return *this;
    }
};

// ─── CVODE memory ────────────────────────────────────────────────────────────

struct CvodeMemGuard {
    void *mem = nullptr;
    // What *mem* points into without owning (its nonlinear solvers): freed after it.
    std::vector<std::shared_ptr<void>> kept;

    CvodeMemGuard() = default;
    explicit CvodeMemGuard(void *m) : mem(m) {}
    ~CvodeMemGuard() {
        if (mem)
            CVodeFree(&mem);
    }

    explicit operator bool() const { return mem != nullptr; }
    operator void *() const { return mem; }

    CvodeMemGuard(const CvodeMemGuard &) = delete;
    CvodeMemGuard &operator=(const CvodeMemGuard &) = delete;
    CvodeMemGuard(CvodeMemGuard &&o) noexcept
        : mem(std::exchange(o.mem, nullptr)), kept(std::move(o.kept)) {}
    CvodeMemGuard &operator=(CvodeMemGuard &&o) noexcept {
        if (this != &o) {
            if (mem)
                CVodeFree(&mem);
            mem = std::exchange(o.mem, nullptr);
            kept = std::move(o.kept);
        }
        return *this;
    }
};

// ─── KINSOL memory ───────────────────────────────────────────────────────────

struct KinsolMemGuard {
    void *mem = nullptr;

    KinsolMemGuard() = default;
    explicit KinsolMemGuard(void *m) : mem(m) {}
    ~KinsolMemGuard() {
        if (mem)
            KINFree(&mem);
    }

    explicit operator bool() const { return mem != nullptr; }
    operator void *() const { return mem; }

    KinsolMemGuard(const KinsolMemGuard &) = delete;
    KinsolMemGuard &operator=(const KinsolMemGuard &) = delete;
    KinsolMemGuard(KinsolMemGuard &&o) noexcept : mem(std::exchange(o.mem, nullptr)) {}
    KinsolMemGuard &operator=(KinsolMemGuard &&o) noexcept {
        if (this != &o) {
            if (mem)
                KINFree(&mem);
            mem = std::exchange(o.mem, nullptr);
        }
        return *this;
    }
};

// ─── SUNMatrix ───────────────────────────────────────────────────────────────

struct SUNMatrixGuard {
    SUNMatrix mat = nullptr;

    SUNMatrixGuard() = default;
    explicit SUNMatrixGuard(SUNMatrix m) : mat(m) {}
    ~SUNMatrixGuard() {
        if (mat)
            SUNMatDestroy(mat);
    }

    explicit operator bool() const { return mat != nullptr; }
    operator SUNMatrix() const { return mat; }

    SUNMatrixGuard(const SUNMatrixGuard &) = delete;
    SUNMatrixGuard &operator=(const SUNMatrixGuard &) = delete;
    SUNMatrixGuard(SUNMatrixGuard &&o) noexcept : mat(std::exchange(o.mat, nullptr)) {}
    SUNMatrixGuard &operator=(SUNMatrixGuard &&o) noexcept {
        if (this != &o) {
            if (mat)
                SUNMatDestroy(mat);
            mat = std::exchange(o.mat, nullptr);
        }
        return *this;
    }
};

// ─── SUNLinearSolver ─────────────────────────────────────────────────────────

struct SUNLinSolGuard {
    SUNLinearSolver ls = nullptr;

    SUNLinSolGuard() = default;
    explicit SUNLinSolGuard(SUNLinearSolver s) : ls(s) {}
    ~SUNLinSolGuard() {
        if (ls)
            SUNLinSolFree(ls);
    }

    explicit operator bool() const { return ls != nullptr; }
    operator SUNLinearSolver() const { return ls; }

    SUNLinSolGuard(const SUNLinSolGuard &) = delete;
    SUNLinSolGuard &operator=(const SUNLinSolGuard &) = delete;
    SUNLinSolGuard(SUNLinSolGuard &&o) noexcept : ls(std::exchange(o.ls, nullptr)) {}
    SUNLinSolGuard &operator=(SUNLinSolGuard &&o) noexcept {
        if (this != &o) {
            if (ls)
                SUNLinSolFree(ls);
            ls = std::exchange(o.ls, nullptr);
        }
        return *this;
    }
};

} // namespace bngsim

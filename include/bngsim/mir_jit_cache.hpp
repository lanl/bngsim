// bngsim/include/bngsim/mir_jit_cache.hpp — one MIR build of a source per process
//
// Issue #2190. A cc build of a model is cached on disk, so every later
// simulator of the model loads the library the first one built. A MIR build was
// not kept anywhere: each CvodeSimulator, steady-state solve and SSA run made
// its own MirJit, so run_batch, parameter_scan and repeated steady_state()
// calls compiled the same source again for every row, point and call.
// MirJitCache::get hands every caller of one source the same compiled module.
//
// - Keyed by the source and the opt level asked for (MirJit::kAuto picks the
//   level from the source, so the pair names the code exactly; the MIR version
//   and the JIT prelude are fixed for a build, and the cache is in memory only).
// - Shared ownership: a module lives as long as any caller holds the pointer get
//   returned, whatever the cache does meanwhile. Its code is never written once
//   it is compiled, and the generated functions keep no state of their own, so
//   any number of threads may call it at once.
// - Bounded: besides the modules callers hold, the cache keeps the modules no
//   caller holds, most recently used first, while what they hold comes to no
//   more than BNGSIM_MIR_CACHE_MB megabytes (kDefaultBudgetMB unless set): the
//   MIR context's heap (MirJit::heap_bytes) and its code's address space
//   (MirJit::mapped_bytes, MIR's reservation included), which a cap on the
//   address space counts. The most recently used one stays whatever its size
//   until another source compiles, so a batch that makes a simulator per row
//   compiles once even for a model bigger than the budget. The rest are freed
//   when another becomes unused, and before another compiles. 0 turns the cache
//   off: each caller compiles a module of its own and frees it with the caller,
//   as before #2190.
// - Thread-safe: callers of one source wait for the one compile (run_batch with
//   num_processors > 1); callers of different sources compile in parallel. A
//   compile that fails is not kept: its waiters get its exception, or try it
//   themselves where it ran out of memory.
// - A compile that runs out of memory or address space (MirOutOfMemory,
//   issue #1215) frees every module no caller holds and is tried once more.
// - fork: the child keeps the compiled modules (its own copy of their code) and
//   forgets compiles that other threads of the parent had under way.

#pragma once

#include "bngsim/mir_jit.hpp"

#include <cstddef>
#include <memory>
#include <string>

namespace bngsim {

class MirJitCache {
  public:
    /// The budget, in megabytes (MiB), for modules no caller holds when
    /// BNGSIM_MIR_CACHE_MB is unset or is not a number of at least 0.
    static constexpr double kDefaultBudgetMB = 256.0;

    /// The module MirJit(c_source, opt_level) would make, compiled once for
    /// every caller of the same source. Throws what MirJit throws.
    static std::shared_ptr<const MirJit> get(const std::string &c_source,
                                             int opt_level = MirJit::kAuto);

    /// BNGSIM_MIR_CACHE_MB in bytes, read on every call, so a change applies
    /// from the next lookup or release. 0 means the cache is off.
    static std::size_t budget_bytes();

    struct Info {
        long long hits = 0;           // get() calls answered without a compile
        long long compiles = 0;       // MIR compiles the process has started (any MirJit)
        std::size_t modules = 0;      // compiled modules in the cache
        std::size_t unused = 0;       // ... of which no caller holds
        std::size_t unused_bytes = 0; // ... and what those hold (heap, code, source)
        std::size_t budget_bytes = 0;
    };
    static Info info();

    /// Free every module no caller holds; returns how many. Modules in use
    /// stay, and stay shared.
    static std::size_t clear();
};

} // namespace bngsim

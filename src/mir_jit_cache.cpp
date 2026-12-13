// bngsim/src/mir_jit_cache.cpp — one MIR build of a source per process
//
// Issue #2190; see include/bngsim/mir_jit_cache.hpp for what the cache keeps
// and for how long.
//
// The cache holds each module through an Entry, and hands callers a "lease": a
// shared_ptr to the module whose deleter (LeaseEnd) holds the Entry. Every
// caller of one module shares one lease, so the lease expires when the last
// caller lets go, and LeaseEnd then marks the module unused and frees the
// unused modules past the budget. An Entry the cache has let go of lives on in
// the lease, so a module in use is never freed under its callers.
//
// The registry's lock is never held while MIR compiles or while a module is
// freed (MIR_finish of a large model's context takes a while), so it is held
// only for a few lookups and pointer updates.

#include "bngsim/mir_jit_cache.hpp"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <limits>
#include <locale>
#include <mutex>
#include <new>
#include <sstream>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <pthread.h>
#endif

namespace bngsim {
namespace {

struct Entry {
    std::size_t hash = 0;
    int opt_level = MirJit::kAuto;
    std::string source;
    std::shared_ptr<const MirJit> module; // null while it compiles
    std::exception_ptr failure;           // why the compile failed, unless it ran out
    std::size_t bytes = 0;                // the module's heap and code, and the source
    std::weak_ptr<const MirJit> lease;    // what callers hold
    std::uint64_t last_used = 0;
    bool in_map = true; // false once the cache has let go of it
};

using EntryPtr = std::shared_ptr<Entry>;
using Map = std::unordered_multimap<std::size_t, EntryPtr>;

struct Registry {
    std::mutex mu;
    // Replaced, not destroyed, in a forked child (see after_fork_in_child).
    std::condition_variable *compiled = new std::condition_variable;
    Map entries;
    std::uint64_t tick = 0;
    long long hits = 0;
};

// Never destroyed: a lease can outlive static destruction (a simulator Python
// frees at exit), and its LeaseEnd takes the lock.
Registry *g_registry = nullptr;

// True on a thread while it holds the registry's lock. A lease whose control
// block cannot be allocated calls its LeaseEnd right away, on the thread that
// holds the lock; LeaseEnd must not take it again there.
thread_local bool t_holding_lock = false;

struct Locked {
    std::unique_lock<std::mutex> lock;
    explicit Locked(Registry &r) : lock(r.mu) { t_holding_lock = true; }
    ~Locked() { t_holding_lock = false; }
    Locked(const Locked &) = delete;
    Locked &operator=(const Locked &) = delete;
};

#ifndef _WIN32
void before_fork() {
    g_registry->mu.lock();
    t_holding_lock = true;
}
void after_fork_in_parent() {
    t_holding_lock = false;
    g_registry->mu.unlock();
}
// The child has only the thread that forked. A compile another thread had
// under way never finishes here, so its entry goes; whoever waited for it in
// the parent is not here either, and a condition variable they waited on can
// block a notify, so the child gets a new one (the old one is leaked).
void after_fork_in_child() {
    Registry &r = *g_registry;
    r.compiled = new std::condition_variable;
    for (auto it = r.entries.begin(); it != r.entries.end();) {
        if (it->second->module == nullptr) {
            it->second->in_map = false;
            it = r.entries.erase(it);
        } else {
            ++it;
        }
    }
    t_holding_lock = false;
    r.mu.unlock();
}
#endif

Registry &registry() {
    static Registry *const made = [] {
        g_registry = new Registry;
#ifndef _WIN32
        pthread_atfork(before_fork, after_fork_in_parent, after_fork_in_child);
#endif
        return g_registry;
    }();
    return *made;
}

// Made as the library loads, on the one thread loading it. Made first on a
// thread while another forked, it would be half made in the child for good,
// and the child's first lookup would wait for it (issue #2319).
[[maybe_unused]] Registry &registry_at_load = registry();

bool unused(const Entry &e) { return e.module != nullptr && e.lease.expired(); }

// Take out of the map, into `freed` (which the caller lets go of once it has
// dropped the lock), the unused entries past the most recently used ones whose
// heap comes to no more than `budget`; with keep_newest, the most recently used
// one stays whatever its size.
void evict_unused(Registry &r, std::size_t budget, bool keep_newest, std::vector<EntryPtr> &freed) {
    std::vector<Map::iterator> idle;
    for (auto it = r.entries.begin(); it != r.entries.end(); ++it) {
        if (unused(*it->second))
            idle.push_back(it);
    }
    std::sort(idle.begin(), idle.end(), [](const Map::iterator &a, const Map::iterator &b) {
        return a->second->last_used > b->second->last_used;
    });
    std::size_t kept = 0;
    std::size_t i = 0;
    for (; i < idle.size(); ++i) {
        const std::size_t bytes = idle[i]->second->bytes;
        if (!(keep_newest && i == 0) && bytes > budget - std::min(kept, budget))
            break;
        kept += bytes;
    }
    if (i == idle.size())
        return;
    freed.reserve(freed.size() + idle.size() - i);
    for (; i < idle.size(); ++i) {
        idle[i]->second->in_map = false;
        freed.push_back(std::move(idle[i]->second));
        r.entries.erase(idle[i]);
    }
}

void erase_entry(Registry &r, const EntryPtr &e) {
    auto range = r.entries.equal_range(e->hash);
    for (auto it = range.first; it != range.second; ++it) {
        if (it->second == e) {
            e->in_map = false;
            r.entries.erase(it);
            return;
        }
    }
}

// The deleter of a lease: the last caller of a module has let go of it.
struct LeaseEnd {
    EntryPtr entry;
    void operator()(const MirJit *) noexcept {
        EntryPtr e = std::move(entry);
        if (t_holding_lock)
            return; // the lease was never handed out (see t_holding_lock)
        std::vector<EntryPtr> freed;
        try {
            const std::size_t budget = MirJitCache::budget_bytes();
            Registry &r = registry();
            Locked locked(r);
            // A caller may have taken a new lease since this one expired.
            if (e->in_map && e->lease.expired()) {
                e->last_used = ++r.tick;
                evict_unused(r, budget, budget > 0, freed);
            }
        } catch (...) {
            // Out of memory for the list of what to free: keep it all.
        }
        // freed, then e: the last reference to a module finishes its context
        // here, with the lock released.
    }
};

// Called with the lock held, on an entry whose module is compiled.
std::shared_ptr<const MirJit> lease_of(const EntryPtr &e) {
    std::shared_ptr<const MirJit> held = e->lease.lock();
    if (held == nullptr) {
        held = std::shared_ptr<const MirJit>(e->module.get(), LeaseEnd{e});
        e->lease = held;
    }
    return held;
}

// A compile that runs out of memory or address space is tried again once the
// modules no caller holds are freed, if there were any: each holds its MIR
// context's heap and its code's address space (issue #1215).
std::shared_ptr<const MirJit> compile_with_room(Registry &r, const std::string &c_source,
                                                int opt_level) {
    std::exception_ptr ran_out;
    try {
        return std::make_shared<const MirJit>(c_source, opt_level);
    } catch (const MirOutOfMemory &) {
        ran_out = std::current_exception();
    } catch (const std::bad_alloc &) {
        ran_out = std::current_exception();
    }
    std::vector<EntryPtr> freed;
    try {
        Locked locked(r);
        evict_unused(r, 0, false, freed);
    } catch (...) {
        std::rethrow_exception(ran_out);
    }
    if (freed.empty())
        std::rethrow_exception(ran_out);
    freed.clear(); // finishes their contexts, unless a LeaseEnd under way holds one
    return std::make_shared<const MirJit>(c_source, opt_level);
}

// A number of megabytes, at least 0, read in the C locale; anything else (or
// nothing) is `fallback`.
double parse_megabytes(const char *raw, double fallback) {
    if (raw == nullptr)
        return fallback;
    std::istringstream in{std::string(raw)};
    in.imbue(std::locale::classic());
    double mb = 0.0;
    in >> mb;
    if (in.fail() || !std::isfinite(mb) || mb < 0.0)
        return fallback;
    in >> std::ws;
    return in.eof() ? mb : fallback;
}

} // namespace

std::size_t MirJitCache::budget_bytes() {
    const double mb = parse_megabytes(std::getenv("BNGSIM_MIR_CACHE_MB"), kDefaultBudgetMB);
    const double bytes = std::ceil(mb * 1024.0 * 1024.0);
    if (bytes >= static_cast<double>(std::numeric_limits<std::size_t>::max()))
        return std::numeric_limits<std::size_t>::max();
    return static_cast<std::size_t>(bytes);
}

std::shared_ptr<const MirJit> MirJitCache::get(const std::string &c_source, int opt_level) {
    const std::size_t budget = budget_bytes();
    if (budget == 0) {
        clear(); // what the cache kept before it was turned off
        return std::make_shared<const MirJit>(c_source, opt_level);
    }

    Registry &r = registry();
    const std::size_t hash = std::hash<std::string>{}(c_source);
    EntryPtr mine;
    std::vector<EntryPtr> freed;
    {
        Locked locked(r);
        for (;;) {
            EntryPtr found;
            auto range = r.entries.equal_range(hash);
            for (auto it = range.first; it != range.second; ++it) {
                if (it->second->opt_level == opt_level && it->second->source == c_source) {
                    found = it->second;
                    break;
                }
            }
            if (found == nullptr)
                break;
            // Another thread may be compiling it: wait for that compile.
            while (found->module == nullptr && found->failure == nullptr && found->in_map)
                r.compiled->wait(locked.lock);
            if (found->module != nullptr) {
                ++r.hits;
                found->last_used = ++r.tick;
                return lease_of(found);
            }
            // A source MIR refuses is refused for each waiter at once, not
            // compiled again by each in turn.
            if (found->failure != nullptr)
                std::rethrow_exception(found->failure);
            // That compile ran out of memory: this thread tries it.
        }
        mine = std::make_shared<Entry>();
        mine->hash = hash;
        mine->opt_level = opt_level;
        mine->source = c_source;
        r.entries.emplace(hash, mine);
        // Room for the compile: the builds no caller holds go down to the
        // budget, the newest too. It stays past the budget for the next user of
        // its own source (the next row of a batch), not through another's compile.
        evict_unused(r, budget, false, freed);
    }
    freed.clear(); // finishes their contexts, with the lock released

    std::shared_ptr<const MirJit> module;
    try {
        module = compile_with_room(r, c_source, opt_level);
    } catch (...) {
        std::exception_ptr failure;
        try {
            throw;
        } catch (const MirOutOfMemory &) {
        } catch (const std::bad_alloc &) {
        } catch (...) {
            failure = std::current_exception();
        }
        Locked locked(r);
        mine->failure = failure;
        erase_entry(r, mine);
        r.compiled->notify_all();
        throw;
    }

    std::shared_ptr<const MirJit> held;
    {
        Locked locked(r);
        // What the entry keeps: the context's heap, its code's address space
        // and the source it is keyed by.
        mine->bytes = module->heap_bytes() + module->mapped_bytes() + mine->source.size();
        mine->module = std::move(module);
        mine->last_used = ++r.tick;
        r.compiled->notify_all();
        held = lease_of(mine);
        evict_unused(r, budget, true, freed);
    }
    return held;
}

MirJitCache::Info MirJitCache::info() {
    Info out;
    out.compiles = MirJit::compiles_started();
    out.budget_bytes = budget_bytes();
    Registry &r = registry();
    Locked locked(r);
    out.hits = r.hits;
    for (const auto &kv : r.entries) {
        if (kv.second->module == nullptr)
            continue;
        ++out.modules;
        if (unused(*kv.second)) {
            ++out.unused;
            out.unused_bytes += kv.second->bytes;
        }
    }
    return out;
}

std::size_t MirJitCache::clear() {
    Registry &r = registry();
    std::vector<EntryPtr> freed;
    {
        Locked locked(r);
        evict_unused(r, 0, false, freed);
    }
    return freed.size();
}

} // namespace bngsim

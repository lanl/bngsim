// bngsim/include/bngsim/loaded_library_cache.hpp — compiled libraries kept loaded
//
// Issue #2225. run() has kept its model's compiled library loaded across calls
// since GH #77, and a MIR build is shared by every caller since #2190, but a
// steady-state solve on the cc backend opened the .so at the start of every
// call and closed it at the end: on a two-species model, a third of the
// call went to dlopen, relocation and munmap. LoadedLibraryCache::get hands every
// caller of one file the same loaded library and keeps the ones last used.
//
// - Keyed by the path and by the file's size and last write time, so a file
//   rebuilt in place is loaded again, not served from the copy already mapped.
//   (The loader itself answers a dlopen of a path it has open with what it has
//   open, so a caller that still holds the old library keeps getting it until it
//   lets go, as before.)
// - Shared ownership: a library stays loaded while any caller holds what get()
//   returned. Besides those, the kKept libraries last asked for stay loaded.
// - Thread-safe. A load that fails is not kept, and throws what DynamicLibrary
//   throws.

#pragma once

#include "bngsim/dynamic_library.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <utility>

namespace bngsim {

class LoadedLibraryCache {
  public:
    /// Libraries kept loaded besides the ones callers hold.
    static constexpr std::size_t kKept = 8;

    /// The library DynamicLibrary(path) would load, loaded once for every caller
    /// of the same unchanged file.
    static std::shared_ptr<const DynamicLibrary> get(const std::string &path) {
        const Stamp stamp = stamp_of(path);
        State &s = state();
        std::lock_guard<std::mutex> lock(s.mutex);
        for (auto it = s.entries.begin(); it != s.entries.end(); ++it) {
            if (it->path != path)
                continue;
            if (it->stamp == stamp && stamp.known) {
                ++s.hits;
                s.entries.splice(s.entries.begin(), s.entries, it);
                return s.entries.front().lib;
            }
            s.entries.erase(it); // rebuilt in place: load it again
            break;
        }
        auto lib = std::make_shared<const DynamicLibrary>(path);
        ++s.loads;
        if (!stamp.known)
            return lib; // a file that cannot be read for its stamp is not kept
        s.entries.push_front(Entry{path, stamp, lib});
        while (s.entries.size() > kKept)
            s.entries.pop_back();
        return lib;
    }

    struct Info {
        long long hits = 0;   // get() calls answered without a load
        long long loads = 0;  // libraries get() loaded
        std::size_t kept = 0; // libraries kept loaded
    };

    static Info info() {
        State &s = state();
        std::lock_guard<std::mutex> lock(s.mutex);
        return Info{s.hits, s.loads, s.entries.size()};
    }

    /// Let go of every library kept; returns how many. One a caller holds stays
    /// loaded until the caller lets go of it.
    static std::size_t clear() {
        State &s = state();
        std::list<Entry> gone;
        {
            std::lock_guard<std::mutex> lock(s.mutex);
            gone.swap(s.entries);
        }
        return gone.size(); // unloaded here, outside the lock
    }

  private:
    struct Stamp {
        bool known = false;
        std::uintmax_t size = 0;
        std::filesystem::file_time_type written{};
        bool operator==(const Stamp &o) const {
            return known == o.known && size == o.size && written == o.written;
        }
    };

    struct Entry {
        std::string path;
        Stamp stamp;
        std::shared_ptr<const DynamicLibrary> lib;
    };

    struct State {
        std::mutex mutex;
        std::list<Entry> entries; // most recently used first
        long long hits = 0;
        long long loads = 0;
    };

    // Never destroyed: a library unloaded by a static destructor at exit could
    // still have callers on other threads, or in another static's destructor.
    static State &state() {
        static State *s = new State;
        return *s;
    }

    static Stamp stamp_of(const std::string &path) {
        std::error_code ec;
        const std::filesystem::path p(path);
        Stamp stamp;
        stamp.size = std::filesystem::file_size(p, ec);
        if (ec)
            return Stamp{};
        stamp.written = std::filesystem::last_write_time(p, ec);
        if (ec)
            return Stamp{};
        stamp.known = true;
        return stamp;
    }
};

} // namespace bngsim

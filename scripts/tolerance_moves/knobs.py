"""Turn a bngsim checkout into a measurement build of the tolerance table (#2072).

Every ``constexpr ... kName = v;`` of the solver's files (``CPP_RELS``), the three
event guards of a run (``CHATTER_LIMIT``, ``REARM_TOL_FACTOR``,
``CASCADE_LIMIT``), the sensitivity floor's cap and ladder, ``kMinAtolS`` and
``kClampNoiseAtols`` becomes a value read once, at its first use, from the
environment variable ``BNGSIM_TUNE_<key>``, with the shipped value as its
default. Every read of one in code also bumps a counter of its own
(``bngsim_tune_hits[id]``), which ``tunehits.py`` reads after each test, so a
run records which constants each test read. A test that never reads a constant
cannot change when only that constant moves.

The Python copies of two constants, ``_switch_sensitivity._INSTANT_ULPS`` and
``_PLAIN_INSTANT_FLOOR``, read the same variable and count into the same
counter, so they move with the C++ constant they copy.

A key is the constant's name, or ``name_<n>`` (1-based, in the files' order) for a
name declared more than once (``kMaxNamed_3``). An array takes a comma-separated
list (``BNGSIM_TUNE_kPoint_1=-2,-1,1,2``).

With ``--probes`` it also counts three paths reading the code could not settle
(#2072): a #908 hold begun, a tread search that used every try, and which of a
held slide's two crawl triggers fired. Their anchors are exact text; a probe
whose anchor is gone is skipped with a warning.

Run it on a checkout made for the purpose (a worktree), never on the one you
work in: it rewrites the sources in place. Then build that checkout as usual
(``uv sync --extra test``).

    python scripts/tolerance_moves/knobs.py <checkout> <state-dir> [--probes]

Writes ``<state-dir>/keys.json``: one entry per counter (id, key, name, file, line,
type, shipped value), which ``moves.py`` reads.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

#: The solver's files, in the order they include each other: a use of a constant comes
#: after its declaration when they are read as one text. The first is included by all
#: the others, so it takes the code that reads the environment and counts.
CPP_RELS = tuple(
    Path("src") / name
    for name in (
        "cvode_impl.hpp",
        "held_roots.hpp",
        "held_screen.hpp",
        "held_timers.hpp",
        "held_columns.hpp",
        "held_integrator.hpp",
        "held_triggers.hpp",
        "held_crossing_sides.hpp",
        "held_pending_events.hpp",
        "held_size_jumps.hpp",
        "held_strict_twins.hpp",
        "held_repeat_guard.hpp",
        "held_firing.hpp",
        "held_events.hpp",
        "held_hypot_corner.hpp",
        "held_columns_host.hpp",
        "held_host.hpp",
        "held_roots.cpp",
        "held_ends.hpp",
        "held_ends.cpp",
        "held_run_parts.hpp",
        "held_run.cpp",
        "held_march.hpp",
        "held_march.cpp",
        "held_host.cpp",
        "held_columns_host.cpp",
        "held_hypot_corner.cpp",
        "held_events.cpp",
        "held_event_start.cpp",
        "held_triggers.cpp",
        "held_crossing_sides.cpp",
        "held_pending_events.cpp",
        "held_size_jumps.cpp",
        "held_strict_twins.cpp",
        "held_repeat_guard.cpp",
        "held_firing.cpp",
        "value_difference.cpp",
        "held_screen.cpp",
        "held_timers.cpp",
        "held_columns.cpp",
        "held_integrator.cpp",
        "cvode_simulator.cpp",
    )
)
SOLVER = "the solver's files"
HDR_REL = Path("include") / "bngsim" / "nonneg_clamp.hpp"
PY_REL = Path("python") / "bngsim" / "_switch_sensitivity.py"

# The tolerance table's count: a declaration whose name begins with k and a
# capital, the same pattern as the page's `grep -cE` and the ratchet.
COUNTED = re.compile(r"constexpr[^=;(]*\bk[A-Z][A-Za-z0-9_]*")
DECL = re.compile(
    r"^(?P<ind>\s*)(?:(?P<inline>inline\s+)|static\s+)?constexpr\s+"
    r"(?P<type>[\w:]+(?:\s+[\w:]+)?)\s+"
    r"(?P<name>k[A-Z]\w*)(?P<arr>\[\d*\])?\s*=\s*(?P<init>.*?);(?P<rest>.*)$"
)
# Outside the count.
GUARDS = ("CHATTER_LIMIT", "REARM_TOL_FACTOR", "CASCADE_LIMIT")
GUARD = re.compile(
    r"^(?P<ind>\s*)(?P<inline>inline\s+)?constexpr\s+(?P<type>\w+)\s+(?P<name>[A-Z_]+)\s*=\s*"
    r"(?P<init>.*?);$"
)
# Runtime defaults with rows of their own: (exact line, key, default).
DEFAULTS = (
    ("    double floor_unresolvable_cap = 1e3;", "floor_unresolvable_cap", "1e3"),
    (
        "    const double kMinAtolS = std::numeric_limits<double>::min();",
        "kMinAtolS",
        "std::numeric_limits<double>::min()",
    ),
    ("    double ladder_first = 1e-6;", "ladder_first", "1e-6"),
    ("    double ladder_ratio = 2.0;", "ladder_ratio", "2.0"),
)
PY_COPIES = (
    ("_INSTANT_ULPS", "kSwitchInstantUlps", "64.0"),
    ("_PLAIN_INSTANT_FLOOR", "kPlainInstantFloor", "1e-125"),
)
HITS = 512  # counters; the build refuses more keys than this


def split_code(line: str) -> list[tuple[bool, str]]:
    """The line in pieces, (is_code, text): string and character literals and
    a trailing // comment are not code."""
    out: list[tuple[bool, str]] = []
    j = start = 0
    while j < len(line):
        c = line[j]
        if c in "\"'":
            out.append((True, line[start:j]))
            k = j + 1
            while k < len(line) and line[k] != c:
                k += 2 if line[k] == "\\" else 1
            out.append((False, line[j : k + 1]))
            j = start = k + 1
            continue
        if line.startswith("//", j):
            out.append((True, line[start:j]))
            out.append((False, line[j:]))
            return [p for p in out if p[1]]
        j += 1
    out.append((True, line[start:]))
    return [p for p in out if p[1]]


def is_member(src: list[str], i: int) -> bool:
    """Whether the declaration at line i is a class member: the nearest code
    line above it with less indentation opens a struct or class."""
    line = src[i]
    ind = len(line) - len(line.lstrip())
    if ind == 0:
        return False
    for j in range(i - 1, -1, -1):
        s = src[j].strip()
        if not s or s.startswith(("//", "#", "*", "/*")):
            continue
        if len(src[j]) - len(src[j].lstrip()) < ind:
            return bool(re.match(r"(struct|class)\b", s)) or s.rstrip(":") in (
                "public",
                "private",
                "protected",
            )
    return False


#: Parts the files where they are read as one text.
_FILE_LINE = "// ==== scripts/tolerance_moves: the start of "


def read_solver(root: Path) -> dict[Path, str]:
    return {rel: (root / rel).read_text() for rel in CPP_RELS}


def rewrite_cpp(
    texts: dict[Path, str], probes: bool
) -> tuple[dict[Path, str], list[dict], list[str]]:
    """The solver's files, each rewritten; the counters; and the probes skipped. The files
    are read as one text, so a constant's uses are found in all of them."""
    src: list[str] = []
    at: list[tuple[Path, int]] = []  # the file and the line there of each line of src
    for rel, text in texts.items():
        lines = [_FILE_LINE + rel.as_posix(), *text.split("\n")]
        src += lines
        at += [(rel, k) for k in range(len(lines))]
    counted = sum(len(COUNTED.findall(line)) for line in src)
    decls = []  # (line index, key, name, type, init, array, match)
    names_count: dict[str, int] = {}
    for line in src:
        m = DECL.match(line)
        if m:
            names_count[m["name"]] = names_count.get(m["name"], 0) + 1
    seen: dict[str, int] = {}
    for i, line in enumerate(src):
        m = DECL.match(line)
        if m:
            name = m["name"]
            seen[name] = seen.get(name, 0) + 1
            key = name if names_count[name] == 1 else f"{name}_{seen[name]}"
            decls.append((i, key, name, m["type"], m["init"], bool(m["arr"]), m))
            continue
        g = GUARD.match(line)
        if g and g["name"] in GUARDS:
            decls.append((i, g["name"], g["name"], g["type"], g["init"], False, g))
    found = sum(1 for d in decls if d[1] not in GUARDS)
    if found != counted:
        missed = [
            f"{at[i][0]}:{at[i][1]}: {line.strip()}"
            for i, line in enumerate(src)
            if COUNTED.search(line) and not DECL.match(line)
        ]
        raise SystemExit(
            f"{SOLVER}: the table counts {counted} constants, the rewriter reads {found}; "
            f"declarations it cannot read: {missed}"
        )
    if sorted(d[1] for d in decls if d[1] in GUARDS) != sorted(GUARDS):
        raise SystemExit(f"{SOLVER}: not every event guard found: {GUARDS}")

    meta: list[dict] = []
    ids: dict[int, int] = {}
    for n, (i, key, name, typ, init, arr, _) in enumerate(decls):
        ids[i] = n
        meta.append(
            {
                "id": n,
                "key": key,
                "name": name,
                "file": at[i][0].as_posix(),
                "line": at[i][1],
                "type": typ,
                "default": init,
                "array": arr,
            }
        )
    by_name: dict[str, list[tuple[int, int]]] = {}
    for i, _key, name, *_ in decls:
        by_name.setdefault(name, []).append((i, ids[i]))
    name_re = re.compile(
        r"(?<![\w:])(" + "|".join(sorted(by_name, key=len, reverse=True)) + r")\b"
    )

    out = []
    for i, line in enumerate(src):
        if i in ids:
            n = ids[i]
            _, key, name, typ, init, arr, m = decls[n]
            ind = m["ind"]
            storage = "inline" if m["inline"] else "static"
            if key in GUARDS:
                out.append(
                    f'{ind}{storage} const {typ} {name} = bngsim_tune_get<{typ}>("{key}", {init});'
                )
                continue
            if arr:
                decl = (
                    f"{storage} const std::vector<double> {name} = "
                    f'bngsim_tune_vec("{key}", {init});'
                )
            elif is_member(src, i):
                decl = (
                    f'static inline const {typ} {name} = bngsim_tune_get<{typ}>("{key}", {init});'
                )
            else:
                decl = f'{storage} const {typ} {name} = bngsim_tune_get<{typ}>("{key}", {init});'
            out.append(f"{ind}{decl}{m['rest']}")
            continue
        if line.lstrip().startswith("static_assert(") and name_re.search(line):
            out.append("// (measurement build: no longer a constant) " + line.strip())
            continue

        def hit(mo: re.Match, i: int = i) -> str:
            cands = [d for li, d in by_name[mo[1]] if li < i]
            return f"(bngsim_tune_hit({cands[-1]}), {mo[1]})" if cands else mo[1]

        out.append("".join(name_re.sub(hit, t) if code else t for code, t in split_code(line)))
    text = "\n".join(out)

    for anchor, key, dflt in DEFAULTS:
        if text.count(anchor) != 1:
            raise SystemExit(
                f"{SOLVER}: the default of {key} is not written as expected: {anchor!r}"
            )
        n = len(meta)
        meta.append(
            {
                "id": n,
                "key": key,
                "name": key,
                "line": None,
                "type": "double",
                "default": dflt,
                "array": False,
            }
        )
        lhs = anchor.split("=")[0]
        text = text.replace(
            anchor, f'{lhs}= (bngsim_tune_hit({n}), bngsim_tune_get<double>("{key}", {dflt}));'
        )
    n_clamp = len(meta)
    meta.append(
        {
            "id": n_clamp,
            "key": "kClampNoiseAtols",
            "name": "kClampNoiseAtols",
            "line": None,
            "type": "double",
            "default": "1e6",
            "array": False,
        }
    )

    skipped: list[str] = []
    if probes:
        text = add_probes(text, meta, skipped)

    if len(meta) > HITS:
        raise SystemExit(f"{len(meta)} counters; the build has {HITS}")
    parts = re.split(rf"^{re.escape(_FILE_LINE)}.*\n", text, flags=re.M)[1:]
    done = {
        rel: part if last else part.removesuffix("\n")
        for rel, part, last in zip(texts, parts, [False] * (len(texts) - 1) + [True], strict=True)
    }
    first = next(iter(done))
    head = done[first]
    last_inc = max(mo.end() for mo in re.finditer(r"^#include [<\"].*$", head, re.M))
    done[first] = (
        head[:last_inc]
        + "\n#include <fcntl.h>\n#include <sys/mman.h>\n#include <unistd.h>\n"
        + PRELUDE
        + head[last_inc:]
    )
    return done, meta, skipped


def add_probes(text: str, meta: list[dict], skipped: list[str]) -> str:
    def event(key: str) -> int:
        n = len(meta)
        meta.append(
            {
                "id": n,
                "key": "event:" + key,
                "name": key,
                "line": None,
                "type": "event",
                "default": None,
                "array": False,
            }
        )
        return n

    def patch(what: str, anchor: str, new: str) -> bool:
        nonlocal text
        if text.count(anchor) != 1:
            skipped.append(what)
            return False
        text = text.replace(anchor, new)
        return True

    begun = event("hold_begun")
    patch(
        "a #908 hold begun",
        "                            state_switch_hold.held[jx] = 1;\n",
        f"                            state_switch_hold.held[jx] = 1;\n                            bngsim_tune_hit({begun});\n",
    )
    run, all_tries = event("tread_search_run"), event("tread_all_tries")
    if patch(
        "a tread search run",
        "                double out_to = 12.0 * a.steps;\n",
        f"                double out_to = 12.0 * a.steps;\n                if (!flat.empty()) bngsim_tune_hit({run});\n",
    ):
        m = re.search(
            r"                for \(int doubling = 0; doubling < \(bngsim_tune_hit\(\d+\), "
            r"kStateSwitchTreadDoublings\) && !flat.empty\(\);\n.*?\n                \}\n",
            text,
            re.S,
        )
        if m:
            text = (
                text[: m.end()]
                + f"                if (!flat.empty()) bngsim_tune_hit({all_tries});\n"
                + text[m.end() :]
            )
        else:
            skipped.append("a tread search that used every try")
    counted, by_fail, by_crawl = (
        event("crawl_counted"),
        event("crawl_fail_share"),
        event("crawl_time"),
    )
    m = re.search(
        r"            counted = \(bngsim_tune_hit\((\d+)\), kHeldSlideFailShare\) \* taken <= failed \|\|\n"
        r"                      t - t_from < \(bngsim_tune_hit\((\d+)\), kHeldSlideCrawl\) \* \(t_to - t_from\);\n",
        text,
    )
    if m:
        text = text.replace(
            m[0],
            f"            const bool by_fail = (bngsim_tune_hit({m[1]}), kHeldSlideFailShare) * taken <= failed;\n"
            f"            const bool by_crawl = t - t_from < (bngsim_tune_hit({m[2]}), kHeldSlideCrawl) * (t_to - t_from);\n"
            f"            bngsim_tune_hit({counted});\n"
            f"            if (by_fail) bngsim_tune_hit({by_fail});\n"
            f"            if (by_crawl) bngsim_tune_hit({by_crawl});\n"
            "            counted = by_fail || by_crawl;\n",
        )
    else:
        skipped.append("a held slide's crawl triggers")
    return text


def rewrite_header(text: str, n_clamp: int) -> str:
    anchor = "inline constexpr double kClampNoiseAtols = 1e6;"
    if text.count(anchor) != 1:
        raise SystemExit(f"{HDR_REL}: kClampNoiseAtols is not written as expected: {anchor!r}")
    return text.replace(
        anchor,
        'extern "C" double bngsim_tune_clamp_noise_atols();\n'
        'extern "C" void bngsim_tune_hit_ext(int);\n'
        f"#define kClampNoiseAtols (bngsim_tune_hit_ext({n_clamp}), bngsim_tune_clamp_noise_atols())",
    )


def rewrite_py(text: str, ids: dict[str, int]) -> str:
    for name, key, dflt in PY_COPIES:
        anchor = f"\n{name} = {dflt}\n"
        if text.count(anchor) != 1:
            raise SystemExit(f"{PY_REL}: {name} is not written as expected: {anchor.strip()!r}")
        text = text.replace(
            anchor,
            f'\n{name} = _TunedFloat(float(__import__("os").environ.get("BNGSIM_TUNE_{key}") or "{dflt}"), '
            f"{ids[key]})\n",
        )
    at = text.index(f"\n{PY_COPIES[0][0]} = _TunedFloat(")
    at = text.rfind("\n\n", 0, at)
    return text[:at] + TUNED_FLOAT + text[at:]


# In a header that every solver file includes, so one counter array, and one mapped file
# for a process started during a test, serve them all: hence inline, not static.
PRELUDE = r"""
// ---- tolerance-table measurement build (scripts/tolerance_moves) -----------
#include <cerrno>
#include <clocale>
#include <cstdio>
#include <locale.h>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>
extern "C" {
__attribute__((visibility("default"), used)) inline unsigned long long bngsim_tune_hits[512] = {};
}
inline unsigned long long *bngsim_tune_counts = bngsim_tune_hits;
inline void bngsim_tune_hit(int id) { ++bngsim_tune_counts[id]; }
extern "C" __attribute__((visibility("default"), used)) inline void bngsim_tune_hit_ext(int id) { ++bngsim_tune_counts[id]; }
// A process started during a test (a subprocess, a multiprocessing worker)
// counts into a file of its own, mapped, so os._exit loses nothing.
struct BngsimTuneChild {
    BngsimTuneChild() {
        const char *dir = std::getenv("BNGSIM_TUNE_CHILD_DIR");
        const char *cur = std::getenv("PYTEST_CURRENT_TEST");
        if (!dir || !cur) return;
        std::string path = std::string(dir) + "/child-" + std::to_string(::getpid()) + ".bin";
        const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) return;
        const size_t size = 4096 + 512 * sizeof(unsigned long long);
        if (::ftruncate(fd, static_cast<off_t>(size)) != 0) { ::close(fd); return; }
        void *base = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        ::close(fd);
        if (base == MAP_FAILED) return;
        std::strncpy(static_cast<char *>(base), cur, 4095);
        bngsim_tune_counts = reinterpret_cast<unsigned long long *>(static_cast<char *>(base) + 4096);
    }
};
inline BngsimTuneChild bngsim_tune_child;
// Read in the C locale whatever LC_NUMERIC a test set: under a decimal comma,
// strtod would read "0.2" as 0.
inline double bngsim_tune_strtod(const char *s, char **end) {
    static const locale_t c = newlocale(LC_NUMERIC_MASK, "C", static_cast<locale_t>(nullptr));
    const locale_t was = uselocale(c);
    const double d = std::strtod(s, end);
    uselocale(was);
    return d;
}
inline const char *bngsim_tune_env(const char *key) {
    std::string n = std::string("BNGSIM_TUNE_") + key;
    const char *v = std::getenv(n.c_str());
    return (v && *v) ? v : nullptr;
}
template <class T> T bngsim_tune_get(const char *key, T dflt) {
    const char *v = bngsim_tune_env(key);
    if (!v) return dflt;
    char *end = nullptr;
    const double d = bngsim_tune_strtod(v, &end);
    if (end == v) { std::fprintf(stderr, "BNGSIM_TUNE_%s unreadable: %s\n", key, v); std::abort(); }
    if constexpr (std::is_integral_v<T>) {
        const double lo = static_cast<double>(std::numeric_limits<T>::lowest());
        const double hi = static_cast<double>(std::numeric_limits<T>::max());
        return static_cast<T>(d < lo ? lo : (d > hi ? hi : d));
    } else {
        return static_cast<T>(d);
    }
}
inline std::vector<double> bngsim_tune_vec(const char *key, std::initializer_list<double> dflt) {
    const char *v = bngsim_tune_env(key);
    if (!v) return std::vector<double>(dflt);
    std::vector<double> out;
    const char *p = v;
    while (*p) {
        char *end = nullptr;
        const double d = bngsim_tune_strtod(p, &end);
        if (end == p) break;
        out.push_back(d);
        p = end;
        while (*p == ',' || *p == ' ') ++p;
    }
    return out;
}
extern "C" __attribute__((visibility("default"), used)) inline double bngsim_tune_clamp_noise_atols() {
    static const double v = bngsim_tune_get<double>("kClampNoiseAtols", 1e6);
    return v;
}
// -----------------------------------------------------------------------------
"""

TUNED_FLOAT = """

class _TunedFloat(float):  # tolerance-table measurement build: counts each read
    __slots__ = ("_tid",)

    def __new__(cls, value, tid):
        self = float.__new__(cls, value)
        self._tid = tid
        return self

    def _hit(self):
        import sys as _s

        core = _s.modules.get("bngsim._bngsim_core")
        if core is None:
            return
        fn = _TUNE_HIT[0]
        if fn is None:
            import ctypes as _c

            fn = _c.CDLL(core.__file__).bngsim_tune_hit_ext
            fn.argtypes = [_c.c_int]
            _TUNE_HIT[0] = fn
        fn(self._tid)

    def __float__(self):
        self._hit()
        return float.__float__(self)

    __hash__ = float.__hash__


_TUNE_HIT = [None]


def _tuned_op(name):
    base = getattr(float, name)

    def op(self, *args):
        self._hit()
        return base(float.__float__(self), *args)

    op.__name__ = name
    return op


for _n in ("__add__", "__radd__", "__sub__", "__rsub__", "__mul__", "__rmul__",
           "__truediv__", "__rtruediv__", "__lt__", "__le__", "__gt__", "__ge__",
           "__eq__", "__ne__", "__neg__", "__abs__", "__pow__", "__rpow__"):
    setattr(_TunedFloat, _n, _tuned_op(_n))
del _n
"""


def main(argv: list[str]) -> None:
    if len(argv) < 2 or argv[0].startswith("-"):
        raise SystemExit(__doc__)
    root, state = Path(argv[0]), Path(argv[1])
    probes = "--probes" in argv[2:]
    hdr, py = root / HDR_REL, root / PY_REL
    texts, meta, skipped = rewrite_cpp(read_solver(root), probes)
    ids = {m["key"]: m["id"] for m in meta}
    n_clamp = ids["kClampNoiseAtols"]
    new_hdr = rewrite_header(hdr.read_text(), n_clamp)
    new_py = rewrite_py(py.read_text(), ids)
    first = next(iter(texts))
    for rel, text in texts.items():
        # The first file holds what reads a knob, and src/held_hypot_corner.cpp
        # does not include it.
        if rel.suffix == ".cpp" and "bngsim_tune_" in text:
            text = f'#include "{first.name}"\n' + text
        (root / rel).write_text(text)
    hdr.write_text(new_hdr)
    py.write_text(new_py)
    state.mkdir(parents=True, exist_ok=True)
    (state / "keys.json").write_text(json.dumps(meta, indent=1))
    n_events = sum(1 for m in meta if m["type"] == "event")
    print(f"{len(meta) - n_events} constants, {n_events} probes; keys in {state / 'keys.json'}")
    for what in skipped:
        print(f"warning: probe skipped, its anchor is gone: {what}", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1:])

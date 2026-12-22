"""No function of the held engine grows past the limit, and the long ones shrink (#2428).

The held engine reached a 2,590-line function (``held::run``) one reasonable
addition at a time. ``scripts/held_function_sizes.py`` counts every function and
lambda of the engine and says which are over the limit; this file runs that check
on the checkout, so it runs on every pull request.

The rest of the file is about the check itself: that it notices each way of
breaking the rule, and that it reads C++ well enough to be believed. When it was
written, its list of the functions in ``held_engine.cpp`` and
``cvode_simulator.cpp`` was compared with the syntax tree clang builds of the same
two files, and the two agreed on all 975.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _source_root import bngsim_source_root  # noqa: E402

_FOUND = bngsim_source_root()
if _FOUND is None or not (_FOUND / "scripts" / "held_function_sizes.py").is_file():
    pytest.skip("scripts/held_function_sizes.py is not in this checkout", allow_module_level=True)
ROOT: Path = _FOUND


def _load():
    spec = importlib.util.spec_from_file_location(
        "held_function_sizes", ROOT / "scripts" / "held_function_sizes.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


sizes = _load()


# ── The checkout ─────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def functions():
    return sizes.held_functions(ROOT)


def test_the_held_engine_keeps_the_limit(functions):
    assert sizes.problems(functions, sizes.OVER_THE_LIMIT) == []


def test_every_file_named_after_the_held_engine_is_counted():
    assert sizes.unlisted_files(ROOT) == []


def test_the_count_sees_the_whole_engine(functions):
    """A reader that lost half a file would find nothing wrong with it."""
    by_file: dict[str, int] = {}
    for f in functions:
        by_file[f.file] = by_file.get(f.file, 0) + 1
    assert set(by_file) >= {
        "src/held_engine.cpp",
        "src/cvode_simulator.cpp",
        "python/bngsim/_held_engine.py",
        "python/bngsim/_held_replan.py",
    }
    assert len(functions) > 400
    assert "run" in {f.name for f in functions if f.file == "src/held_engine.cpp"}


def test_every_source_of_the_engine_can_be_read():
    """The reader stops with an error on a file it cannot follow. It can follow every
    file of ours, so a function that moves to another file is still counted."""
    files = [
        *(ROOT / "src").glob("*.cpp"),
        *(ROOT / "src").glob("*.hpp"),
        *(ROOT / "include" / "bngsim").glob("*.hpp"),
    ]
    assert len(files) > 30
    for path in files:
        sizes.cpp_functions(path.read_text(encoding="utf-8"), path.name)


# ── Breaking the rule ────────────────────────────────────────────────────────


def _body(lines: int, statement: str = "x += 1;") -> str:
    """The inside of a function that has ``lines`` lines of code in all."""
    return f"    {statement}\n" * (lines - 2)


LONG = {
    "function": "void f(int x) {\n%s}\n",
    "method": "struct S {\n  void f(int x) const override {\n%s}\n};\n",
    "method defined outside its class": "void S::f(int x) noexcept {\n%s}\n",
    "constructor with initializers": "S::S(int x) : a_(x), b_{x}, c_({1, 2}) {\n%s}\n",
    "constructor with a templated base": "S::S(int x) : Base<int>{x}, a_(x) {\n%s}\n",
    "constructor with a templated base last": "S::S(int x) : a_(x), Base<int>{x} {\n%s}\n",
    "destructor": "S::~S() {\n%s}\n",
    "operator": "bool S::operator()(int x) const {\n%s}\n",
    "template": "template <class T, int N = 3> T f(T x) {\n%s}\n",
    "trailing return type": "auto f(int x) -> std::pair<int, double> {\n%s}\n",
    "function in an unnamed namespace": "namespace {\nint f(int x) {\n%s}\n}\n",
    "try block of a function": "void f(int x) try {\n%s} catch (...) {\n}\n",
}


@pytest.mark.parametrize("source", LONG.values(), ids=LONG.keys())
def test_a_new_function_over_the_limit_is_a_problem(source):
    """Exactly one line over is refused, and exactly the limit is not."""
    at_the_limit = sizes.cpp_functions(source % _body(sizes.LIMIT), "a.cpp")
    assert [f.code for f in at_the_limit if f.code > 2] == [sizes.LIMIT]
    assert sizes.problems(at_the_limit, {}) == []
    (problem,) = sizes.problems(sizes.cpp_functions(source % _body(sizes.LIMIT + 1), "a.cpp"), {})
    assert f"has {sizes.LIMIT + 1} lines of code" in problem


def test_a_lambda_over_the_limit_is_a_problem_of_its_own():
    source = "void f() {\n  auto g = [&](int x) {\n%s  };\n}\n"
    found = sizes.problems(sizes.cpp_functions(source % _body(sizes.LIMIT + 1), "a.cpp"), {})
    assert [p.split(" has ")[0] for p in found] == ["a.cpp:1: f", "a.cpp:2: f::g"]


def test_a_function_cannot_be_made_short_by_cutting_it_into_lambdas():
    lam = f"  auto g = [&](int x) {{\n{_body(40)}  }};\n"
    source = f"void f() {{\n{3 * lam}}}\n"
    (problem,) = sizes.problems(sizes.cpp_functions(source, "a.cpp"), {})
    assert problem.startswith("a.cpp:1: f has 122 lines of code")


def test_a_python_function_over_the_limit_is_a_problem():
    inner = "        x = 1\n" * sizes.LIMIT
    found = sizes.python_functions(f"class A:\n    def f(self):\n{inner}", "a.py")
    (problem,) = sizes.problems(found, {})
    assert problem.startswith(f"a.py:2: A.f has {sizes.LIMIT + 1} lines of code")


def _one(code: int, name: str = "f"):
    return sizes.Function("a.cpp", name, 1, code, code)


@pytest.mark.parametrize(
    "functions, says",
    [
        ([_one(301)], "grew from 300 lines of code to 301"),
        ([_one(299)], "Lower its number in OVER_THE_LIMIT from 300"),
        ([_one(100)], "is down to 100 lines of code. Take it out of OVER_THE_LIMIT."),
        ([], "is not among the functions counted. If it was split or removed, take it out"),
        ([_one(300), _one(150)], "has 150 lines of code"),  # another function of the name
    ],
    ids=["grown", "shrunk", "under the limit", "gone", "a second of the name"],
)
def test_a_listed_function_only_gets_shorter(functions, says):
    listed = {"a.cpp": {"f": 300}}
    assert sizes.problems([_one(300)], listed) == []
    (problem,) = sizes.problems(functions, listed)
    assert says in problem


def test_an_entry_covers_its_own_file_only():
    (new, gone) = sizes.problems([_one(300)], {"b.cpp": {"f": 300}})
    assert new.startswith("a.cpp:1: f has 300") and gone.startswith("b.cpp: f is not among")


def test_a_new_held_file_has_to_be_listed(tmp_path):
    for name in ("src/held/batch.cpp", "src/held_batch.cpp", "python/bngsim/_held_batch.py"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()
    (tmp_path / "include").mkdir()
    assert sizes.unlisted_files(tmp_path) == [
        "python/bngsim/_held_batch.py",
        "src/held/batch.cpp",
        "src/held_batch.cpp",
    ]


@pytest.mark.parametrize(
    "file, text",
    [
        ("src/batch.cpp", "bool held::run(Integrator &integ) {\n}\n"),
        ("src/batch.cpp", "namespace bngsim::inner {\nstruct HeldBatch {};\n}\n"),
        ("src/batch.cpp", "namespace held {\n}\n"),
        ("src/batch.cpp", "namespace bngsim::held {\n}\n"),
        ("src/batch.hpp", "namespace bngsim :: held::inner {\n}\n"),
        ("src/sens_run.cpp", "Result CvodeSimulator::Impl::run_held_columns(int n) {\n}\n"),
        ("include/bngsim/batch.hpp", "void apply(HeldEventRuntime &events);\n"),
        ("python/bngsim/_batch.py", "class HeldBatch:\n    pass\n"),
    ],
)
def test_held_code_in_a_file_with_another_name_has_to_be_listed(tmp_path, file, text):
    """Moving a long function to a new file does not take it out of the count."""
    root = _checkout_with(tmp_path, file, text)
    assert sizes.unlisted_files(root) == [file]
    # The words of a comment, or of a string, are no code.
    words = text.splitlines()[0]
    quoted = f"# {words}\n" if file.endswith(".py") else f'// {words}\nauto a = "{words}";\n'
    (root / file).write_text(quoted, encoding="utf-8")
    assert sizes.unlisted_files(root) == []


def test_a_function_named_after_the_engine_is_counted_in_any_file(tmp_path):
    """As is one in a listed part of a file, whatever its name and what stands over it."""
    long = f"int held_more(int x) {{\n{_body(sizes.LIMIT + 1)}}}\n"
    root = _checkout_with(tmp_path, "src/elsewhere.cpp", long)
    assert "elsewhere.cpp:1: held_more has 101 lines" in "".join(
        sizes.problems(sizes.held_functions(root), sizes.OVER_THE_LIMIT)
    )
    file = root / "src" / "cvode_simulator.cpp"
    heading = "// ─── A frame that keeps another switch's singular power (issue #2054)"
    lines = file.read_text(encoding="utf-8").splitlines(keepends=True)
    (at,) = [i for i, line in enumerate(lines) if line.startswith(heading)]
    helper = f"int helper(int x) {{\n{_body(5)}}}\n"
    other = long.replace("held_more", "other")
    lines.insert(at + 1, helper + other)
    file.write_text("".join(lines), encoding="utf-8")
    counted = {f.name: f.code for f in sizes.held_functions(root)}
    assert counted["helper"] == 5 and counted["other"] == sizes.LIMIT + 1
    frame = "CvodeSimulator::Impl::held_refuse_a_frame_that_keeps_a_power"
    assert counted[frame] == sizes.OVER_THE_LIMIT["src/cvode_simulator.cpp"][frame]


def _checkout_with(tmp_path: Path, file: str, extra: str) -> Path:
    """A copy of the engine's files, with ``extra`` written at the end of ``file``."""
    (tmp_path / file).parent.mkdir(parents=True, exist_ok=True)
    if file not in (*sizes.HELD_FILES, *sizes.HELD_PARTS, ""):
        (tmp_path / file).write_text(extra, encoding="utf-8")
    for name in (*sizes.HELD_FILES, *sizes.HELD_PARTS):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        text = (ROOT / name).read_text(encoding="utf-8")
        path.write_text(text + extra if name == file else text, encoding="utf-8")
    return tmp_path


def test_the_command_fails_on_a_long_function_and_only_then(tmp_path, capsys):
    root = _checkout_with(tmp_path, "src/held_engine.cpp", "")
    assert sizes.main(["--root", str(root)]) == 0
    assert "PROBLEM" not in capsys.readouterr().out
    grown = f"\nvoid grown() {{\n{_body(sizes.LIMIT + 1)}}}\n"
    root = _checkout_with(tmp_path, "src/held_engine.cpp", grown)
    assert sizes.main(["--root", str(root)]) == 1
    assert "grown has 101 lines of code" in capsys.readouterr().out


# ── Reading C++ ──────────────────────────────────────────────────────────────


def _read(source: str) -> dict[str, int]:
    return {f.name: f.code for f in sizes.cpp_functions(textwrap.dedent(source), "a.cpp")}


def test_blank_lines_and_comments_are_free():
    source = """\
        void f() {
            // One line of comment.

            /* A comment
               of two lines. */
            int a = 1; // beside code
            /* before code */ int b = 2;
        }
        """
    assert _read(source) == {"f": 4}


def test_docstrings_and_comments_are_free_in_python():
    source = '''\
        def f():
            """A docstring
            of two lines."""
            # A comment.

            x = """a string
            that is code"""
            return x
        '''
    (f,) = sizes.python_functions(textwrap.dedent(source), "a.py")
    assert (f.name, f.code) == ("f", 4)


@pytest.mark.parametrize(
    "line",
    [
        'const char *a = "}";',
        "char a = '}';",
        r'const char *a = "\"}";',
        r"char a = '\''; char b = '{';",
        'const char *a = R"(})";',
        'const char *a = R"x(}")x";',
        "// }",
        "/* } */",
        "int a = 1'000'000; int b = 0xF'F; char c = '}';",
        "wchar_t a = L'}'; char8_t b = u8'{'; auto c = u'}' + U'{';",
        "// a comment that goes on \\\n}",
        "#define OPEN {",
        "#define OPEN { \\\n  {",
    ],
)
def test_a_brace_that_is_not_code_opens_and_closes_nothing(line):
    source = f"void f() {{\n{line}\n}}\nvoid g() {{\n}}\n"
    assert [f.name for f in sizes.cpp_functions(source)] == ["f", "g"]


def test_only_the_first_branch_of_an_if_opens_a_brace():
    source = """\
        #if A
        void f(int a) {
        #elif B
        void f(long a) {
        #else
        void f() {
        #endif
            g();
        }
        void h() {
        }
        """
    assert list(_read(source)) == ["f", "h"]


def test_what_a_brace_opens():
    """Classes, loops and initializers are no functions, and a name has its scopes."""
    source = """\
        namespace a::b {
        struct S final : Base<int> {
            int x{0};
            std::vector<int> v = {1, 2};
            enum class E : int { one, two };
            S() : x{1}, v({2}) {
            }
            int get() const {
                return x;
            }
        };
        static const std::map<int, S> table = {{1, S{}}, {2, S{}}};
        int S::out(int n) {
            for (int i : {1, 2}) {
                if (n) {
                    n += g(h(i), {}, Pair{n, size()});
                } else {
                    n = ok(i) ? Pair{i, i} : none;
                }
            }
            do {
                switch (n) {
                case 1: {
                    break;
                }
                }
            } while (n);
            std::sort(v.begin(), v.end(), [](int p, int q) { return p < q; });
            const auto late = [&]() mutable -> int { return a[n]; };
            return late();
        }
        }
        """
    assert list(_read(source)) == ["S::S", "S::get", "S::out::<lambda>", "S::out::late", "S::out"]


@pytest.mark.parametrize(
    "source",
    [
        "void f() {\n",
        "void f() {\n}\n}\n",
        "void f() {\n  g(1;\n}\n",
        'const char *a = "open;\n',
        "/* open",
        "#if A\nvoid f() {}\n",
        "#endif\n",
    ],
)
def test_a_file_that_does_not_match_up_is_an_error(source):
    with pytest.raises(sizes.UnreadableSource):
        sizes.cpp_functions(source, "a.cpp")


def test_a_held_part_that_lost_its_heading_is_an_error(tmp_path, monkeypatch):
    root = _checkout_with(tmp_path, "", "")
    (file, parts), *_ = sizes.HELD_PARTS.items()
    monkeypatch.setattr(sizes, "HELD_PARTS", {file: (*parts, ("// no such heading", "}"))})
    with pytest.raises(sizes.UnreadableSource, match="needs exactly one"):
        sizes.held_functions(root)

// Absolute TFUN file paths for an NFsim load (issue #1314).
//
// NFsim opens a TFUN's `file=` at load (GlobalFunction::loadParamFile) by the
// path as written, so a relative one resolves against the process's working
// directory. bngsim used to change into the XML's directory around the load,
// which is process-wide: every other thread saw that directory for the
// duration, and an exception out of NFinput::initializeFromXML skipped the
// change back, leaving the host there. Instead, the XML NFsim reads gets each
// relative `file=` rewritten against the original XML's directory, so nothing
// about the process changes.

#pragma once

#include "seed_count_rounding.hpp" // detail::trim, make_temp_xml_path
#include "xml_start_tags.hpp"

#include <cctype>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

namespace bngsim::tfunpath {

namespace detail {

// The start-tag scan, shared with the parameter and seed readers.
using xmltags::Attribute;
using xmltags::is_xml_name_char;
using xmltags::is_xml_space;
using xmltags::read_attributes;
using xmltags::tag_named_at;
using xmltags::xml_escape;
using xmltags::xml_unescape;

} // namespace detail

// Write a temp copy of `src_xml_path` in which every relative `file=` of a
// `<Function>` inside `<ListOfFunctions>` (a TFUN's table) is absolute, resolved
// against `base_dir`: the directory of the XML the user gave, which is not where
// an override or seed-round copy lives. nullopt when there is nothing to rewrite
// (no relative `file=`), or the copy cannot be written, in which case NFsim
// reads the path as written, as it always has.
//
// The XML is read as NFsim's TinyXML reads it, not by line: a tag may share a
// line with others or run over several, and `file = '…'`, `file="…"` and an
// unquoted `file=…` are all one attribute. A path the scan missed would be
// opened against the process's working directory, where a table of the same
// name is the wrong one.
//
// Only the base directory is inserted, escaped; the written value is kept as
// the XML holds it (its entities still encoded), so TinyXML decodes the pair
// to the path the user meant. A path with a root (`/data/t.dat`, and on Windows
// `C:t.dat` too) is left as written.
//
// `then_dir`, when given, is where a file that `base_dir` does not hold is taken
// from if it is there: RuleMonkey looks in two directories.
inline std::optional<std::filesystem::path>
write_tfun_absolute_xml(const std::string &src_xml_path, const std::filesystem::path &base_dir,
                        const std::filesystem::path &then_dir = {}) {
    namespace fs = std::filesystem;
    namespace sd = bngsim::seedround::detail;
    try {
        std::ifstream in(src_xml_path, std::ios::binary);
        if (!in) {
            return std::nullopt;
        }
        const std::string text((std::istreambuf_iterator<char>(in)),
                               std::istreambuf_iterator<char>());
        const std::string prefix = detail::xml_escape((fs::absolute(base_dir) / "").string());
        // The directory to write before a `file=` that reads `written`.
        const auto prefix_for = [&](const std::string &written) {
            const auto name = then_dir.empty() ? std::nullopt : detail::xml_unescape(written);
            const fs::path then = fs::absolute(then_dir.empty() ? base_dir : then_dir);
            std::error_code ec;
            const bool elsewhere = name && !fs::exists(base_dir / *name, ec) &&
                                   fs::exists((then / *name).lexically_normal(), ec);
            return elsewhere ? detail::xml_escape((then.lexically_normal() / "").string()) : prefix;
        };
        std::string out;
        out.reserve(text.size() + 256);
        std::size_t copied = 0;
        bool in_functions = false;
        bool changed = false;
        std::size_t i = 0;
        while (i < text.size()) {
            if (text[i] != '<') {
                ++i;
                continue;
            }
            if (text.compare(i, 4, "<!--") == 0) {
                const std::size_t e = text.find("-->", i + 4);
                i = e == std::string::npos ? text.size() : e + 3;
                continue;
            }
            if (text.compare(i, 9, "<![CDATA[") == 0) {
                const std::size_t e = text.find("]]>", i + 9);
                i = e == std::string::npos ? text.size() : e + 3;
                continue;
            }
            if (detail::tag_named_at(text, i, "ListOfFunctions", /*closing=*/true)) {
                in_functions = false;
                ++i;
                continue;
            }
            const bool list = detail::tag_named_at(text, i, "ListOfFunctions");
            const bool function = in_functions && detail::tag_named_at(text, i, "Function");
            if (!list && !function) {
                ++i;
                continue;
            }
            const std::size_t name_end = i + 1 + (list ? 15 : 8);
            std::size_t tag_end = 0;
            bool self_closing = false;
            const auto attrs = detail::read_attributes(text, name_end, &tag_end, &self_closing);
            if (list) {
                in_functions = !self_closing;
            } else {
                for (const auto &a : attrs) {
                    if (a.name != "file") {
                        continue;
                    }
                    const std::string written = sd::trim(text.substr(a.begin, a.end - a.begin));
                    if (written.empty() || fs::path(written).has_root_path()) {
                        continue;
                    }
                    out.append(text, copied, a.begin - copied);
                    if (a.quote) {
                        out += prefix_for(written) + written;
                    } else {
                        out += '"' + prefix_for(written) + written + '"';
                    }
                    copied = a.end;
                    changed = true;
                }
            }
            i = tag_end < text.size() ? tag_end + 1 : text.size();
        }
        if (!changed) {
            return std::nullopt;
        }
        out.append(text, copied, std::string::npos);
        fs::path tmp = sd::make_temp_xml_path();
        std::ofstream outf(tmp, std::ios::binary);
        if (!outf) {
            return std::nullopt;
        }
        outf << out;
        outf.close();
        if (!outf) {
            std::error_code ec;
            fs::remove(tmp, ec);
            return std::nullopt;
        }
        return tmp;
    } catch (const std::exception &) {
        return std::nullopt;
    }
}

} // namespace bngsim::tfunpath

// Start tags of a BNG XML, read as TinyXML reads them.
//
// NFsim and RuleMonkey load a BNG XML with an XML reader, which does not care
// where a file's line breaks fall. bngsim reads the same file itself, for the
// parameters and their expressions, the seed amounts, the functions and the
// table files, and each of those readers must find what the engine finds. One
// that went by line, expecting a whole tag on each as BNG2.pl writes it, read
// nothing from a file with other line breaks, and a parameter change then
// reached the engine without the parameters that depend on it.
//
// The readers share this scan: a tag may share a line with others or run over
// several; `id = 'k'`, `id="k"` and an unquoted `id=k` are one attribute; a `>`
// inside a quoted value does not end a tag; a comment or a CDATA section holds
// no tags.

#pragma once

#include <cctype>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace bngsim::xmltags {

// `s` as XML attribute text: what TinyXML decodes back to `s`.
inline std::string xml_escape(const std::string &s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        switch (c) {
        case '&':
            out += "&amp;";
            break;
        case '<':
            out += "&lt;";
            break;
        case '>':
            out += "&gt;";
            break;
        case '"':
            out += "&quot;";
            break;
        case '\'':
            out += "&apos;";
            break;
        default:
            out += c;
        }
    }
    return out;
}

// The text that `text`, an attribute's value or character data as the XML holds
// it, stands for. nullopt where it holds a `&` that starts neither one of XML's
// five entities nor a reference to an ASCII character by number.
inline std::optional<std::string> xml_unescape(const std::string &text) {
    std::string out;
    out.reserve(text.size());
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] != '&') {
            out += text[i];
            continue;
        }
        const std::size_t end = text.find(';', i);
        if (end == std::string::npos) {
            return std::nullopt;
        }
        const std::string name = text.substr(i + 1, end - i - 1);
        if (name == "lt") {
            out += '<';
        } else if (name == "gt") {
            out += '>';
        } else if (name == "amp") {
            out += '&';
        } else if (name == "quot") {
            out += '"';
        } else if (name == "apos") {
            out += '\'';
        } else if (name.size() > 1 && name[0] == '#') {
            const bool hex = name[1] == 'x';
            const std::string digits = name.substr(hex ? 2 : 1);
            if (digits.empty() || digits.size() > 7 ||
                digits.find_first_not_of(hex ? "0123456789abcdefABCDEF" : "0123456789") !=
                    std::string::npos) {
                return std::nullopt;
            }
            const unsigned long code = std::stoul(digits, nullptr, hex ? 16 : 10);
            if (code == 0 || code > 127) {
                return std::nullopt;
            }
            out += static_cast<char>(code);
        } else {
            return std::nullopt;
        }
        i = end;
    }
    return out;
}

inline bool is_xml_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

// A character of an XML name, as TinyXML's ReadName takes one.
inline bool is_xml_name_char(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-' || c == '.' ||
           c == ':';
}

// Whether the tag `<name` (or `</name` with `closing`) starts at `pos`, the name
// ending there rather than running on into a longer one.
inline bool tag_named_at(const std::string &text, std::size_t pos, const std::string &name,
                         bool closing = false) {
    const std::string open = closing ? "</" + name : "<" + name;
    if (text.compare(pos, open.size(), open) != 0) {
        return false;
    }
    const std::size_t after = pos + open.size();
    return after < text.size() && !is_xml_name_char(text[after]);
}

// An attribute of a start tag: its name, and the [begin, end) span of its value
// in the text, between the quotes, with `quote` 0 for an unquoted value.
struct Attribute {
    std::string name;
    std::size_t begin = 0;
    std::size_t end = 0;
    char quote = 0;
};

// The attributes of the start tag whose name ends at `pos`, read as TinyXML's
// TiXmlAttribute::Parse reads them: whitespace round the `=`, a value in single
// or double quotes, or unquoted up to whitespace, `/` or `>`. `*tag_end` is the
// index of the `>` that closes the tag (text.size() if none), `*self_closing`
// whether it is `/>`.
inline std::vector<Attribute> read_attributes(const std::string &text, std::size_t pos,
                                              std::size_t *tag_end, bool *self_closing) {
    std::vector<Attribute> attrs;
    std::size_t i = pos;
    *self_closing = false;
    while (i < text.size()) {
        while (i < text.size() && is_xml_space(text[i])) {
            ++i;
        }
        if (i >= text.size()) {
            break;
        }
        if (text[i] == '>') {
            *tag_end = i;
            return attrs;
        }
        if (text[i] == '/') {
            if (i + 1 < text.size() && text[i + 1] == '>') {
                *self_closing = true;
                *tag_end = i + 1;
                return attrs;
            }
            ++i;
            continue;
        }
        const std::size_t name_begin = i;
        while (i < text.size() && is_xml_name_char(text[i])) {
            ++i;
        }
        if (i == name_begin) {
            ++i; // not a name: step over it, as no attribute starts here
            continue;
        }
        Attribute a;
        a.name = text.substr(name_begin, i - name_begin);
        while (i < text.size() && is_xml_space(text[i])) {
            ++i;
        }
        if (i >= text.size() || text[i] != '=') {
            continue; // a name with no value: TinyXML refuses the document
        }
        ++i;
        while (i < text.size() && is_xml_space(text[i])) {
            ++i;
        }
        if (i < text.size() && (text[i] == '"' || text[i] == '\'')) {
            a.quote = text[i];
            a.begin = i + 1;
            const std::size_t close = text.find(a.quote, a.begin);
            a.end = close == std::string::npos ? text.size() : close;
            i = close == std::string::npos ? text.size() : close + 1;
        } else {
            a.begin = i;
            while (i < text.size() && !is_xml_space(text[i]) && text[i] != '/' && text[i] != '>') {
                ++i;
            }
            a.end = i;
        }
        attrs.push_back(std::move(a));
    }
    *tag_end = text.size();
    return attrs;
}

// A start tag found by `for_each_in_list`: where it begins (its `<`), the index
// of the `>` that closes it, and its attributes.
struct StartTag {
    std::size_t begin = 0;
    std::size_t end = 0;
    std::vector<Attribute> attributes;

    // The first attribute of this name, as TinyXML's Attribute() gives it.
    const Attribute *find(const std::string &name) const {
        for (const auto &a : attributes) {
            if (a.name == name) {
                return &a;
            }
        }
        return nullptr;
    }

    // Its value as TinyXML gives it, entities decoded (`k&gt;1` is `k>1`, and
    // an id written `&#107;` is `k`). The text as written where it holds a `&`
    // that starts no entity this reads.
    std::optional<std::string> value(const std::string &text, const std::string &name) const {
        const Attribute *a = find(name);
        if (a == nullptr) {
            return std::nullopt;
        }
        const std::string written = text.substr(a->begin, a->end - a->begin);
        return xml_unescape(written).value_or(written);
    }
};

// Calls `on_tag(const StartTag &)` for every `<child …>` start tag between the
// first `<list …>` and its `</list>`, in the order of the text. Tags in a
// comment or a CDATA section are not tags. Returns whether the list was found.
// The scan ends at the list's end tag, so for a list near the top of a large
// file (the parameters) it is the read of the file that costs.
template <typename OnTag>
bool for_each_in_list(const std::string &text, const std::string &list, const std::string &child,
                      OnTag &&on_tag) {
    bool in_list = false;
    bool found = false;
    std::size_t i = 0;
    while ((i = text.find('<', i)) != std::string::npos) {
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
        if (in_list && tag_named_at(text, i, list, /*closing=*/true)) {
            return true;
        }
        const bool is_list = !in_list && !found && tag_named_at(text, i, list);
        const bool is_child = in_list && tag_named_at(text, i, child);
        if (!is_list && !is_child) {
            ++i;
            continue;
        }
        StartTag tag;
        tag.begin = i;
        bool self_closing = false;
        tag.attributes = read_attributes(text, i + 1 + (is_list ? list.size() : child.size()),
                                         &tag.end, &self_closing);
        if (is_list) {
            found = true;
            if (self_closing) {
                return true;
            }
            in_list = true;
        } else {
            on_tag(static_cast<const StartTag &>(tag));
        }
        i = tag.end < text.size() ? tag.end + 1 : text.size();
    }
    return found;
}

// The bytes of the file at `path`, or nullopt where it is not a file that can
// be opened and read whole (a directory, a pipe).
inline std::optional<std::string> read_file(const std::string &path) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
        return std::nullopt;
    }
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        return std::nullopt;
    }
    // One read of the file's size: a character at a time is some fifteen times
    // slower, a sixth of a second on a 30 MB XML for each reader.
    const std::streamoff size = in.tellg();
    if (size < 0) {
        return std::nullopt;
    }
    std::string text(static_cast<std::size_t>(size), '\0');
    in.seekg(0);
    in.read(text.data(), size);
    if (in.gcount() != size) {
        return std::nullopt;
    }
    return text;
}

// `text` with the [begin, end) spans in `edits` replaced, each by its string.
// The spans are in the order of the text and do not overlap.
struct Edit {
    std::size_t begin = 0;
    std::size_t end = 0;
    std::string with;
};
inline std::string spliced(const std::string &text, const std::vector<Edit> &edits) {
    std::string out;
    out.reserve(text.size() + 32 * edits.size());
    std::size_t copied = 0;
    for (const auto &e : edits) {
        out.append(text, copied, e.begin - copied);
        out += e.with;
        copied = e.end;
    }
    out.append(text, copied, std::string::npos);
    return out;
}

// What to write over an attribute's value span so that it reads `value`: an
// unquoted value gets quotes, since `value` may hold what would end one.
inline Edit set_value(const Attribute &a, const std::string &value) {
    return {a.begin, a.end, a.quote ? value : '"' + value + '"'};
}

} // namespace bngsim::xmltags

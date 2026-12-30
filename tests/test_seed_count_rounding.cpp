// bngsim/tests/test_seed_count_rounding.cpp — unit tests for the cold-start
// stochastic seed-count rounding policy (GH #51).
//
// Exercises the header-only rewriter that bngsim applies to BNG XML before
// handing it to the network-free engines: round-half-up of fractional
// <Species concentration> values, the integer fast-path (no temp file), and the
// fail-safe (unresolvable tokens left verbatim). The end-to-end behavior through
// real NFsim/RuleMonkey is covered by python/tests/test_seed_count_rounding.py;
// this pins the rewriter contract directly.

#include "seed_count_rounding.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static int tests_run = 0;
static int tests_passed = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::cout << "    CHECK failed: " #cond " (line " << __LINE__ << ")\n";                \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

#define RUN_TEST(func)                                                                             \
    do {                                                                                           \
        ++tests_run;                                                                               \
        std::cout << "  " << #func << "... " << std::flush;                                        \
        int _rc = func();                                                                          \
        if (_rc == 0) {                                                                            \
            ++tests_passed;                                                                        \
            std::cout << "OK" << std::endl;                                                        \
        } else {                                                                                   \
            std::cout << "FAILED" << std::endl;                                                    \
        }                                                                                          \
    } while (0)

namespace seedround = bngsim::seedround;

static int test_round_half_up_count_matrix() {
    // The issue's representative values and exact halves (ties away from zero).
    CHECK(seedround::round_half_up_count(0.389) == 0);
    CHECK(seedround::round_half_up_count(0.10001) == 0);
    CHECK(seedround::round_half_up_count(5.7) == 6);
    CHECK(seedround::round_half_up_count(155.6747) == 156);
    CHECK(seedround::round_half_up_count(466.98) == 467);
    CHECK(seedround::round_half_up_count(0.5) == 1);
    CHECK(seedround::round_half_up_count(1.5) == 2);
    CHECK(seedround::round_half_up_count(2.5) == 3);
    CHECK(seedround::round_half_up_count(3.5) == 4);
    // Idempotent on integers.
    CHECK(seedround::round_half_up_count(0.0) == 0);
    CHECK(seedround::round_half_up_count(5.0) == 5);
    CHECK(seedround::round_half_up_count(467.0) == 467);
    // Symmetric (never arises for populations, but defined).
    CHECK(seedround::round_half_up_count(-0.5) == -1);
    CHECK(seedround::round_half_up_count(-2.5) == -3);
    return 0;
}

static std::filesystem::path write_temp(const std::string &contents) {
    static int counter = 0;
    auto p = std::filesystem::temp_directory_path() /
             ("bngsim_seedround_test_in_" + std::to_string(::getpid()) + "_" +
              std::to_string(counter++) + ".xml");
    std::ofstream out(p);
    out << contents;
    out.close();
    return p;
}

static std::string read_file(const std::filesystem::path &p) {
    std::ifstream in(p);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

static const char *XML_HEAD =
    "<?xml version=\"1.0\"?>\n<sbml><model id=\"m\">\n  <ListOfParameters>\n";
static const char *XML_MID = "  </ListOfParameters>\n  <ListOfSpecies>\n";
static const char *XML_TAIL = "  </ListOfSpecies>\n</model></sbml>\n";

static int test_literal_fractional_rounds() {
    std::string xml = std::string(XML_HEAD) + XML_MID +
                      "    <Species id=\"S1\" concentration=\"5.7\" name=\"X()\"/>\n" + XML_TAIL;
    auto in = write_temp(xml);
    auto out = seedround::write_seed_rounded_xml(in.string(), {});
    CHECK(out.has_value());
    std::string body = read_file(*out);
    CHECK(body.find("concentration=\"6\"") != std::string::npos);
    CHECK(body.find("5.7") == std::string::npos);
    std::filesystem::remove(in);
    std::filesystem::remove(*out);
    return 0;
}

static int test_param_id_concentration_rounds() {
    // concentration references a parameter whose value= is fractional.
    std::string xml = std::string(XML_HEAD) + "    <Parameter id=\"n_init\" value=\"1.9\"/>\n" +
                      XML_MID + "    <Species id=\"S1\" concentration=\"n_init\" name=\"X()\"/>\n" +
                      XML_TAIL;
    auto in = write_temp(xml);
    auto out = seedround::write_seed_rounded_xml(in.string(), {});
    CHECK(out.has_value());
    std::string body = read_file(*out);
    CHECK(body.find("concentration=\"2\"") != std::string::npos);
    std::filesystem::remove(in);
    std::filesystem::remove(*out);
    return 0;
}

static int test_overlay_wins_over_xml_value() {
    // Overlay (e.g. a setParameter override) supersedes the XML value= attr.
    std::string xml = std::string(XML_HEAD) + "    <Parameter id=\"n_init\" value=\"1.9\"/>\n" +
                      XML_MID + "    <Species id=\"S1\" concentration=\"n_init\" name=\"X()\"/>\n" +
                      XML_TAIL;
    auto in = write_temp(xml);
    std::unordered_map<std::string, double> overlay{{"n_init", 5.7}};
    auto out = seedround::write_seed_rounded_xml(in.string(), overlay);
    CHECK(out.has_value());
    std::string body = read_file(*out);
    CHECK(body.find("concentration=\"6\"") != std::string::npos); // 5.7 -> 6, not 1.9 -> 2
    std::filesystem::remove(in);
    std::filesystem::remove(*out);
    return 0;
}

static int test_integer_only_returns_nullopt() {
    // No fractional seed → byte-identical → nullopt (fast path, no temp file).
    std::string xml = std::string(XML_HEAD) + "    <Parameter id=\"k\" value=\"100\"/>\n" +
                      XML_MID +
                      "    <Species id=\"S1\" concentration=\"5000\" name=\"X()\"/>\n"
                      "    <Species id=\"S2\" concentration=\"k\" name=\"Y()\"/>\n" +
                      XML_TAIL;
    auto in = write_temp(xml);
    auto out = seedround::write_seed_rounded_xml(in.string(), {});
    CHECK(!out.has_value());
    std::filesystem::remove(in);
    return 0;
}

static int test_unresolvable_token_left_verbatim() {
    // A compound expression bngsim does not resolve is left for the engine to
    // handle exactly as before (fail-safe): no rounding, nullopt.
    std::string xml = std::string(XML_HEAD) + "    <Parameter id=\"a\" value=\"1.0\"/>\n" +
                      XML_MID + "    <Species id=\"S1\" concentration=\"a+0.5\" name=\"X()\"/>\n" +
                      XML_TAIL;
    auto in = write_temp(xml);
    auto out = seedround::write_seed_rounded_xml(in.string(), {});
    CHECK(!out.has_value());
    std::filesystem::remove(in);
    return 0;
}

static int test_missing_source_is_fail_safe() {
    auto out = seedround::write_seed_rounded_xml("/nonexistent/path/to/model.xml", {});
    CHECK(!out.has_value());
    return 0;
}

// Issue #1954: each amount that is rounded is reported, from a literal, a
// parameter id and the caller's own amount alike, with its species' name; a
// whole-number amount is not, and an unreadable source reports none.
static int test_rounded_seeds_are_reported() {
    std::string xml = std::string(XML_HEAD) +
                      "    <Parameter id=\"LT\" type=\"Constant\" value=\"1806.6\"/>\n" + XML_MID +
                      "    <Species id=\"S1\" concentration=\"LT\" name=\"A()\"/>\n"
                      "    <Species id=\"S2\" concentration=\"19.2\" name=\"B()\"/>\n"
                      "    <Species id=\"S3\" concentration=\"7\" name=\"C()\"/>\n"
                      "    <Species id=\"S4\" concentration=\"3\" name=\"D()\"/>\n"
                      "    <Species id=\"S5\" concentration=\"2.5\"/>\n" +
                      XML_TAIL;
    auto in = write_temp(xml);
    std::vector<std::string> applied;
    std::vector<seedround::RoundedSeed> rounded;
    auto out =
        seedround::write_seed_rounded_xml(in.string(), {}, {{"S4", 0.5}}, &applied, &rounded);
    CHECK(out.has_value());
    CHECK(rounded.size() == 4);
    CHECK(rounded[0].id == "S1" && rounded[0].name == "A()");
    CHECK(rounded[0].amount == 1806.6 && rounded[0].count == 1807);
    CHECK(rounded[1].name == "B()" && rounded[1].amount == 19.2 && rounded[1].count == 19);
    CHECK(rounded[2].id == "S4" && rounded[2].name == "D()");
    CHECK(rounded[2].amount == 0.5 && rounded[2].count == 1);
    CHECK(rounded[3].id == "S5" && rounded[3].name.empty() && rounded[3].count == 3);
    // Only S4's amount is the caller's; the engine alone reads the others.
    CHECK(!rounded[0].from_caller && !rounded[1].from_caller);
    CHECK(rounded[2].from_caller && !rounded[3].from_caller);
    std::filesystem::remove(*out);

    // The caller's amount rounds to the count the XML already holds, and no
    // other line changes: no copy is written, and the rounding is still told.
    auto same = seedround::write_seed_rounded_xml(in.string(), {{"LT", 1806.0}},
                                                  {{"S2", 19.0}, {"S3", 6.6}, {"S5", 2.0}},
                                                  &applied, &rounded);
    CHECK(same.has_value()); // S2 and S5 are written as given
    std::filesystem::remove(*same);
    std::string literal = std::string(XML_HEAD) + XML_MID +
                          "    <Species id=\"S1\" concentration=\"7\" name=\"C()\"/>\n" + XML_TAIL;
    auto in_literal = write_temp(literal);
    rounded.clear(); // or the last call's S3, the same amount, would pass for this one's
    auto unchanged = seedround::write_seed_rounded_xml(in_literal.string(), {}, {{"S1", 6.6}},
                                                       &applied, &rounded);
    CHECK(!unchanged.has_value());
    CHECK(rounded.size() == 1 && rounded[0].name == "C()" && rounded[0].from_caller);
    CHECK(rounded[0].amount == 6.6 && rounded[0].count == 7);
    std::filesystem::remove(in_literal);

    // Whole numbers throughout: nothing rewritten, nothing reported.
    rounded.assign(1, seedround::RoundedSeed{});
    auto whole = seedround::write_seed_rounded_xml(in.string(), {{"LT", 1806.0}},
                                                   {{"S2", 19.0}, {"S5", 2.0}}, &applied, &rounded);
    CHECK(whole.has_value()); // S2 and S5 are written as given
    CHECK(rounded.empty());
    std::filesystem::remove(*whole);
    std::filesystem::remove(in);

    // The fail-safe leaves the engine to truncate: nothing was rounded, and
    // what the caller holds is left as it was.
    rounded.assign(1, seedround::RoundedSeed{});
    auto missing =
        seedround::write_seed_rounded_xml("/no/such/file.xml", {}, {}, &applied, &rounded);
    CHECK(!missing.has_value());
    CHECK(rounded.size() == 1);
    return 0;
}

// The tags are read as the engines' XML readers read them, not by line: a file
// with other line breaks than BNG2.pl's had no seed rounded and no caller's
// amount written (the caller then failed with "could not seed species").
static int test_tags_are_found_wherever_the_line_breaks_fall() {
    const std::string param = "<Parameter id=\"n_init\" value=\"1.9\"/>";
    const std::string species = "<Species id=\"S1\" concentration=\"n_init\" name=\"X()\"/>";
    const std::string layouts[] = {
        // on one line
        "<sbml><model id=\"m\"><ListOfParameters>" + param + "</ListOfParameters><ListOfSpecies>" +
            species + "</ListOfSpecies></model></sbml>",
        // a tag over several lines, spaces round the equals signs, single quotes
        std::string(XML_HEAD) + "    <Parameter id = 'n_init'\n       value = '1.9'/>\n" + XML_MID +
            "    <Species id=\"S1\"\n      concentration = 'n_init'\n      name=\"X()\"/>\n" +
            XML_TAIL,
        // the amount first; a commented-out species and parameter ahead of the real ones
        std::string(XML_HEAD) + "    <!-- <Parameter id=\"n_init\" value=\"7\"/> -->" + param +
            "\n" + XML_MID +
            "    <!-- <Species id=\"S1\" concentration=\"3.5\"/> -->\n"
            "    <Species concentration=\"n_init\" name=\"a>b\" id=\"S1\"/>\n" +
            XML_TAIL,
    };
    for (const auto &xml : layouts) {
        auto in = write_temp(xml);
        std::vector<seedround::RoundedSeed> rounded;
        auto out = seedround::write_seed_rounded_xml(in.string(), {}, {}, nullptr, &rounded);
        CHECK(out.has_value());
        const std::string body = read_file(*out);
        CHECK(body.find("concentration=\"2\"") != std::string::npos ||
              body.find("concentration = '2'") != std::string::npos);
        // Nothing else moved: the copy is the source but for that value.
        CHECK(body.size() == xml.size() - std::string("n_init").size() + 1);
        CHECK(rounded.size() == 1 && rounded[0].id == "S1" && rounded[0].count == 2);
        std::filesystem::remove(*out);

        // The caller's own amount is written, and reported as written.
        std::vector<std::string> applied;
        auto pinned = seedround::write_seed_rounded_xml(in.string(), {}, {{"S1", 41.0}}, &applied);
        CHECK(pinned.has_value());
        CHECK(applied.size() == 1 && applied[0] == "S1");
        const std::string held = read_file(*pinned);
        CHECK(held.find("concentration=\"41\"") != std::string::npos ||
              held.find("concentration = '41'") != std::string::npos);
        std::filesystem::remove(in);
        std::filesystem::remove(*pinned);
    }
    return 0;
}

// An unquoted value is written back in quotes, and a species outside
// <ListOfSpecies> (or in a comment) is not a seed.
static int test_an_unquoted_amount_and_a_species_elsewhere() {
    std::string xml = std::string(XML_HEAD) + XML_MID +
                      "    <Species id=S1 concentration=5.7 name=X/>\n" + XML_TAIL +
                      "<Other><Species id=\"S9\" concentration=\"0.5\"/></Other>\n";
    auto in = write_temp(xml);
    auto out = seedround::write_seed_rounded_xml(in.string(), {});
    CHECK(out.has_value());
    const std::string body = read_file(*out);
    CHECK(body.find("concentration=\"6\" name=X/>") != std::string::npos);
    CHECK(body.find("concentration=\"0.5\"") != std::string::npos);
    std::filesystem::remove(in);
    std::filesystem::remove(*out);
    return 0;
}

// A seed amount worked out in full where the file has its eight digits: one
// that is a whole count in the file was not rounded by anyone.
static int test_a_whole_count_in_the_file_is_not_a_rounded_seed() {
    std::string xml = std::string(XML_HEAD) + "    <Parameter id=\"A0\" value=\"57\"/>\n" +
                      "    <Parameter id=\"B0\" value=\"56.5\"/>\n" +
                      "    <Parameter id=\"C0\" value=\"58\"/>\n" + XML_MID +
                      "    <Species id=\"S1\" concentration=\"A0\" name=\"A\"/>\n" +
                      "    <Species id=\"S2\" concentration=\" B0 \" name=\"B\"/>\n" +
                      "    <Species id=\"S3\" concentration=\"C0\" name=\"C\"/>\n" + XML_TAIL;
    auto in = write_temp(xml);
    // In full: 0.57*100, 56.5 itself, and one that rounds to another count
    // than the file's.
    const std::unordered_map<std::string, double> full = {
        {"A0", 0.57 * 100}, {"B0", 56.5}, {"C0", 57.25}};
    const std::unordered_map<std::string, double> written = {
        {"A0", 57.0}, {"B0", 56.5}, {"C0", 58.0}};
    CHECK(0.57 * 100 != 57.0);

    std::vector<seedround::RoundedSeed> rounded;
    auto out = seedround::write_seed_rounded_xml(in.string(), full, {}, nullptr, &rounded, &written);
    CHECK(out.has_value());
    const std::string body = read_file(*out);
    // Each is written as its count, the file's count among them...
    CHECK(body.find("id=\"S1\" concentration=\"57\"") != std::string::npos);
    CHECK(body.find("id=\"S2\" concentration=\"57\"") != std::string::npos);
    CHECK(body.find("id=\"S3\" concentration=\"57\"") != std::string::npos);
    // ...and only the two the file does not hold as that count are reported.
    CHECK(rounded.size() == 2);
    CHECK(rounded[0].id == "S2" && rounded[0].amount == 56.5 && rounded[0].count == 57);
    CHECK(rounded[1].id == "S3" && rounded[1].amount == 57.25 && rounded[1].count == 57);
    std::filesystem::remove(*out);

    // Without the file's numbers, as with a parameter the caller set: all three.
    rounded.clear();
    auto plain = seedround::write_seed_rounded_xml(in.string(), full, {}, nullptr, &rounded);
    CHECK(plain.has_value());
    CHECK(rounded.size() == 3 && rounded[0].id == "S1" && rounded[0].count == 57);
    std::filesystem::remove(*plain);
    std::filesystem::remove(in);
    return 0;
}

int main() {
    std::cout << "Running seed-count rounding tests (GH #51)\n";
    RUN_TEST(test_round_half_up_count_matrix);
    RUN_TEST(test_literal_fractional_rounds);
    RUN_TEST(test_param_id_concentration_rounds);
    RUN_TEST(test_overlay_wins_over_xml_value);
    RUN_TEST(test_integer_only_returns_nullopt);
    RUN_TEST(test_unresolvable_token_left_verbatim);
    RUN_TEST(test_missing_source_is_fail_safe);
    RUN_TEST(test_rounded_seeds_are_reported);
    RUN_TEST(test_tags_are_found_wherever_the_line_breaks_fall);
    RUN_TEST(test_an_unquoted_amount_and_a_species_elsewhere);
    RUN_TEST(test_a_whole_count_in_the_file_is_not_a_rounded_seed);
    std::cout << "\n" << tests_passed << "/" << tests_run << " tests passed\n";
    return (tests_passed == tests_run) ? 0 : 1;
}

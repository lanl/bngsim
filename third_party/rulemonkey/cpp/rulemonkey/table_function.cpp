#include "table_function.hpp"

#include "c_number.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace rulemonkey {

TableFunction::TableFunction(std::string name, std::vector<double> xs, std::vector<double> ys,
                             std::string counter_name, TfunMethod method)
    : name_(std::move(name)), counter_name_(std::move(counter_name)), xs_(std::move(xs)),
      ys_(std::move(ys)), method_(method) {
  if (xs_.size() < 2)
    throw std::runtime_error("tfun '" + name_ + "': requires at least 2 data points");
  if (xs_.size() != ys_.size())
    throw std::runtime_error("tfun '" + name_ + "': x and y arrays must have equal length");
  // An x must not be NaN (issue #146).  Every comparison with NaN is false,
  // so the ordering test below let one through, and evaluate()'s binary
  // search needs the xs sorted: with NaN last, a finite index could run the
  // search off the end.  `.tfun` files and inline xData are both read with
  // strtod, which accepts "nan".
  for (size_t i = 0; i < xs_.size(); ++i) {
    if (std::isnan(xs_[i]))
      throw std::runtime_error("tfun '" + name_ + "': x value " + std::to_string(i + 1) +
                               " is NaN");
  }
  for (size_t i = 1; i < xs_.size(); ++i) {
    if (xs_[i] <= xs_[i - 1])
      throw std::runtime_error("tfun '" + name_ + "': x values must be strictly increasing");
  }
}

TableFunction TableFunction::from_file(const std::string& name, const std::string& filepath,
                                       const std::string& counter_name, TfunMethod method) {
  std::ifstream in(filepath);
  if (!in.is_open())
    throw std::runtime_error("tfun '" + name + "': cannot open file '" + filepath + "'");

  std::vector<double> xs, ys;
  std::string line;
  bool header_found = false;

  while (std::getline(in, line)) {
    // Trim leading whitespace
    auto start = line.find_first_not_of(" \t");
    if (start == std::string::npos)
      continue;
    line = line.substr(start);

    if (line[0] == '#') {
      if (!header_found) {
        // First comment line is the header — validate column names
        header_found = true;
      }
      continue;
    }

    // The two columns as text, then each in the "C" locale (issue #122):
    // `iss >> x` would read them in the C++ global locale, where a host's
    // decimal-comma locale can take the `.` for a thousands separator.
    std::istringstream iss(line);
    std::string x_text;
    std::string y_text;
    if (!(iss >> x_text >> y_text))
      // Error path; one-time allocation cost is irrelevant.
      // NOLINTNEXTLINE(performance-inefficient-string-concatenation)
      throw std::runtime_error("tfun '" + name + "': malformed data line: " + line);
    xs.push_back(parse_c_double(x_text, "tfun '" + name + "'"));
    ys.push_back(parse_c_double(y_text, "tfun '" + name + "'"));
  }

  return {name, std::move(xs), std::move(ys), counter_name, method};
}

double TableFunction::evaluate(double x) const {
  // Boundary semantics match BNG Network3 (`bng2/Network3/src/model/tfun.cpp`):
  // out-of-range x clamps to the nearest endpoint y, not 0 (NFsim's TFUN
  // returns 0 for x < xs.front() because its CompositeFunction lazily advances
  // an internal cursor — that is implementation detail of NFsim's streaming
  // counter, not a BNG-spec semantic).  Authors who want zero-before-table
  // behavior must place an explicit (xs[0], 0) leading sample.
  //
  // A NaN index has no table value (issue #146).  Both endpoint tests are
  // false for NaN, so it used to reach the binary search, which put it past
  // the last breakpoint: the step method returned ys.back(), and the linear
  // method read xs[n] and ys[n].  It now gives NaN, which the rate law
  // carries as a NaN rate.  An infinite index is ordered, and clamps.
  if (std::isnan(x))
    return x;
  if (x <= xs_.front())
    return ys_.front();
  if (x >= xs_.back())
    return ys_.back();

  // Binary search for the interval [xs[i], xs[i+1]) containing x.
  auto it = std::upper_bound(xs_.begin(), xs_.end(), x);
  size_t const i = static_cast<size_t>(it - xs_.begin()) - 1;

  if (method_ == TfunMethod::Step) {
    // Step interpolation: f(x) = ys[i] for x in [xs[i], xs[i+1]).  This is
    // a RIGHT-continuous step function — at the breakpoint x = xs[i+1] the
    // value jumps to ys[i+1] (lim_{t→xs[i+1]+} f(t) = f(xs[i+1]) = ys[i+1]).
    // BNG Network3's `Tfun::stepInterpolate` mislabels this as "left-
    // continuous" in its comment but implements identical semantics; we
    // match BNG's behavior exactly and keep the terminology accurate here.
    return ys_[i];
  }

  // Linear interpolation between (xs[i], ys[i]) and (xs[i+1], ys[i+1]).
  double const x0 = xs_[i], x1 = xs_[i + 1];
  double const y0 = ys_[i], y1 = ys_[i + 1];
  double const t = (x - x0) / (x1 - x0);
  return y0 + (t * (y1 - y0));
}

} // namespace rulemonkey

#pragma once

// Internal to the engine, not part of the public API.  A header of its own so
// that tests/cpp/mol_set_test.cpp can drive it: a molecule listed twice, or one
// the set has lost track of, mostly costs the engine time and not a wrong
// count, so a test of a whole model does not see it.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace rulemonkey::engine_detail {

// A set of molecules that is kept and filled again for each event (issue
// #133).  The ids are in a list, and `place_` has where in it each one is.  An
// id is in the set if the list holds it at that place, so to empty the set is
// to empty the list, whatever `place_` still says.  Walked in the order the ids
// went in, except that the last one takes the place of one erased.
class MolSet {
public:
  MolSet() = default;
  MolSet(const MolSet&) = delete; // copies a place for every molecule of the pool
  MolSet& operator=(const MolSet&) = delete;
  MolSet(MolSet&&) = default;
  MolSet& operator=(MolSet&&) = default;
  ~MolSet() = default;

  bool contains(int mid) const {
    auto const m = static_cast<std::size_t>(mid);
    return mid >= 0 && m < place_.size() && place_[m] < list_.size() && list_[place_[m]] == mid;
  }
  void insert(int mid) {
    if (mid < 0 || contains(mid))
      return;
    auto const m = static_cast<std::size_t>(mid);
    if (m >= place_.size())
      place_.resize(std::max(m + 1, 2 * place_.size()), 0);
    place_[m] = static_cast<uint32_t>(list_.size());
    list_.push_back(mid);
  }
  void insert_all(const MolSet& other) {
    for (int const mid : other)
      insert(mid);
  }
  void erase(int mid) {
    if (!contains(mid))
      return;
    uint32_t const at = place_[static_cast<std::size_t>(mid)];
    list_[at] = list_.back();
    place_[static_cast<std::size_t>(list_[at])] = at;
    list_.pop_back();
  }
  void clear() { list_.clear(); }

  std::size_t size() const { return list_.size(); }
  bool empty() const { return list_.empty(); }
  int operator[](std::size_t i) const { return list_[i]; }
  std::vector<int>::const_iterator begin() const { return list_.begin(); }
  std::vector<int>::const_iterator end() const { return list_.end(); }
  const std::vector<int>& list() const { return list_; }

private:
  std::vector<int> list_;
  std::vector<uint32_t> place_; // [molecule], up to the largest id seen
};

} // namespace rulemonkey::engine_detail

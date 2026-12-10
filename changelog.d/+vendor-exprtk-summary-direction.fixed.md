- **`scripts/vendor_exprtk.py --summary` counted the header diff backwards.** It
  diffed the candidate header against the vendored one, so a refresh that adds
  192 lines and removes 63 was reported as 63 insertions and 192 deletions. It
  now counts from the vendored header to the candidate.

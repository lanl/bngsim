- **`uv sync --extra dev --group parity` works on a fresh checkout.** It failed
  with `No module named pip`: PyBioNetGen's `setup.py` runs `python -m pip`, and
  uv puts no pip in a venv. The group now brings pip and setuptools itself. This
  affects contributors only; no installed package changes.

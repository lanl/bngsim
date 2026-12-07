- **`scripts/rebuild_editable.py --help` started a full rebuild.** The script read
  no arguments, so `--help` or a mistyped flag ran the configure and rebuild in
  the shared build tree. It now reads its command line first: `--help` prints
  what it does and the CMake settings an environment variable can set, and any
  argument is refused before anything is built.

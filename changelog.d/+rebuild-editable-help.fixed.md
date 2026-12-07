- **`scripts/rebuild_editable.py --help` started a full rebuild.** The script read
  no arguments, so `--help` or a mistyped flag ran the configure and rebuild in
  the shared build tree. It now reads its command line first: `--help` prints
  what it does and the build type and feature and tuning options an environment
  variable of the same name asks for, and any argument is refused before
  anything is built.

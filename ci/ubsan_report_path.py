#!/usr/bin/env python3
"""Send UBSan's reports to the file UBSAN_OPTIONS's log_path names (#1901).

sanitizers.yml's python job builds the extension with GCC's
``-fsanitize=address,undefined`` and preloads both runtimes into the test
interpreter, libasan first. GCC ships them as two libraries, each with its own
copy of the sanitizers' common code, and so its own report file, and both
export the function that sets it, ``__sanitizer_set_report_path``. UBSan reads
log_path from UBSAN_OPTIONS and passes it to that function by name, and the
dynamic linker resolves the name to the first library that defines it, libasan
(``LD_DEBUG=bindings`` shows libubsan's call bound there on ubuntu-latest's
GCC 15). UBSan's own report file stays stderr. An xdist worker that UBSan stops
(halt_on_error=1) then takes its report with it: for five nights the job's log
said only "worker 'gwN' crashed" and "No sanitizer reports".

Imported at the start of every interpreter of the job's virtual environment,
through the .pth file ``--install`` writes, this module calls libubsan's own
copy of the function, looked up on libubsan's handle, with the same path. It
does nothing in an interpreter that has not preloaded libubsan, or where
UBSAN_OPTIONS names no log_path, and it never stops an interpreter from
starting: the job's guard step plants a UBSan report and fails when it is not
where log_path says.

    python3 ci/ubsan_report_path.py --install SITE_PACKAGES
"""

from __future__ import annotations

import os
import re
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

# The rest is imported where it is used: this module is imported at the start of
# every interpreter of the environment it is installed in.

#: The name the module is installed under in the virtual environment.
MODULE = "bngsim_ci_ubsan_report_path"

#: One flag of a sanitizer options string, which separates flags by spaces,
#: colons or commas and lets a value be quoted to hold them.
_LOG_PATH = re.compile(r"""(?:^|[\s:,])log_path=(?:'([^']*)'|"([^"]*)"|([^\s:,'"]*))""")


def log_path(options: str) -> str | None:
    """The log_path *options* sets (the last, as the sanitizers read it), or
    None where it sets none or sets it empty."""
    found = [next(g for g in m.groups() if g is not None) for m in _LOG_PATH.finditer(options)]
    return found[-1] if found and found[-1] else None


def ubsan_library(preload: str) -> str | None:
    """The libubsan *preload* (an LD_PRELOAD value) names, or None."""
    for entry in re.split(r"[\s:]+", preload):
        if os.path.basename(entry).startswith("libubsan"):
            return entry
    return None


def point(environ: Mapping[str, str] = os.environ) -> bool:
    """Set the preloaded libubsan's own report path to UBSAN_OPTIONS's
    log_path. Whether it was set."""
    library = ubsan_library(environ.get("LD_PRELOAD", ""))
    path = log_path(environ.get("UBSAN_OPTIONS", ""))
    if library is None or path is None:
        return False
    import ctypes

    # A handle's lookup starts in that library, so this is libubsan's copy,
    # where a lookup by name alone would find libasan's.
    ctypes.CDLL(library).__sanitizer_set_report_path(path.encode())
    return True


def _point_quietly() -> None:
    """``point()`` for the .pth line: an interpreter starts whatever happens."""
    import contextlib

    # The guard step in sanitizers.yml fails when the path did not take.
    with contextlib.suppress(Exception):
        point()


def install(site_packages: Path) -> None:
    """Copy this module into *site_packages* and add the .pth line that imports
    it at every start of that environment's interpreter."""
    import shutil

    shutil.copyfile(__file__, site_packages / f"{MODULE}.py")
    (site_packages / f"{MODULE}.pth").write_text(
        f"import {MODULE}; {MODULE}._point_quietly()\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--install", metavar="SITE_PACKAGES", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.install.is_dir():
        print(f"error: {args.install} is not a directory", file=sys.stderr)
        return 2
    install(args.install)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

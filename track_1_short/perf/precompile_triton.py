"""Launch run.sh with a private GCC precompiled header for cold Triton builds.

Triton compiles a C launcher for each distinct kernel signature. Reuse its
header prefix across all ranks. This optional wrapper affects only the C
launchers, and leaves Triton's GPU compilation and cache keys unchanged.
"""

import importlib.util
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sysconfig
import tempfile


PREAMBLE = """#include "cuda.h"
#include <dlfcn.h>
#include <stdbool.h>
#include <stdlib.h>
#define PY_SSIZE_T_CLEAN
#include <Python.h>
"""


def main():
    cc = shutil.which(os.environ.get("CC", "gcc"))
    if not cc or "gcc" not in Path(cc).resolve().name:
        raise RuntimeError("The optional precompiled launcher header requires GCC")
    triton = importlib.util.find_spec("triton")
    if triton is None or triton.origin is None:
        raise RuntimeError("Triton is required to build its launcher header")
    backend = Path(triton.origin).parent / "backends" / "nvidia"
    cuda = backend / "include"
    driver = backend / "driver.py"
    if not driver.is_file() or PREAMBLE not in driver.read_text().replace(r'\"', '"'):
        raise RuntimeError("Unknown Triton launcher layout. Use bash run.sh without precompilation.")

    # The C wrappers marshal arguments. Spending time optimizing them
    # buys little when training replays CUDA graphs. Use the same level
    # for the header so GCC accepts the precompiled copy.
    with tempfile.TemporaryDirectory(prefix="track2-cc-") as work:
        header = Path(work) / "launch.h"
        header.write_text(PREAMBLE)
        subprocess.run([cc, "-O0", "-fPIC", "-Wno-psabi", "-I", str(cuda),
                        "-I", sysconfig.get_paths()["include"], "-x", "c-header", str(header),
                        "-o", str(header) + ".gch"], check=True)
        wrapper = Path(work) / "cc"
        launch = shlex.join([cc, "-include", str(header)])
        wrapper.write_text(f"""#!/bin/sh
case "$1" in
  */__triton_launcher.c) exec {launch} "$@" -O0 -pipe ;;
  *) exec {shlex.quote(cc)} "$@" ;;
esac
""")
        wrapper.chmod(0o700)
        return subprocess.run(["bash", "run.sh"], env=dict(os.environ, CC=str(wrapper))).returncode


if __name__ == "__main__":
    raise SystemExit(main())

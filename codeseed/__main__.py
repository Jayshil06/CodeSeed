import os
import shutil
import sys
import sysconfig

from .assistant import main


def path_hint():
    """When only python -m codeseed works, say where the codeseed command was installed."""
    if shutil.which("codeseed"):
        return
    name = "codeseed.exe" if os.name == "nt" else "codeseed"
    for scheme in dict.fromkeys((sysconfig.get_default_scheme(), sysconfig.get_preferred_scheme("user"))):
        folder = sysconfig.get_path("scripts", scheme)
        if os.path.isfile(os.path.join(folder, name)):
            print(
                f"Tip: the codeseed command is in {folder}, which is not on your PATH. "
                "Add that folder to PATH to type codeseed directly, or keep using python -m codeseed.",
                file=sys.stderr,
            )
            return


if __name__ == "__main__":
    path_hint()
    raise SystemExit(main())

"""Start the browser viewer: ``hand2hand-viewer`` or ``python -m hand2hand.viewer``.

The viewer is a set of static files (HTML/JS) with a small local server, ``web/serve.py``.
It is shipped with the package as data and does not use the rest of the library, except for
its conversion page. This module only finds those files and runs the server.
"""

from __future__ import annotations

import runpy
from pathlib import Path


def web_dir() -> Path:
    """Directory with the viewer's files."""
    here = Path(__file__).resolve().parent
    # A source checkout (``web/`` at the repository root) comes first, then the installed copy.
    for path in (here.parents[1] / "web", here / "web"):
        if (path / "serve.py").is_file() and (path / "index.html").is_file():
            return path
    raise FileNotFoundError(
        "The viewer files were not found. Reinstall hand2hand, or run web/serve.py from a "
        "clone of the repository."
    )


def main() -> None:
    """Run the viewer's server. Options: ``--model-dir PATH``, ``--port N``, ``--no-browser``."""
    runpy.run_path(str(web_dir() / "serve.py"), run_name="__main__")


if __name__ == "__main__":
    main()

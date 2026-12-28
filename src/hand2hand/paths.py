"""Resolution of user-provided model directories.

Model files are never bundled with hand2hand. Users download them from the
official websites and tell hand2hand where they are.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Union

PathLike = Union[str, "os.PathLike[str]"]

ENV_MODEL_DIR = "HAND2HAND_MODEL_DIR"
DEFAULT_MODEL_DIR = Path("models")


class ModelNotFoundError(FileNotFoundError):
    """Raised when a model file cannot be located."""


def resolve_model_dir(model_dir: PathLike | None = None) -> Path:
    """Return the model root: ``model_dir`` > ``$HAND2HAND_MODEL_DIR`` > ``./models``."""
    if model_dir is not None:
        return Path(model_dir).expanduser()
    env = os.environ.get(ENV_MODEL_DIR)
    if env:
        return Path(env).expanduser()
    return DEFAULT_MODEL_DIR


def find_model_file(
    filename: str,
    candidates: Sequence[str],
    model_dir: PathLike | None = None,
    *,
    model_name: str,
    download_url: str,
) -> Path:
    """Find ``filename`` under the model root.

    ``model_dir`` may point to the file itself, to a directory containing it, or to
    the model root; each relative directory in ``candidates`` is tried in order.
    """
    root = resolve_model_dir(model_dir)
    if root.is_file():
        return root
    tried = []
    for rel in ("", *candidates):
        path = root / rel / filename
        tried.append(path)
        if path.is_file():
            return path
    tried_str = "\n".join(f"  - {p}" for p in tried)
    raise ModelNotFoundError(
        f"{model_name} model file '{filename}' was not found. Tried:\n{tried_str}\n"
        f"Download {model_name} from {download_url} (a license agreement is required), "
        f"extract it, and pass its location via `model_dir=` or the {ENV_MODEL_DIR} "
        "environment variable."
    )

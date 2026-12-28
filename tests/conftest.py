from __future__ import annotations

import os
from pathlib import Path

import pytest

from hand2hand.paths import ENV_MODEL_DIR


def real_model_dir_or_skip(marker: str) -> Path:
    """Return the user's model root if ``<root>/<marker>`` exists, otherwise skip the test.

    Real model files are never committed; tests that need them run only locally.
    """
    for candidate in (os.environ.get(ENV_MODEL_DIR), "models"):
        if candidate and (Path(candidate) / marker).exists():
            return Path(candidate)
    pytest.skip(f"Real model files are not available ({marker})")

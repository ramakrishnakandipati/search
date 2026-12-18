import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(scope="session")
def pipe():
    """Shared pipeline; builds data/index once if artifacts are missing."""
    from src.pipeline import get_pipeline
    p = get_pipeline()
    p.ensure_ready()
    return p
